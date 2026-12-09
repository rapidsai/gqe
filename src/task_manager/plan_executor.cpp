/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <gqe/task_manager/plan_executor.hpp>

#include <gqe/optimizer/statistics.hpp>
#include <gqe/physical/snapshot.hpp>
#include <gqe/rpc/serialization/statistics.hpp>
#include <gqe/storage/in_memory.hpp>
#include <gqe/task_manager_context.hpp>
#include <gqe/utility/cudf_to_arrow.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/logger.hpp>

#include <cudf/interop.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <arrow/api.h>
#include <arrow/c/bridge.h>
#include <arrow/io/api.h>
#include <arrow/ipc/api.h>

#include <format>
#include <stdexcept>

namespace gqe::task_manager {

/// Serialize result views to Arrow IPC bytes.
std::string plan_executor::serialize_to_arrow_ipc(std::span<cudf::table_view const> result_views,
                                                  cuda::stream_ref stream,
                                                  rmm::device_async_resource_ref mr)
{
  std::vector<std::string> column_names;
  auto num_cols = result_views[0].num_columns();
  column_names.reserve(num_cols);
  for (cudf::size_type i = 0; i < num_cols; ++i) {
    column_names.push_back(std::format("column_{}", i));
  }

  auto batch  = gqe::utility::cudf_table_to_arrow(result_views, column_names, stream, mr);
  auto sink   = arrow::io::BufferOutputStream::Create().ValueOrDie();
  auto writer = arrow::ipc::MakeStreamWriter(sink, batch->schema()).ValueOrDie();
  auto status = writer->WriteRecordBatch(*batch);
  if (!status.ok()) {
    throw std::runtime_error(std::format("Failed to write Arrow IPC: {}", status.ToString()));
  }
  status = writer->Close();
  if (!status.ok()) {
    throw std::runtime_error(
      std::format("Failed to close Arrow IPC writer: {}", status.ToString()));
  }
  auto buffer = sink->Finish().ValueOrDie();
  return std::string(reinterpret_cast<char const*>(buffer->data()), buffer->size());
}

namespace {

/// Read the single record batch out of an Arrow IPC stream buffer.
std::shared_ptr<arrow::RecordBatch> deserialize_arrow_ipc(std::string const& bytes)
{
  auto buffer = arrow::Buffer::FromString(bytes);
  // Throw (rather than ValueOrDie's abort) on a malformed or incompatible payload, so the
  // RefreshStatsTables handler can report success=false instead of terminating the task manager.
  auto reader_result =
    arrow::ipc::RecordBatchStreamReader::Open(std::make_shared<arrow::io::BufferReader>(buffer));
  if (!reader_result.ok()) {
    throw std::runtime_error(
      std::format("Failed to open stats Arrow IPC stream: {}", reader_result.status().ToString()));
  }
  auto reader = std::move(reader_result).ValueOrDie();
  std::shared_ptr<arrow::RecordBatch> batch;
  auto status = reader->ReadNext(&batch);
  if (!status.ok()) {
    throw std::runtime_error(std::format("Failed to read stats Arrow IPC: {}", status.ToString()));
  }
  if (!batch) { throw std::runtime_error("Stats Arrow IPC stream contained no record batch"); }
  return batch;
}

/// Convert an Arrow record batch to a cuDF device table via the Arrow C data interface.
std::unique_ptr<cudf::table> arrow_batch_to_cudf(arrow::RecordBatch const& batch,
                                                 cuda::stream_ref stream)
{
  ArrowSchema c_schema;
  ArrowArray c_array;
  auto status = arrow::ExportRecordBatch(batch, &c_array, &c_schema);
  if (!status.ok()) {
    throw std::runtime_error(std::format("Failed to export record batch: {}", status.ToString()));
  }
  auto table = cudf::from_arrow(&c_schema, &c_array, stream);
  // cudf::from_arrow copies the data; release the C structures we exported.
  if (c_array.release != nullptr) { c_array.release(&c_array); }
  if (c_schema.release != nullptr) { c_schema.release(&c_schema); }
  return table;
}

}  // namespace

plan_executor::plan_executor(task_manager_context* ctx) : _cache(ctx), _ctx(ctx) {}

/**
 * @brief Load a table from, or export it to, a snapshot, without building a task graph.
 *
 * Only rank 0 does the work, because the table lives in shared memory. The other ranks see a
 * loaded table through its storage revision on their next query.
 *
 * @return For a load, the statistics of the loaded rows. Nothing for an export.
 */
service::execution_result plan_executor::execute_snapshot(
  physical::snapshot_relation const& snapshot,
  optimization_parameters const& params,
  std::vector<storage::descriptor> descriptors)
{
  _cache.update(std::move(descriptors));

  service::execution_result result;
  if (_ctx->rank() != 0) { return result; }

  auto const table      = _cache.get_table(snapshot.table_name());
  auto* in_memory_table = dynamic_cast<storage::in_memory_table_interface*>(table.get());
  GQE_EXPECTS(
    in_memory_table != nullptr,
    std::format("COPY {} (FORMAT snapshot) requires an in-memory table", snapshot.table_name()),
    std::invalid_argument);

  auto const stream = cudf::get_default_stream();
  if (snapshot.snapshot_direction() == physical::snapshot_relation::direction::save) {
    stream.sync();
    in_memory_table->serialize_table_to_disk(
      snapshot.snapshot_root(), snapshot.table_name(), params, stream);
    GQE_LOG_INFO(
      "Exported table '{}' to snapshot '{}'", snapshot.table_name(), snapshot.snapshot_root());
    return result;
  }

  table_statistics_manager statistics{table_statistics{}};
  in_memory_table->deserialize_table_from_disk(
    snapshot.snapshot_root(),
    params,
    _ctx->get_table_memory_resource(in_memory_table->get_memory_kind()),
    stream,
    &statistics);
  result.has_write_stats = true;
  result.write_stats     = rpc::serialize_table_statistics(statistics.statistics());
  GQE_LOG_INFO(
    "Loaded table '{}' from snapshot '{}'", snapshot.table_name(), snapshot.snapshot_root());
  return result;
}

void plan_executor::refresh_stats(std::vector<service::stats_table_write> writes,
                                  utility::uuid query_id,
                                  std::vector<storage::descriptor> descriptors,
                                  std::uint64_t epoch)
{
  // The node manager owns the statistics tables but cannot write shared row groups itself (the
  // shared write path requires a task manager's rank-0 context and CUDA stream). So it
  // projects the current statistics into Arrow batches and ships them here; rank 0 publishes them
  // into the node-created shared segment via shared_in_memory_table::replace_contents(), which
  // advances the table's storage_revision. Every other rank simply reattaches to the new contents
  // on its next read of the table, when the read's descriptor carries the bumped revision (see
  // remote_table_cache::update) — so only rank 0 writes, and the data lives once in shared memory.
  //
  // (void)epoch: the previous implementation mixed `epoch` into per-refresh shared-object names to
  // avoid collisions; replace_contents now frees the prior row group before publishing, so the
  // epoch is no longer needed for naming.
  (void)epoch;
  GQE_LOG_INFO("Task manager rank {} refreshing {} stats table(s) (refresh {})",
               _ctx->rank(),
               writes.size(),
               query_id);

  // Register the statistics-table descriptors so this rank can resolve them; on non-writer ranks
  // this also ensures a subsequent read reattaches to the contents rank 0 publishes below.
  _cache.update(std::move(descriptors));

  // Only rank 0 writes the shared contents; other ranks reattach via storage_revision on read.
  if (_ctx->rank() != 0) { return; }

  auto stream   = cudf::get_default_stream();
  auto const mr = _ctx->get_table_memory_resource(memory_kind::shared_segment{});

  for (auto const& write : writes) {
    auto table      = _cache.get_table(write.table_name);
    auto* in_memory = dynamic_cast<storage::shared_in_memory_table*>(table.get());
    if (in_memory == nullptr) {
      throw std::runtime_error(
        std::format("Stats refresh target '{}' is not a shared in-memory table", write.table_name));
    }

    if (write.arrow_ipc.empty()) {
      // Nothing to materialize (e.g. no source tables): leave the stats table empty.
      in_memory->clear_row_groups(stream, mr);
      continue;
    }

    auto batch      = deserialize_arrow_ipc(write.arrow_ipc);
    auto cudf_table = arrow_batch_to_cudf(*batch, stream);
    // replace_contents reads from this device table; make sure it is fully materialized first.
    stream.sync();
    in_memory->replace_contents(cudf_table->view(), mr, stream);
    stream.sync();
  }
}

}  // namespace gqe::task_manager
