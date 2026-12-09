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

#include <gqe/context_reference.hpp>
#include <gqe/executor/qep_task_graph_transformation.hpp>
#include <gqe/executor/task_graph.hpp>
#include <gqe/qep/physical_qep_transformation.hpp>
#include <gqe/qep/pipeline_normalization.hpp>
#include <gqe/qep/shapes/write_statistics.hpp>
#include <gqe/query_context.hpp>
#include <gqe/rpc/serialization/statistics.hpp>
#include <gqe/task_manager/plan_executor.hpp>
#include <gqe/task_manager/query_memory_frame.hpp>
#include <gqe/task_manager_context.hpp>
#include <gqe/utility/cuda.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/logger.hpp>

#include <cudf/utilities/default_stream.hpp>

#include <stdexcept>

namespace gqe::task_manager {
namespace {

/** @brief Extract the terminal write statistics emitted by a QEP task graph. */
table_statistics collect_qep_write_statistics(task_graph const& task_graph)
{
  GQE_EXPECTS(task_graph.root_tasks.size() == 1,
              "QEP write task graph must have exactly one root task",
              std::logic_error);

  auto state = task_graph.root_tasks.front()->qep_state_result();
  GQE_EXPECTS(state.has_value(), "QEP write root task did not emit a result", std::logic_error);

  auto statistics = qep::try_write_statistics(*state);
  GQE_EXPECTS(
    statistics.has_value(), "QEP write root task did not emit write statistics", std::logic_error);
  return std::move(*statistics);
}

}  // namespace

task_graph_plan_executor::task_graph_plan_executor(task_manager_context* ctx, bool multi_process)
  : plan_executor(ctx), _multi_process(multi_process)
{
}

service::execution_result task_graph_plan_executor::operator()(
  physical::identified_plan physical_plan,
  utility::uuid query_id,
  std::vector<storage::descriptor> descriptors,
  gqe::optimization_parameters opt_params)
{
  GQE_LOG_INFO("Task manager rank {} executing query {}", _ctx->rank(), query_id);
  utility::nvtx_scoped_range execute_range("execute_plan");

  if (physical_plan.root()->type() == physical::relation::relation_type::snapshot) {
    return execute_snapshot(static_cast<physical::snapshot_relation const&>(*physical_plan.root()),
                            opt_params,
                            std::move(descriptors));
  }

  // Write plans (COPY) use ALL_TO_ALL so that every rank executes the write
  // task and populates its local in-memory table cache with row group references.
  // Only rank 0 actually writes data to shared memory,
  // but all ranks create column_base references pointing to the shared objects.
  // Query plans use ROUND_ROBIN to distribute work across ranks.
  bool const is_write = physical_plan.root()->type() == physical::relation::relation_type::write;

  if (opt_params.execution_backend == execution_backend_type::qep_task_graph) {
    if (_multi_process) {
      throw std::invalid_argument(
        "QEP task-graph execution does not support multiple task manager processes");
    }
  }

  if (_multi_process) {
    auto* mp_ctx = dynamic_cast<multi_process_task_manager_context*>(_ctx);
    if (mp_ctx) {
      mp_ctx->update_scheduler(is_write ? SCHEDULER_TYPE::ALL_TO_ALL : SCHEDULER_TYPE::ROUND_ROBIN);
    }
  }

  _cache.update(std::move(descriptors));

  if (_multi_process) {
    // FIXME: Multi-GPU task migration doesn't work with zero-copy enabled.
    opt_params.read_use_zero_copy = false;
  }
  gqe::query_context query_ctx{query_id, opt_params, gqe::optimizer::optimization_configuration{}};
  gqe::context_reference ctx_ref{_ctx, &query_ctx};

  // RAII guard to unregister all tasks for this query on scope exit (success or exception).
  struct query_registration_guard {
    task_migration_service* service;
    utility::uuid query_id;
    ~query_registration_guard()
    {
      if (service) service->unregister_query(query_id);
    }
  };

  task_migration_service* migration_svc = nullptr;
  if (_multi_process) {
    auto* mp_ctx = dynamic_cast<multi_process_task_manager_context*>(_ctx);
    if (mp_ctx) migration_svc = mp_ctx->migration_service.get();
  }
  query_registration_guard guard{migration_svc, query_id};

  // Peak tracking is off unless `track_query_memory` was set when the context was created.
  // Declared before the task graph so that the graph's deallocations fall inside the frame.
  query_memory_frame memory_frame{_ctx->query_memory_statistics()};

  // Declared after `query_ctx` so the graph and all QEP-owned state are destroyed before the
  // query-owned streams they may rely on, including during exception unwinding.
  std::unique_ptr<gqe::task_graph> task_graph;
  {
    utility::nvtx_scoped_range build_range("build_task_graph");
    switch (query_ctx.parameters.execution_backend) {
      case execution_backend_type::legacy_task_graph: {
        gqe::task_graph_builder graph_builder(ctx_ref, &_cache);
        task_graph = graph_builder.build(physical_plan.root().get());
        break;
      }
      case execution_backend_type::qep_task_graph: {
        auto lowered =
          qep::physical_qep_transformation(physical_plan, &_cache, query_ctx.parameters);
        auto normalized = qep::pipeline_normalization(
          lowered.plan, lowered.output_data_types, lowered.stable_keys, lowered.physical_relations);
        task_graph = qep_task_graph_transform(ctx_ref, normalized);
        break;
      }
      default: throw std::logic_error("Unsupported execution backend");
    }
  }

  {
    utility::nvtx_scoped_range exec_range("execute_task_graph");
    if (_multi_process) {
      gqe::execute_task_graph_multi_process(ctx_ref, task_graph.get());
    } else {
      gqe::execute_task_graph_single_gpu(ctx_ref, task_graph.get());
    }
  }

  if (memory_frame.is_tracking()) {
    // Profilers match the mark by name on the thread that pushed `execute_plan`. Under a CUPTI
    // NVTX subscriber, each distinct payload grows CUPTI's attribute intern table, and every later
    // GQE-domain NVTX event in the process pays for its size. See `track_query_memory`.
    auto const peak_bytes = memory_frame.peak_bytes();
    utility::nvtx_mark(
      nvtx3::event_attributes{"query_memory_peak_bytes", nvtx3::payload{peak_bytes}});
    GQE_LOG_DEBUG("Task manager rank {} query {} peak query memory {} bytes above its start",
                  _ctx->rank(),
                  query_id,
                  peak_bytes);
  }

  service::execution_result result;

  {
    utility::nvtx_scoped_range output_range("collect_results");

    // QEP operations such as the Parquet writer can use dedicated query-owned streams. Drain
    // them before copying results to Arrow storage or publishing written storage through the
    // catalog.
    if (query_ctx.parameters.execution_backend == execution_backend_type::qep_task_graph) {
      query_ctx.close_and_synchronize_streams();
    }

    if (is_write) {
      // Queries that write their result to a table don't return any result rows.
      GQE_EXPECTS(
        query_ctx.parameters.execution_backend == execution_backend_type::qep_task_graph ||
          task_graph->write_statistics != nullptr,
        "Legacy write task graph did not provide a statistics manager",
        std::logic_error);
      auto statistics =
        query_ctx.parameters.execution_backend == execution_backend_type::qep_task_graph
          ? collect_qep_write_statistics(*task_graph)
          : task_graph->write_statistics->statistics();
      result.has_write_stats = true;
      result.write_stats     = rpc::serialize_table_statistics(statistics);
    } else {
      // Collect result rows for non-write queries.
      //
      // Both backends synchronize their producing streams before publishing results. Dedicated
      // query-owned streams were also drained above, so serialization can use this thread's
      // cuDF default stream.
      auto const result_stream = cudf::get_default_stream();
      auto const result_mr     = cudf::get_current_device_resource_ref();
      std::vector<cudf::table_view> result_views;
      for (auto const& root_task : task_graph->root_tasks) {
        if (root_task->result().has_value()) {
          result_views.push_back(root_task->result().value());
        }
      }

      if (!result_views.empty()) {
        result.arrow_ipc = serialize_to_arrow_ipc(result_views, result_stream, result_mr);
      }
    }
  }

  return result;
}

}  // namespace gqe::task_manager
