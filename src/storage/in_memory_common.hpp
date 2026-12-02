/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights
 * reserved. SPDX-License-Identifier: Apache-2.0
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

#pragma once

#include <gqe/storage/in_memory.hpp>
#include <gqe/storage/pruning.hpp>

#include <cudf/types.hpp>

#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace gqe::storage::detail {

/// The in-memory compression configuration of the session parameters @p opt_params.
[[nodiscard]] compression::configuration make_compression_config(
  optimization_parameters const& opt_params);

/// Whether @p config can store columns compressed: a format is configured or selection is on.
[[nodiscard]] bool stores_compressed(compression::configuration const& config);

/**
 * @brief Reject a non-positive @p partition_size when @p config stores columns compressed, since
 * compressed-sliced storage partitions every column by it. Both write tasks call this on entry.
 *
 * @throws std::invalid_argument if the partition size is not positive.
 */
void require_partition_size_for_compressed_storage(compression::configuration const& config,
                                                   cudf::size_type partition_size);

/**
 * @brief Select the physical storage layout for a column.
 */
[[nodiscard]] column_layout pick_column_layout(cudf::column_view const& column,
                                               compression::configuration const& config,
                                               cuda::stream_ref stream);

/**
 * @brief Materialize and append one process-local row group.
 *
 * @param row_group Position of the row group among those its write produces.
 * @param plan The formats a replayed plan gives the units of the table, or null.
 * @param compute_mr Device memory resource for the compression work of the row group.
 * @param host_compute_mr Host memory resource for the compression work the CPU runs.
 */
[[nodiscard]] std::optional<table_statistics> write_row_group(
  in_memory_table::row_group_appender& row_group_appender,
  cudf::table_view input_table,
  rmm::device_async_resource_ref memory_resource,
  std::vector<cudf::size_type> const& column_indexes,
  std::vector<cudf::data_type> const& data_types,
  compression::configuration const& compression_config,
  cudf::size_type partition_size,
  size_t row_group,
  optimizer::table_compression_plan const* plan,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref compute_mr,
  rmm::device_async_resource_ref host_compute_mr);

/**
 * @brief Materialize and append one shared-memory row group.
 *
 * @param row_group Position of the row group among those its write produces.
 * @param plan The formats a replayed plan gives the units of the table, or null.
 * @param compute_mr Device memory resource for the compression work of the row group.
 * @param host_compute_mr Host memory resource for the compression work the CPU runs.
 * @return Statistics for a published row group, or `std::nullopt` when this rank does not publish.
 */
[[nodiscard]] std::optional<table_statistics> write_row_group(
  shared_in_memory_table::row_group_appender& row_group_appender,
  cudf::table_view input_table,
  rmm::device_async_resource_ref memory_resource,
  std::vector<cudf::size_type> const& column_indexes,
  std::vector<cudf::data_type> const& data_types,
  compression::configuration const& compression_config,
  cudf::size_type partition_size,
  size_t row_group,
  optimizer::table_compression_plan const* plan,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref compute_mr,
  rmm::device_async_resource_ref host_compute_mr);

/**
 * @brief Return the logical cuDF type stored by an in-memory column.
 */
[[nodiscard]] cudf::data_type cudf_type_of(column_base const& column);

/**
 * @brief Return whether a layout stores nvCOMP-compressed strings, with 32- or 64-bit offsets.
 *
 * Writers pick the offset width per row group, so one column can use both layouts, and readers
 * must accept that mix.
 */
[[nodiscard]] bool is_compressed_string_layout(column_layout layout);

/**
 * @brief Return the aggregate selected row count after validating that it fits in cuDF.
 */
[[nodiscard]] cudf::size_type checked_row_count(pruning_results_t const& pruning_results);

/**
 * @brief Create a column view slice.
 */
[[nodiscard]] cudf::column_view slice_column(const cudf::column_view& full_column,
                                             const cudf::size_type size,
                                             const cudf::size_type offset,
                                             const cudf::size_type null_counts);

}  // namespace gqe::storage::detail
