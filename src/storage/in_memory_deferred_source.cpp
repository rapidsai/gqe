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

#include "in_memory_deferred_source.hpp"

#include "in_memory_common.hpp"

#include <gqe/storage/in_memory.hpp>
#include <gqe/utility/cuda.hpp>
#include <gqe/utility/error.hpp>

#include <cudf/table/table.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace gqe::storage::detail {

in_memory_deferred_source::in_memory_deferred_source(
  context_reference ctx_ref,
  std::vector<cudf::size_type> table_column_indexes,
  std::vector<cudf::data_type> output_data_types,
  pruning_results_t pruning_results,
  std::shared_ptr<table const> table_anchor)
  : qep::deferred_table_source_state{checked_row_count(pruning_results),
                                     std::move(output_data_types)},
    _ctx_ref{ctx_ref},
    _table_column_indexes{std::move(table_column_indexes)},
    _pruning_results{std::move(pruning_results)},
    _table_anchor{std::move(table_anchor)}
{
  // The builder dereferences both contexts at materialization time.
  GQE_EXPECTS(_ctx_ref._query_context != nullptr && _ctx_ref._task_manager_context != nullptr,
              "in_memory_deferred_source: query and task-manager contexts must not be null",
              std::invalid_argument);
  GQE_EXPECTS(
    static_cast<std::size_t>(num_columns()) == _table_column_indexes.size(),
    "in_memory_deferred_source: table_column_indexes and output_data_types must have the same "
    "length",
    std::invalid_argument);
  // The builder reads the layout of the first row group.
  GQE_EXPECTS(!_pruning_results.empty(),
              "in_memory_deferred_source: pruning_results must not be empty",
              std::invalid_argument);
  GQE_EXPECTS(std::ranges::none_of(_pruning_results,
                                   [](auto const& entry) { return entry.first == nullptr; }),
              "in_memory_deferred_source: row groups must not be null",
              std::invalid_argument);
}

std::vector<std::unique_ptr<cudf::column>> in_memory_deferred_source::materialize_columns_impl(
  std::span<cudf::size_type const> source_column_indices,
  query_stream const& stream_handle,
  rmm::device_async_resource_ref mr) const
{
  utility::nvtx_scoped_range range{"in_memory_deferred_source::materialize"};

  std::vector<cudf::size_type> requested_table_column_indexes;
  std::vector<cudf::data_type> types;
  requested_table_column_indexes.reserve(source_column_indices.size());
  types.reserve(source_column_indices.size());
  for (auto const index : source_column_indices) {
    requested_table_column_indexes.push_back(
      _table_column_indexes[static_cast<std::size_t>(index)]);
    types.push_back(column_type(index));
  }

  output_table_builder builder{_ctx_ref,
                               std::move(requested_table_column_indexes),
                               std::move(types),
                               std::make_unique<pruning_results_t>(_pruning_results)};
  return builder.build(stream_handle.ref(), mr)->release();
}

}  // namespace gqe::storage::detail
