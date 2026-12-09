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

#include <gqe/context_reference.hpp>
#include <gqe/qep/shapes/deferred_column.hpp>
#include <gqe/query_context.hpp>
#include <gqe/storage/pruning.hpp>
#include <gqe/storage/table.hpp>

#include <cudf/column/column.hpp>
#include <cudf/types.hpp>
#include <rmm/resource_ref.hpp>

#include <memory>
#include <span>
#include <vector>

namespace gqe::storage::detail {

/**
 * @brief Deferred source materializing columns of one or more in-memory row groups.
 *
 * Holds the inputs of one `output_table_builder` call: the execution context, the projected column
 * indexes and types, and the pruning results. Each request builds the requested columns of all row
 * groups in one call.
 *
 * # Column Indexes
 *
 * The source's columns are a subset of the table's columns, in the source's own order. A source
 * column index counts within that subset, and a table column index counts within the table's
 * schema. `table_column_indexes[i]` is the table column index of source column `i`.
 *
 * # Row Space
 *
 * The source's rows are the rows remaining after pruning, concatenated in `pruning_results` order.
 * Positions passed to `materialize_columns_at` index this row space.
 *
 * # Lifetime
 *
 * The source holds bare row-group pointers, which all belong to one in-memory table. Pass that
 * table as `table_anchor` to keep it alive. With a null anchor, the table must outlive the query.
 */
class in_memory_deferred_source final : public qep::deferred_table_source_state {
 public:
  /**
   * @brief Construct an in-memory deferred source.
   *
   * @param[in] ctx_ref Execution context for the builder. Both contexts must not be null.
   * @param[in] table_column_indexes Projected table column index of each source column.
   * @param[in] output_data_types cuDF type of each source column, aligned with
   * `table_column_indexes`.
   * @param[in] pruning_results Row groups and their pruning results. Must not be empty, and row
   * groups must not be null.
   * @param[in] table_anchor In-memory table owning all of the row groups, or null if the table
   * outlives the query.
   *
   * @throws std::invalid_argument If a context or row group is null, `pruning_results` is empty, or
   * `table_column_indexes` and `output_data_types` differ in length.
   * @throws std::overflow_error If the row count after pruning exceeds `cudf::size_type`.
   */
  in_memory_deferred_source(context_reference ctx_ref,
                            std::vector<cudf::size_type> table_column_indexes,
                            std::vector<cudf::data_type> output_data_types,
                            pruning_results_t pruning_results,
                            std::shared_ptr<table const> table_anchor);

 protected:
  [[nodiscard]] std::vector<std::unique_ptr<cudf::column>> materialize_columns_impl(
    std::span<cudf::size_type const> source_column_indices,
    query_stream const& stream_handle,
    rmm::device_async_resource_ref mr) const override;

 private:
  context_reference _ctx_ref;
  std::vector<cudf::size_type> _table_column_indexes;
  pruning_results_t _pruning_results;
  std::shared_ptr<table const> _table_anchor;
};

}  // namespace gqe::storage::detail
