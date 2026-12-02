/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights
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

#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/executor/read.hpp>
#include <gqe/storage/pruning.hpp>
#include <gqe/storage/readable_view.hpp>

namespace gqe {
namespace storage {
class in_memory_table;
class in_memory_table_interface;
class shared_in_memory_table;
}  // namespace storage
}  // namespace gqe

#include <span>

namespace gqe {

namespace storage {

/**
 * @brief Data access method to read an in-memory table.
 *
 * `get_read_tasks` acquires a shared read-only latch on the row groups
 * collection in the table for the duration of creating new read tasks.
 */
class in_memory_readable_view : public readable_view {
 public:
  friend class in_memory_table;
  friend class shared_in_memory_table;

  /**
   * @copydoc gqe::storage::readable_view::get_read_tasks()
   */
  std::vector<std::unique_ptr<read_task_base>> get_read_tasks(
    std::vector<readable_view::task_parameters>&& task_parameters,
    context_reference ctx_ref,
    int32_t stage_id,
    std::vector<std::string> column_names,
    std::vector<cudf::data_type> data_types,
    std::unique_ptr<gqe::expression> partial_filter) override;

  /**
   * @copydoc gqe::storage::readable_view::get_iterate_task()
   */
  [[nodiscard]] std::unique_ptr<qep::iterate_task> get_iterate_task(
    std::vector<std::string> column_names,
    std::vector<cudf::data_type> data_types,
    std::optional<cudf::size_type> partition_column_idx = std::nullopt,
    std::unique_ptr<gqe::expression> partial_filter     = nullptr) override;

 private:
  in_memory_readable_view(in_memory_table_interface* non_owning_table);

  in_memory_table_interface* _non_owning_table;
};

namespace detail {

/**
 * @brief Assign row groups to tasks, depending on the pruning strategy.
 *
 * Pruning happens either at runtime (during read_task execution) or at compile time (during
 * task_graph generation). Always returns at least one task, even if every row group is pruned, so
 * that downstream
 * task-graph generation always has an input to work with. Never returns more tasks than requested.
 * Row groups are assigned whole when there are at least as many surviving row groups as the
 * effective task count; otherwise, row groups are split across tasks.
 *
 * @param row_groups Row groups to assign to tasks.
 * @param zone_map_filter Filter to evaluate against each row group's zone map, if present.
 * @param num_tasks Number of tasks requested.
 * @param num_workers Number of workers available to execute tasks.
 * @param column_indexes Columns to compute null counts for when no zone map exists.
 * @param parameters Pruning configuration, including which pruning strategy to use.
 *
 * @note This method is exposed to test the assignment performed in
 * in_memory_readable_view::get_read_task. The assignment is not observable by executing the
 * read_tasks because they produce the same output, independent of the pruning strategy.
 */
std::vector<std::unique_ptr<pruning_results_t>> assign_tasks(
  std::vector<row_group_interface const*> const& row_groups,
  std::optional<arrow::compute::Expression> zone_map_filter,
  size_t num_tasks,
  size_t num_workers,
  std::span<cudf::size_type const> column_indexes,
  optimization_parameters const& parameters);

}  // namespace detail

}  // namespace storage

}  // namespace gqe
