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

#include <gqe/storage/in_memory_readable_view.hpp>

#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/expression/json_formatter.hpp>
#include <gqe/storage/in_memory.hpp>
#include <gqe/storage/in_memory_read_task.hpp>
#include <gqe/storage/oneshot_in_memory_reader.hpp>
#include <gqe/storage/zone_map.hpp>
#include <gqe/utility/contiguous_partition.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/helpers.hpp>
#include <gqe/utility/logger.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace gqe {

namespace storage {

namespace {

/**
 * @brief Transform a filter expression into an equivalent expression for the zone map.
 * @returns Returns the transformed expression; or std::nullopt, if
 * (1) the filter expression is nullptr; or
 * (2) the filter expression cannot be transformed; or
 * (3) partition pruning is disabled in the query context.
 */
std::optional<arrow::compute::Expression> try_transform_partial_filter(
  gqe::expression* partial_filter, optimization_parameters const& parameters)
{
  if (!partial_filter) {
    GQE_LOG_DEBUG("No partial filter specified");
    return std::nullopt;
  }
  if (!parameters.use_partition_pruning) {
    GQE_LOG_DEBUG("Partition pruning disabled for this query");
    return std::nullopt;
  }
  auto zone_map_filter = zone_map_expression_transformer::transform(*partial_filter);
  if (!zone_map_filter) {
    GQE_LOG_DEBUG("Could not transform partial filter:\n{}",
                  expression_json_formatter::to_json(*partial_filter));
    return std::nullopt;
  }
  GQE_LOG_DEBUG("Using partial filter to prune results\nPartial filter:\n{}\nZone map filter:\n{}",
                expression_json_formatter::to_json(*partial_filter),
                zone_map_filter->ToString());
  return zone_map_filter;
}

/**
 * @brief Assign full row groups to tasks without splitting.
 *
 * Each task receives at most ceil(num_rgs / num_tasks) row groups, so the number of generated tasks
 * may be smaller than the requested @p num_tasks. This happens in two cases. When there are fewer
 * row groups than tasks, one task is generated per row group. When the row groups do not divide
 * evenly, the larger per-task capacity yields fewer tasks; for example, 5 row groups over 4 tasks
 * gives 3 tasks of at most 2 row groups each. One task may hold fewer row groups than the others.
 *
 * Requires @p num_tasks > 0 and a non-empty @p pruning_results.
 *
 * # Design
 *
 * Each task receives a contiguous run of row groups in table order. Among all such cuts into
 * exactly `num_out_tasks` runs of at most `rg_per_task` row groups, the cut minimizes the load of
 * the most loaded task. The load of a row group is its surviving-partition count if it has a
 * pruning result, and its row count otherwise.
 *
 * Contiguity matters because a table is often clustered on one column while queries group on a
 * correlated column. For example, TPC-H `lineitem` clustered by `l_shipdate` places the line items
 * of one order in neighboring row groups. When neighboring row groups go to different tasks, each
 * group key shows up in the partial result of several tasks. A partitioned aggregation then
 * concatenates more partial rows, and at TPC-H scale factor 1000 Q18 exceeds the cuDF column size
 * limit of 2^31 - 1 rows.
 *
 * Longest-processing-time-first scheduling was rejected for this reason. It balances loads
 * slightly better, but it assigns equally sized row groups round-robin, so every task spans the
 * whole table.
 *
 * The cut comes from `utility::balanced_contiguous_cuts`, with at most `rg_per_task` row groups
 * per task. It also spreads the slack below the minimal load across the tasks, so that the last
 * task is not left with much less work than the others.
 */
std::vector<std::unique_ptr<pruning_results_t>> assign_full_row_groups(
  pruning_results_t pruning_results, size_t num_tasks)
{
  // Both divisors below are derived from these, and a zero divisor would divide by zero.
  GQE_EXPECTS(num_tasks > 0, "Must request at least one task");
  GQE_EXPECTS(!pruning_results.empty(), "Must have at least one row group");

  const size_t num_rgs       = pruning_results.size();
  const size_t rg_per_task   = utility::divide_round_up(num_rgs, num_tasks);
  const size_t num_out_tasks = utility::divide_round_up(num_rgs, rg_per_task);

  std::vector<int64_t> loads;
  loads.reserve(num_rgs);
  for (const auto& entry : pruning_results) {
    loads.push_back(static_cast<int64_t>(entry.pruning_result.has_value()
                                           ? entry.pruning_result->partition_indexes().size()
                                           : entry.row_group->size()));
  }

  // num_out_tasks <= num_rgs and num_out_tasks * rg_per_task >= num_rgs, so the cut has exactly
  // num_out_tasks runs.
  const auto cuts = utility::balanced_contiguous_cuts(loads, num_out_tasks, rg_per_task);

  std::vector<std::unique_ptr<pruning_results_t>> pruning_results_per_task;
  pruning_results_per_task.reserve(num_out_tasks);
  for (size_t run = 0; run + 1 < cuts.size(); ++run) {
    auto task = std::make_unique<pruning_results_t>();
    for (size_t i = cuts[run]; i < cuts[run + 1]; ++i) {
      task->push_back(std::move(pruning_results[i]));
    }
    pruning_results_per_task.push_back(std::move(task));
  }
  return pruning_results_per_task;
}

/**
 * @brief Split pruned row groups into @p num_tasks fragments.
 *
 * Used when there are fewer surviving row groups than tasks and splitting is required to expose
 * the requested parallelism.
 *
 * Tries to balance the workload by repeatedly halving the largest fragment until there are as many
 * fragments as requested tasks.
 *
 * The number of returned fragments is bounded by the number of partitions in the pruned row groups,
 * so this method may return fewer tasks than requested. The returned tasks are ordered
 * deterministically.
 *
 * Requires @p num_tasks > 0 and a non-empty @p pruning_results.
 *
 * @param pruning_results Row groups to split, each already pruned.
 * @param num_tasks Number of fragments to split into.
 */
std::vector<std::unique_ptr<pruning_results_t>> split_row_groups(pruning_results_t pruning_results,
                                                                 size_t num_tasks)
{
  // The loop below inspects heap.front(), which requires a non-empty heap.
  GQE_EXPECTS(num_tasks > 0, "Must request at least one task");
  GQE_EXPECTS(!pruning_results.empty(), "Must have at least one row group");

  struct heap_entry {
    size_t partition_count;
    size_t seq_id;  // insertion order; used as a tiebreaker for deterministic ordering
    const row_group_interface* rg;
    pruning_result_t pruning_result;
    // Max-heap by partition_count; seq_id as tiebreaker for deterministic ordering.
    bool operator<(const heap_entry& other) const
    {
      if (partition_count != other.partition_count) {
        return partition_count < other.partition_count;
      }
      return seq_id > other.seq_id;
    }
  };

  std::vector<heap_entry> heap;
  heap.reserve(num_tasks);
  size_t next_seq = 0;
  for (auto& [rg, pr] : pruning_results) {
    heap.push_back({pr->partition_indexes().size(), next_seq++, rg, std::move(*pr)});
  }
  std::make_heap(heap.begin(), heap.end());

  while (heap.size() < num_tasks) {
    if (heap.front().partition_count <= 1) {
      GQE_LOG_WARN(
        "Row group fragments are indivisible; creating {} tasks instead of the requested {}",
        heap.size(),
        num_tasks);
      break;
    }
    std::pop_heap(heap.begin(), heap.end());
    auto entry = std::move(heap.back());
    heap.pop_back();

    const size_t half        = entry.partition_count / 2;
    auto [first_pr, rest_pr] = entry.pruning_result.split(half);

    heap.push_back(
      {first_pr.partition_indexes().size(), next_seq++, entry.rg, std::move(first_pr)});
    std::push_heap(heap.begin(), heap.end());

    heap.push_back({rest_pr.partition_indexes().size(), next_seq++, entry.rg, std::move(rest_pr)});
    std::push_heap(heap.begin(), heap.end());
  }

  // Useful for multi-GPU execution where task index determines GPU assignment.
  std::sort(heap.begin(), heap.end());

  std::vector<std::unique_ptr<pruning_results_t>> result;
  result.reserve(heap.size());
  for (auto& entry : heap) {
    auto task_result = std::make_unique<pruning_results_t>();
    task_result->emplace_back(entry.rg, std::move(entry.pruning_result));
    result.push_back(std::move(task_result));
  }
  return result;
}

}  // namespace

namespace detail {

std::vector<std::unique_ptr<pruning_results_t>> assign_tasks(
  std::vector<row_group_interface const*> const& row_groups,
  std::optional<arrow::compute::Expression> zone_map_filter,
  size_t num_tasks,
  size_t num_workers,
  std::span<cudf::size_type const> column_indexes,
  optimization_parameters const& parameters)
{
  pruning_results_t pruning_results = detail::make_pruning_results(row_groups);
  size_t num_partitions             = 0;
  if (parameters.use_compile_time_pruning) {
    GQE_LOG_DEBUG("Pruning during task graph generation");
    prune_row_groups(
      pruning_results, zone_map_filter, column_indexes, parameters.use_partition_pruning);
    for (const auto& [row_group, pruning_result] : pruning_results) {
      num_partitions += pruning_result->partition_indexes().size();
    }
  } else {
    GQE_LOG_DEBUG("Prune during read task execution");
  }

  if (pruning_results.empty() || (parameters.use_compile_time_pruning && num_partitions == 0)) {
    GQE_LOG_WARN("Nothing to read after pruning; creating a single empty-result task");
    std::vector<std::unique_ptr<pruning_results_t>> result;
    result.push_back(std::make_unique<pruning_results_t>());
    return result;
  }

  const size_t effective_num_tasks = std::min(num_workers, num_tasks);

  if (!parameters.use_compile_time_pruning || pruning_results.size() >= effective_num_tasks) {
    return assign_full_row_groups(std::move(pruning_results), num_tasks);
  }
  return split_row_groups(std::move(pruning_results),
                          std::min(effective_num_tasks, num_partitions));
}

}  // namespace detail

in_memory_readable_view::in_memory_readable_view(in_memory_table_interface* non_owning_table)
  : readable_view(), _non_owning_table(non_owning_table)
{
}

std::vector<std::unique_ptr<read_task_base>> in_memory_readable_view::get_read_tasks(
  std::vector<readable_view::task_parameters>&& task_parameters,
  context_reference ctx_ref,
  int32_t stage_id,
  std::vector<std::string> column_names,
  std::vector<cudf::data_type> data_types,
  std::unique_ptr<gqe::expression> partial_filter)
{
  GQE_EXPECTS(stage_id >= 0, "Stage ID must be a positive value");
  GQE_EXPECTS(!task_parameters.empty(), "Must have at least one read task");
  GQE_EXPECTS(std::ranges::all_of(task_parameters, [](auto& tp) { return tp.task_id >= 0; }),
              "Task ID must be a positive value");

  // Transform column names into column indexes
  std::vector<cudf::size_type> column_indexes;
  column_indexes.reserve(column_names.size());
  std::ranges::transform(
    column_names, std::back_inserter(column_indexes), [this](const std::string& column_name) {
      return _non_owning_table->get_column_index(column_name);
    });

  // Transform partial filter to zone map filter
  const auto zone_map_filter =
    try_transform_partial_filter(partial_filter.get(), ctx_ref._query_context->parameters);

  // Acquire shared read latch on row groups and release on function return
  std::shared_lock latch_guard(_non_owning_table->row_group_latch());

  // TODO: add begin()/end() iterators to in_memory_table_interface to avoid manual indexing here.
  std::vector<row_group_interface const*> row_groups;
  row_groups.reserve(_non_owning_table->num_row_groups());
  for (size_t i = 0; i < _non_owning_table->num_row_groups(); ++i) {
    row_groups.push_back(_non_owning_table->row_group_at(i));
  }

  auto task_assignments = detail::assign_tasks(row_groups,
                                               zone_map_filter,
                                               task_parameters.size(),
                                               ctx_ref._query_context->parameters.num_workers,
                                               column_indexes,
                                               ctx_ref._query_context->parameters);

  // Create read task for each task assignment
  std::vector<std::unique_ptr<read_task_base>> read_tasks;
  read_tasks.reserve(task_assignments.size());
  {
    auto task_parameter_it  = task_parameters.begin();
    auto pruning_results_it = task_assignments.begin();

    // Iterate over multiple iterators at the same time
    while (task_parameter_it != task_parameters.end() &&
           pruning_results_it != task_assignments.end()) {
      auto read_task =
        std::make_unique<in_memory_read_task>(ctx_ref,
                                              task_parameter_it->task_id,
                                              stage_id,
                                              std::move(*pruning_results_it),
                                              column_indexes,
                                              data_types,
                                              _non_owning_table->get_memory_kind(),
                                              zone_map_filter,
                                              std::move(task_parameter_it->subquery_tasks));
      read_tasks.push_back(std::move(read_task));
      ++task_parameter_it;
      ++pruning_results_it;
    }
    GQE_EXPECTS(pruning_results_it == task_assignments.end(),
                "Some row groups were not assigned to tasks");
    if (task_parameter_it != task_parameters.end()) {
      // This is a common occurence. It can happen, when (1) there are fewer row groups than tasks
      // or workers, (2) when row groups do not evenly distribute to tasks, (3) when there are fewer
      // partitions than tasks/workers.
      GQE_LOG_DEBUG(
        "task_parameters.size() = {}, task_assignment.size() = {}, read_tasks.size() = {}, ",
        task_parameters.size(),
        task_assignments.size(),
        read_tasks.size());
      GQE_LOG_WARN("Created fewer read tasks than requested");
    }
  }

  return read_tasks;
}

std::unique_ptr<qep::iterate_task> in_memory_readable_view::get_iterate_task(
  std::vector<std::string> column_names,
  std::vector<cudf::data_type> data_types,
  std::optional<cudf::size_type> partition_column_idx,
  std::unique_ptr<gqe::expression> partial_filter)
{
  GQE_EXPECTS(data_types.size() == column_names.size(),
              "data_types must have the same length as the number of columns",
              std::length_error);
  GQE_EXPECTS(!partition_column_idx.has_value(),
              "in-memory QEP reads do not support partition-column pruning",
              std::logic_error);

  std::vector<cudf::size_type> column_indexes;
  column_indexes.reserve(column_names.size());
  std::transform(column_names.cbegin(),
                 column_names.cend(),
                 std::back_inserter(column_indexes),
                 [this](std::string const& column_name) {
                   return _non_owning_table->get_column_index(column_name);
                 });

  std::vector<row_group_interface const*> row_groups;
  {
    std::shared_lock latch_guard(_non_owning_table->row_group_latch());
    auto const num_row_groups = _non_owning_table->num_row_groups();
    row_groups.reserve(num_row_groups);
    for (std::size_t row_group_idx = 0; row_group_idx < num_row_groups; ++row_group_idx) {
      row_groups.push_back(_non_owning_table->row_group_at(row_group_idx));
    }
  }

  return std::make_unique<oneshot_in_memory_read_task>(std::move(row_groups),
                                                       std::move(column_indexes),
                                                       std::move(data_types),
                                                       std::move(partial_filter));
}

}  // namespace storage
}  // namespace gqe
