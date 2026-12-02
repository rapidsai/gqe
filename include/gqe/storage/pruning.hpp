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

#include <gqe/storage/zone_map.hpp>

#include <cudf/types.hpp>

#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace gqe {
namespace storage {

class row_group_interface;

/**
 * @brief Indicate which partitions of an in-memory table remain after partition pruning and which
 * can be skipped.
 *
 * Depending on the column type, the projected columns of an in_memory_read_task compute the same
 * information over the list of partitions returned by the zone map evaluation. For example,
 * contiguous columns consolidate individual partitions into maximally large partitions, whereas
 * compressed sliced columns require individual partition indices. All column classes require the
 * number of rows remaining after partition pruning.
 *
 * This class precomputes these values, so that they are only computed once when accessed by
 * multiple columns.
 */
class pruning_result_t {
 public:
  /**
   * @brief Compute derived partition data for @p partitions.
   *
   * Precomputes candidate partitions, consolidated partitions, partition indexes, and the total
   * row count, so that these derived values only have to be computed once instead of per column
   * that reads them.
   *
   * @param partitions Partitions produced by evaluating a filter on a zone map.
   * @param partition_size Number of rows per partition.
   */
  explicit pruning_result_t(const std::vector<zone_map::partition>& partitions,
                            cudf::size_type partition_size);

  [[nodiscard]] cudf::size_type partition_size() const;

  /// @brief Return all partitions which are not pruned.
  [[nodiscard]] const std::vector<zone_map::partition>& candidate_partitions() const;

  /// @brief Return maximally consolidated partitions.
  [[nodiscard]] const std::vector<zone_map::partition>& consolidated_partitions() const;

  /// @brief Return partition ids
  [[nodiscard]] const std::vector<size_t>& partition_indexes() const;

  /**
   * @brief Split this pruning result into two.
   *
   * The first result contains the specified number of partitions and the second contains the
   * remaining partitions. Note that afterwards, this pruning result is empty.
   *
   * @param num_required_partitions Number of partitions to put into the first result.
   */
  std::pair<pruning_result_t, pruning_result_t> split(size_t num_required_partitions);

  /// @brief Return the number of rows after pruning.
  [[nodiscard]] cudf::size_type num_rows() const;

 private:
  std::vector<zone_map::partition> _partitions;
  cudf::size_type _partition_size;
  std::vector<zone_map::partition> _candidate_partitions;
  std::vector<zone_map::partition> _consolidated_partitions;
  std::vector<size_t> _partition_indexes;
  cudf::size_type _num_rows;
};

/**
 * @brief Pair a row group with its partition pruning result.
 *
 * If @c pruning_result is @c std::nullopt, the row group has not been pruned yet.
 */
struct pruned_row_group {
  const row_group_interface* row_group;
  std::optional<pruning_result_t> pruning_result;
};

/**
 * @brief Pruning results of all row groups of an in-memory table
 */
using pruning_results_t = std::vector<pruned_row_group>;

namespace detail {

/**
 * @brief Build an unpruned @c pruning_results_t from @p row_groups, one entry per row group with
 * @c pruning_result set to @c std::nullopt.
 */
[[nodiscard]] pruning_results_t make_pruning_results(
  std::span<row_group_interface const* const> row_groups);

/**
 * @brief Prune row groups in-place using zone-map evaluation.
 *
 * Each entry without a pruning result is handled as follows:
 * - A row group with zero rows is removed.
 * - A row group without a zone map gets a single partition covering the entire row group.
 * - If @p partial_filter is set and @p use_partition_pruning is true, the filter is evaluated
 *   against the row group's zone map, and the row group is removed if every partition is pruned.
 * - Otherwise, the row group gets its zone map's partitions.
 *
 * Partition sizes are taken from each row group's zone map. The session's
 * zone_map_partition_size is not used: it only applies to tables written after it is set.
 *
 * When the filter is evaluated, row groups are processed in parallel; otherwise sequentially.
 * Surviving entries keep their input order. Entries that already have a pruning result (e.g.
 * computed earlier during compile-time task-graph generation) are left untouched.
 *
 * @param[in,out] pruning_results Entries to prune in-place; removed entries are erased.
 * @param[in] partial_filter Filter to evaluate against each row group's zone map, if present.
 * @param[in] column_indexes Columns to compute null counts for when no zone map exists.
 * @param[in] use_partition_pruning Whether to evaluate @p partial_filter against zone maps.
 */
void prune_row_groups(pruning_results_t& pruning_results,
                      std::optional<arrow::compute::Expression> const& partial_filter,
                      std::span<cudf::size_type const> column_indexes,
                      bool use_partition_pruning);

/**
 * @brief Prune row groups using zone-map evaluation.
 *
 * @note Convenience function which calls @c make_pruning_results and then prunes them inplace.
 * @see The in-place overload for pruning semantics.
 */
[[nodiscard]] std::unique_ptr<pruning_results_t> prune_row_groups(
  std::span<row_group_interface const* const> row_groups,
  std::optional<arrow::compute::Expression> const& partial_filter,
  std::span<cudf::size_type const> column_indexes,
  bool use_partition_pruning);

}  // namespace detail

}  // namespace storage
}  // namespace gqe
