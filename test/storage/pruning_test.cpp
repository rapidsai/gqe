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

#include <gqe/storage/pruning.hpp>

#include "storage_test_helpers.hpp"

#include <gqe/storage/in_memory.hpp>
#include <gqe/storage/zone_map.hpp>

#include <cudf_test/column_wrapper.hpp>
#include <gtest/gtest.h>

#include <arrow/compute/expression.h>

#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

using gqe_test::make_max_gt_filter;
using gqe_test::make_pruning_results;
using gqe_test::make_row_groups;
using gqe_test::make_zoned_row_groups;
using gqe_test::owned_row_groups;

}  // namespace

// ============================================================================
// Group A — filter branch (partial_filter && use_partition_pruning)
// ============================================================================

// Fully-pruned row groups are removed; one survivor is partially retained and one in full.
TEST(PruneRowGroupsTest, WithFilter_RemovesPrunedAndRetainsSurvivors)
{
  // rg0=[0,999], rg1=[1000,1999], rg2=[2000,2999]; partition_size=250 → 4 partitions/rg
  // filter max>1500:
  //   rg0 partition maxes: 249,499,749,999 — all ≤1500 → fully pruned
  //   rg1 partition maxes: 1249,1499,1749,1999 — first 2 pruned, last 2 kept → 500 rows
  //   rg2 partition maxes: 2249,2499,2749,2999 — all kept → 1000 rows
  constexpr cudf::size_type num_rows       = 1000;
  constexpr cudf::size_type partition_size = 250;

  auto rgs     = make_zoned_row_groups(3, num_rows, partition_size);
  auto results = make_pruning_results(rgs);
  auto filter  = make_max_gt_filter(1500);

  gqe::storage::detail::prune_row_groups(results, filter, {}, /*use_partition_pruning=*/true);

  ASSERT_EQ(results.size(), 2u);
  for (auto const& entry : results) {
    ASSERT_TRUE(entry.pruning_result.has_value());
  }
  // Collect surviving row counts (order-independent).
  std::vector<cudf::size_type> row_counts;
  for (auto const& entry : results) {
    row_counts.push_back(entry.pruning_result->num_rows());
  }
  std::sort(row_counts.begin(), row_counts.end());
  EXPECT_EQ(row_counts[0], 500);   // rg1: 2 of 4 partitions kept
  EXPECT_EQ(row_counts[1], 1000);  // rg2: all partitions kept
}

// A row group without a zone map is kept whole when a filter is present.
TEST(PruneRowGroupsTest, WithFilter_NoZoneMap_RetainsRowGroupWithSinglePartition)
{
  constexpr cudf::size_type num_rows = 1000;

  auto rgs     = make_row_groups(2, num_rows);
  auto results = make_pruning_results(rgs);

  gqe::storage::detail::prune_row_groups(
    results, make_max_gt_filter(1500), {}, /*use_partition_pruning=*/true);

  ASSERT_EQ(results.size(), 2u);
  for (auto const& entry : results) {
    ASSERT_TRUE(entry.pruning_result.has_value());
    EXPECT_EQ(entry.pruning_result->num_rows(), num_rows);
    ASSERT_EQ(entry.pruning_result->consolidated_partitions().size(), 1u);
  }
}

// ============================================================================
// Group B — no filter, zone map present
// ============================================================================

// All row groups are retained with pruning_result populated from zone map partitions.
TEST(PruneRowGroupsTest, NoFilter_WithZoneMap_RetainsAllRowGroupsAndSetsPruningResult)
{
  constexpr cudf::size_type num_rows       = 1000;
  constexpr cudf::size_type partition_size = 1000;

  auto rgs     = make_zoned_row_groups(3, num_rows, partition_size);
  auto results = make_pruning_results(rgs);

  gqe::storage::detail::prune_row_groups(results, std::nullopt, {}, /*use_partition_pruning=*/true);

  ASSERT_EQ(results.size(), 3u);
  for (auto const& entry : results) {
    ASSERT_TRUE(entry.pruning_result.has_value());
    EXPECT_EQ(entry.pruning_result->num_rows(), num_rows);
    EXPECT_EQ(entry.pruning_result->partition_size(), partition_size);
  }
}

// ============================================================================
// Group C — no filter, no zone map
// ============================================================================

// All row groups are retained with a single partition covering the full row group.
TEST(PruneRowGroupsTest, NoFilter_NoZoneMap_RetainsAllRowGroupsWithSinglePartition)
{
  constexpr cudf::size_type num_rows = 1000;

  auto rgs     = make_row_groups(3, num_rows);
  auto results = make_pruning_results(rgs);

  gqe::storage::detail::prune_row_groups(
    results, std::nullopt, {}, /*use_partition_pruning=*/false);

  ASSERT_EQ(results.size(), 3u);
  for (auto const& entry : results) {
    ASSERT_TRUE(entry.pruning_result.has_value());
    EXPECT_EQ(entry.pruning_result->num_rows(), num_rows);
    EXPECT_EQ(entry.pruning_result->partition_size(), num_rows);
    ASSERT_EQ(entry.pruning_result->candidate_partitions().size(), 1u);
    EXPECT_EQ(entry.pruning_result->candidate_partitions()[0].start, 0);
    EXPECT_EQ(entry.pruning_result->candidate_partitions()[0].end, num_rows);
    EXPECT_FALSE(entry.pruning_result->candidate_partitions()[0].pruned);
  }
}

// ============================================================================
// Group D — pruning results computed during task graph generation
//
// When compile-time pruning is enabled, assign_tasks populates pruning_result before the read
// tasks are created, and may hand a task only a subset of a row group's partitions. The read task
// still calls prune_row_groups, which must leave those entries untouched.
//
// assign_tasks either leaves every entry unpruned (runtime pruning) or populates every surviving
// entry (compile-time pruning), so only these two uniform cases are covered. Each test runs with
// and without a partial filter to exercise both branches of prune_row_groups.
// ============================================================================

namespace {

/// A pruning result covering a single partition [0, partition_size) of a row group.
gqe::storage::pruning_result_t make_single_partition_result(cudf::size_type partition_size)
{
  const gqe::zone_map::partition partition{
    .pruned = false, .start = 0, .end = partition_size, .null_counts = {}};
  return gqe::storage::pruning_result_t{{partition}, partition_size};
}

}  // namespace

/// Runs prune_row_groups with and without a partial filter. The filter retains every partition, so
/// both branches are expected to produce the same result.
class PruneRowGroupsBranchTest : public ::testing::TestWithParam<bool> {
 protected:
  static constexpr cudf::size_type num_rows       = 1000;
  static constexpr cudf::size_type partition_size = 250;  // 4 partitions per row group
  static constexpr size_t num_row_groups          = 2;

  [[nodiscard]] std::optional<arrow::compute::Expression> filter() const
  {
    return GetParam() ? std::optional{make_max_gt_filter(-1)} : std::nullopt;
  }

  static constexpr bool use_partition_pruning = true;
};

INSTANTIATE_TEST_SUITE_P(FilterPresentAndAbsent,
                         PruneRowGroupsBranchTest,
                         testing::Bool(),
                         [](const auto& info) { return info.param ? "with_filter" : "no_filter"; });

// Pruning results computed during task graph generation are kept as is. This guards the partition
// subset that split_row_groups assigns to a task when a row group is split across tasks.
TEST_P(PruneRowGroupsBranchTest, KeepsPruningResultComputedAtTaskGraphGeneration)
{
  auto rgs     = make_zoned_row_groups(num_row_groups, num_rows, partition_size);
  auto results = make_pruning_results(rgs);
  // Task graph generation assigned only the first partition of each row group to this task.
  for (auto& entry : results) {
    entry.pruning_result = make_single_partition_result(partition_size);
  }

  gqe::storage::detail::prune_row_groups(results, filter(), {}, use_partition_pruning);

  ASSERT_EQ(results.size(), num_row_groups);
  for (auto const& entry : results) {
    ASSERT_TRUE(entry.pruning_result.has_value());
    // Still the single assigned partition, not all four.
    EXPECT_EQ(entry.pruning_result->num_rows(), partition_size);
    EXPECT_EQ(entry.pruning_result->candidate_partitions().size(), 1u);
  }
}

// Entries without a pruning result are evaluated as usual.
TEST_P(PruneRowGroupsBranchTest, ComputesPruningResultWhenAbsent)
{
  auto rgs     = make_zoned_row_groups(num_row_groups, num_rows, partition_size);
  auto results = make_pruning_results(rgs);

  gqe::storage::detail::prune_row_groups(results, filter(), {}, use_partition_pruning);

  ASSERT_EQ(results.size(), num_row_groups);
  for (auto const& entry : results) {
    ASSERT_TRUE(entry.pruning_result.has_value());
    // The filter retains everything, so all partitions of every row group survive.
    EXPECT_EQ(entry.pruning_result->num_rows(), num_rows);
    EXPECT_EQ(entry.pruning_result->candidate_partitions().size(), 4u);
    EXPECT_EQ(entry.pruning_result->partition_size(), partition_size);
    EXPECT_EQ(entry.pruning_result->partition_indexes(), (std::vector<size_t>{0, 1, 2, 3}));
  }
}

// Zero-row row groups are dropped in both branches. Their zone map has no partitions, and readers
// require at least one partition for every row group they receive.
TEST_P(PruneRowGroupsBranchTest, DropsZeroRowRowGroups)
{
  // Build the non-empty row group first: its column creates the CUDA context, which the
  // zero-element column wrapper needs but does not create.
  auto filled = make_zoned_row_groups(1, num_rows, partition_size);
  auto empty  = make_zoned_row_groups(1, 0, partition_size);
  gqe::storage::pruning_results_t results{{empty.ptrs[0], std::nullopt},
                                          {filled.ptrs[0], std::nullopt}};

  gqe::storage::detail::prune_row_groups(results, filter(), {}, use_partition_pruning);

  ASSERT_EQ(results.size(), 1u);
  EXPECT_EQ(results[0].row_group, filled.ptrs[0]);
  ASSERT_TRUE(results[0].pruning_result.has_value());
  EXPECT_EQ(results[0].pruning_result->num_rows(), num_rows);
}

TEST_P(PruneRowGroupsBranchTest, DropsZeroRowRowGroupsWithoutZoneMap)
{
  auto empty   = make_row_groups(1, 0);
  auto results = make_pruning_results(empty);

  gqe::storage::detail::prune_row_groups(results, filter(), {}, use_partition_pruning);

  EXPECT_TRUE(results.empty());
}

// An exception thrown while pruning a row group reaches the caller in both branches. The trigger
// is an out-of-range column index, which the bounds-checked row_group::get_column rejects.
TEST_P(PruneRowGroupsBranchTest, PropagatesException)
{
  auto rgs     = make_row_groups(num_row_groups, num_rows);  // No zone map, no columns.
  auto results = make_pruning_results(rgs);
  std::vector<cudf::size_type> const column_indexes{0};

  EXPECT_THROW(gqe::storage::detail::prune_row_groups(
                 results, filter(), column_indexes, use_partition_pruning),
               std::out_of_range);
}
