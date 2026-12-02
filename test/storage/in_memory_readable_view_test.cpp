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

#include <gqe/storage/in_memory_readable_view.hpp>

#include "storage_test_helpers.hpp"

#include <gqe/context_reference.hpp>
#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/query_context.hpp>
#include <gqe/storage/in_memory.hpp>
#include <gqe/storage/zone_map.hpp>
#include <gqe/task_manager_context.hpp>
#include <gqe_test/base_fixture.hpp>

#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <cudf/concatenate.hpp>
#include <cudf/sorting.hpp>

#include <arrow/compute/expression.h>
#include <fmt/format.h>

#include <algorithm>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using gqe_test::make_max_gt_filter;
using gqe_test::make_pruning_params;
using gqe_test::make_row_groups;
using gqe_test::make_zoned_row_groups;
using gqe_test::owned_row_groups;

// ---------------------------------------------------------------------------
// Result evaluation helpers
// ---------------------------------------------------------------------------

using pruning_results_per_task_t = std::vector<std::unique_ptr<gqe::storage::pruning_results_t>>;

/// Flattens all row group pointers from every task into a single vector.
std::vector<gqe::storage::row_group_interface const*> collect_row_groups(
  pruning_results_per_task_t const& result)
{
  std::vector<gqe::storage::row_group_interface const*> rgs;
  for (auto const& task : result) {
    for (auto const& [rg, pr] : *task) {
      rgs.push_back(rg);
    }
  }
  return rgs;
}

/// Returns true iff every (rg, pruning_result) pair in every task has a pruning_result set.
bool all_have_pruning_result(pruning_results_per_task_t const& result)
{
  for (auto const& task : result) {
    for (auto const& [rg, pr] : *task) {
      if (!pr.has_value()) return false;
    }
  }
  return true;
}

/// Returns true iff no (rg, pruning_result) pair in any task has a pruning_result set.
bool none_have_pruning_result(pruning_results_per_task_t const& result)
{
  for (auto const& task : result) {
    for (auto const& [rg, pr] : *task) {
      if (pr.has_value()) return false;
    }
  }
  return true;
}

/// Asserts that result contains exactly num_tasks tasks, each holding rgs_per_task row groups.
void expect_task_structure(pruning_results_per_task_t const& result,
                           size_t num_tasks,
                           size_t rgs_per_task)
{
  ASSERT_EQ(result.size(), num_tasks);
  for (auto const& task : result) {
    ASSERT_NE(task, nullptr);
    EXPECT_EQ(task->size(), rgs_per_task);
  }
}

/// Asserts that the set of row groups across all tasks matches expected (order-independent).
void expect_row_groups_assigned(pruning_results_per_task_t const& result,
                                std::vector<gqe::storage::row_group_interface const*> expected)
{
  auto assigned = collect_row_groups(result);
  std::sort(assigned.begin(), assigned.end());
  std::sort(expected.begin(), expected.end());
  EXPECT_EQ(assigned, expected);
}

}  // namespace

// ============================================================================
// Group A — compile-time pruning disabled
// ============================================================================

// More row groups than task slots; RGs are batched evenly, producing fewer tasks than requested.
TEST(AssignTasksTest, RuntimePruning_DistributesRowGroupsEvenlyAcrossTasks)
{
  // 28 rgs, 16 tasks → ceil(28/16)=2 per task → 14 tasks; pruning_result deferred (nullopt)
  constexpr size_t num_rgs     = 28;
  constexpr size_t num_tasks   = 16;
  constexpr size_t num_workers = 4;  // unused: runtime pruning path ignores num_workers

  auto rgs    = make_row_groups(num_rgs);
  auto params = make_pruning_params(/*use_compile_time=*/false);

  auto result =
    gqe::storage::detail::assign_tasks(rgs.ptrs, std::nullopt, num_tasks, num_workers, {}, params);

  expect_task_structure(result, 14, 2);
  EXPECT_TRUE(none_have_pruning_result(result));
  expect_row_groups_assigned(result, rgs.ptrs);
}

// Fewer row groups than task slots; task count is capped to the number of row groups, one per task.
TEST(AssignTasksTest, RuntimePruning_CreatesSingleTaskPerRowGroupWhenFewerThanTasksRequested)
{
  // 3 rgs, 16 tasks → ceil(3/16)=1 per task → 3 tasks
  constexpr size_t num_rgs     = 3;
  constexpr size_t num_tasks   = 16;
  constexpr size_t num_workers = 4;  // unused: runtime pruning path ignores num_workers

  auto rgs    = make_row_groups(num_rgs);
  auto params = make_pruning_params(/*use_compile_time=*/false);

  auto result =
    gqe::storage::detail::assign_tasks(rgs.ptrs, std::nullopt, num_tasks, num_workers, {}, params);

  expect_task_structure(result, 3, 1);
  EXPECT_TRUE(none_have_pruning_result(result));
  expect_row_groups_assigned(result, rgs.ptrs);
}

/**
 * @brief Whole row groups are assigned to tasks as contiguous runs in table order.
 *
 * Neighboring row groups of a clustered table share group keys. Keeping them in one task keeps
 * the partial results of a partitioned aggregation small.
 */
TEST(AssignTasksTest, RuntimePruning_AssignsContiguousRowGroupsToEachTask)
{
  constexpr size_t num_rgs     = 56;
  constexpr size_t num_tasks   = 4;
  constexpr size_t num_workers = 4;

  auto rgs    = make_row_groups(num_rgs);
  auto params = make_pruning_params(/*use_compile_time=*/false);

  auto result =
    gqe::storage::detail::assign_tasks(rgs.ptrs, std::nullopt, num_tasks, num_workers, {}, params);

  expect_task_structure(result, 4, 14);
  EXPECT_EQ(collect_row_groups(result), rgs.ptrs);
}

/**
 * @brief Contiguous runs of row groups with different sizes minimize the most loaded task.
 *
 * Row groups with 300, 300, 100, 100, and 100 rows over two tasks allow runs of two and three, or
 * three and two, row groups. The cut after the second row group yields loads of 600 and 300,
 * instead of 700 and 200.
 */
TEST(AssignTasksTest, RuntimePruning_BalancesContiguousRowGroupsBySize)
{
  constexpr size_t num_tasks   = 2;
  constexpr size_t num_workers = 2;

  owned_row_groups rgs;
  for (cudf::size_type rows : {300, 300, 100, 100, 100}) {
    rgs.storage.push_back(std::make_unique<gqe::storage::row_group>(
      rows, std::vector<std::unique_ptr<gqe::storage::column_base>>{}, nullptr));
    rgs.ptrs.push_back(rgs.storage.back().get());
  }
  auto params = make_pruning_params(/*use_compile_time=*/false);

  auto result =
    gqe::storage::detail::assign_tasks(rgs.ptrs, std::nullopt, num_tasks, num_workers, {}, params);

  ASSERT_EQ(result.size(), 2u);
  ASSERT_EQ(result[0]->size(), 2u);
  ASSERT_EQ(result[1]->size(), 3u);
  EXPECT_EQ(collect_row_groups(result), rgs.ptrs);
}

// ============================================================================
// Group B1 — compile-time on, no filter, survivors ≥ workers (whole row groups)
// ============================================================================

// No filter; survivors ≥ workers so RGs are batched evenly without splitting.
TEST(AssignTasksTest, CompileTimePruning_NoFilter_DistributesRowGroupsEvenlyAcrossTasks)
{
  // 28 rgs ≥ 4 workers → B1; ceil(28/16)=2 → 14 tasks; pruning_result set (trivial)
  constexpr size_t num_rgs     = 28;
  constexpr size_t num_tasks   = 16;
  constexpr size_t num_workers = 4;

  auto rgs    = make_row_groups(num_rgs);
  auto params = make_pruning_params(/*use_compile_time=*/true);

  auto result =
    gqe::storage::detail::assign_tasks(rgs.ptrs, std::nullopt, num_tasks, num_workers, {}, params);

  expect_task_structure(result, 14, 2);
  EXPECT_TRUE(all_have_pruning_result(result));
  expect_row_groups_assigned(result, rgs.ptrs);
}

// ============================================================================
// Group B2 — compile-time on, no filter, survivors < workers (split path)
// ============================================================================

// Fewer survivors than workers but only 1 partition per RG; task count is capped at total
// partitions and no splitting occurs.
TEST(AssignTasksTest, CompileTimePruning_NoFilter_LimitsTaskCountToTotalPartitionCount)
{
  // 2 rgs, partition_size=0 → effective_partition_size=max(1,1000)=1000 → 1 partition/rg
  // 2 survivors < 8 workers → B2; effective=min(8,2)=2; heap already at 2=num_tasks, no split
  constexpr size_t num_rgs   = 2;
  constexpr size_t num_tasks = 8;
  constexpr size_t num_workers =
    8;  // any value > num_rgs triggers B2 with the same effective count

  auto rgs    = make_row_groups(num_rgs, 1000);
  auto params = make_pruning_params(
    /*use_compile_time=*/true, /*use_partition_pruning=*/true, /*zone_map_partition_size=*/0);

  auto result =
    gqe::storage::detail::assign_tasks(rgs.ptrs, std::nullopt, num_tasks, num_workers, {}, params);

  expect_task_structure(result, 2, 1);
  EXPECT_TRUE(all_have_pruning_result(result));
  expect_row_groups_assigned(result, rgs.ptrs);
}

// ============================================================================
// Group F — compile-time on, WITH filter (zone maps required)
//
// Zone map convention: field_ref("1") is max of column 0.
// make_max_gt_filter(t) keeps a partition when max_col0 > t; prunes otherwise.
// make_zoned_row_groups(n, rows, sz) produces n contiguous RGs of `rows` rows each.
// ============================================================================

// All row groups are pruned by the filter; no tasks are generated.
TEST(AssignTasksTest, CompileTimePruning_WithFilter_ReturnsSingleEmptyTaskWhenAllRowGroupsPruned)
{
  // rg0=[0,999], rg1=[1000,1999], rg2=[2000,2999]; filter max>3000 → all pruned.
  // A single task with no row groups is returned instead of none, so downstream task-graph
  // generation (e.g. concatenate()) always has at least one input to work with.
  constexpr cudf::size_type num_rows       = 1000;
  constexpr cudf::size_type partition_size = 100;
  constexpr size_t num_workers             = 4;  // unused: early exit before num_workers check
  constexpr size_t num_tasks               = 4;

  auto rgs    = make_zoned_row_groups(3, num_rows, partition_size);
  auto filter = make_max_gt_filter(3000);
  auto params =
    make_pruning_params(/*use_compile_time=*/true, /*use_partition_pruning=*/true, partition_size);

  auto result =
    gqe::storage::detail::assign_tasks(rgs.ptrs, filter, num_tasks, num_workers, {}, params);

  ASSERT_EQ(result.size(), 1u);
  EXPECT_TRUE(result[0]->empty());
}

// 2 survivors with 1 partition each; task count is limited to 2 (total partitions), fewer than the
// 4 workers.
TEST(AssignTasksTest, CompileTimePruning_WithFilter_AssignsOnlySurvivorsWhenSurvivorsGeWorkers)
{
  // rg0=[0,999] max=999, rg1=[1000,1999] max=1999, rg2=[2000,2999] max=2999, rg3=[3000,3999]
  // max=3999 filter max>2000: rg0 and rg1 pruned (max≤2000); rg2 and rg3 kept 2 survivors, 1
  // partition/rg → 2 total partitions; effective=min(4,2)=2 tasks × 1 rg each
  constexpr cudf::size_type num_rows       = 1000;
  constexpr cudf::size_type partition_size = 1000;
  constexpr size_t num_workers             = 4;
  constexpr size_t num_tasks               = 4;

  auto rgs    = make_zoned_row_groups(4, num_rows, partition_size);
  auto filter = make_max_gt_filter(2000);
  auto params =
    make_pruning_params(/*use_compile_time=*/true, /*use_partition_pruning=*/true, partition_size);

  auto result =
    gqe::storage::detail::assign_tasks(rgs.ptrs, filter, num_tasks, num_workers, {}, params);

  expect_task_structure(result, 2, 1);
  EXPECT_TRUE(all_have_pruning_result(result));
  // rg2 and rg3 must be assigned; rg0 and rg1 must not appear
  expect_row_groups_assigned(result, {rgs.ptrs[2], rgs.ptrs[3]});
}

// 2 survivors with 4 partitions each and 4 workers; each survivor is split evenly into 2 fragments.
TEST(AssignTasksTest, CompileTimePruning_WithFilter_SplitsRowGroupsWhenSurvivorsLtWorkers)
{
  // rg0=[0,999], rg1=[1000,1999], rg2=[2000,2999]; partition_size=250 → 4 partitions/rg
  // filter max>1000:
  //   rg0 partition maxes: 249,499,749,999 — all ≤1000 → rg0 fully pruned
  //   rg1 partition maxes: 1249,1499,1749,1999 — all >1000 → 4 partitions survive
  //   rg2: all 4 partitions survive
  // 2 survivors < 4 workers → B2; num_partitions=8; effective=min(4,8)=4
  // Each rg split in half → 4 fragments × 2 partitions each
  constexpr cudf::size_type num_rows       = 1000;
  constexpr cudf::size_type partition_size = 250;
  constexpr size_t num_workers             = 4;
  constexpr size_t num_tasks               = 4;

  auto rgs    = make_zoned_row_groups(3, num_rows, partition_size);
  auto filter = make_max_gt_filter(1000);
  auto params =
    make_pruning_params(/*use_compile_time=*/true, /*use_partition_pruning=*/true, partition_size);

  auto result =
    gqe::storage::detail::assign_tasks(rgs.ptrs, filter, num_tasks, num_workers, {}, params);

  expect_task_structure(result, 4, 1);
  EXPECT_TRUE(all_have_pruning_result(result));
  // rg0 absent; rg1 and rg2 each appear exactly twice (split into 2 fragments)
  auto assigned = collect_row_groups(result);
  EXPECT_EQ(std::count(assigned.begin(), assigned.end(), rgs.ptrs[0]), 0);
  EXPECT_EQ(std::count(assigned.begin(), assigned.end(), rgs.ptrs[1]), 2);
  EXPECT_EQ(std::count(assigned.begin(), assigned.end(), rgs.ptrs[2]), 2);
}

// 2 survivors × 4 partitions, 3 workers; one split is made → rg1 halved (2 fragments × 2
// partitions), rg2 whole (1 fragment × 4 partitions).
TEST(AssignTasksTest,
     CompileTimePruning_WithFilter_SplitsUnevenlyWhenTaskCountNotMultipleOfSurvivors)
{
  // rg0=[0,999], rg1=[1000,1999], rg2=[2000,2999]; partition_size=250 → 4 partitions/rg
  // filter max>1000: rg0 pruned; rg1 and rg2 kept → 8 total partitions
  // 2 survivors < 3 workers → B2; effective=min(3,8)=3; one split needed (2→3 entries)
  // rg1 is picked first (lower seq_id tiebreak) → rg1 split, rg2 unsplit
  constexpr cudf::size_type num_rows       = 1000;
  constexpr cudf::size_type partition_size = 250;
  constexpr size_t num_workers             = 3;
  constexpr size_t num_tasks               = 4;

  auto rgs    = make_zoned_row_groups(3, num_rows, partition_size);
  auto filter = make_max_gt_filter(1000);
  auto params =
    make_pruning_params(/*use_compile_time=*/true, /*use_partition_pruning=*/true, partition_size);

  auto result =
    gqe::storage::detail::assign_tasks(rgs.ptrs, filter, num_tasks, num_workers, {}, params);

  expect_task_structure(result, 3, 1);
  EXPECT_TRUE(all_have_pruning_result(result));
  // rg0 absent; rg1 split into 2 fragments, rg2 kept whole
  auto assigned = collect_row_groups(result);
  EXPECT_EQ(std::count(assigned.begin(), assigned.end(), rgs.ptrs[0]), 0);
  EXPECT_EQ(std::count(assigned.begin(), assigned.end(), rgs.ptrs[1]), 2);
  EXPECT_EQ(std::count(assigned.begin(), assigned.end(), rgs.ptrs[2]), 1);
}

// A single row group with several partitions and more workers than requested tasks; the row group
// is not split because callers provide exactly num_tasks task parameters.
TEST(AssignTasksTest, CompileTimePruning_WithFilter_NeverExceedsRequestedTaskCountForOneRowGroup)
{
  // rg0=[0,999]; partition_size=250 → 4 partitions; filter max>0 keeps all of them
  // 1 survivor < 2 workers but num_tasks=1 → effective=min(2,1)=1; no split
  constexpr cudf::size_type num_rows       = 1000;
  constexpr cudf::size_type partition_size = 250;
  constexpr size_t num_workers             = 2;
  constexpr size_t num_tasks               = 1;

  auto rgs    = make_zoned_row_groups(1, num_rows, partition_size);
  auto filter = make_max_gt_filter(0);
  auto params =
    make_pruning_params(/*use_compile_time=*/true, /*use_partition_pruning=*/true, partition_size);

  auto result =
    gqe::storage::detail::assign_tasks(rgs.ptrs, filter, num_tasks, num_workers, {}, params);

  expect_task_structure(result, 1, 1);
  EXPECT_TRUE(all_have_pruning_result(result));
  expect_row_groups_assigned(result, {rgs.ptrs[0]});
}

// More partitions than requested tasks; splitting stops at the requested task count.
TEST(AssignTasksTest, CompileTimePruning_WithFilter_NeverExceedsRequestedTaskCountForSplits)
{
  // rg0=[0,999], rg1=[1000,1999]; partition_size=250 → 4 partitions/rg; filter max>0 keeps all
  // 2 survivors < min(8 workers, 3 tasks)=3 → split; effective=min(3,8 partitions)=3 (not 8)
  constexpr cudf::size_type num_rows       = 1000;
  constexpr cudf::size_type partition_size = 250;
  constexpr size_t num_workers             = 8;
  constexpr size_t num_tasks               = 3;

  auto rgs    = make_zoned_row_groups(2, num_rows, partition_size);
  auto filter = make_max_gt_filter(0);
  auto params =
    make_pruning_params(/*use_compile_time=*/true, /*use_partition_pruning=*/true, partition_size);

  auto result =
    gqe::storage::detail::assign_tasks(rgs.ptrs, filter, num_tasks, num_workers, {}, params);

  expect_task_structure(result, 3, 1);
  EXPECT_TRUE(all_have_pruning_result(result));
}

// ============================================================================
// End-to-end tests
//
// The tests below build an in-memory table, request read tasks through
// in_memory_readable_view::get_read_tasks, execute them, and assert on the rows each task
// produced. Every case runs under both pruning strategies:
//
//   compile-time — row groups are pruned during task graph generation. Fully pruned row groups
//                  never get a task, and a surviving row group can be split across tasks.
//   runtime      — row groups are pruned inside in_memory_read_task::execute(). Every row group
//                  is assigned to a task up front and row groups are never split.
//
// Most cases produce the same rows either way and are declared once, applying to both strategies.
// Where the strategies differ, the case is declared twice, once per strategy.
// ============================================================================

namespace {

// Used to specify filters (start, end) or value ranges (offset, length).
using ranges_t = std::vector<std::pair<int32_t, int32_t>>;

/// Which pruning strategies a test case applies to.
enum class pruning_strategies { runtime, compile_time, both };

/// Controls a single end-to-end scenario.
struct test_parameters {
  size_t num_row_groups;
  size_t num_tasks;              // Number of tasks REQUESTED from get_read_tasks
  ranges_t partial_filters;      // Filter ranges applied to the input rows
  std::vector<ranges_t> rows;    // Expected rows per task; rows.size() is the EXPECTED task count
  std::string_view description;  // Gets appended to test names
  // Default values for most tests
  size_t num_rows_per_row_group = 100;
  size_t partition_size         = 10;
  bool enable_pruning           = true;
  // Number of workers. Defaults to num_tasks (i.e., one worker per task). Set explicitly to test
  // the num_workers < num_tasks case.
  size_t num_workers = 0;
  // Strategies this case applies to. A case whose expected rows differ between the strategies is
  // declared twice, once per strategy, each with its own `rows`.
  pruning_strategies strategies = pruning_strategies::both;
  // Resolved by expand_pruning_strategies; not set by test cases.
  bool use_compile_time_pruning = true;
};

/// Expand each case into one instance per pruning strategy it applies to, setting
/// use_compile_time_pruning explicitly on each copy.
std::vector<test_parameters> expand_pruning_strategies(std::vector<test_parameters> base)
{
  std::vector<test_parameters> result;
  result.reserve(base.size() * 2);
  for (auto const& params : base) {
    if (params.strategies != pruning_strategies::runtime) {
      auto compile_time                     = params;
      compile_time.use_compile_time_pruning = true;
      result.push_back(compile_time);
    }
    if (params.strategies != pruning_strategies::compile_time) {
      auto runtime                     = params;
      runtime.use_compile_time_pruning = false;
      result.push_back(runtime);
    }
  }
  return result;
}

std::string make_test_name(const ::testing::TestParamInfo<test_parameters>& info)
{
  // Only a-zA-Z0-9_ are supported characters
  std::string description{info.param.description};
  if (!description.empty()) { description += "__"; }
  return fmt::format("num_row_groups_{}__num_tasks_{}__{}{}",
                     info.param.num_row_groups,
                     info.param.num_tasks,
                     description,
                     info.param.use_compile_time_pruning ? "compile_time" : "runtime");
}

}  // namespace

class InMemoryReadableViewTest : public gqe::test::BaseFixtureWithParam<test_parameters> {
 protected:
  std::vector<std::string> _column_names   = {"int_column"};
  std::vector<cudf::data_type> _data_types = {cudf::data_type{cudf::type_id::INT32}};

  std::unique_ptr<gqe::storage::in_memory_table> _table;
  test_parameters _params;

  InMemoryReadableViewTest()
  {
    _params     = GetParam();
    auto params = gqe_test::make_pruning_params(
      _params.use_compile_time_pruning, _params.enable_pruning, _params.partition_size);
    params.num_workers = _params.num_workers == 0 ? _params.num_tasks : _params.num_workers;
    initialize_contexts(params);

    _table = std::make_unique<gqe::storage::in_memory_table>(
      gqe::memory_kind::system{}, _column_names, _data_types, get_task_manager_ctx());
  }

  gqe::context_reference ctx_ref()
  {
    return gqe::context_reference{get_task_manager_ctx(), get_query_ctx()};
  }

  // Create a CUDF table containing a column of integers starting at offset.
  static std::unique_ptr<cudf::table> create_table(int32_t offset, size_t num_rows)
  {
    std::vector<int32_t> values(num_rows);
    std::iota(values.begin(), values.end(), offset);
    cudf::test::fixed_width_column_wrapper<int32_t> column_view(values.begin(), values.end());
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(column_view.release());
    return std::make_unique<cudf::table>(std::move(columns));
  }

  // Create a table from a list of (possibly discontiguous) row ranges. Each row range specifies
  // the starting offset and the number of values.
  static std::unique_ptr<cudf::table> create_table(const ranges_t& row_ranges)
  {
    std::vector<std::unique_ptr<cudf::table>> tables;
    for (const auto& [offset, num_rows] : row_ranges) {
      tables.push_back(create_table(offset, num_rows));
    }
    std::vector<cudf::table_view> table_views;
    std::ranges::transform(
      tables, std::back_inserter(table_views), [](const auto& table) { return table->view(); });
    return cudf::concatenate(table_views);
  }

  // Create row groups containing consecutive values. Each row group contains
  // num_rows_per_row_group values. The first row group starts at value 0.
  void create_row_groups(size_t num_row_groups) const
  {
    for (size_t i = 0; i < num_row_groups; ++i) {
      auto input_table =
        create_table(i * _params.num_rows_per_row_group, _params.num_rows_per_row_group);
      auto zone_map =
        std::make_unique<gqe::local_zone_map>(input_table->view(), _params.partition_size);
      auto cudf_columns = input_table->release();
      std::vector<std::unique_ptr<gqe::storage::column_base>> columns;
      std::ranges::transform(cudf_columns, std::back_inserter(columns), [](const auto& column) {
        return std::make_unique<gqe::storage::contiguous_column>(std::move(*column));
      });
      gqe::storage::row_group row_group{std::move(columns), std::move(zone_map)};
      _table->get_row_group_appender()(std::move(row_group));
    }
  }

  // Create an expression tree which selects any row from inside a list of filter ranges. If filter
  // ranges is empty, return nullptr. If there are two or more filter ranges, combine them with OR.
  static std::unique_ptr<gqe::expression> create_partial_filter(const ranges_t& filter_ranges)
  {
    std::unique_ptr<gqe::expression> root = nullptr;
    for (const auto& [start, end] : filter_ranges) {
      std::unique_ptr<gqe::expression> filter_expression =
        std::make_unique<gqe::logical_and_expression>(
          std::make_unique<gqe::less_equal_expression>(
            std::make_unique<gqe::literal_expression<int32_t>>(start),
            std::make_unique<gqe::column_reference_expression>(0)),
          std::make_unique<gqe::less_equal_expression>(
            std::make_unique<gqe::column_reference_expression>(0),
            std::make_unique<gqe::literal_expression<int32_t>>(end)));
      if (!root) {
        root = std::move(filter_expression);
      } else {
        root = std::make_unique<gqe::logical_or_expression>(std::move(root),
                                                            std::move(filter_expression));
      }
    }
    return root;
  }

  // Create the specified number of tasks, using readable_view::get_read_tasks, with an optional
  // partial filter. Execute the tasks, so that they compute their result.
  std::vector<std::unique_ptr<gqe::read_task_base>> create_and_execute_read_tasks(
    const size_t num_tasks, std::unique_ptr<gqe::expression>&& partial_filter)
  {
    std::vector<gqe::storage::readable_view::task_parameters> task_parameters;
    for (size_t i = 0; i < num_tasks; ++i) {
      task_parameters.push_back(gqe::storage::readable_view::task_parameters{
        .task_id = static_cast<int32_t>(i), .subquery_tasks = {}});
    }
    auto tasks = _table->readable_view()->get_read_tasks(std::move(task_parameters),
                                                         ctx_ref(),
                                                         /* stage_id */ 0,
                                                         _column_names,
                                                         _data_types,
                                                         std::move(partial_filter));
    for (const auto& task : tasks) {
      task->execute();
    }
    return tasks;
  }

  // Print the contents of a table for debugging
  static void print_int32_table(std::string_view label, cudf::table_view table)
  {
    auto [data, nulls] = cudf::test::to_host<int32_t>(table.column(0));
    std::cout << label << " (" << data.size() << " rows): [";
    for (size_t i = 0; i < data.size(); ++i) {
      if (i) { std::cout << ", "; }
      std::cout << data[i];
    }
    std::cout << "]\n";
  }
};

// The assignment of row group to tasks is non-deterministic in principle, as the zone maps are
// evaluated concurrently in multiple threads. However, we can deterministically determine the
// result if ANY of the following conditions is true:
// (1) There is no partial filter and hence no pruning
// (2) There is a single row group
// (3) There is a single task
// The test logic depends on whether the assignment is deterministic or not. In the deterministic
// case, we want to verify the actual assignment of partitions to tasks. In the non-deterministic
// case, we can only compare the resulting rows. However, both test methods use the same helper
// methods of the test fixture. The classes below serve as markers for the deterministic test and
// the non-deterministic test.
//
// The remaining class covers the case where the filter prunes every row group (or there are no
// row groups at all). Under both strategies at least one task is always created — never zero —
// so that downstream task-graph generation (e.g. concatenate()) always has an input to work with;
// that task returns an empty table.
class InMemoryRowGroupAssignmentTest : public InMemoryReadableViewTest {};
class InMemoryRowSelectionTest : public InMemoryReadableViewTest {};
class InMemoryEmptyTableTest : public InMemoryReadableViewTest {};

// The deterministic test. Verify that the expected partitions/row groups are assigned to tasks.
TEST_P(InMemoryRowGroupAssignmentTest, testRowGroupAssignment)
{
  create_row_groups(_params.num_row_groups);
  auto partial_filter = create_partial_filter(_params.partial_filters);
  const auto tasks    = create_and_execute_read_tasks(_params.num_tasks, std::move(partial_filter));
  // rows holds the expected result of each task, so its size is the expected number of tasks. This
  // can be fewer than the requested number of tasks, e.g., when runtime pruning assigns whole row
  // groups and there are fewer row groups than requested tasks.
  ASSERT_EQ(tasks.size(), _params.rows.size());
  // Test that all tasks contain the specified rows
  for (size_t i = 0; i < tasks.size(); ++i) {
    const auto expected = create_table(_params.rows[i]);
    CUDF_TEST_EXPECT_TABLES_EQUAL(*tasks[i]->result(), expected->view());
    if (HasFailure()) {
      print_int32_table(fmt::format("task[{}] result  ", i), *tasks[i]->result());
      print_int32_table(fmt::format("task[{}] expected", i), expected->view());
    }
  }
}

// The non-deterministic test. Verify that the rows from the expected partitions are selected.
TEST_P(InMemoryRowSelectionTest, testRowSelection)
{
  // rows[0] holds the aggregate expected result across all tasks
  create_row_groups(_params.num_row_groups);
  auto partial_filter = create_partial_filter(_params.partial_filters);
  const auto tasks    = create_and_execute_read_tasks(_params.num_tasks, std::move(partial_filter));
  // The strategies can create a different number of tasks, but never more than requested.
  ASSERT_FALSE(tasks.empty());
  ASSERT_LE(tasks.size(), _params.num_tasks);
  // Concatenate all task results into a single table
  std::vector<cudf::table_view> result_views;
  result_views.reserve(tasks.size());
  for (const auto& task : tasks) {
    result_views.push_back(*task->result());
  }
  auto combined_result = cudf::sort(*cudf::concatenate(result_views));
  // Tests that the expected rows were processed
  const auto expected = create_table(_params.rows[0]);
  CUDF_TEST_EXPECT_TABLES_EQUAL(combined_result->view(), expected->view());
  if (HasFailure()) {
    print_int32_table("combined result  ", combined_result->view());
    print_int32_table("combined expected", expected->view());
  }
}

// Whether pruning removes every row group at task-graph generation (compile-time) or at task
// execution (runtime), at least one task is always created, and it returns an empty table.
TEST_P(InMemoryEmptyTableTest, testEmptyTable)
{
  create_row_groups(_params.num_row_groups);
  auto partial_filter = create_partial_filter(_params.partial_filters);
  const auto tasks    = create_and_execute_read_tasks(_params.num_tasks, std::move(partial_filter));
  ASSERT_FALSE(tasks.empty());
  for (const auto& task : tasks) {
    ASSERT_TRUE(task->result().has_value());
    EXPECT_EQ(task->result()->num_rows(), 0);
  }
}

INSTANTIATE_TEST_SUITE_P(
  TestRowGroupAssignMentWithoutPartialFilter,
  InMemoryRowGroupAssignmentTest,
  testing::ValuesIn(expand_pruning_strategies({
    // The simplest case. A single row group is assigned to a single task.
    test_parameters{.num_row_groups = 1, .num_tasks = 1, .rows = {{{0, 100}}}},
    // Multiple row groups are assigned to a single task.
    test_parameters{.num_row_groups = 4, .num_tasks = 1, .rows = {{{0, 4 * 100}}}},
    // Compile-time pruning splits the single row group among 4 tasks.
    test_parameters{.num_row_groups = 1,
                    .num_tasks      = 4,
                    .rows           = {{{50, 20}}, {{0, 20}}, {{70, 30}}, {{20, 30}}},
                    .strategies     = pruning_strategies::compile_time},
    // Runtime pruning cannot split a row group, so it produces a single task holding all of it.
    test_parameters{.num_row_groups = 1,
                    .num_tasks      = 4,
                    .rows           = {{{0, 100}}},
                    .strategies     = pruning_strategies::runtime},
    // Compile-time pruning splits the row groups to fill all tasks when num_row_groups <<
    // num_tasks.
    test_parameters{.num_row_groups = 3,
                    .num_tasks      = 8,
                    .rows           = {{{50, 20}},
                                       {{0, 20}},
                                       {{70, 30}},
                                       {{20, 30}},
                                       {{250, 50}},
                                       {{200, 50}},
                                       {{150, 50}},
                                       {{100, 50}}},
                    .strategies     = pruning_strategies::compile_time},
    // Runtime pruning assigns one whole row group per task instead of splitting.
    test_parameters{.num_row_groups = 3,
                    .num_tasks      = 8,
                    .rows           = {{{0, 100}}, {{100, 100}}, {{200, 100}}},
                    .strategies     = pruning_strategies::runtime},
    // num_row_groups >> num_tasks: row groups are assigned whole as contiguous runs under both
    // strategies, so the result is identical.
    test_parameters{.num_row_groups = 25,
                    .num_tasks      = 4,
                    .rows           = {{{0, 600}}, {{600, 600}}, {{1200, 700}}, {{1900, 600}}}},
  })),
  make_test_name);

INSTANTIATE_TEST_SUITE_P(
  TestRowGroupAssignMentWithPartialFilter,
  InMemoryRowGroupAssignmentTest,
  testing::ValuesIn(expand_pruning_strategies({
    // The simplest case. There is a single filter which selects a contiguous range from a single
    // row group.
    test_parameters{.num_row_groups  = 1,
                    .num_tasks       = 1,
                    .partial_filters = {{15, 75}},  // Selects rows 10 to 79
                    .rows = {{{10, 70}}},  // Single table with 70 rows starting from offset 10
                    .description = "contiguous_from_single_row_group"},
    // Same as above, but compile-time pruning distributes the surviving partitions among 4 tasks.
    test_parameters{.num_row_groups  = 1,
                    .num_tasks       = 4,
                    .partial_filters = {{15, 75}},
                    .rows            = {{{10, 10}}, {{20, 20}}, {{60, 20}}, {{40, 20}}},
                    .description     = "contiguous_from_single_row_group",
                    .strategies      = pruning_strategies::compile_time},
    // Runtime pruning cannot split the row group, so it produces a single task with all surviving
    // rows.
    test_parameters{.num_row_groups  = 1,
                    .num_tasks       = 4,
                    .partial_filters = {{15, 75}},
                    .rows            = {{{10, 70}}},
                    .description     = "contiguous_from_single_row_group",
                    .strategies      = pruning_strategies::runtime},
    // Filter selects two discontiguous ranges in a single row group, which get assigned to a
    // single task.
    test_parameters{.num_row_groups = 1,
                    .num_tasks      = 1,
                    // Selects rows 10 to 29 and 40 to 69
                    .partial_filters = {{15, 25}, {45, 65}},
                    // Single table with two discontiguous ranges
                    .rows        = {{{10, 20}, {40, 30}}},
                    .description = "multiple_discontiguous_from_single_row_group"},
  })),
  make_test_name);

INSTANTIATE_TEST_SUITE_P(
  TestRowSelectionWithPartialFilter,
  InMemoryRowSelectionTest,
  testing::ValuesIn(expand_pruning_strategies({
    // Filter selects contiguous range which spans multiple row groups. Row group 4 is eliminated.
    // 13 partitions across row groups 1-3 yield 130 rows starting at offset 90.
    test_parameters{.num_row_groups  = 4,
                    .num_tasks       = 2,
                    .partial_filters = {{95, 215}},
                    .rows            = {{{90, 130}}},
                    .description     = "contiguous_from_multiple_row_groups"},
    // Filter selects discontiguous ranges which span multiple row groups. Row group 4 is
    // eliminated. 6 partitions yield two discontiguous ranges: {80-119} (40 rows) and {190-209}
    // (20 rows).
    test_parameters{.num_row_groups  = 4,
                    .num_tasks       = 2,
                    .partial_filters = {{85, 115}, {195, 205}},
                    .rows            = {{{80, 40}, {190, 20}}},
                    .description     = "discontiguous_from_multiple_row_groups"},
  })),
  make_test_name);

INSTANTIATE_TEST_SUITE_P(
  TestIrregularPartitionSize,
  InMemoryRowGroupAssignmentTest,
  testing::ValuesIn(expand_pruning_strategies({
    // The last partition of each row group has fewer rows, so compile-time pruning produces
    // unbalanced tasks.
    test_parameters{.num_row_groups         = 3,
                    .num_tasks              = 8,
                    .rows                   = {{{50, 20}},
                                               {{0, 20}},
                                               {{70, 25}},
                                               {{20, 30}},
                                               {{240, 45}},
                                               {{190, 50}},
                                               {{145, 45}},
                                               {{95, 50}}},
                    .num_rows_per_row_group = 95,
                    .strategies             = pruning_strategies::compile_time},
    // Runtime pruning assigns one whole row group per task, so the irregular last partition does
    // not affect the assignment.
    test_parameters{.num_row_groups         = 3,
                    .num_tasks              = 8,
                    .rows                   = {{{0, 95}}, {{95, 95}}, {{190, 95}}},
                    .num_rows_per_row_group = 95,
                    .strategies             = pruning_strategies::runtime},
  })),
  make_test_name);

INSTANTIATE_TEST_SUITE_P(
  TestDisabledPruning,
  InMemoryRowGroupAssignmentTest,
  testing::ValuesIn(expand_pruning_strategies({
    test_parameters{.num_row_groups  = 1,
                    .num_tasks       = 1,
                    .partial_filters = {{15, 75}},  // Selects rows 10 to 79
                    .rows = {{{0, 100}}},  // Task contains all rows because pruning is disabled
                    .enable_pruning = false},
  })),
  make_test_name);

INSTANTIATE_TEST_SUITE_P(TestFullyPruned,
                         InMemoryEmptyTableTest,
                         testing::ValuesIn(expand_pruning_strategies({
                           // The filter matches no row in any row group.
                           test_parameters{.num_row_groups  = 4,
                                           .num_tasks       = 2,
                                           .partial_filters = {{10000, 10001}},
                                           .rows            = {},
                                           .description     = "no_matching_rows"},
                         })),
                         make_test_name);

INSTANTIATE_TEST_SUITE_P(
  TestNoRowGroups,
  InMemoryEmptyTableTest,
  testing::ValuesIn(expand_pruning_strategies({
    // The table has no row groups at all, e.g., a freshly created empty table. A single task is
    // still created under either pruning strategy, and it returns an empty table.
    test_parameters{
      .num_row_groups = 0, .num_tasks = 2, .rows = {}, .description = "no_row_groups"},
  })),
  make_test_name);
