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
#include <gqe/storage/zone_map.hpp>

#include <cudf_test/column_wrapper.hpp>

#include <arrow/compute/expression.h>

#include <memory>
#include <numeric>
#include <vector>

namespace gqe_test {

// ---------------------------------------------------------------------------
// Row-group factories
// ---------------------------------------------------------------------------

/// Bundles unique_ptrs (which must stay alive for the test) with raw pointers to pass to
/// detail functions. cols keeps column data alive for zone-mapped row groups; empty otherwise.
struct owned_row_groups {
  std::vector<cudf::test::fixed_width_column_wrapper<int32_t>> cols;
  std::vector<std::unique_ptr<gqe::storage::row_group>> storage;
  std::vector<gqe::storage::row_group_interface const*> ptrs;
};

/// Row groups with no columns and no zone map — just a row count.
owned_row_groups make_row_groups(size_t count, cudf::size_type rows_per_rg = 1000)
{
  owned_row_groups rgs;
  rgs.storage.reserve(count);
  rgs.ptrs.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    rgs.storage.push_back(std::make_unique<gqe::storage::row_group>(
      rows_per_rg, std::vector<std::unique_ptr<gqe::storage::column_base>>{}, nullptr));
    rgs.ptrs.push_back(rgs.storage.back().get());
  }
  return rgs;
}

/// Row groups with contiguous int32 values and a zone map. Value ranges have no gaps.
owned_row_groups make_zoned_row_groups(size_t count,
                                       cudf::size_type num_rows,
                                       cudf::size_type partition_size)
{
  auto make_zoned_row_group = [&](int32_t base_value) {
    std::vector<int32_t> values(num_rows);
    std::iota(values.begin(), values.end(), base_value);
    cudf::test::fixed_width_column_wrapper<int32_t> col(values.begin(), values.end());
    cudf::table_view table{{static_cast<cudf::column_view>(col)}};
    auto zone_map = std::make_unique<gqe::local_zone_map>(table, partition_size);
    auto rg       = std::make_unique<gqe::storage::row_group>(
      num_rows, std::vector<std::unique_ptr<gqe::storage::column_base>>{}, std::move(zone_map));
    return std::pair{std::move(col), std::move(rg)};
  };

  owned_row_groups rgs;
  rgs.cols.reserve(count);
  rgs.storage.reserve(count);
  rgs.ptrs.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    auto [col, rg] = make_zoned_row_group(i * num_rows);
    rgs.cols.push_back(std::move(col));
    rgs.storage.push_back(std::move(rg));
    rgs.ptrs.push_back(rgs.storage.back().get());
  }
  return rgs;
}

// ---------------------------------------------------------------------------
// Filter factory
// ---------------------------------------------------------------------------

/// Zone-map-compatible expression "field_ref("1") > literal(threshold)".
/// Field index 1 = max of column 0 in the zone map schema [min_col0, max_col0, ...].
/// A partition is kept when its max_col0 > threshold; pruned otherwise.
arrow::compute::Expression make_max_gt_filter(int32_t threshold)
{
  return arrow::compute::greater(arrow::compute::field_ref("1"),
                                 arrow::compute::literal(threshold));
}

// ---------------------------------------------------------------------------
// Parameters factory
// ---------------------------------------------------------------------------

gqe::optimization_parameters make_pruning_params(bool use_compile_time_pruning           = false,
                                                 bool use_partition_pruning              = true,
                                                 cudf::size_type zone_map_partition_size = 0)
{
  // Skip environment variable overrides so tests are insulated from the environment.
  auto params                     = gqe::make_optimization_parameters(/*only_defaults=*/true);
  params.use_compile_time_pruning = use_compile_time_pruning;
  params.zone_map_partition_size  = zone_map_partition_size;
  params.use_partition_pruning    = use_partition_pruning;
  return params;
}

// ---------------------------------------------------------------------------
// Pruning result factory
// ---------------------------------------------------------------------------

/// Build a pruning_results_t with nullopt pruning results from an owned_row_groups.
gqe::storage::pruning_results_t make_pruning_results(owned_row_groups const& rgs)
{
  gqe::storage::pruning_results_t results;
  results.reserve(rgs.storage.size());
  for (auto const& rg : rgs.storage) {
    results.push_back({rg.get(), std::nullopt});
  }
  return results;
}

}  // namespace gqe_test
