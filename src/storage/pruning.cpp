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

#include <gqe/storage/pruning.hpp>

#include <gqe/storage/in_memory.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/helpers.hpp>
#include <gqe/utility/logger.hpp>

#include <algorithm>
#include <exception>
#include <execution>
#include <mutex>
#include <span>
#include <stdexcept>

namespace gqe {

namespace storage {

pruning_result_t::pruning_result_t(const std::vector<zone_map::partition>& partitions,
                                   cudf::size_type partition_size)
  : _partitions(partitions), _partition_size(partition_size)
{
  // TODO Lazily compute these fields. Needs special care because this type is moved constantly, and
  // split() mutates the fields.
  // Candidate partitions
  _candidate_partitions.reserve(partitions.size());
  std::copy_if(partitions.begin(),
               partitions.end(),
               std::back_inserter(_candidate_partitions),
               [](const auto& partition) { return !partition.pruned; });

  // Consolidated partitions
  _consolidated_partitions = zone_map::consolidate_partitions(partitions);
  auto it                  = std::remove_if(_consolidated_partitions.begin(),
                           _consolidated_partitions.end(),
                           [](const zone_map::partition& partition) { return partition.pruned; });
  _consolidated_partitions.erase(it, _consolidated_partitions.end());

  // Partition indexes. Unpartitioned results keep only row ranges; compressed-sliced
  // materialization requires a positive partition size.
  if (_partition_size > 0) {
    size_t num_partition_indexes = 0;
    for (const auto& partition : _consolidated_partitions) {
      const size_t start_idx = partition.start / _partition_size;
      const size_t end_idx   = gqe::utility::divide_round_up(partition.end, _partition_size);
      num_partition_indexes += end_idx - start_idx;
    }
    _partition_indexes.reserve(num_partition_indexes);

    for (const auto& partition : _consolidated_partitions) {
      size_t start_idx = partition.start / _partition_size;
      size_t end_idx   = gqe::utility::divide_round_up(partition.end, _partition_size);
      for (size_t partition_idx = start_idx; partition_idx < end_idx; ++partition_idx) {
        _partition_indexes.emplace_back(partition_idx);
      }
    }
  }

  // Total number of rows
  _num_rows = 0;
  for (const auto& partition : _consolidated_partitions) {
    _num_rows += partition.end - partition.start;
  }
}

cudf::size_type pruning_result_t::partition_size() const { return _partition_size; }

const std::vector<zone_map::partition>& pruning_result_t::candidate_partitions() const
{
  return _candidate_partitions;
}

const std::vector<zone_map::partition>& pruning_result_t::consolidated_partitions() const
{
  return _consolidated_partitions;
}

const std::vector<size_t>& pruning_result_t::partition_indexes() const
{
  return _partition_indexes;
}

std::pair<pruning_result_t, pruning_result_t> pruning_result_t::split(
  size_t num_required_partitions)
{
  if (num_required_partitions > _candidate_partitions.size()) {
    throw std::logic_error("Attempted to split pruning_result into more partitions than exist");
  }
  this->_consolidated_partitions.clear();
  this->_partition_indexes.clear();
  this->_partition_indexes.clear();
  this->_num_rows = 0;
  // We have to copy the partition vector in order to create two separate vectors. However, we can
  // reuse the existing vector for the larger copy.
  auto begin         = _candidate_partitions.begin();
  auto split_pos     = begin + num_required_partitions;
  auto end           = _candidate_partitions.end();
  auto num_remaining = _candidate_partitions.size() - num_required_partitions;
  if (num_required_partitions > num_remaining) {
    std::vector<zone_map::partition> remainder = std::vector(split_pos, end);
    _candidate_partitions.erase(split_pos, end);
    return {pruning_result_t{std::move(_candidate_partitions), _partition_size},
            pruning_result_t{remainder, _partition_size}};
  } else {
    std::vector<zone_map::partition> required = std::vector(begin, split_pos);
    _candidate_partitions.erase(begin, split_pos);
    return {pruning_result_t{required, _partition_size},
            pruning_result_t{std::move(_candidate_partitions), _partition_size}};
  }
}

cudf::size_type pruning_result_t::num_rows() const { return _num_rows; }

namespace detail {

pruning_results_t make_pruning_results(std::span<row_group_interface const* const> row_groups)
{
  pruning_results_t pruning_results;
  pruning_results.reserve(row_groups.size());
  std::ranges::transform(row_groups, std::back_inserter(pruning_results), [](auto const* rg) {
    return pruned_row_group{rg, std::nullopt};
  });
  return pruning_results;
}

void prune_row_groups(pruning_results_t& pruning_results,
                      std::optional<arrow::compute::Expression> const& partial_filter,
                      std::span<cudf::size_type const> column_indexes,
                      bool use_partition_pruning)
{
  bool const evaluate_filter = partial_filter.has_value() && use_partition_pruning;

  // Row groups without a zone map have no compressed-sliced columns, because compressed writes
  // require a positive zone-map partition size. So the partition size does not address any
  // slices here; the row count is used as the size of the single partition.
  auto make_full_rg_pruning_result = [&](row_group_interface const* rg) -> pruning_result_t {
    std::vector<cudf::size_type> null_counts(rg->num_columns(), 0);
    std::for_each(column_indexes.begin(), column_indexes.end(), [&](auto i) {
      null_counts[i] = rg->get_column(i).null_count();
    });
    const auto num_rows = static_cast<cudf::size_type>(rg->size());
    const zone_map::partition partition{
      .pruned = false, .start = 0, .end = num_rows, .null_counts = null_counts};
    return pruning_result_t{{partition}, num_rows};
  };

  auto compute_pruning_result =
    [&](row_group_interface const* rg) -> std::optional<pruning_result_t> {
    if (rg->size() == 0) { return std::nullopt; }
    auto const* zone_map = rg->zone_map();
    if (!zone_map) { return make_full_rg_pruning_result(rg); }
    if (evaluate_filter) {
      auto const partitions = zone_map->evaluate(*partial_filter);
      if (std::none_of(
            partitions.begin(), partitions.end(), [](const auto& p) { return !p.pruned; })) {
        return std::nullopt;
      }
      return pruning_result_t{partitions, zone_map->partition_size()};
    }
    return pruning_result_t{zone_map->partitions(), zone_map->partition_size()};
  };

  auto prune_entry = [&](auto& entry) {
    if (!entry.pruning_result.has_value()) {
      entry.pruning_result = compute_pruning_result(entry.row_group);
    }
  };

  GQE_LOG_DEBUG("partial_filter.has_value() = {}, use_partition_pruning = {}",
                partial_filter.has_value(),
                use_partition_pruning);

  if (evaluate_filter) {
    // Exceptions must not escape the parallel element function (std::terminate), so capture the
    // first one and rethrow it on the calling thread after the loop.
    std::exception_ptr first_error;
    std::mutex error_mutex;
    std::for_each(
      std::execution::par, pruning_results.begin(), pruning_results.end(), [&](auto& entry) {
        try {
          prune_entry(entry);
        } catch (...) {
          std::lock_guard<std::mutex> guard(error_mutex);
          if (!first_error) { first_error = std::current_exception(); }
        }
      });
    if (first_error) { std::rethrow_exception(first_error); }
  } else {
    // TODO: Run this branch in parallel too and drop the if/else; the per-row-group work is
    // independent. Not measured: it may help with many row groups or partitions and cost more
    // than it saves for few. Requires concurrent reads of shared storage to be safe, which the
    // filter branch already assumes for row groups without a zone map.
    std::for_each(pruning_results.begin(), pruning_results.end(), prune_entry);
  }
  std::erase_if(pruning_results,
                [](const auto& entry) { return !entry.pruning_result.has_value(); });
  GQE_LOG_DEBUG("Row groups after pruning: {}", pruning_results.size());
}

std::unique_ptr<pruning_results_t> prune_row_groups(
  std::span<row_group_interface const* const> row_groups,
  std::optional<arrow::compute::Expression> const& partial_filter,
  std::span<cudf::size_type const> column_indexes,
  bool use_partition_pruning)
{
  auto pruning_results = std::make_unique<pruning_results_t>(make_pruning_results(row_groups));
  prune_row_groups(*pruning_results, partial_filter, column_indexes, use_partition_pruning);
  return pruning_results;
}

}  // namespace detail

}  // namespace storage
}  // namespace gqe
