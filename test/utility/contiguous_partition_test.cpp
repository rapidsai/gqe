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

#include <gqe/utility/contiguous_partition.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace {

using gqe::utility::balanced_contiguous_cuts;

/** @brief Weights of the parts that `cuts` defines over `weights`. */
std::vector<int64_t> part_weights(std::vector<int64_t> const& weights,
                                  std::vector<std::size_t> const& cuts)
{
  std::vector<int64_t> result;
  for (std::size_t i = 0; i + 1 < cuts.size(); ++i) {
    int64_t sum = 0;
    for (auto item = cuts[i]; item < cuts[i + 1]; ++item) {
      sum += weights[item];
    }
    result.push_back(sum);
  }
  return result;
}

/**
 * @brief Smallest largest part weight over all cuts into exactly `parts` nonempty parts of at
 * most `max_items` items, by exhaustive search.
 */
int64_t brute_force_bound(std::vector<int64_t> const& weights,
                          std::size_t begin,
                          std::size_t parts,
                          std::size_t max_items)
{
  auto const items = weights.size();
  if (parts == 1) {
    if (items - begin > max_items) { return std::numeric_limits<int64_t>::max(); }
    int64_t sum = 0;
    for (auto item = begin; item < items; ++item) {
      sum += weights[item];
    }
    return sum;
  }
  int64_t best = std::numeric_limits<int64_t>::max();
  int64_t head = 0;
  for (auto end = begin + 1; end + parts - 1 <= items && end - begin <= max_items; ++end) {
    head += weights[end - 1];
    best = std::min(best, std::max(head, brute_force_bound(weights, end, parts - 1, max_items)));
  }
  return best;
}

}  // namespace

/**
 * @brief Equal weights are spread evenly instead of leaving the remainder in the last part.
 */
TEST(BalancedContiguousCutsTest, SpreadsEqualWeightsEvenly)
{
  std::vector<int64_t> const weights(25, 1);

  auto const cuts = balanced_contiguous_cuts(weights, 4);

  EXPECT_EQ(cuts, (std::vector<std::size_t>{0, 6, 12, 18, 25}));
}

/**
 * @brief Parts of different weight are cut where the largest part weight is minimal.
 *
 * With weights 300, 300, 100, 100, and 100 and at most three items per part, the cut after the
 * second item gives parts of 600 and 300 instead of 700 and 200.
 */
TEST(BalancedContiguousCutsTest, MinimizesLargestPartWeight)
{
  std::vector<int64_t> const weights{300, 300, 100, 100, 100};

  auto const cuts = balanced_contiguous_cuts(weights, 2, 3);

  EXPECT_EQ(cuts, (std::vector<std::size_t>{0, 2, 5}));
}

/**
 * @brief The item limit takes precedence over the weight balance.
 *
 * Without the limit, the four light items would form one part next to the heavy one. With at most
 * three items per part, the heavy part takes one light item, for weights of 3 and 101.
 */
TEST(BalancedContiguousCutsTest, RespectsItemLimit)
{
  std::vector<int64_t> const weights{1, 1, 1, 1, 100};

  auto const cuts = balanced_contiguous_cuts(weights, 2, 3);

  EXPECT_EQ(cuts, (std::vector<std::size_t>{0, 3, 5}));
}

/**
 * @brief Every part holds at least one item, even if all weights are zero.
 */
TEST(BalancedContiguousCutsTest, KeepsPartsNonemptyWithZeroWeights)
{
  std::vector<int64_t> const weights(3, 0);

  auto const cuts = balanced_contiguous_cuts(weights, 2);

  ASSERT_EQ(cuts.size(), 3u);
  EXPECT_EQ(cuts.front(), 0u);
  EXPECT_EQ(cuts.back(), 3u);
  EXPECT_TRUE(std::is_sorted(cuts.begin(), cuts.end()));
  EXPECT_EQ(std::adjacent_find(cuts.begin(), cuts.end()), cuts.end());
}

/**
 * @brief More parts than items yield one part per item.
 */
TEST(BalancedContiguousCutsTest, CapsPartsAtItemCount)
{
  std::vector<int64_t> const weights{5, 1, 3};

  auto const cuts = balanced_contiguous_cuts(weights, 8);

  EXPECT_EQ(cuts, (std::vector<std::size_t>{0, 1, 2, 3}));
}

/**
 * @brief Invalid arguments throw instead of returning a cut that violates a limit.
 */
TEST(BalancedContiguousCutsTest, RejectsInvalidArguments)
{
  std::vector<int64_t> const empty;
  std::vector<int64_t> const weights{1, 2, 3, 4};
  std::vector<int64_t> const negative{1, -2};

  EXPECT_THROW(std::ignore = balanced_contiguous_cuts(empty, 2), std::logic_error);
  EXPECT_THROW(std::ignore = balanced_contiguous_cuts(weights, 0), std::logic_error);
  EXPECT_THROW(std::ignore = balanced_contiguous_cuts(weights, 2, 0), std::logic_error);
  EXPECT_THROW(std::ignore = balanced_contiguous_cuts(weights, 2, 1), std::logic_error);
  EXPECT_THROW(std::ignore = balanced_contiguous_cuts(negative, 2), std::logic_error);
}

/**
 * @brief On random inputs, the cut satisfies both limits and matches the optimal largest part
 * weight from an exhaustive search.
 */
TEST(BalancedContiguousCutsTest, MatchesExhaustiveSearch)
{
  std::mt19937 generator{42};
  std::uniform_int_distribution<int> item_count(1, 9);
  std::uniform_int_distribution<int64_t> weight(0, 20);

  for (int trial = 0; trial < 2000; ++trial) {
    std::vector<int64_t> weights(static_cast<std::size_t>(item_count(generator)));
    for (auto& w : weights) {
      w = weight(generator);
    }
    auto const items     = weights.size();
    auto const max_parts = std::uniform_int_distribution<std::size_t>(1, items + 1)(generator);
    auto const parts     = std::min(max_parts, items);
    auto const min_items = (items + parts - 1) / parts;
    auto const max_items = std::uniform_int_distribution<std::size_t>(min_items, items)(generator);

    auto const cuts = balanced_contiguous_cuts(weights, max_parts, max_items);

    ASSERT_EQ(cuts.size(), parts + 1);
    ASSERT_EQ(cuts.front(), 0u);
    ASSERT_EQ(cuts.back(), items);
    for (std::size_t i = 0; i + 1 < cuts.size(); ++i) {
      ASSERT_LT(cuts[i], cuts[i + 1]);
      ASSERT_LE(cuts[i + 1] - cuts[i], max_items);
    }
    auto const largest = std::ranges::max(part_weights(weights, cuts));
    ASSERT_EQ(largest, brute_force_bound(weights, 0, parts, max_items)) << "trial " << trial;
  }
}
