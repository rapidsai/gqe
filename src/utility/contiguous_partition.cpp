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

#include <gqe/utility/error.hpp>
#include <gqe/utility/helpers.hpp>

#include <algorithm>
#include <functional>
#include <numeric>

namespace gqe::utility {

std::vector<std::size_t> balanced_contiguous_cuts(std::span<int64_t const> weights,
                                                  std::size_t max_parts,
                                                  std::size_t max_items_per_part)
{
  auto const items = weights.size();
  GQE_EXPECTS(items > 0, "Must have at least one item");
  GQE_EXPECTS(max_parts > 0, "Must allow at least one part");
  GQE_EXPECTS(max_items_per_part > 0, "Must allow at least one item per part");
  GQE_EXPECTS(std::all_of(weights.begin(), weights.end(), [](int64_t w) { return w >= 0; }),
              "Weights must be non-negative");

  auto const parts = std::min(max_parts, items);
  GQE_EXPECTS(max_items_per_part >= divide_round_up(items, parts),
              "The parts must be able to hold all items");

  std::vector<int64_t> prefix(items + 1, 0);
  std::inclusive_scan(
    weights.begin(), weights.end(), prefix.begin() + 1, std::plus<>{}, int64_t{0});
  auto const total = prefix.back();

  // The latest cut that ends a part of at most `bound` weight starting at `cut`.
  auto const pack_forward = [&](std::size_t cut, int64_t bound) {
    auto const by_weight = static_cast<std::size_t>(
      std::upper_bound(prefix.begin() + cut, prefix.end(), prefix[cut] + bound) - prefix.begin() -
      1);
    return std::min(by_weight, cut + std::min(max_items_per_part, items - cut));
  };
  auto const fits = [&](int64_t bound) {
    std::size_t cut = 0;
    for (std::size_t used = 0; used < parts && cut < items; ++used) {
      cut = pack_forward(cut, bound);
    }
    return cut == items;
  };

  // Step 1. The heaviest item is a lower bound, and the total weight always fits because the
  // precondition guarantees that the item limit alone needs at most `parts` parts.
  int64_t bound = *std::max_element(weights.begin(), weights.end());
  for (int64_t upper = total; bound < upper;) {
    auto const middle = bound + (upper - bound) / 2;
    if (fits(middle)) {
      upper = middle;
    } else {
      bound = middle + 1;
    }
  }

  // Step 2.
  std::vector<std::size_t> earliest(parts, items);
  for (std::size_t r = 1; r < parts; ++r) {
    auto const end       = earliest[r - 1];
    auto const by_weight = static_cast<std::size_t>(
      std::lower_bound(prefix.begin(), prefix.begin() + end + 1, prefix[end] - bound) -
      prefix.begin());
    earliest[r] = std::max(by_weight, end - std::min(max_items_per_part, end));
  }

  // Step 3.
  std::vector<std::size_t> cuts{0};
  cuts.reserve(parts + 1);
  std::size_t cut = 0;
  for (std::size_t m = 1; m < parts; ++m) {
    auto const even = static_cast<int64_t>(m) * total / static_cast<int64_t>(parts);
    auto nearest = static_cast<std::size_t>(std::lower_bound(prefix.begin(), prefix.end(), even) -
                                            prefix.begin());
    if (nearest > 0 && even - prefix[nearest - 1] <= prefix[nearest] - even) { --nearest; }

    auto const remaining = parts - m;
    auto const lowest    = std::max(cut + 1, earliest[remaining]);
    auto const highest   = std::min(pack_forward(cut, bound), items - remaining);
    GQE_EXPECTS(lowest <= highest, "The clamp range of a cut must not be empty");

    cut = std::clamp(nearest, lowest, highest);
    cuts.push_back(cut);
  }
  cuts.push_back(items);
  return cuts;
}

}  // namespace gqe::utility
