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

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace gqe::utility {

/**
 * @brief Cut a sequence of weighted items into contiguous parts whose largest weight is minimal.
 *
 * A part is a nonempty run of consecutive items, and its weight is the sum of its item weights.
 * The function cuts the `n` items into exactly `k = min(max_parts, n)` parts of at most
 * `max_items_per_part` items each. Among all such cuts, the largest part weight is minimal.
 *
 * # Use Case Examples
 *
 * - The bounded hash aggregate scan cuts the occupancy histogram of its map into slices with
 *   about the same number of groups.
 * - The in-memory readable view cuts the row groups of a table into read tasks with about the
 *   same number of rows. Contiguous runs keep neighboring row groups, which share group keys on
 *   clustered tables, in one task.
 *
 * # Algorithm
 *
 * `prefix[i]` is the total weight of the first `i` items, `W` is the total weight, and a cut `i`
 * places a part boundary before item `i`.
 *
 *  1. Binary-search the smallest bound `B` such that greedily packing items into parts of at most
 *     `B` weight and `max_items_per_part` items needs at most `k` parts. No cut into `k` parts
 *     has a smaller largest weight.
 *  2. For each `r`, find `earliest[r]`, the earliest cut whose suffix fits into `r` parts under
 *     both limits. Greedy packing backward from the end finds it.
 *  3. Place cut `m` nearest to the even share `m * W / k`. Clamp it so that the part before it
 *     is nonempty and fits both limits, the suffix fits into the remaining parts, and each
 *     remaining part keeps at least one item.
 *
 * Step 3 spreads the slack below `B` across the parts. Greedy packing alone would leave all of
 * it in the last part, which can then hold much less than the others.
 *
 * The clamp range in step 3 is never empty. The previous cut lies at or after `earliest` for the
 * parts left before it, so the next part can reach `earliest` for the parts left after it. Every
 * item weighs at most `B`, so a part of one item always fits.
 *
 * # Complexity
 *
 * The time is O(n + k log n log W), where `n` is the item count, `k` is the part count, and `W`
 * is the total weight. The memory is O(n + k).
 *
 * @param[in] weights Non-negative weight of each item.
 * @param[in] max_parts Number of parts to aim for. The result has `min(max_parts, n)` parts.
 * @param[in] max_items_per_part Most items a part may hold.
 *
 * @pre `weights` is not empty. Enforced with `GQE_EXPECTS`.
 * @pre Every weight is non-negative. Enforced with `GQE_EXPECTS`.
 * @pre `max_parts` and `max_items_per_part` are positive. Enforced with `GQE_EXPECTS`.
 * @pre `min(max_parts, n) * max_items_per_part >= n`, so that some cut fits. Enforced with
 *      `GQE_EXPECTS`.
 *
 * @return `k + 1` strictly ascending item indices, starting at 0 and ending at `n`.
 */
[[nodiscard]] std::vector<std::size_t> balanced_contiguous_cuts(
  std::span<int64_t const> weights,
  std::size_t max_parts,
  std::size_t max_items_per_part = std::numeric_limits<std::size_t>::max());

}  // namespace gqe::utility
