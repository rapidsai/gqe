/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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

#include <gqe/optimizer/compression_candidates.hpp>

#include <gqe/device_properties.hpp>

#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>

using gqe::compression_format;
using gqe::optimizer::compressed_representation;
using gqe::optimizer::select_format;
using gqe::optimizer::stored_representation;

namespace {

constexpr std::size_t uncompressed_bytes = std::size_t{1} << 20;

constexpr compressed_representation lz4_half{
  compression_format::lz4, uncompressed_bytes, uncompressed_bytes / 2};
constexpr compressed_representation ans_quarter{
  compression_format::ans, uncompressed_bytes, uncompressed_bytes / 4};
constexpr compressed_representation ans_half{
  compression_format::ans, uncompressed_bytes, uncompressed_bytes / 2};
constexpr compressed_representation no_side{compression_format::none, uncompressed_bytes, 0};

}  // namespace

/**
 * @brief The smaller of the two sides is stored, whichever backend it is for.
 */
TEST(CompressionCandidatesTest, TheSmallerSideIsStored)
{
  EXPECT_EQ(select_format(lz4_half, ans_quarter), stored_representation::sm);

  constexpr compressed_representation lz4_quarter{
    compression_format::lz4, uncompressed_bytes, uncompressed_bytes / 4};
  EXPECT_EQ(select_format(lz4_quarter, ans_half), stored_representation::de);
}

/**
 * @brief A tie in size goes to the DE, which leaves the SMs to the query kernels.
 */
TEST(CompressionCandidatesTest, ATieGoesToTheDe)
{
  EXPECT_EQ(select_format(lz4_half, ans_half), stored_representation::de);
}

/**
 * @brief The smaller side is stored only if it is smaller than the unit uncompressed.
 */
TEST(CompressionCandidatesTest, TheWinnerMustShrinkTheUnit)
{
  constexpr compressed_representation lz4_same{
    compression_format::lz4, uncompressed_bytes, uncompressed_bytes};
  constexpr compressed_representation ans_larger{
    compression_format::ans, uncompressed_bytes, uncompressed_bytes + 1};
  EXPECT_EQ(select_format(lz4_same, ans_larger), stored_representation::uncompressed);
}

/**
 * @brief A side without a format or bytes takes no part, so the other one is compared with the
 * unit alone, and without either the unit is stored uncompressed.
 */
TEST(CompressionCandidatesTest, ASideWithoutFormatTakesNoPart)
{
  EXPECT_EQ(select_format(no_side, ans_half), stored_representation::sm);
  EXPECT_EQ(select_format(lz4_half, no_side), stored_representation::de);
  EXPECT_EQ(select_format(no_side, no_side), stored_representation::uncompressed);
}

/**
 * @brief Two sides that describe units of different sizes are an error.
 */
TEST(CompressionCandidatesTest, SidesOfDifferentUnitsAreAnError)
{
  constexpr compressed_representation other_unit{
    compression_format::ans, uncompressed_bytes * 2, uncompressed_bytes / 2};
  EXPECT_THROW(static_cast<void>(select_format(lz4_half, other_unit)), std::invalid_argument);
}

/** @brief Every format of `sm_candidate_formats` is an SM candidate. */
TEST(CompressionCandidatesTest, EverySmFormatIsACandidate)
{
  EXPECT_TRUE(gqe::optimizer::sm_candidates().all());
}

/**
 * @brief The DE candidates are exactly the formats the DE of the device decompresses, so a device
 * without a DE has none.
 */
TEST(CompressionCandidatesTest, DeCandidatesFollowTheDevice)
{
  rmm::cuda_device_id const device{0};
  gqe::optimizer::de_format_set const candidates = gqe::optimizer::de_candidates(device);
  for (std::size_t format_idx = 0; format_idx < gqe::optimizer::de_candidate_formats.size();
       ++format_idx) {
    compression_format const format = gqe::optimizer::de_candidate_formats[format_idx];
    SCOPED_TRACE(gqe::to_string(format));
    EXPECT_EQ(candidates.test(format_idx), gqe::decompression_engine_decodes(device, format));
  }
}
