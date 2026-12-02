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

#include <gqe/optimizer/compression_cost_model.hpp>

#include <gqe/device_properties.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

using gqe::compression_format;
using gqe::optimizer::compressed_representation;
using gqe::optimizer::make_cost_parameters;
using gqe::optimizer::profile_by_name;
using gqe::optimizer::select_format;
using gqe::optimizer::stored_representation;

namespace {

constexpr std::size_t uncompressed_bytes = std::size_t{1} << 20;
constexpr std::size_t compressed_bytes   = std::size_t{1} << 19;
constexpr double bytes_per_gib           = static_cast<double>(std::size_t{1} << 30);

constexpr compressed_representation lz4{
  compression_format::lz4, uncompressed_bytes, compressed_bytes};
constexpr compressed_representation ans{
  compression_format::ans, uncompressed_bytes, compressed_bytes};

}  // namespace

TEST(CompressionCostModelTest, CostParametersDefaultToTheProfile)
{
  for (auto const& profile : gqe::optimizer::calibration_profiles()) {
    SCOPED_TRACE(std::string{profile.name});
    auto const cost = make_cost_parameters(profile.name, std::nullopt, std::nullopt);
    EXPECT_EQ(cost.profile, &profile);
    EXPECT_DOUBLE_EQ(cost.memcpy_bw_gibps, profile.memcpy_bw_gibps);
    EXPECT_DOUBLE_EQ(cost.sm_advantage, profile.sm_advantage);
  }
  auto const overridden = make_cost_parameters("gb200", 10.0, 0.0);
  EXPECT_DOUBLE_EQ(overridden.memcpy_bw_gibps, 10.0);
  EXPECT_DOUBLE_EQ(overridden.sm_advantage, 0.0);
}

TEST(CompressionCostModelTest, InvalidCostParametersAreRejected)
{
  EXPECT_THROW(static_cast<void>(make_cost_parameters("", std::nullopt, std::nullopt)),
               std::invalid_argument);
  EXPECT_THROW(static_cast<void>(make_cost_parameters("h100", std::nullopt, std::nullopt)),
               std::invalid_argument);
  EXPECT_THROW(static_cast<void>(make_cost_parameters("gb200", 0.0, std::nullopt)),
               std::invalid_argument);
  EXPECT_THROW(static_cast<void>(make_cost_parameters("gb200", std::nullopt, -1.0)),
               std::invalid_argument);
}

TEST(CompressionCostModelTest, SmCandidatesAreTheFormatsWithACurve)
{
  EXPECT_TRUE(gqe::optimizer::sm_candidates(profile_by_name("rtx6000"), NVCOMP_TYPE_INT).all());

  // GB300 has SM curves for ans, bitpacking and cascaded only.
  gqe::optimizer::sm_format_set expected;
  for (compression_format const format :
       {compression_format::ans, compression_format::bitpacking, compression_format::cascaded}) {
    expected.set(std::ranges::find(gqe::optimizer::automatic_sm_formats, format) -
                 gqe::optimizer::automatic_sm_formats.begin());
  }
  EXPECT_EQ(gqe::optimizer::sm_candidates(profile_by_name("gb300"), NVCOMP_TYPE_INT), expected);
  gqe::optimizer::calibration_profile const empty{.name = "empty"};
  EXPECT_TRUE(gqe::optimizer::sm_candidates(empty, NVCOMP_TYPE_INT).none());
}

/// An SM representation that does not shrink the data cannot be ranked, and one without a curve
/// is an error.
TEST(CompressionCostModelTest, SmTime)
{
  auto const cost = make_cost_parameters("gb200", 100.0, 1.0);
  EXPECT_GT(gqe::optimizer::sm_time_s(
              cost, NVCOMP_TYPE_INT, compression_format::ans, compressed_bytes, uncompressed_bytes),
            0.0);
  EXPECT_EQ(
    gqe::optimizer::sm_time_s(
      cost, NVCOMP_TYPE_INT, compression_format::ans, uncompressed_bytes, uncompressed_bytes),
    std::numeric_limits<double>::infinity());
  EXPECT_THROW(
    static_cast<void>(gqe::optimizer::sm_time_s(
      cost, NVCOMP_TYPE_SHORT, compression_format::ans, compressed_bytes, uncompressed_bytes)),
    std::logic_error);
}

/// The SM side displaces the DE side only when its time undercuts the DE side's by more than the
/// SM advantage. A slow copy makes both faster than storing the unit uncompressed.
TEST(CompressionCostModelTest, SmDisplacesDeOnlyPastTheAdvantage)
{
  auto const any_advantage =
    select_format(make_cost_parameters("gb200", 1.0, 0.0), NVCOMP_TYPE_INT, lz4, ans);
  EXPECT_DOUBLE_EQ(any_advantage.de_ratio, 2.0);
  EXPECT_EQ(any_advantage.stored, stored_representation::sm);

  auto const no_advantage =
    select_format(make_cost_parameters("gb200", 1.0, 1e9), NVCOMP_TYPE_INT, lz4, ans);
  EXPECT_EQ(no_advantage.stored, stored_representation::de);
  EXPECT_LT(no_advantage.de_total_time_s, no_advantage.uncompressed_time_s);
}

/// The winner of the two sides is stored only if it beats the uncompressed copy, which the
/// advantage does not apply to.
TEST(CompressionCostModelTest, TheWinnerMustBeatTheUncompressedCopy)
{
  auto const fast_copy =
    select_format(make_cost_parameters("gb200", 1e9, 1.0), NVCOMP_TYPE_INT, lz4, ans);
  EXPECT_EQ(fast_copy.stored, stored_representation::uncompressed);
  EXPECT_GT(fast_copy.de_total_time_s, fast_copy.uncompressed_time_s);
  EXPECT_GT(fast_copy.sm_total_time_s, fast_copy.uncompressed_time_s);
}

/// A side without a format takes no part, so the other one is compared with the copy alone.
TEST(CompressionCostModelTest, ALoneSideIsComparedWithTheCopy)
{
  constexpr compressed_representation no_de{
    compression_format::none, uncompressed_bytes, uncompressed_bytes};
  auto const selection =
    select_format(make_cost_parameters("gb200", 1.0, 1e9), NVCOMP_TYPE_INT, no_de, ans);
  EXPECT_EQ(selection.stored, stored_representation::sm);
  EXPECT_DOUBLE_EQ(selection.de_total_time_s, 0.0);
  EXPECT_DOUBLE_EQ(selection.uncompressed_time_s,
                   static_cast<double>(uncompressed_bytes) / bytes_per_gib / 1.0);
}

TEST(CompressionCostModelTest, NothingToCompareStoresTheUnitUncompressed)
{
  constexpr compressed_representation no_side{compression_format::none, 0, 0};
  auto const selection =
    select_format(make_cost_parameters("gb200", 100.0, 1.0), NVCOMP_TYPE_INT, no_side, no_side);
  EXPECT_EQ(selection.stored, stored_representation::uncompressed);
  EXPECT_DOUBLE_EQ(selection.uncompressed_time_s, 0.0);
}

TEST(CompressionCostModelTest, UncalibratedSideIsAnError)
{
  constexpr compressed_representation snappy{
    compression_format::snappy, uncompressed_bytes, compressed_bytes};
  EXPECT_THROW(static_cast<void>(select_format(
                 make_cost_parameters("gb300", 100.0, 1.0), NVCOMP_TYPE_INT, lz4, snappy)),
               std::logic_error);
}

/// The DE candidates are the formats the engine decodes that the profile has an engine curve for.
TEST(CompressionCostModelTest, DeCandidatesAreTheDecodableFormatsWithACurve)
{
  gqe::optimizer::de_format_set const both{0b11};
  EXPECT_EQ(gqe::optimizer::de_candidates(profile_by_name("gb200"), NVCOMP_TYPE_INT, both), both);
  EXPECT_EQ(gqe::optimizer::de_candidates(profile_by_name("gb300"), NVCOMP_TYPE_INT, both),
            gqe::optimizer::de_format_set{0b01});
  EXPECT_TRUE(gqe::optimizer::de_candidates(
                profile_by_name("gb200"), NVCOMP_TYPE_INT, gqe::optimizer::de_format_set{})
                .none());
  EXPECT_TRUE(
    gqe::optimizer::de_candidates(profile_by_name("rtx6000"), NVCOMP_TYPE_INT, both).none());
}

/// The SM backend leaves no DE candidate, and a device whose engine decodes no format neither.
TEST(CompressionCostModelTest, NoDeCandidateWithTheSmBackendOrWithoutAnEngine)
{
  using gqe::decompression_backend;
  auto const& gb200 = profile_by_name("gb200");
  rmm::cuda_device_id const device{0};
  EXPECT_TRUE(
    gqe::optimizer::de_candidates(gb200, NVCOMP_TYPE_INT, device, decompression_backend::sm)
      .none());
  gqe::optimizer::de_format_set engine_decodes;
  for (std::size_t format_idx = 0; format_idx < gqe::optimizer::automatic_de_formats.size();
       ++format_idx) {
    engine_decodes[format_idx] =
      gqe::decompression_engine_decodes(device, gqe::optimizer::automatic_de_formats[format_idx]);
  }
  EXPECT_EQ(
    gqe::optimizer::de_candidates(gb200, NVCOMP_TYPE_INT, device, decompression_backend::auto_),
    gqe::optimizer::de_candidates(gb200, NVCOMP_TYPE_INT, engine_decodes));
}

/// A better ratio is cheaper because the copy shrinks, a representation that does not shrink the
/// data cannot be ranked, and the uncompressed unit costs its copy alone.
TEST(CompressionCostModelTest, DeTimeAndUncompressedTime)
{
  constexpr std::size_t gib = std::size_t{1} << 30;
  auto const de_time        = [&](char const* profile, compression_format format, double ratio) {
    return gqe::optimizer::de_time_s(make_cost_parameters(profile, 100.0, std::nullopt),
                                     NVCOMP_TYPE_INT,
                                     format,
                                     static_cast<std::size_t>(static_cast<double>(gib) / ratio),
                                     gib);
  };
  EXPECT_LT(de_time("gb200", compression_format::lz4, 4.0),
            de_time("gb200", compression_format::lz4, 2.0));
  EXPECT_LT(de_time("gb200", compression_format::snappy, 4.0),
            de_time("gb200", compression_format::snappy, 2.0));
  EXPECT_TRUE(std::isinf(de_time("gb200", compression_format::lz4, 1.0)));
  EXPECT_THROW(static_cast<void>(de_time("gb300", compression_format::snappy, 2.0)),
               std::logic_error);
  EXPECT_DOUBLE_EQ(
    gqe::optimizer::uncompressed_time_s(make_cost_parameters("gb200", 100.0, std::nullopt), gib),
    1.0 / 100.0);
}
