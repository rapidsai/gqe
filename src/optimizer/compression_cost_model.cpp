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

#include <gqe/optimizer/compression_cost_model.hpp>

#include <gqe/device_properties.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/logger.hpp>

#include <algorithm>
#include <limits>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>

namespace gqe::optimizer {

namespace {

constexpr double bytes_per_gib = static_cast<double>(std::size_t{1} << 30);

/// Copy time plus decode time in seconds. An infinite throughput costs the copy alone.
double copy_plus_decode_time_s(double memcpy_bw_gibps,
                               double throughput_gibps,
                               std::size_t compressed_bytes,
                               std::size_t uncompressed_bytes)
{
  return static_cast<double>(compressed_bytes) / bytes_per_gib / memcpy_bw_gibps +
         static_cast<double>(uncompressed_bytes) / bytes_per_gib / throughput_gibps;
}

double compression_ratio(compressed_representation const& representation)
{
  return static_cast<double>(representation.uncompressed_bytes) /
         static_cast<double>(representation.compressed_bytes);
}

void expect_calibrated(double throughput_gibps,
                       nvcompType_t data_type,
                       gqe::compression_format format)
{
  if (throughput_gibps > 0.0) { return; }
  throw std::logic_error("The calibration profile has no decode throughput for format '" +
                         gqe::to_string(format) + "' at nvCOMP type " +
                         std::to_string(static_cast<int>(data_type)));
}

/// The formats of @p formats that have a curve in @p points at @p data_type.
template <std::size_t N>
std::bitset<N> formats_with_curve(std::span<throughput_point const> points,
                                  std::array<gqe::compression_format, N> const& formats,
                                  nvcompType_t data_type)
{
  std::bitset<N> with_curve;
  for (std::size_t format_idx = 0; format_idx < formats.size(); ++format_idx) {
    with_curve[format_idx] = std::ranges::any_of(points, [&](throughput_point const& point) {
      return point.physical_type == data_type && point.format == formats[format_idx];
    });
  }
  return with_curve;
}

/// The compression ratio, decode throughput and copy-plus-decode time of a representation.
struct copy_and_decode_estimate {
  double ratio;
  double throughput_gibps;
  double time_s;
};

/**
 * @brief Estimate copying @p representation to the device and decoding it at the throughput
 * @p throughput_of gives.
 *
 * @param throughput_of `double(calibration_profile const&, nvcompType_t, compression_format,
 * double compression_ratio)`, such as `sm_throughput_gibps`.
 * @throws std::logic_error if the profile has no curve for the representation.
 */
copy_and_decode_estimate estimate_copy_and_decode(cost_parameters const& cost,
                                                  nvcompType_t data_type,
                                                  compressed_representation const& representation,
                                                  auto&& throughput_of)
{
  double const ratio      = compression_ratio(representation);
  double const throughput = throughput_of(*cost.profile, data_type, representation.format, ratio);
  expect_calibrated(throughput, data_type, representation.format);
  return {.ratio            = ratio,
          .throughput_gibps = throughput,
          .time_s           = copy_plus_decode_time_s(cost.memcpy_bw_gibps,
                                            throughput,
                                            representation.compressed_bytes,
                                            representation.uncompressed_bytes)};
}

/// Copy-plus-decode time of a representation with the decode throughput of @p throughput_of, or
/// infinity if it is not smaller than the uncompressed data.
double representation_time_s(cost_parameters const& cost,
                             nvcompType_t data_type,
                             gqe::compression_format format,
                             std::size_t compressed_bytes,
                             std::size_t uncompressed_bytes,
                             auto&& throughput_of)
{
  if (compressed_bytes >= uncompressed_bytes) { return std::numeric_limits<double>::infinity(); }
  return estimate_copy_and_decode(
           cost, data_type, {format, uncompressed_bytes, compressed_bytes}, throughput_of)
    .time_s;
}

}  // namespace

cost_parameters make_cost_parameters(std::string_view profile_name,
                                     std::optional<double> memcpy_bw_gibps,
                                     std::optional<double> sm_advantage)
{
  GQE_EXPECTS(!profile_name.empty(),
              "auto_compression_selection needs auto_compression_profile",
              std::invalid_argument);
  GQE_EXPECTS(!memcpy_bw_gibps || *memcpy_bw_gibps > 0.0,
              "The host-to-device copy bandwidth of automatic compression selection must be "
              "positive",
              std::invalid_argument);
  GQE_EXPECTS(!sm_advantage || *sm_advantage >= 0.0,
              "The SM advantage of automatic compression selection must not be negative",
              std::invalid_argument);
  calibration_profile const& profile = profile_by_name(profile_name);
  return cost_parameters{.profile         = &profile,
                         .memcpy_bw_gibps = memcpy_bw_gibps.value_or(profile.memcpy_bw_gibps),
                         .sm_advantage    = sm_advantage.value_or(profile.sm_advantage)};
}

void warn_if_calibrated_on_another_gpu(calibration_profile const& profile,
                                       rmm::cuda_device_id device)
{
  auto const device_name =
    gqe::device_properties::instance().get<gqe::device_properties::property::name>(device);
  if (is_calibrated_on(profile, device_name)) { return; }
  static std::once_flag warned;
  std::call_once(warned, [&] {
    GQE_LOG_WARN(
      "Automatic compression selection uses the calibration profile '{}' on '{}', which is not the "
      "GPU it was calibrated on.",
      profile.name,
      device_name);
  });
}

de_format_set de_candidates(calibration_profile const& profile,
                            nvcompType_t data_type,
                            de_format_set engine_decodes)
{
  return engine_decodes & formats_with_curve(profile.de_points, automatic_de_formats, data_type);
}

de_format_set de_candidates(calibration_profile const& profile,
                            nvcompType_t data_type,
                            rmm::cuda_device_id device,
                            gqe::decompression_backend backend)
{
  if (backend == gqe::decompression_backend::sm) { return {}; }
  de_format_set engine_decodes;
  for (std::size_t format_idx = 0; format_idx < automatic_de_formats.size(); ++format_idx) {
    engine_decodes[format_idx] =
      gqe::decompression_engine_decodes(device, automatic_de_formats[format_idx]);
  }
  return de_candidates(profile, data_type, engine_decodes);
}

sm_format_set sm_candidates(calibration_profile const& profile, nvcompType_t data_type)
{
  return formats_with_curve(profile.sm_points, automatic_sm_formats, data_type);
}

double sm_time_s(cost_parameters const& cost,
                 nvcompType_t data_type,
                 gqe::compression_format format,
                 std::size_t compressed_bytes,
                 std::size_t uncompressed_bytes)
{
  return representation_time_s(
    cost, data_type, format, compressed_bytes, uncompressed_bytes, sm_throughput_gibps);
}

double de_time_s(cost_parameters const& cost,
                 nvcompType_t data_type,
                 gqe::compression_format format,
                 std::size_t compressed_bytes,
                 std::size_t uncompressed_bytes)
{
  return representation_time_s(
    cost, data_type, format, compressed_bytes, uncompressed_bytes, de_throughput_gibps);
}

double uncompressed_time_s(cost_parameters const& cost, std::size_t uncompressed_bytes)
{
  return copy_plus_decode_time_s(cost.memcpy_bw_gibps,
                                 std::numeric_limits<double>::infinity(),
                                 uncompressed_bytes,
                                 uncompressed_bytes);
}

format_selection select_format(cost_parameters const& cost,
                               nvcompType_t data_type,
                               compressed_representation de,
                               compressed_representation sm)
{
  format_selection selection;
  auto const takes_part = [](compressed_representation const& side) {
    return side.format != gqe::compression_format::none && side.compressed_bytes > 0;
  };
  bool const has_de = takes_part(de);
  bool const has_sm = takes_part(sm);
  if (!has_de && !has_sm) { return selection; }

  if (has_de) {
    auto const [ratio, throughput, time_s] =
      estimate_copy_and_decode(cost, data_type, de, de_throughput_gibps);
    selection.de_ratio            = ratio;
    selection.de_throughput_gibps = throughput;
    selection.de_total_time_s     = time_s;
  }
  if (has_sm) {
    auto const [ratio, throughput, time_s] =
      estimate_copy_and_decode(cost, data_type, sm, sm_throughput_gibps);
    selection.sm_ratio            = ratio;
    selection.sm_throughput_gibps = throughput;
    selection.sm_total_time_s     = time_s;
  }

  selection.uncompressed_time_s =
    uncompressed_time_s(cost, has_sm ? sm.uncompressed_bytes : de.uncompressed_bytes);
  bool const sm_beats_de =
    has_sm &&
    (!has_de || selection.de_total_time_s / selection.sm_total_time_s > cost.sm_advantage);
  double const winner_time_s = sm_beats_de ? selection.sm_total_time_s : selection.de_total_time_s;
  if (winner_time_s < selection.uncompressed_time_s) {
    selection.stored = sm_beats_de ? stored_representation::sm : stored_representation::de;
  }
  return selection;
}

}  // namespace gqe::optimizer
