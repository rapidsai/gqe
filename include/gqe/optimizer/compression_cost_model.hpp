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

#pragma once

#include <gqe/optimizer/decode_throughput.hpp>
#include <gqe/types.hpp>

#include <nvcomp/shared_types.h>
#include <rmm/cuda_device.hpp>

#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

/**
 * @file
 * @brief Cost model of automatic compression format selection.
 *
 * A representation costs the time to copy its compressed bytes to the device plus the time to
 * decode them. The best SM-decoded format must be faster than the best DE-decoded one by the SM
 * advantage to displace it, and the winner is stored only if it is faster than copying the unit
 * uncompressed.
 */
namespace gqe::optimizer {

/// The engine-decoded formats automatic selection ranks against each other, in alphabetical order.
/// A tie in both time and ratio goes to the first.
inline constexpr std::array<gqe::compression_format, 2> automatic_de_formats{
  gqe::compression_format::lz4, gqe::compression_format::snappy};

/// The SM-decoded formats automatic selection ranks against each other, in alphabetical order. LZ4
/// and Snappy are on both sides, at the throughput of each backend.
inline constexpr std::array<gqe::compression_format, 6> automatic_sm_formats{
  gqe::compression_format::ans,
  gqe::compression_format::bitcomp,
  gqe::compression_format::bitpacking,
  gqe::compression_format::cascaded,
  gqe::compression_format::lz4,
  gqe::compression_format::snappy};

/// A subset of `automatic_de_formats`. Bit i selects `automatic_de_formats[i]`.
using de_format_set = std::bitset<automatic_de_formats.size()>;

/// A subset of `automatic_sm_formats`. Bit i selects `automatic_sm_formats[i]`.
using sm_format_set = std::bitset<automatic_sm_formats.size()>;

/// Validated inputs of the cost model. Build them with `make_cost_parameters`.
struct cost_parameters {
  calibration_profile const* profile;

  /// Host-to-device copy bandwidth in GiB/s.
  double memcpy_bw_gibps;

  /// Factor by which the SM representation's time must undercut the DE one to be stored.
  double sm_advantage;
};

/**
 * @brief The cost parameters of the profile named @p profile_name, with the bandwidth and the SM
 * advantage overridden where set.
 *
 * @throws std::invalid_argument if @p profile_name is empty or no profile has that name, if
 * @p memcpy_bw_gibps is not positive, or if @p sm_advantage is negative.
 */
[[nodiscard]] cost_parameters make_cost_parameters(std::string_view profile_name,
                                                   std::optional<double> memcpy_bw_gibps,
                                                   std::optional<double> sm_advantage);

/// Log a warning, once per process, if @p profile was not calibrated on @p device.
void warn_if_calibrated_on_another_gpu(calibration_profile const& profile,
                                       rmm::cuda_device_id device);

/// The DE formats the engine decodes, from @p engine_decodes, that @p profile has a curve for at
/// @p data_type.
[[nodiscard]] de_format_set de_candidates(calibration_profile const& profile,
                                          nvcompType_t data_type,
                                          de_format_set engine_decodes);

/**
 * @brief The DE candidates of a load with the decompression backend @p backend on @p device.
 *
 * @details None with the `sm` backend. Otherwise the DE formats the engine of @p device decodes
 * that @p profile has a curve for at @p data_type, none on a device without an engine.
 */
[[nodiscard]] de_format_set de_candidates(calibration_profile const& profile,
                                          nvcompType_t data_type,
                                          rmm::cuda_device_id device,
                                          gqe::decompression_backend backend);

/// The SM formats @p profile has a curve for at @p data_type.
[[nodiscard]] sm_format_set sm_candidates(calibration_profile const& profile,
                                          nvcompType_t data_type);

/**
 * @brief Estimated copy-plus-decode time in seconds of an SM-decoded representation.
 *
 * @return Infinity if the representation is not smaller than the uncompressed data.
 * @throws std::logic_error if the profile has no curve for (@p data_type, @p format).
 */
[[nodiscard]] double sm_time_s(cost_parameters const& cost,
                               nvcompType_t data_type,
                               gqe::compression_format format,
                               std::size_t compressed_bytes,
                               std::size_t uncompressed_bytes);

/**
 * @brief Estimated copy-plus-decode time in seconds of an engine-decoded representation.
 *
 * @return Infinity if the representation is not smaller than the uncompressed data.
 * @throws std::logic_error if the profile has no engine curve for (@p data_type, @p format).
 */
[[nodiscard]] double de_time_s(cost_parameters const& cost,
                               nvcompType_t data_type,
                               gqe::compression_format format,
                               std::size_t compressed_bytes,
                               std::size_t uncompressed_bytes);

/// Estimated time in seconds to copy @p uncompressed_bytes stored uncompressed.
[[nodiscard]] double uncompressed_time_s(cost_parameters const& cost,
                                         std::size_t uncompressed_bytes);

/// One side of the DE-versus-SM comparison of a compression unit.
struct compressed_representation {
  gqe::compression_format format;
  std::size_t uncompressed_bytes;
  std::size_t compressed_bytes;
};

/// What of a compression unit is stored.
enum class stored_representation : int8_t { uncompressed, de, sm };

/// The decision of one compression unit and the numbers behind it. A side that takes no part
/// keeps its fields at zero.
struct format_selection {
  double de_ratio{0.0};
  double sm_ratio{0.0};
  double de_throughput_gibps{0.0};
  double sm_throughput_gibps{0.0};
  double de_total_time_s{0.0};
  double sm_total_time_s{0.0};
  double uncompressed_time_s{0.0};
  stored_representation stored{stored_representation::uncompressed};
};

/**
 * @brief Choose between the best DE representation @p de, the best SM representation @p sm and
 * the unit uncompressed.
 *
 * @details A side whose format is `none` takes no part.
 *
 * @throws std::logic_error if the profile has no curve for a side that takes part.
 */
[[nodiscard]] format_selection select_format(cost_parameters const& cost,
                                             nvcompType_t data_type,
                                             compressed_representation de,
                                             compressed_representation sm);

}  // namespace gqe::optimizer
