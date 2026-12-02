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

#include <gqe/types.hpp>

#include <nvcomp/shared_types.h>

#include <span>
#include <string_view>

/**
 * @file
 * @brief Per-GPU decode-throughput calibration for automatic compression format selection.
 *
 * A profile holds the measurements of one GPU in one system, since the host-to-device bandwidth
 * depends on how the GPU is connected. A session selects a profile by name, never by device name.
 * See `docs/tuning/automatic-compression-calibration.md` for how to measure and add a profile.
 */
namespace gqe::optimizer {

/// Decode throughput of one (physical type, format) curve at one measured compression ratio.
struct throughput_point {
  nvcompType_t physical_type;
  gqe::compression_format format;
  double compression_ratio;
  double throughput_gibps_p50;
};

/// The decode-throughput tables and cost-model constants of one GPU.
struct calibration_profile {
  /// Name a session selects the profile by, for example "gb300".
  std::string_view name;

  /// Device-name prefix of the calibrated GPU, to tell whether a profile fits the GPU in use.
  std::string_view calibrated_on;

  /// Hardware decompression engine table. Empty on a GPU without the engine.
  std::span<throughput_point const> de_points;

  /// SM decode table.
  std::span<throughput_point const> sm_points;

  /// Host-to-device copy bandwidth in GiB/s.
  double memcpy_bw_gibps;

  /// Factor by which an SM representation's estimated time must undercut the DE one to replace it.
  double sm_advantage;
};

/// Every calibrated profile.
[[nodiscard]] std::span<calibration_profile const> calibration_profiles();

/**
 * @brief The profile of @p profiles named @p name.
 *
 * @throws std::invalid_argument if no profile has that name. The message lists the known names.
 */
[[nodiscard]] calibration_profile const& profile_by_name(
  std::span<calibration_profile const> profiles, std::string_view name);

/// The profile of `calibration_profiles()` named @p name. Throws like the overload above.
[[nodiscard]] calibration_profile const& profile_by_name(std::string_view name);

/// Whether @p gpu_name, as reported by `cudaDeviceProp::name`, starts with `calibrated_on`.
[[nodiscard]] bool is_calibrated_on(calibration_profile const& profile, std::string_view gpu_name);

/**
 * @brief Hardware decompression engine throughput in GiB/s at the calibrated ratio nearest to
 * @p compression_ratio, or 0 if the (type, format) curve was not calibrated.
 */
[[nodiscard]] double de_throughput_gibps(calibration_profile const& profile,
                                         nvcompType_t data_type,
                                         gqe::compression_format format,
                                         double compression_ratio);

/**
 * @brief SM decode throughput in GiB/s at the calibrated ratio nearest to @p compression_ratio, or
 * 0 if the (type, format) curve was not calibrated.
 */
[[nodiscard]] double sm_throughput_gibps(calibration_profile const& profile,
                                         nvcompType_t data_type,
                                         gqe::compression_format format,
                                         double compression_ratio);

}  // namespace gqe::optimizer
