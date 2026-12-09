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

#include <rmm/cuda_device.hpp>

#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>

/**
 * @file
 * @brief Candidate formats of a compression unit and the choice between them.
 *
 * A compression unit is the batch of buffers that one `compress_batch` call compresses. Trying
 * every format compresses a unit with every candidate format, on the decompression engine (DE) and
 * on the SMs, and records the size of each. An offline planner chooses the formats of a load from
 * these sizes. The load that records them stores the smallest representation, so that it takes as
 * little memory as it can.
 *
 * `sm_candidates` and `de_candidates` give the formats a device can decompress on each backend:
 * every format of `sm_candidate_formats`, and the formats of `de_candidate_formats` that the DE of
 * the device decompresses. The planner prices a candidate with the curves of a calibration profile
 * and leaves out a format that has no curve for the unit's nvCOMP type.
 */
namespace gqe::optimizer {

/**
 * @brief Every DE candidate format, the formats that the DE decompresses, in
 * alphabetical order.
 *
 * Of two candidates of the same size, the first is kept.
 */
inline constexpr std::array<gqe::compression_format, 2> de_candidate_formats{
  gqe::compression_format::lz4, gqe::compression_format::snappy};

/**
 * @brief Every SM candidate format, the formats that the SMs decompress, in
 * alphabetical order.
 *
 * LZ4 and Snappy are also in `de_candidate_formats`. Each pass compresses them for its own
 * decompressor, so their sizes are recorded once for each backend.
 */
inline constexpr std::array<gqe::compression_format, 6> sm_candidate_formats{
  gqe::compression_format::ans,
  gqe::compression_format::bitcomp,
  gqe::compression_format::bitpacking,
  gqe::compression_format::cascaded,
  gqe::compression_format::lz4,
  gqe::compression_format::snappy};

/** @brief A subset of `de_candidate_formats`. Bit i selects `de_candidate_formats[i]`. */
using de_format_set = std::bitset<de_candidate_formats.size()>;

/** @brief A subset of `sm_candidate_formats`. Bit i selects `sm_candidate_formats[i]`. */
using sm_format_set = std::bitset<sm_candidate_formats.size()>;

/**
 * @brief The SM candidates: every format of `sm_candidate_formats`, which the SMs of every device
 * decompress.
 */
[[nodiscard]] sm_format_set sm_candidates();

/**
 * @brief The DE candidates on @p device: the formats of `de_candidate_formats` that its DE
 * decompresses.
 *
 * @details Empty on a device without a DE.
 */
[[nodiscard]] de_format_set de_candidates(rmm::cuda_device_id device);

/**
 * @brief One side of the DE-versus-SM comparison of a compression unit.
 */
struct compressed_representation {
  /** @brief Format of the representation, or `none` if the side takes no part. */
  gqe::compression_format format;

  /** @brief Size of the unit in bytes before compression. */
  std::size_t uncompressed_bytes;

  /** @brief Size of the representation in bytes. */
  std::size_t compressed_bytes;
};

/**
 * @brief The compression format of a buffer, abstracted to the decompression backend that
 * decompresses it.
 *
 * The enumerators do not name an nvCOMP format. They only say whether the buffer is compressed and,
 * if so, whether the DE or the SMs decompress it. `select_format` returns one of them.
 */
enum class stored_representation : int8_t {
  uncompressed, /**< The unit is stored uncompressed. */
  de,           /**< The representation of the DE side is stored. */
  sm            /**< The representation of the SM side is stored. */
};

/**
 * @brief Choose between the smallest DE representation @p de, the smallest SM representation
 * @p sm and the unit uncompressed.
 *
 * @details A side takes no part when its format is `none` or its `compressed_bytes` is zero. The
 * smaller side is stored if it is smaller than the unit uncompressed; a tie goes to the DE, which
 * leaves the SMs to the query kernels.
 *
 * @throws std::invalid_argument if both sides take part with different `uncompressed_bytes`.
 */
[[nodiscard]] stored_representation select_format(compressed_representation de,
                                                  compressed_representation sm);

}  // namespace gqe::optimizer
