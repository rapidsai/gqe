/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights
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

#include <gqe/optimizer/compression_cost_model.hpp>
#include <gqe/optimizer/compression_plan.hpp>
#include <gqe/types.hpp>

#include <cuda/stream>
#include <cudf/types.hpp>
#include <nvcomp/shared_types.h>
#include <rmm/device_buffer.hpp>

#include <array>
#include <optional>
#include <vector>

namespace gqe {
namespace compression {

/**
 * @brief Configuration used by compression functions.
 */
struct configuration {
  gqe::compression_format primary_compression_format;
  gqe::compression_format secondary_compression_format;
  int compression_chunk_size;
  double compression_ratio_threshold;
  double secondary_compression_ratio_threshold;
  double secondary_compression_multiplier_threshold;
  bool use_cpu_compression;
  int compression_level;
  gqe::decompression_backend decompress_backend{gqe::decompression_backend::auto_};

  /// Cost-model inputs of automatic selection, which is on exactly when this is set.
  std::optional<optimizer::cost_parameters> auto_selection{};

  /// Formats of the SM pass of automatic selection. When any is set, `compress_batch` keeps the
  /// one with the lowest estimated time and ignores the primary and secondary formats.
  optimizer::sm_format_set sm_candidates{};

  /// Formats of the DE pass of automatic selection, used like `sm_candidates`.
  optimizer::de_format_set de_candidates{};
};

/**
 * @brief The plan and the candidates of the compression units of one column of one row group.
 *
 * @details Compression asks `plan` for the format of every part it compresses and records in
 * `candidates` the formats it compressed each part with.
 */
struct column_units {
  /// The plan of the table, or null when automatic selection chooses.
  optimizer::table_compression_plan const* plan = nullptr;
  size_t column_position = 0;  ///< Position of the column among the written columns.
  size_t row_group       = 0;  ///< Position of the row group among those of the write.

  /// The candidates of each part, indexed by `column_part`.
  std::array<std::vector<compression_candidate_statistics>, num_column_parts> candidates;
};

/**
 * @brief The backend a stored buffer decodes on.
 *
 * @details A device whose engine cannot decode the format decodes on the SMs. Otherwise a buffer
 * decodes on the backend automatic selection chose its format for, and a buffer without one on the
 * configured backend.
 *
 * @param decompression_backend The backend recorded with the buffer, `auto_` when none was.
 * @param engine_decodes_format Whether this device's decompression engine decodes the format.
 */
[[nodiscard]] constexpr gqe::decompression_backend select_decompression_backend(
  configuration const& config,
  gqe::decompression_backend decompression_backend,
  bool engine_decodes_format)
{
  if (!engine_decodes_format) { return gqe::decompression_backend::sm; }
  if (decompression_backend != gqe::decompression_backend::auto_) { return decompression_backend; }
  return config.decompress_backend;
}

/// The backend a stored buffer of @p format with the recorded @p decompression_backend decodes on,
/// on the current device. See `select_decompression_backend`.
[[nodiscard]] gqe::decompression_backend effective_decompression_backend(
  configuration const& config,
  gqe::decompression_backend decompression_backend,
  gqe::compression_format format);

/**
 * @brief Function to perform decompression of a batch of compressed buffers
 *
 * @param[in] config Compression configuration
 * @param[in] data_type nvCOMP data type of the column being decompressed
 * @param[in] device_decompressed_base_ptr Base decompression output buffer
 * @param[in] device_compressed Array of pointers to compressed buffers
 * @param[in] host_compressed A copy of device_compressed available to host
 * @param[in] batch_count the number of compressed batches to decompress
 * @param[in] compression_format The compression format used for the compressed buffers.
 * @param[in] decompression_backend The backend recorded with the buffers, `auto_` when none was.
 * @param[in] stream Stream to use for decompression
 * @param[in] mr Memory resource to use for decompression
 *
 * This function synchronizes @p stream before returning because nvCOMP may access request-local
 * decompression metadata until the asynchronous decompression completes.
 */
void decompress_batch(configuration const& config,
                      nvcompType_t data_type,
                      uint8_t* const device_decompressed_base_ptr,
                      const uint8_t* const* device_compressed,
                      const uint8_t* const* host_compressed,
                      const size_t batch_count,
                      gqe::compression_format compression_format,
                      gqe::decompression_backend decompression_backend,
                      cuda::stream_ref stream,
                      rmm::device_async_resource_ref mr);

/// Whether @p config is a pass of automatic selection, which has candidates to keep the fastest
/// of, rather than a pass of the ratio policy.
[[nodiscard]] bool is_selection_pass(configuration const& config);

/**
 * @brief Whether a `compress_batch` pass under @p config stages its input and output in host
 * memory instead of device memory.
 *
 * @details
 * - A ratio-policy pass whose every format compresses on the CPU works in host memory, which the
 *   CPU compressor reads and writes directly.
 * - A pass with a format that compresses on the GPU works in device memory, because the GPU cannot
 *   read pageable memory without HMM or ATS. Its CPU formats copy through the host.
 * - A pass of automatic selection always works in device memory.
 */
[[nodiscard]] bool stages_in_host_memory(configuration const& config,
                                         bool try_secondary_compression);

/**
 * @brief Function to perform compression of a batch of uncompressed buffers
 *
 * @param[in] config Compression configuration
 * @param[in] data_type nvCOMP data type of the column being compressed
 * @param[in] device_uncompressed Array of pointers to uncompressed buffers
 * @param[out] selected_format The selected compression format. compression_format::none
 * indicates uncompressed output.
 * @param[out] compressed_size Total size of the compressed column in bytes
 * @param[out] uncompressed_size Total size of the uncompressed column in bytes
 * @param[out] candidates Every format the column was compressed with and its total size, appended
 * in the order they were tried
 * @param[out] compressed_sizes Vector of sizes of the compressed buffers
 * @param[in] memory_kind Memory kind of the column being compressed
 * @param[in] try_secondary_compression Boolean flag that stores whether to try secondary
 * compression. Ignored in a pass of automatic selection.
 * @param[in] stream Stream to use for compression
 * @param[in] mr Memory resource to use for compression
 * @return The compressed buffers, or the uncompressed input buffers if no format was kept. Each
 * buffer's `size()` is its compressed size. Its capacity may stay at the format's worst-case output
 * size.
 */
std::vector<rmm::device_buffer> compress_batch(
  configuration const& config,
  nvcompType_t data_type,
  std::vector<rmm::device_buffer>&& device_uncompressed,
  gqe::compression_format& selected_format,
  size_t& compressed_size,
  size_t& uncompressed_size,
  std::vector<compression_candidate_statistics>& candidates,
  std::vector<cudf::size_type>& compressed_sizes,
  memory_kind::type memory_kind,
  bool try_secondary_compression,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

// Function to map cudf::type_id to nvcomp_data_format
inline nvcompType_t get_optimal_nvcomp_data_type(cudf::type_id dtype)
{
  switch (dtype) {
    case cudf::type_id::INT8: return NVCOMP_TYPE_CHAR;
    case cudf::type_id::INT16: return NVCOMP_TYPE_SHORT;
    case cudf::type_id::INT32: return NVCOMP_TYPE_INT;
    case cudf::type_id::INT64: return NVCOMP_TYPE_LONGLONG;
    case cudf::type_id::UINT8: return NVCOMP_TYPE_UCHAR;
    case cudf::type_id::UINT16: return NVCOMP_TYPE_USHORT;
    case cudf::type_id::UINT32: return NVCOMP_TYPE_UINT;
    case cudf::type_id::UINT64: return NVCOMP_TYPE_ULONGLONG;
    case cudf::type_id::BOOL8: return NVCOMP_TYPE_CHAR;
    case cudf::type_id::TIMESTAMP_DAYS:
    case cudf::type_id::TIMESTAMP_SECONDS:
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
    case cudf::type_id::DURATION_DAYS:
    case cudf::type_id::DURATION_SECONDS:
    case cudf::type_id::DURATION_MILLISECONDS:
    case cudf::type_id::DURATION_MICROSECONDS:
    case cudf::type_id::DURATION_NANOSECONDS:
    case cudf::type_id::DECIMAL32: return NVCOMP_TYPE_INT;
    case cudf::type_id::DECIMAL64:
    case cudf::type_id::DECIMAL128: return NVCOMP_TYPE_LONGLONG;
    default: return NVCOMP_TYPE_CHAR;
  }
}

}  // namespace compression
}  // namespace gqe
