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
#include <gqe/storage/compression.hpp>

#include <gtest/gtest.h>

#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

using gqe::compression_format;
using gqe::decompression_backend;
using gqe::compression::configuration;

namespace {

constexpr size_t buffer_count = 2;

/**
 * @brief Buffers of highly repetitive INT32 data, which every candidate format compresses well.
 */
std::vector<rmm::device_buffer> make_compressible_buffers(cuda::stream_ref stream)
{
  constexpr size_t num_values = size_t{1} << 20;
  std::vector<int32_t> host_values(num_values);
  for (size_t value_idx = 0; value_idx < num_values; ++value_idx) {
    host_values[value_idx] = static_cast<int32_t>(value_idx / 4096);
  }
  std::vector<rmm::device_buffer> buffers;
  for (size_t buffer_idx = 0; buffer_idx < buffer_count; ++buffer_idx) {
    buffers.emplace_back(host_values.data(),
                         host_values.size() * sizeof(int32_t),
                         stream,
                         rmm::mr::get_current_device_resource_ref());
  }
  return buffers;
}

/**
 * @brief Buffers of uniformly random INT32 data, which no candidate format shrinks.
 */
std::vector<rmm::device_buffer> make_incompressible_buffers(cuda::stream_ref stream)
{
  constexpr size_t num_values = size_t{1} << 20;
  std::mt19937 generator(42);
  std::vector<int32_t> host_values(num_values);
  for (auto& value : host_values) {
    value = static_cast<int32_t>(generator());
  }
  std::vector<rmm::device_buffer> buffers;
  for (size_t buffer_idx = 0; buffer_idx < buffer_count; ++buffer_idx) {
    buffers.emplace_back(host_values.data(),
                         host_values.size() * sizeof(int32_t),
                         stream,
                         rmm::mr::get_current_device_resource_ref());
  }
  return buffers;
}

/**
 * @brief A ratio-policy configuration with @p primary_format and no secondary format.
 */
configuration make_config(compression_format primary_format)
{
  return configuration{.primary_compression_format                 = primary_format,
                       .secondary_compression_format               = compression_format::none,
                       .compression_chunk_size                     = 1 << 16,
                       .compression_ratio_threshold                = 1.0,
                       .secondary_compression_ratio_threshold      = 1.0,
                       .secondary_compression_multiplier_threshold = 1.0,
                       .use_cpu_compression                        = false,
                       .compression_level                          = 10};
}

/**
 * @brief The outputs of one `compress_batch` call.
 */
struct compress_result {
  /** @brief The compressed buffers, or the uncompressed ones if nothing was selected. */
  std::vector<rmm::device_buffer> buffers;

  /** @brief The selected format. */
  compression_format selected_format{};

  /** @brief Total size of the stored buffers in bytes. */
  size_t compressed_size{};

  /** @brief Total size of the input buffers in bytes. */
  size_t uncompressed_size{};

  /** @brief Total size of the primary-format result in bytes. */
  size_t primary_compressed_size{};

  /** @brief Total size of the secondary-format result in bytes. */
  size_t secondary_compressed_size{};
};

/**
 * @brief `compress_batch` of the buffers of `make_compressible_buffers` (or of
 * `make_incompressible_buffers` if @p incompressible_input) under @p config, kept in pinned memory
 * unless @p in_device_memory.
 */
compress_result compress(configuration const& config,
                         bool try_secondary_compression = false,
                         bool in_device_memory          = false,
                         bool incompressible_input      = false)
{
  auto const stream = cudf::get_default_stream();
  compress_result result;
  std::vector<cudf::size_type> compressed_sizes;
  result.buffers = gqe::compression::compress_batch(
    config,
    NVCOMP_TYPE_INT,
    incompressible_input ? make_incompressible_buffers(stream) : make_compressible_buffers(stream),
    result.selected_format,
    result.compressed_size,
    result.uncompressed_size,
    result.primary_compressed_size,
    result.secondary_compressed_size,
    compressed_sizes,
    in_device_memory
      ? gqe::memory_kind::type{gqe::memory_kind::device{rmm::get_current_cuda_device()}}
      : gqe::memory_kind::type{gqe::memory_kind::pinned{}},
    try_secondary_compression,
    stream,
    in_device_memory ? rmm::mr::get_current_device_resource_ref()
                     : cudf::get_pinned_memory_resource());
  stream.sync();
  return result;
}

/**
 * @brief An SM-pass configuration with the candidates LZ4 and ANS.
 */
configuration make_lz4_ans_sm_pass()
{
  auto config = make_config(compression_format::none);
  for (auto const format : {compression_format::lz4, compression_format::ans}) {
    auto const format_idx = std::ranges::find(gqe::optimizer::sm_candidate_formats, format) -
                            gqe::optimizer::sm_candidate_formats.begin();
    config.sm_candidates.set(static_cast<size_t>(format_idx));
  }
  return config;
}

/**
 * @brief A DE-pass configuration with the candidates LZ4 and Snappy.
 */
configuration make_lz4_snappy_de_pass()
{
  auto config = make_config(compression_format::none);
  config.de_candidates.set();
  return config;
}

/**
 * @brief The index of @p format in @p formats.
 */
template <std::size_t N>
size_t index_of(std::array<compression_format, N> const& formats, compression_format format)
{
  return static_cast<size_t>(std::ranges::find(formats, format) - formats.begin());
}

}  // namespace

/**
 * @brief The ratio policy keeps the primary format when its ratio clears the threshold.
 */
TEST(CompressionSelectionTest, PrimaryFormatIsKeptWhenItClearsTheThreshold)
{
  auto const result = compress(make_config(compression_format::lz4));

  EXPECT_EQ(result.selected_format, compression_format::lz4);
  EXPECT_EQ(result.buffers.size(), buffer_count);
  EXPECT_LT(result.compressed_size, result.uncompressed_size);
  EXPECT_EQ(result.primary_compressed_size, result.compressed_size);
  EXPECT_EQ(result.secondary_compressed_size, 0U);
}

/**
 * @brief A format compressed on the GPU after one compressed on the CPU reads the device buffers,
 * not the host copies that the CPU compression made of them.
 */
TEST(CompressionSelectionTest, GpuFormatAfterCpuFormatCompressesTheDeviceBuffers)
{
  auto config                         = make_config(compression_format::lz4);
  config.secondary_compression_format = compression_format::cascaded;
  config.use_cpu_compression          = true;
  auto const after_cpu =
    compress(config, /*try_secondary_compression=*/true, /*in_device_memory=*/true);

  auto const gpu_only = compress(make_config(compression_format::cascaded),
                                 /*try_secondary_compression=*/false,
                                 /*in_device_memory=*/true);
  EXPECT_GT(after_cpu.primary_compressed_size, 0U);
  // GPU compression of the same input can differ by a few bytes from one call to the next, while
  // compressing freed host copies would not come close.
  EXPECT_NEAR(static_cast<double>(after_cpu.secondary_compressed_size),
              static_cast<double>(gpu_only.primary_compressed_size),
              0.01 * static_cast<double>(gpu_only.primary_compressed_size));
}

/**
 * @brief The SM pass with every SM candidate stores one SM format and reports no primary/secondary
 * split. It ignores the ratio threshold, which only the ratio policy uses.
 */
TEST(CompressionSelectionTest, SmPassKeepsOneSmFormat)
{
  auto config = make_config(compression_format::none);
  config.sm_candidates.set();
  auto const result = compress(config);

  EXPECT_NE(std::ranges::find(gqe::optimizer::sm_candidate_formats, result.selected_format),
            gqe::optimizer::sm_candidate_formats.end());
  EXPECT_EQ(result.buffers.size(), buffer_count);
  EXPECT_LT(result.compressed_size, result.uncompressed_size);
  EXPECT_EQ(result.primary_compressed_size, 0U);
  EXPECT_EQ(result.secondary_compressed_size, 0U);

  config.compression_ratio_threshold = 1e9;
  EXPECT_EQ(compress(config).selected_format, result.selected_format);
}

/**
 * @brief The DE pass with every DE candidate keeps one DE format. Like the SM pass it ignores the
 * ratio threshold.
 */
TEST(CompressionSelectionTest, DePassKeepsOneDeFormat)
{
  auto config = make_config(compression_format::none);
  config.de_candidates.set();
  auto const result = compress(config);
  EXPECT_NE(std::ranges::find(gqe::optimizer::de_candidate_formats, result.selected_format),
            gqe::optimizer::de_candidate_formats.end());
  EXPECT_LT(result.compressed_size, result.uncompressed_size);

  config.compression_ratio_threshold = 1e9;
  EXPECT_EQ(compress(config).selected_format, result.selected_format);
}

/**
 * @brief The SM pass keeps the smaller of its candidates, whichever comes first.
 */
TEST(CompressionSelectionTest, SmPassKeepsTheSmallerCandidate)
{
  // GPU compression of the same input can differ by a few bytes from one call to the next, so the
  // candidates must differ clearly and the sizes are not compared exactly.
  auto const size_alone = [](compression_format format) {
    auto config = make_lz4_ans_sm_pass();
    config.sm_candidates.reset();
    config.sm_candidates.set(index_of(gqe::optimizer::sm_candidate_formats, format));
    return compress(config).compressed_size;
  };
  auto const lz4_size = size_alone(compression_format::lz4);
  auto const ans_size = size_alone(compression_format::ans);
  ASSERT_GT(std::max(lz4_size, ans_size), std::min(lz4_size, ans_size) * 11 / 10);
  auto const result = compress(make_lz4_ans_sm_pass());
  EXPECT_EQ(result.selected_format,
            lz4_size < ans_size ? compression_format::lz4 : compression_format::ans);
  EXPECT_LT(result.compressed_size, std::max(lz4_size, ans_size));
}

/**
 * @brief The SM pass keeps nothing when no candidate shrinks the data.
 */
TEST(CompressionSelectionTest, SmPassKeepsNothingForIncompressibleData)
{
  auto const result = compress(make_lz4_ans_sm_pass(),
                               /*try_secondary_compression=*/false,
                               /*in_device_memory=*/false,
                               /*incompressible_input=*/true);
  EXPECT_EQ(result.selected_format, compression_format::none);
}

/**
 * @brief A pass over the candidates cannot have both SM and DE candidates.
 */
TEST(CompressionSelectionTest, InconsistentSelectionConfigurationIsRejected)
{
  auto both_sets = make_lz4_ans_sm_pass();
  both_sets.de_candidates.set(0);
  EXPECT_THROW(static_cast<void>(compress(both_sets)), std::invalid_argument);
}

/**
 * @brief The DE pass keeps the smaller of its candidates, whichever comes first.
 */
TEST(CompressionSelectionTest, DePassKeepsTheSmallerCandidate)
{
  static_assert(gqe::optimizer::de_candidate_formats.size() == 2);
  // See `SmPassKeepsTheSmallerCandidate` for why the sizes are not compared exactly.
  auto const size_alone = [](compression_format format) {
    auto config = make_lz4_snappy_de_pass();
    config.de_candidates.reset();
    config.de_candidates.set(index_of(gqe::optimizer::de_candidate_formats, format));
    return compress(config).compressed_size;
  };
  auto const lz4_size    = size_alone(compression_format::lz4);
  auto const snappy_size = size_alone(compression_format::snappy);
  ASSERT_GT(std::max(lz4_size, snappy_size), std::min(lz4_size, snappy_size) * 11 / 10);
  auto const result = compress(make_lz4_snappy_de_pass());
  EXPECT_EQ(result.selected_format,
            lz4_size < snappy_size ? compression_format::lz4 : compression_format::snappy);
  EXPECT_LT(result.compressed_size, std::max(lz4_size, snappy_size));
}

/**
 * @brief A pass over the candidates does not use the primary and the secondary format, so it
 * accepts the same format for both and selects as if they were unset. The ratio policy, which uses
 * them, rejects the same format for both.
 */
TEST(CompressionSelectionTest, CandidatePassIgnoresEqualPrimaryAndSecondaryFormats)
{
  auto config                         = make_lz4_ans_sm_pass();
  config.primary_compression_format   = compression_format::lz4;
  config.secondary_compression_format = compression_format::lz4;
  EXPECT_EQ(compress(config).selected_format, compress(make_lz4_ans_sm_pass()).selected_format);

  auto manual_config                         = make_config(compression_format::lz4);
  manual_config.secondary_compression_format = compression_format::lz4;
  EXPECT_THROW(static_cast<void>(compress(manual_config)), std::invalid_argument);
}
