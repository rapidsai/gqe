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
#include <gqe/storage/compression.hpp>

#include <gtest/gtest.h>

#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

using gqe::compression_format;
using gqe::decompression_backend;
using gqe::compression::configuration;
using gqe::compression::select_decompression_backend;

/// A format the engine cannot decode decodes on the SMs. Otherwise a buffer decodes on the backend
/// recorded with it, and a buffer without one on the configured backend.
TEST(CompressionSelectionTest, DecodeBackendFollowsTheEngineThenTheRecordedBackend)
{
  constexpr configuration configured{.decompress_backend = decompression_backend::sm};
  constexpr decompression_backend not_recorded = decompression_backend::auto_;

  static_assert(select_decompression_backend(configured, decompression_backend::de, false) ==
                decompression_backend::sm);
  static_assert(select_decompression_backend(configured, decompression_backend::de, true) ==
                decompression_backend::de);
  static_assert(select_decompression_backend(configured, not_recorded, true) ==
                decompression_backend::sm);
}

namespace {

constexpr size_t buffer_count = 2;

/// Buffers of highly repetitive INT32 data, which every candidate format compresses well.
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

struct compress_result {
  std::vector<rmm::device_buffer> buffers;
  compression_format selected_format{};
  size_t compressed_size{};
  size_t uncompressed_size{};
  std::vector<gqe::compression_candidate_statistics> candidates;
};

/// `compress_batch` of the buffers of `make_compressible_buffers` under @p config, kept in pinned
/// memory unless @p in_device_memory.
compress_result compress(configuration const& config,
                         bool try_secondary_compression = false,
                         bool in_device_memory          = false)
{
  auto const stream = cudf::get_default_stream();
  compress_result result;
  std::vector<cudf::size_type> compressed_sizes;
  result.buffers = gqe::compression::compress_batch(
    config,
    NVCOMP_TYPE_INT,
    make_compressible_buffers(stream),
    result.selected_format,
    result.compressed_size,
    result.uncompressed_size,
    result.candidates,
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

}  // namespace

/// A pass stages in host memory only when every format it tries compresses on the CPU.
TEST(CompressionSelectionTest, StagesInHostMemoryOnlyWhenEveryFormatCompressesOnTheCpu)
{
  using gqe::compression::stages_in_host_memory;
  auto config                = make_config(compression_format::lz4);
  config.use_cpu_compression = true;
  EXPECT_TRUE(stages_in_host_memory(config, /*try_secondary_compression=*/true));

  config.secondary_compression_format = compression_format::cascaded;
  EXPECT_FALSE(stages_in_host_memory(config, /*try_secondary_compression=*/true));
  EXPECT_TRUE(stages_in_host_memory(config, /*try_secondary_compression=*/false));

  auto gpu_only                = make_config(compression_format::cascaded);
  gpu_only.use_cpu_compression = true;
  EXPECT_FALSE(stages_in_host_memory(gpu_only, /*try_secondary_compression=*/false));

  config.use_cpu_compression = false;
  EXPECT_FALSE(stages_in_host_memory(config, /*try_secondary_compression=*/false));
}

TEST(CompressionSelectionTest, PrimaryFormatIsKeptWhenItClearsTheThreshold)
{
  auto const result = compress(make_config(compression_format::lz4));

  EXPECT_EQ(result.selected_format, compression_format::lz4);
  EXPECT_EQ(result.buffers.size(), buffer_count);
  EXPECT_LT(result.compressed_size, result.uncompressed_size);
  ASSERT_EQ(result.candidates.size(), 1U);
  EXPECT_EQ(result.candidates[0].format, compression_format::lz4);
  EXPECT_EQ(result.candidates[0].compressed_size, static_cast<int64_t>(result.compressed_size));
}

/// A format compressed on the GPU after one compressed on the CPU reads the device buffers, not the
/// host copies the CPU compression made of them.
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
  ASSERT_EQ(after_cpu.candidates.size(), 2U);
  ASSERT_EQ(gpu_only.candidates.size(), 1U);
  EXPECT_EQ(after_cpu.candidates[1].format, compression_format::cascaded);
  EXPECT_EQ(after_cpu.candidates[1].compressed_size, gpu_only.candidates[0].compressed_size);
}

/// The SM pass stores one SM format and reports every SM candidate it compressed with.
TEST(CompressionSelectionTest, SmPassKeepsOneSmFormat)
{
  auto config           = make_config(compression_format::none);
  config.auto_selection = gqe::optimizer::make_cost_parameters("gb200", std::nullopt, std::nullopt);
  config.sm_candidates =
    gqe::optimizer::sm_candidates(*config.auto_selection->profile, NVCOMP_TYPE_INT);
  auto const result = compress(config);

  EXPECT_NE(std::ranges::find(gqe::optimizer::automatic_sm_formats, result.selected_format),
            gqe::optimizer::automatic_sm_formats.end());
  EXPECT_EQ(result.buffers.size(), buffer_count);
  EXPECT_LT(result.compressed_size, result.uncompressed_size);
  EXPECT_EQ(result.candidates.size(), config.sm_candidates.count());
  EXPECT_NE(
    std::ranges::find(
      result.candidates, result.selected_format, &gqe::compression_candidate_statistics::format),
    result.candidates.end());
}

/// The DE pass keeps the fastest of the engine formats the profile has a curve for. Like the SM
/// pass it ignores the ratio threshold, which only the ratio policy uses.
TEST(CompressionSelectionTest, DePassKeepsTheFasterEngineFormat)
{
  auto config           = make_config(compression_format::none);
  config.auto_selection = gqe::optimizer::make_cost_parameters("gb200", std::nullopt, std::nullopt);
  config.de_candidates  = gqe::optimizer::de_candidates(
    *config.auto_selection->profile, NVCOMP_TYPE_INT, gqe::optimizer::de_format_set{}.set());
  auto const result = compress(config);
  EXPECT_NE(std::ranges::find(gqe::optimizer::automatic_de_formats, result.selected_format),
            gqe::optimizer::automatic_de_formats.end());
  EXPECT_LT(result.compressed_size, result.uncompressed_size);

  config.compression_ratio_threshold = 1e9;
  EXPECT_EQ(compress(config).selected_format, result.selected_format);
}
