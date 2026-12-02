/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights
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

/* IMPORTANT NOTE: Any changes to the in-class members  will break serialization and
   deserialization. Both need to be updated.*/

#include <gqe/device_properties.hpp>
#include <gqe/executor/aggregate.hpp>
#include <gqe/optimizer/compression_cost_model.hpp>
#include <gqe/rpc/serialization/data_type.hpp>
#include <gqe/storage/compression.hpp>
#include <gqe/storage/in_memory.hpp>
#include <gqe/utility/cuda.hpp>
#include <gqe/utility/helpers.hpp>
#include <gqe/utility/logger.hpp>
#include <gqe/utility/serialization.hpp>

#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <google/protobuf/repeated_field.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace gqe {
namespace storage {

namespace {

/// Uncompressed byte size of a fixed-width data column.
[[nodiscard]] size_t uncompressed_data_bytes(cudf::data_type dtype, int64_t num_rows)
{
  if (num_rows <= 0) { return 0; }
  return static_cast<size_t>(num_rows) * cudf::size_of(dtype);
}

/// Uncompressed byte size of a partitioned null mask (per-partition 32-bit word rounding).
[[nodiscard]] size_t null_mask_uncompressed_bytes(size_t num_rows, size_t partition_size)
{
  if (num_rows == 0) { return 0; }
  size_t const npart      = gqe::utility::divide_round_up(num_rows, partition_size);
  size_t const tail_rows  = num_rows - (npart - 1) * partition_size;
  size_t const full_words = gqe::utility::divide_round_up(partition_size, 32);
  size_t const tail_words = gqe::utility::divide_round_up(tail_rows, 32);
  return ((npart - 1) * full_words + tail_words) * 4;
}

/// The result of compressing one unit. Its buffers are scratch until the winner is stored.
struct compression_pass {
  gqe::compression_format compression_format{gqe::compression_format::none};
  gqe::decompression_backend decompression_backend{gqe::decompression_backend::auto_};
  size_t compressed_size{0};
  size_t uncompressed_size{0};
  std::vector<compression_candidate_statistics> candidates;
  std::vector<cudf::size_type> compressed_sizes;
  std::vector<rmm::device_buffer> buffers;

  [[nodiscard]] gqe::optimizer::compressed_representation representation() const
  {
    return {compression_format, uncompressed_size, compressed_size};
  }
};

/// The compression statistics of one stored buffer, which is one row group.
template <class BufferStorage>
fixed_width_compression_statistics buffer_compression_stats(BufferStorage const& buffer)
{
  bool const is_compressed = buffer.compression_format != gqe::compression_format::none;
  return {.num_compressed_row_groups = is_compressed ? size_t{1} : size_t{0},
          .compressed_size           = static_cast<int64_t>(buffer.compressed_size),
          .uncompressed_size         = static_cast<int64_t>(buffer.uncompressed_size)};
}

// Append the unit @p buffer stores to @p units, unless the part is absent, as the null mask of a
// column without nulls is.
template <class BufferStorage>
void append_unit_stats(std::vector<compression_unit_statistics>& units,
                       BufferStorage const& buffer,
                       gqe::column_part part,
                       gqe::compression::configuration const& config)
{
  if (buffer.uncompressed_size == 0) { return; }
  bool const is_compressed = buffer.compression_format != gqe::compression_format::none;
  auto const backend       = is_compressed
                               ? std::optional{gqe::compression::effective_decompression_backend(
                             config, buffer.decompression_backend, buffer.compression_format)}
                               : std::nullopt;
  units.push_back({.part              = part,
                   .element_type      = buffer.element_type.id(),
                   .format            = buffer.compression_format,
                   .backend           = backend,
                   .uncompressed_size = static_cast<int64_t>(buffer.uncompressed_size),
                   .compressed_size   = static_cast<int64_t>(buffer.compressed_size)});
}

/// Stage a device copy of a unit's uncompressed partitions in @p mr. `compress_batch` consumes its
/// input, so every pass stages its own copy.
std::vector<rmm::device_buffer> stage_partitions(std::vector<const void*> const& input_ptrs,
                                                 std::vector<size_t> const& input_sizes,
                                                 cuda::stream_ref stream,
                                                 rmm::device_async_resource_ref mr)
{
  std::vector<rmm::device_buffer> staged;
  std::vector<void*> device_ptrs;
  staged.reserve(input_sizes.size());
  device_ptrs.reserve(input_sizes.size());
  for (size_t size : input_sizes) {
    staged.emplace_back(size, stream, mr);
    device_ptrs.push_back(staged.back().data());
  }
  gqe::utility::do_batched_memcpy(device_ptrs.data(),
                                  const_cast<void**>(input_ptrs.data()),
                                  const_cast<size_t*>(input_sizes.data()),
                                  input_sizes.size(),
                                  stream.get());
  return staged;
}

/** @brief The null mask of a column view, starting at the view's first row. */
struct row_aligned_null_mask {
  /** @brief The copy of a sliced view's null mask. It is empty when the view is not sliced. */
  rmm::device_buffer copy;

  /** @brief The null mask, either the view's own or @ref copy. */
  cudf::bitmask_type const* data;
};

/**
 * @brief The null mask of @p column, starting at its first row.
 *
 * @details A sliced view's mask starts at bit `offset()`, which is not a partition boundary. Only
 * then is it copied, into @p compute_mr.
 */
row_aligned_null_mask make_row_aligned_null_mask(cudf::column_view column,
                                                 cuda::stream_ref stream,
                                                 rmm::device_async_resource_ref compute_mr)
{
  if (column.offset() == 0) { return {.copy = {}, .data = column.null_mask()}; }
  auto copy        = cudf::copy_bitmask(column, stream, compute_mr);
  auto const* data = static_cast<cudf::bitmask_type const*>(copy.data());
  return {.copy = std::move(copy), .data = data};
}

/** @brief The scratch memory of one `compress_batch` pass. */
struct pass_resources {
  /** @brief Memory resource for the pass's staged input and its outputs. */
  rmm::device_async_resource_ref mr;

  /** @brief Memory kind of @ref mr, which tells `compress_batch` how to access the buffers. */
  gqe::memory_kind::type kind;
};

/**
 * @brief Select the scratch memory of a `compress_batch` pass under @p config.
 *
 * - A pass the CPU compressor runs uses @p host_compute_mr, because the compressor needs host
 *   pointers.
 * - Any other pass uses @p compute_mr.
 *
 * @return The scratch memory resource and its memory kind.
 */
pass_resources compression_pass_resources(gqe::compression::configuration const& config,
                                          bool try_secondary_compression,
                                          rmm::device_async_resource_ref compute_mr,
                                          rmm::device_async_resource_ref host_compute_mr)
{
  if (gqe::compression::stages_in_host_memory(config, try_secondary_compression)) {
    return {.mr = host_compute_mr, .kind = gqe::memory_kind::pinned{}};
  }
  return {.mr = compute_mr, .kind = gqe::memory_kind::device{rmm::get_current_cuda_device()}};
}

/// Record @p pass in @p out and copy its buffers into storage allocated from @p storage_mr.
template <class BufferStorage>
void store_compression_pass(BufferStorage& out,
                            compression_pass const& pass,
                            cuda::stream_ref stream,
                            rmm::device_async_resource_ref storage_mr)
{
  out.compression_format    = pass.compression_format;
  out.decompression_backend = pass.decompression_backend;
  out.compressed_size       = pass.compressed_size;
  out.uncompressed_size     = pass.uncompressed_size;
  out.buffers.reserve(pass.buffers.size());
  for (auto const& buffer : pass.buffers) {
    out.buffers.emplace_back(buffer, stream, storage_mr);
  }
}

/**
 * @brief Compress one unit, choosing its format with the optimizer when automatic selection is on.
 *
 * @details A pass works in @p compute_mr or @p host_compute_mr, never in the table's memory.
 *
 * @param input_ptrs The unit's uncompressed partitions.
 * @param input_sizes The byte sizes of @p input_ptrs.
 * @param planned The format a replayed plan gives the unit, which is then stored whatever it saves.
 * @throws std::invalid_argument if the plan gives the engine a unit of an SM-only load, or a format
 * it does not decode.
 */
compression_pass compress_unit(gqe::compression::configuration const& config,
                               nvcompType_t data_type,
                               std::vector<const void*> const& input_ptrs,
                               std::vector<size_t> const& input_sizes,
                               bool try_secondary_compression,
                               std::optional<gqe::optimizer::planned_format> planned,
                               cuda::stream_ref stream,
                               rmm::device_async_resource_ref compute_mr,
                               rmm::device_async_resource_ref host_compute_mr)
{
  auto stage = [&](rmm::device_async_resource_ref mr) {
    return stage_partitions(input_ptrs, input_sizes, stream, mr);
  };

  auto run = [&](gqe::compression::configuration const& pass_config) {
    // compress_batch reads the memory kind to know where the pass's buffers live.
    auto const [pass_mr, pass_kind] = compression_pass_resources(
      pass_config, try_secondary_compression, compute_mr, host_compute_mr);
    compression_pass pass;
    pass.buffers = gqe::compression::compress_batch(pass_config,
                                                    data_type,
                                                    stage(pass_mr),
                                                    pass.compression_format,
                                                    pass.compressed_size,
                                                    pass.uncompressed_size,
                                                    pass.candidates,
                                                    pass.compressed_sizes,
                                                    pass_kind,
                                                    try_secondary_compression,
                                                    stream,
                                                    pass_mr);
    return pass;
  };

  auto uncompressed = [&] {
    compression_pass pass;
    pass.buffers = stage(compute_mr);
    for (auto const& buffer : pass.buffers) {
      pass.compressed_sizes.push_back(static_cast<cudf::size_type>(buffer.size()));
      pass.uncompressed_size += buffer.size();
    }
    pass.compressed_size = pass.uncompressed_size;
    return pass;
  };

  // Records the backend a pass was chosen for, on the pass and on each of its candidates.
  auto const finish = [&](compression_pass pass, gqe::decompression_backend backend) {
    if (pass.compression_format != gqe::compression_format::none) {
      pass.decompression_backend = backend;
    }
    for (auto& candidate : pass.candidates) {
      candidate.backend = backend;
    }
    return pass;
  };

  if (!config.auto_selection) {
    if (planned) { throw std::logic_error("A compression plan needs automatic selection"); }
    return finish(run(config), gqe::decompression_backend::auto_);
  }
  auto const& cost = *config.auto_selection;

  // The plan decides: its format is stored on its backend without weighing it against the
  // uncompressed copy, as the planner traded time for memory. Only the planned format was tried,
  // so there are no candidates.
  if (planned) {
    if (planned->format == gqe::compression_format::none) { return uncompressed(); }
    // A DE-only load rejects an SM unit, as an SM-only load rejects a DE unit.
    if (planned->backend == gqe::decompression_backend::sm &&
        config.decompress_backend == gqe::decompression_backend::de) {
      throw std::invalid_argument("The compression plan gives the SMs a unit of a DE-only load");
    }
    if (planned->backend == gqe::decompression_backend::de) {
      // The engine of a GB200 decodes LZ4 in an SM-only load too, so that load is checked first.
      if (config.decompress_backend == gqe::decompression_backend::sm) {
        throw std::invalid_argument(
          "The compression plan gives the engine a unit of an SM-only load");
      }
      if (!gqe::decompression_engine_decodes(rmm::get_current_cuda_device(), planned->format)) {
        throw std::invalid_argument(
          std::format("The compression plan gives the engine {}, which it does not decode here",
                      gqe::to_string(planned->format)));
      }
    }
    auto planned_config                         = config;
    planned_config.auto_selection               = std::nullopt;
    planned_config.primary_compression_format   = planned->format;
    planned_config.secondary_compression_format = gqe::compression_format::none;
    planned_config.compression_ratio_threshold  = 0.0;
    auto pass                                   = finish(run(planned_config), planned->backend);
    pass.candidates.clear();
    return pass;
  }

  auto sm_config          = config;
  sm_config.sm_candidates = gqe::optimizer::sm_candidates(*cost.profile, data_type);
  std::optional<compression_pass> sm_pass;
  if (sm_config.sm_candidates.any()) {
    sm_pass = finish(run(sm_config), gqe::decompression_backend::sm);
  }

  auto de_config          = config;
  de_config.de_candidates = gqe::optimizer::de_candidates(
    *cost.profile, data_type, rmm::get_current_cuda_device(), config.decompress_backend);
  std::optional<compression_pass> de_pass;
  if (de_config.de_candidates.any()) {
    de_pass = finish(run(de_config), gqe::decompression_backend::de);
  }

  // Both passes' candidates are recorded, whichever representation is stored.
  std::vector<compression_candidate_statistics> candidates;
  for (auto const* pass : {&sm_pass, &de_pass}) {
    if (*pass) {
      candidates.insert(candidates.end(), (*pass)->candidates.begin(), (*pass)->candidates.end());
    }
  }
  auto const side = [](std::optional<compression_pass> const& pass) {
    return pass ? pass->representation()
                : gqe::optimizer::compressed_representation{gqe::compression_format::none, 0, 0};
  };
  auto stored = [&]() -> compression_pass {
    switch (gqe::optimizer::select_format(cost, data_type, side(de_pass), side(sm_pass)).stored) {
      case gqe::optimizer::stored_representation::sm: return std::move(*sm_pass);
      case gqe::optimizer::stored_representation::de: return std::move(*de_pass);
      case gqe::optimizer::stored_representation::uncompressed: break;
    }
    // A pass that kept no format still holds the unit uncompressed; one that kept a format
    // consumed its staged input, so the unit is staged again.
    if (sm_pass && sm_pass->compression_format == gqe::compression_format::none) {
      return std::move(*sm_pass);
    }
    if (de_pass && de_pass->compression_format == gqe::compression_format::none) {
      return std::move(*de_pass);
    }
    return uncompressed();
  }();
  stored.candidates = std::move(candidates);
  return stored;
}

/// Compress the partitions @p input_ptrs into @p out, the stored buffer of the unit @p part, with
/// the format @p units plans and into the candidates of @p units, if any.
template <class BufferStorage>
void compress_into(BufferStorage& out,
                   gqe::column_part part,
                   gqe::compression::configuration const& config,
                   std::vector<const void*> const& input_ptrs,
                   std::vector<size_t> const& input_sizes,
                   cuda::stream_ref stream,
                   rmm::device_async_resource_ref storage_mr,
                   rmm::device_async_resource_ref compute_mr,
                   rmm::device_async_resource_ref host_compute_mr,
                   gqe::compression::column_units* units)
{
  auto const data_type = gqe::compression::get_optimal_nvcomp_data_type(out.element_type.id());
  auto const uncompressed_size =
    static_cast<int64_t>(std::accumulate(input_sizes.begin(), input_sizes.end(), size_t{0}));
  auto const planned = units != nullptr && units->plan != nullptr
                         ? std::optional{units->plan->at(
                             units->column_position, part, units->row_group, uncompressed_size)}
                         : std::nullopt;
  auto pass          = compress_unit(config,
                            data_type,
                            input_ptrs,
                            input_sizes,
                            part != gqe::column_part::null_mask /*try_secondary_compression*/,
                            planned,
                            stream,
                            compute_mr,
                            host_compute_mr);
  store_compression_pass(out, pass, stream, storage_mr);
  if (units != nullptr) {
    units->candidates.at(static_cast<size_t>(part)) = std::move(pass.candidates);
  }
}

/**
 * @brief Split @p contiguous into partitions of the given byte sizes and compress them with
 * @p config.
 *
 * @details The pass works in @p compute_mr or @p host_compute_mr, like `compress_unit`. The caller
 * copies the returned scratch buffers into the table's memory.
 *
 * @param[out] out_format The selected format.
 * @return The compressed partition buffers.
 */
[[nodiscard]] std::vector<rmm::device_buffer> compress_contiguous_partitions(
  gqe::compression::configuration const& config,
  cudf::data_type element_type,
  rmm::device_buffer const& contiguous,
  std::vector<size_t> const& partition_byte_sizes,
  gqe::compression_format& out_format,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref compute_mr,
  rmm::device_async_resource_ref host_compute_mr)
{
  auto const [pass_mr, pass_kind] = compression_pass_resources(
    config, /*try_secondary_compression=*/false, compute_mr, host_compute_mr);
  std::vector<rmm::device_buffer> partitions;
  partitions.reserve(partition_byte_sizes.size());
  auto const* base = static_cast<std::byte const*>(contiguous.data());
  size_t offset    = 0;
  for (size_t const bytes : partition_byte_sizes) {
    rmm::device_buffer partition(bytes, stream, pass_mr);
    if (bytes > 0) {
      GQE_CUDA_TRY(
        cudaMemcpyAsync(partition.data(), base + offset, bytes, cudaMemcpyDefault, stream.get()));
    }
    partitions.push_back(std::move(partition));
    offset += bytes;
  }
  std::vector<cudf::size_type> compressed_sizes;
  std::vector<compression_candidate_statistics> candidates;
  size_t compressed_size = 0, uncompressed_size = 0;
  auto const data_type = gqe::compression::get_optimal_nvcomp_data_type(element_type.id());
  return gqe::compression::compress_batch(config,
                                          data_type,
                                          std::move(partitions),
                                          out_format,
                                          compressed_size,
                                          uncompressed_size,
                                          candidates,
                                          compressed_sizes,
                                          pass_kind,
                                          /*try_secondary=*/false,
                                          stream,
                                          pass_mr);
}

}  // namespace

bool compressed_sliced_buffer_view::is_compressed() const
{
  return _compression_format != gqe::compression_format::none;
}

gqe::decompression_backend compressed_sliced_buffer_view::decompression_backend() const
{
  return _decompression_backend;
}

gqe::compression_format compressed_sliced_buffer_view::compression_format() const
{
  return _compression_format;
}

cudf::data_type compressed_sliced_buffer_view::element_type() const { return _element_type; }

partition_span compressed_sliced_buffer_view::get_partition(size_t partition_idx) const
{
  if (partition_idx >= _buffers.size()) {
    throw std::out_of_range("compressed_sliced_buffer_view partition index out of range");
  }
  auto const* data = reinterpret_cast<uint8_t const*>(_buffers[partition_idx].data());
  return partition_span{data, _buffers[partition_idx].size()};
}

template <class Allocator>
compressed_sliced_column_storage<Allocator>::compressed_sliced_column_storage(
  cudf::column_view cudf_column,
  int partition_size,
  gqe::compression::configuration compression_config,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref storage_mr,
  rmm::device_async_resource_ref compute_mr,
  rmm::device_async_resource_ref host_compute_mr,
  allocator_type const& alloc,
  gqe::compression::column_units* units)
  : compressed_sliced_column_storage(
      cudf_column, partition_size, std::move(compression_config), alloc)
{
  compress(cudf_column, stream, storage_mr, compute_mr, host_compute_mr, units);
}

template <class Allocator>
compressed_sliced_column_storage<Allocator>::compressed_sliced_column_storage(
  cudf::column_view cudf_column,
  int partition_size,
  gqe::compression::configuration compression_config,
  allocator_type const& alloc)
  : _cudf_type(cudf_column.type()),
    _null_counts(gqe::storage_rebind_allocator_t<Allocator, cudf::size_type>(alloc)),
    _compression_config(std::move(compression_config)),
    _data_buffer(cudf_column.type(), alloc),
    _null_mask_buffer(cudf::data_type(cudf::type_id::INT32), alloc)
{
  if (partition_size <= 0) {
    throw std::invalid_argument("compressed_sliced_column requires a positive partition size.");
  }
  _partition_size = static_cast<size_t>(partition_size);
  _size           = cudf_column.size();
}

template <class Allocator>
void compressed_sliced_column_storage<Allocator>::do_compress(
  void const* input,
  typename compressed_sliced_column_storage<Allocator>::buffer_storage& output,
  size_t num_rows,
  size_t num_partitions,
  gqe::column_part part,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref storage_mr,
  rmm::device_async_resource_ref compute_mr,
  rmm::device_async_resource_ref host_compute_mr,
  gqe::compression::column_units* units)
{
  utility::nvtx_scoped_range compress_batch_range("compress_batch");

  const uint8_t* bytes_buffer = static_cast<const uint8_t*>(input);
  size_t start_ix             = 0;

  std::vector<const void*> input_ptrs;
  std::vector<size_t> input_sizes;
  input_ptrs.reserve(num_partitions);
  input_sizes.reserve(num_partitions);
  for (size_t ix_partition = 0; ix_partition < num_partitions; ix_partition++) {
    size_t row_start_ix = ix_partition * _partition_size;
    size_t row_count    = std::min(num_rows - row_start_ix, _partition_size);
    size_t size         = row_count * cudf::size_of(output.element_type);
    if (part == gqe::column_part::null_mask) {
      size = gqe::utility::divide_round_up(row_count, 32) * 4;
    }

    input_ptrs.push_back(reinterpret_cast<const void*>(bytes_buffer + start_ix));
    input_sizes.push_back(size);
    start_ix += size;
  }

  compress_into(output,
                part,
                _compression_config,
                input_ptrs,
                input_sizes,
                stream,
                storage_mr,
                compute_mr,
                host_compute_mr,
                units);

  stream.sync();
}

template <class Allocator>
void compressed_sliced_column_storage<Allocator>::compress(
  cudf::column_view cudf_column,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref storage_mr,
  rmm::device_async_resource_ref compute_mr,
  rmm::device_async_resource_ref host_compute_mr,
  gqe::compression::column_units* units)
{
  const size_t num_rows        = cudf_column.size();
  const size_t num_partitions  = gqe::utility::divide_round_up(num_rows, _partition_size);
  const auto column_null_count = cudf_column.null_count();

  // The values of a sliced view start at its offset, so they are compressed in place.
  auto const* values =
    static_cast<std::byte const*>(cudf_column.head()) +
    static_cast<size_t>(cudf_column.offset()) * cudf::size_of(cudf_column.type());
  do_compress(values,
              _data_buffer,
              num_rows,
              num_partitions,
              gqe::column_part::value,
              stream,
              storage_mr,
              compute_mr,
              host_compute_mr,
              units);

  if (column_null_count > 0) {
    auto const null_mask = make_row_aligned_null_mask(cudf_column, stream, compute_mr);
    do_compress(null_mask.data,
                _null_mask_buffer,
                num_rows,
                num_partitions,
                gqe::column_part::null_mask,
                stream,
                storage_mr,
                compute_mr,
                host_compute_mr,
                units);
    _null_counts.reserve(num_partitions);
    for (size_t ix_partition = 0; ix_partition < num_partitions; ix_partition++) {
      // Get the null count for this partition
      size_t start_ix = ix_partition * _partition_size;
      size_t stop_ix  = std::min(start_ix + _partition_size, num_rows);
      _null_counts.push_back(cudf::null_count(null_mask.data, start_ix, stop_ix, stream));
    }
  }
}

template <class Allocator>
void compressed_sliced_column_storage<Allocator>::deallocate(cuda::stream_ref stream,
                                                             rmm::device_async_resource_ref mr)
{
  // TODO: Fix system_memory_resource, pinned_memory_resource, numa_memory_resource, and
  // shared_memory_resource, which immediately free host/shared memory while ignoring
  // the stream. Remove this once they satisfy RMM stream-ordered semantics.
  stream.sync();
  _data_buffer.deallocate(stream, mr);
  _null_mask_buffer.deallocate(stream, mr);
}

template <class Allocator>
int64_t compressed_sliced_column_storage<Allocator>::size() const
{
  return _size;
}

template <class Allocator>
cudf::size_type compressed_sliced_column_storage<Allocator>::null_count() const
{
  return std::accumulate(_null_counts.begin(), _null_counts.end(), cudf::size_type{0});
}

template <class Allocator>
bool compressed_sliced_column_storage<Allocator>::is_compressed() const
{
  return _data_buffer.compression_format != gqe::compression_format::none;
}

template <class Allocator>
int64_t compressed_sliced_column_storage<Allocator>::get_compressed_size() const
{
  return static_cast<int64_t>(_data_buffer.compressed_size + _null_mask_buffer.compressed_size);
}

template <class Allocator>
int64_t compressed_sliced_column_storage<Allocator>::get_uncompressed_size() const
{
  return static_cast<int64_t>(_data_buffer.uncompressed_size + _null_mask_buffer.uncompressed_size);
}

template <class Allocator>
column_compression_statistics compressed_sliced_column_storage<Allocator>::get_compression_stats()
  const
{
  auto fixed_width_stats              = buffer_compression_stats(_data_buffer);
  fixed_width_stats.compressed_size   = get_compressed_size();
  fixed_width_stats.uncompressed_size = get_uncompressed_size();
  return column_compression_statistics(fixed_width_stats);
}

template <class Allocator>
std::vector<compression_unit_statistics>
compressed_sliced_column_storage<Allocator>::get_unit_stats() const
{
  std::vector<compression_unit_statistics> units;
  append_unit_stats(units, _data_buffer, gqe::column_part::value, _compression_config);
  append_unit_stats(units, _null_mask_buffer, gqe::column_part::null_mask, _compression_config);
  return units;
}

template <bool large_string_mode, class Allocator>
string_compressed_sliced_column_storage<large_string_mode, Allocator>::
  string_compressed_sliced_column_storage(cudf::column_view cudf_column,
                                          int partition_size,
                                          gqe::compression::configuration compression_config,
                                          cuda::stream_ref stream,
                                          rmm::device_async_resource_ref storage_mr,
                                          rmm::device_async_resource_ref compute_mr,
                                          rmm::device_async_resource_ref host_compute_mr,
                                          allocator_type const& alloc,
                                          gqe::compression::column_units* units)
  : compressed_sliced_column_storage<Allocator>(
      cudf_column, partition_size, std::move(compression_config), alloc),
    _offset_buffer(offset_element_type, alloc),
    _partition_char_array_sizes(gqe::storage_rebind_allocator_t<Allocator, cudf::size_type>(alloc))
{
  compress(cudf_column, stream, storage_mr, compute_mr, host_compute_mr, units);
}

template <bool large_string_mode, class Allocator>
bool string_compressed_sliced_column_storage<large_string_mode, Allocator>::is_large_string() const
{
  return large_string_mode;
}

/*
 * This is similar to the compress method for the regular compressed sliced column
 * but we need to compress the offsets separately and the char arrays for each slice are variably
 * sized based on the total string size for each slice
 *
 * We define each slice as a contiguous chunk of rows of partition_size
 * There's then an associated character array sized as offset((ix_partition+1) * partition_size) -
 * offset(ix_partition * partition_size) An offset array with one offset per row, where the offset
 * indicates the start position of the row in the string This is different from arrow, where there
 * is one more offset than row with the last offset holding the total string size
 *
 * When decompressing, we'll combine the strings from all the unpruned slices and adjust the offsets
 * to point correctly into the combined char array
 *
 * We'll also make this into valid arrow by adding an extra offset that indicates the total string
 * size
 */
template <bool large_string_mode, class Allocator>
void string_compressed_sliced_column_storage<large_string_mode, Allocator>::compress(
  cudf::column_view cudf_column,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref storage_mr,
  rmm::device_async_resource_ref compute_mr,
  rmm::device_async_resource_ref host_compute_mr,
  gqe::compression::column_units* units)
{
  const size_t num_rows        = cudf_column.size();
  const size_t num_partitions  = gqe::utility::divide_round_up(num_rows, this->_partition_size);
  const auto column_null_count = cudf_column.null_count();

  // First we'll compress the character array
  // These are variable length depending on the row lengths in each partition
  //
  // The offsets of a sliced view index the parent's characters, so neither is copied. The view's
  // offsets start at its offset in the offsets child.
  auto const* char_data = cudf_column.head<uint8_t>();
  std::vector<offsets_type> offsets_data_host(num_rows + 1);
  // An empty strings column may have no offsets child.
  if (num_rows > 0) {
    auto const offsets = cudf::strings_column_view(cudf_column).offsets();
    GQE_CUDA_TRY(cudaMemcpy(offsets_data_host.data(),
                            offsets.head<offsets_type>() + cudf_column.offset(),
                            offsets_data_host.size() * sizeof(offsets_type),
                            cudaMemcpyDefault));
  }

  std::vector<const void*> input_ptrs;
  std::vector<size_t> input_sizes;
  input_ptrs.reserve(num_partitions);
  input_sizes.reserve(num_partitions);
  _partition_char_array_sizes.reserve(num_partitions);
  for (size_t ix_partition = 0; ix_partition < num_partitions; ix_partition++) {
    size_t start_offset        = ix_partition * this->_partition_size;
    size_t end_offset          = std::min(start_offset + this->_partition_size, num_rows);
    size_t partition_char_size = offsets_data_host[end_offset] - offsets_data_host[start_offset];
    input_ptrs.push_back(
      reinterpret_cast<const void*>(char_data + offsets_data_host[start_offset]));
    input_sizes.push_back(partition_char_size);
    _partition_char_array_sizes.push_back(partition_char_size);
  }

  compress_into(this->_data_buffer,
                gqe::column_part::chars,
                this->_compression_config,
                input_ptrs,
                input_sizes,
                stream,
                storage_mr,
                compute_mr,
                host_compute_mr,
                units);

  // Compress the null mask using the parent class method
  if (column_null_count > 0) {
    // Use do_compress here because the null mask is the same as in the normal compressed sliced
    // column Char buffers and offset arrays are set up differently for strings and can't use the
    // shared helper.
    auto const null_mask = make_row_aligned_null_mask(cudf_column, stream, compute_mr);
    this->do_compress(null_mask.data,
                      this->_null_mask_buffer,
                      num_rows,
                      num_partitions,
                      gqe::column_part::null_mask,
                      stream,
                      storage_mr,
                      compute_mr,
                      host_compute_mr,
                      units);
    this->_null_counts.reserve(num_partitions);
    for (size_t ix_partition = 0; ix_partition < num_partitions; ix_partition++) {
      // Get the null count for this partition
      size_t start_ix = ix_partition * this->_partition_size;
      size_t stop_ix  = std::min(start_ix + this->_partition_size, num_rows);
      this->_null_counts.push_back(cudf::null_count(null_mask.data, start_ix, stop_ix, stream));
    }
  }

  // Adjust the offset array and compress it. We can do the offset adjustment on the CPU because
  // the write task isn't timed.
  input_ptrs.clear();
  input_sizes.clear();
  for (size_t ix_partition = 0; ix_partition < num_partitions; ++ix_partition) {
    size_t ix_start       = ix_partition * this->_partition_size;
    size_t ix_end         = std::min(ix_start + this->_partition_size, num_rows);
    size_t partition_rows = ix_end - ix_start;
    size_t partition_base = offsets_data_host[ix_start];
    // We'll adjust each offset such that for the partition, the offsets start at zero
    for (size_t ix_offset = ix_start; ix_offset < ix_end; ++ix_offset) {
      offsets_data_host[ix_offset] -= partition_base;
    }
    input_ptrs.push_back(reinterpret_cast<const void*>(&offsets_data_host[ix_start]));
    input_sizes.push_back(partition_rows * sizeof(offsets_type));
  }

  compress_into(_offset_buffer,
                gqe::column_part::offsets,
                this->_compression_config,
                input_ptrs,
                input_sizes,
                stream,
                storage_mr,
                compute_mr,
                host_compute_mr,
                units);

  stream.sync();
}

template <bool large_string_mode, class Allocator>
size_t string_compressed_sliced_column_storage<large_string_mode, Allocator>::
  get_char_partition_output_size(size_t partition_idx) const
{
  return _partition_char_array_sizes[partition_idx];
}

template <bool large_string_mode, class Allocator>
int64_t string_compressed_sliced_column_storage<large_string_mode, Allocator>::get_compressed_size()
  const
{
  return static_cast<int64_t>(this->_data_buffer.compressed_size + _offset_buffer.compressed_size +
                              this->_null_mask_buffer.compressed_size);
}

template <bool large_string_mode, class Allocator>
int64_t
string_compressed_sliced_column_storage<large_string_mode, Allocator>::get_uncompressed_size() const
{
  return static_cast<int64_t>(this->_data_buffer.uncompressed_size +
                              _offset_buffer.uncompressed_size +
                              this->_null_mask_buffer.uncompressed_size);
}

template <bool large_string_mode, class Allocator>
bool string_compressed_sliced_column_storage<large_string_mode, Allocator>::is_compressed() const
{
  return this->_data_buffer.compression_format != gqe::compression_format::none ||
         _offset_buffer.compression_format != gqe::compression_format::none;
}

template <bool large_string_mode, class Allocator>
column_compression_statistics
string_compressed_sliced_column_storage<large_string_mode, Allocator>::get_compression_stats() const
{
  string_compression_statistics string_stats;
  string_stats.offsets_stats = buffer_compression_stats(_offset_buffer);
  string_stats.chars_stats   = buffer_compression_stats(this->_data_buffer);
  return column_compression_statistics(string_stats);
}

template <bool large_string_mode, class Allocator>
std::vector<compression_unit_statistics>
string_compressed_sliced_column_storage<large_string_mode, Allocator>::get_unit_stats() const
{
  auto const& config = this->_compression_config;
  std::vector<compression_unit_statistics> units;
  append_unit_stats(units, this->_data_buffer, gqe::column_part::chars, config);
  append_unit_stats(units, _offset_buffer, gqe::column_part::offsets, config);
  append_unit_stats(units, this->_null_mask_buffer, gqe::column_part::null_mask, config);
  return units;
}

template <bool large_string_mode, class Allocator>
void string_compressed_sliced_column_storage<large_string_mode, Allocator>::deallocate(
  cuda::stream_ref stream, rmm::device_async_resource_ref mr)
{
  // TODO: Fix system_memory_resource, pinned_memory_resource, numa_memory_resource, and
  // shared_memory_resource, which immediately free host/shared memory while ignoring
  // the stream. Remove this once they satisfy RMM stream-ordered semantics.
  stream.sync();
  this->_data_buffer.deallocate(stream, mr);
  this->_null_mask_buffer.deallocate(stream, mr);
  _offset_buffer.deallocate(stream, mr);
}

// ---------------------------------------------------------------------------
// Serialization (writes the partition buffers + metadata to a single .bin file).
//
// Binary layout (native byte order):
//   uint32  magic (utility::serialized_column_magic, "GQE")
//   uint64  metadata length
//   bytes   gqe.proto.ColumnMetadata (see proto/gqe_in_memory_tables.proto for every field)
//   bytes   concatenated data/chars, then null-mask, then (string) offset partition payloads
//
// The payloads are appended raw rather than embedded in the message because a column can exceed
// protobuf's 2 GB limit. Their per-partition byte sizes live in the message.
// ---------------------------------------------------------------------------
template <class Allocator>
void compressed_sliced_column_storage<Allocator>::serialize_impl(
  std::string const& column_name,
  std::filesystem::path const& file_path,
  cuda::stream_ref stream,
  buffer_storage const* offset_buffer,
  std::span<cudf::size_type const> partition_char_array_sizes,
  bool is_large_string) const
{
  bool const is_string        = _cudf_type.id() == cudf::type_id::STRING;
  size_t const num_partitions = _data_buffer.buffers.size();
  bool const has_null_mask    = !_null_mask_buffer.buffers.empty();

  // Gather per-partition byte sizes and null counts.
  std::vector<std::int32_t> data_sizes(num_partitions, 0);
  std::vector<std::int32_t> null_sizes(num_partitions, 0);
  std::vector<std::int32_t> null_counts(num_partitions, 0);
  std::vector<std::int32_t> offset_sizes(is_string ? num_partitions : 0, 0);
  std::vector<std::int32_t> char_array_sizes(is_string ? num_partitions : 0, 0);
  for (size_t i = 0; i < num_partitions; ++i) {
    data_sizes[i] = static_cast<std::int32_t>(_data_buffer.buffers[i].size());
    if (has_null_mask) {
      null_sizes[i] = static_cast<std::int32_t>(_null_mask_buffer.buffers[i].size());
    }
    if (i < _null_counts.size()) { null_counts[i] = static_cast<std::int32_t>(_null_counts[i]); }
    if (is_string) {
      if (offset_buffer != nullptr && i < offset_buffer->buffers.size()) {
        offset_sizes[i] = static_cast<std::int32_t>(offset_buffer->buffers[i].size());
      }
      if (i < partition_char_array_sizes.size()) {
        char_array_sizes[i] = static_cast<std::int32_t>(partition_char_array_sizes[i]);
      }
    }
  }

  // Each buffer records the codec it actually holds. String offset buffers are compressed
  // independently from the characters and may select a different codec, so they record their own.
  auto const offsets_format = (is_string && offset_buffer != nullptr)
                                ? offset_buffer->compression_format
                                : gqe::compression_format::none;

  std::filesystem::create_directories(file_path.parent_path());
  std::ofstream file(file_path, std::ios::binary | std::ios::trunc);
  if (!file) {
    throw std::runtime_error("serialize_to_disk: cannot open '" + file_path.string() +
                             "' for write");
  }

  namespace u = gqe::utility;
  gqe::proto::ColumnMetadata metadata;

  auto& layout           = *metadata.mutable_layout();
  *layout.mutable_type() = gqe::rpc::serialize_data_type(_cudf_type);
  layout.set_num_rows(static_cast<std::int64_t>(_size));
  layout.set_partition_size(static_cast<std::uint64_t>(_partition_size));

  auto& data = *metadata.mutable_data();
  data.set_compression_format(gqe::to_string(_data_buffer.compression_format));
  data.mutable_partition_sizes()->Assign(data_sizes.begin(), data_sizes.end());

  // The null-mask and string submessages are written only when they apply, so their absence is
  // what tells the reader the column has no mask or is not a string.
  if (has_null_mask) {
    auto& null_mask = *metadata.mutable_null_mask();
    null_mask.set_compression_format(gqe::to_string(_null_mask_buffer.compression_format));
    null_mask.mutable_partition_sizes()->Assign(null_sizes.begin(), null_sizes.end());
    null_mask.mutable_null_counts()->Assign(null_counts.begin(), null_counts.end());
  }

  if (is_string) {
    auto& strings = *metadata.mutable_strings();
    strings.set_large_offsets(is_large_string);
    strings.set_offsets_compression_format(gqe::to_string(offsets_format));
    strings.mutable_offset_partition_sizes()->Assign(offset_sizes.begin(), offset_sizes.end());
    strings.mutable_char_array_sizes()->Assign(char_array_sizes.begin(), char_array_sizes.end());
  }
  u::write_serialized_column_metadata(file, metadata);

  // Ensure any pending device work on this column's buffers has completed before copying to host.
  GQE_CUDA_TRY(cudaStreamSynchronize(stream.get()));

  auto const write_partition_payload = [&](gqe::storage::buffer const& buffer,
                                           std::int32_t nbytes) {
    if (nbytes <= 0) { return; }
    std::vector<char> host(static_cast<size_t>(nbytes));
    // The buffer is backed by the table's memory kind, which may be host (numa, pinned, system) or
    // device memory. Use cudaMemcpyDefault and let the runtime infer the direction from the
    // pointer.
    GQE_CUDA_TRY(cudaMemcpyAsync(
      host.data(), buffer.data(), static_cast<size_t>(nbytes), cudaMemcpyDefault, stream.get()));
    GQE_CUDA_TRY(cudaStreamSynchronize(stream.get()));
    file.write(host.data(), static_cast<std::streamsize>(nbytes));
  };

  for (size_t i = 0; i < num_partitions; ++i) {
    write_partition_payload(_data_buffer.buffers[i], data_sizes[i]);
  }
  if (has_null_mask) {
    for (size_t i = 0; i < num_partitions; ++i) {
      write_partition_payload(_null_mask_buffer.buffers[i], null_sizes[i]);
    }
  }
  if (is_string && offset_buffer != nullptr) {
    for (size_t i = 0; i < num_partitions; ++i) {
      write_partition_payload(offset_buffer->buffers[i], offset_sizes[i]);
    }
  }

  // close() flushes buffered data. Check afterwards for deferred write errors such as disk full.
  file.close();
  if (file.fail()) {
    throw std::runtime_error("serialize_to_disk: write/close error for '" + file_path.string() +
                             "'");
  }
}

template <class Allocator>
void compressed_sliced_column_storage<Allocator>::serialize_to_disk(
  std::string const& column_name,
  std::filesystem::path const& file_path,
  cuda::stream_ref stream) const
{
  if (_cudf_type.id() == cudf::type_id::STRING) {
    throw std::logic_error(
      "serialize_to_disk: STRING column must be serialized through string storage (column '" +
      column_name + "')");
  }
  serialize_impl(column_name,
                 file_path,
                 stream,
                 /*offset_buffer=*/nullptr,
                 /*partition_char_array_sizes=*/{},
                 /*is_large_string=*/false);
}

template <bool large_string_mode, class Allocator>
void string_compressed_sliced_column_storage<large_string_mode, Allocator>::serialize_to_disk(
  std::string const& column_name,
  std::filesystem::path const& file_path,
  cuda::stream_ref stream) const
{
  this->serialize_impl(column_name,
                       file_path,
                       stream,
                       &_offset_buffer,
                       std::span<cudf::size_type const>{_partition_char_array_sizes.data(),
                                                        _partition_char_array_sizes.size()},
                       is_large_string());
}

// ---------------------------------------------------------------------------
// Deserialization support.
// ---------------------------------------------------------------------------

// Reconstruct storage from already-loaded compressed partition buffers. The raw device buffers are
// copied into the allocator-aware partition storage. Compression metadata is derived from the flags
// and config.
template <class Allocator>
compressed_sliced_column_storage<Allocator>::compressed_sliced_column_storage(
  size_t size,
  size_t partition_size,
  cudf::data_type cudf_type,
  gqe::compression::configuration compression_config,
  gqe::compression_format data_format,
  gqe::compression_format null_mask_format,
  std::vector<cudf::size_type>&& null_counts,
  std::vector<rmm::device_buffer>&& compressed_data_buffers,
  std::vector<rmm::device_buffer>&& compressed_null_masks,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr,
  allocator_type const& alloc)
  : compressed_sliced_column_storage(
      size, partition_size, cudf_type, std::move(compression_config), std::move(null_counts), alloc)
{
  auto const sum_buffer_bytes = [](auto const& buffers) {
    return std::accumulate(
      buffers.begin(), buffers.end(), size_t{0}, [](size_t total, auto const& b) {
        return total + b.size();
      });
  };

  // Copy the staging buffers into allocator-aware partition storage. Freeing each one in stream
  // order once its copy is queued keeps the transient footprint at about one partition.
  _data_buffer.buffers.reserve(compressed_data_buffers.size());
  for (auto& dev : compressed_data_buffers) {
    _data_buffer.buffers.emplace_back(dev, stream, mr);
    dev = rmm::device_buffer{};
  }
  _data_buffer.compression_format = data_format;
  _data_buffer.compressed_size    = sum_buffer_bytes(_data_buffer.buffers);
  _data_buffer.uncompressed_size  = uncompressed_data_bytes(cudf_type, static_cast<int64_t>(size));

  // The null-mask buffers are staged the same way.
  _null_mask_buffer.buffers.reserve(compressed_null_masks.size());
  for (auto& dev : compressed_null_masks) {
    _null_mask_buffer.buffers.emplace_back(dev, stream, mr);
    dev = rmm::device_buffer{};
  }
  _null_mask_buffer.compression_format = null_mask_format;
  _null_mask_buffer.compressed_size    = sum_buffer_bytes(_null_mask_buffer.buffers);
  _null_mask_buffer.uncompressed_size =
    _null_mask_buffer.buffers.empty() ? 0 : null_mask_uncompressed_bytes(size, partition_size);
}

template <class Allocator>
rmm::device_buffer compressed_sliced_column_storage<Allocator>::decompress_buffer_storage(
  typename compressed_sliced_column_storage<Allocator>::buffer_storage const& source,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr) const
{
  rmm::device_buffer out(source.uncompressed_size, stream, mr);
  if (source.uncompressed_size == 0 || source.buffers.empty()) { return out; }

  if (source.compression_format == gqe::compression_format::none) {
    // Stored uncompressed: concatenate partition bytes in order to rebuild the contiguous layout.
    size_t offset = 0;
    for (auto const& buffer : source.buffers) {
      if (buffer.empty()) { continue; }
      GQE_CUDA_TRY(cudaMemcpyAsync(static_cast<std::byte*>(out.data()) + offset,
                                   buffer.data(),
                                   buffer.size(),
                                   cudaMemcpyDeviceToDevice,
                                   stream.get()));
      offset += buffer.size();
    }
    return out;
  }

  // Stored compressed: decompress every partition into the contiguous output buffer.
  size_t const num_partitions = source.buffers.size();
  std::vector<uint8_t const*> compressed_ptrs(num_partitions);
  for (size_t ix = 0; ix < num_partitions; ++ix) {
    compressed_ptrs[ix] = reinterpret_cast<uint8_t const*>(source.buffers[ix].data());
  }
  auto const data_type = gqe::compression::get_optimal_nvcomp_data_type(source.element_type.id());
  gqe::compression::decompress_batch(_compression_config,
                                     data_type,
                                     reinterpret_cast<uint8_t*>(out.data()),
                                     compressed_ptrs.data(),
                                     compressed_ptrs.data(),
                                     num_partitions,
                                     source.compression_format,
                                     source.decompression_backend,
                                     stream,
                                     mr);
  return out;
}

// Scalar-only reconstruct ctor (used by the string storage reconstruct path). Initializes the base
// members and leaves the partition buffers empty for the derived class to populate.
template <class Allocator>
compressed_sliced_column_storage<Allocator>::compressed_sliced_column_storage(
  size_t size,
  size_t partition_size,
  cudf::data_type cudf_type,
  gqe::compression::configuration compression_config,
  std::vector<cudf::size_type>&& null_counts,
  allocator_type const& alloc)
  : _cudf_type(cudf_type),
    _null_counts(gqe::storage_rebind_allocator_t<Allocator, cudf::size_type>(alloc)),
    _compression_config(std::move(compression_config)),
    _data_buffer(cudf_type, alloc),
    _null_mask_buffer(cudf::data_type(cudf::type_id::INT32), alloc)
{
  if (partition_size == 0) {
    throw std::invalid_argument("compressed_sliced_column deserialize: partition_size is zero");
  }
  _size           = size;
  _partition_size = partition_size;
  _null_counts.assign(null_counts.begin(), null_counts.end());
}

// Reconstruct string storage from already-loaded compressed partition buffers.
template <bool large_string_mode, class Allocator>
string_compressed_sliced_column_storage<large_string_mode, Allocator>::
  string_compressed_sliced_column_storage(size_t size,
                                          size_t partition_size,
                                          gqe::compression::configuration compression_config,
                                          gqe::compression_format chars_format,
                                          gqe::compression_format offsets_format,
                                          gqe::compression_format null_mask_format,
                                          std::vector<cudf::size_type>&& null_counts,
                                          std::vector<cudf::size_type>&& partition_char_array_sizes,
                                          std::vector<rmm::device_buffer>&& chars_buffers,
                                          std::vector<rmm::device_buffer>&& offset_buffers,
                                          std::vector<rmm::device_buffer>&& null_mask_buffers,
                                          cuda::stream_ref stream,
                                          rmm::device_async_resource_ref mr,
                                          allocator_type const& alloc)
  : base_type(size,
              partition_size,
              cudf::data_type{cudf::type_id::STRING},
              std::move(compression_config),
              std::move(null_counts),
              alloc),
    _offset_buffer(offset_element_type, alloc),
    _partition_char_array_sizes(gqe::storage_rebind_allocator_t<Allocator, cudf::size_type>(alloc))
{
  _partition_char_array_sizes.assign(partition_char_array_sizes.begin(),
                                     partition_char_array_sizes.end());

  // Copy raw device buffers into an allocator-aware buffer_storage and tag its compression
  // metadata.
  auto const populate = [&](buffer_storage& buf,
                            std::vector<rmm::device_buffer>& src,
                            gqe::compression_format format,
                            size_t uncompressed_size) {
    // Free each staging buffer in stream order once its copy is queued, as the fixed-width
    // reconstruct constructor does.
    buf.buffers.reserve(src.size());
    for (auto& dev : src) {
      buf.buffers.emplace_back(dev, stream, mr);
      dev = rmm::device_buffer{};
    }
    buf.compression_format = format;
    buf.compressed_size    = std::accumulate(
      buf.buffers.begin(), buf.buffers.end(), size_t{0}, [](size_t t, auto const& b) {
        return t + b.size();
      });
    buf.uncompressed_size = uncompressed_size;
  };

  // Characters (data) buffer: uncompressed size is the sum of per-partition char-array sizes.
  size_t const chars_uncompressed =
    std::accumulate(_partition_char_array_sizes.begin(),
                    _partition_char_array_sizes.end(),
                    size_t{0},
                    [](size_t t, cudf::size_type v) { return t + static_cast<size_t>(v); });
  populate(this->_data_buffer, chars_buffers, chars_format, chars_uncompressed);

  // Offsets buffer: one offset per row.
  populate(_offset_buffer, offset_buffers, offsets_format, size * sizeof(offsets_type));

  size_t const null_mask_uncompressed =
    null_mask_buffers.empty() ? 0 : null_mask_uncompressed_bytes(size, partition_size);
  populate(this->_null_mask_buffer, null_mask_buffers, null_mask_format, null_mask_uncompressed);
}

template <class Allocator>
typename compressed_sliced_column_storage<Allocator>::recompressed_null_mask
compressed_sliced_column_storage<Allocator>::recompress_null_mask(
  gqe::compression::configuration const& target_config,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref compute_mr,
  rmm::device_async_resource_ref host_compute_mr) const
{
  recompressed_null_mask out;
  if (_null_mask_buffer.buffers.empty()) { return out; }

  size_t const num_rows       = _size;
  size_t const num_partitions = gqe::utility::divide_round_up(num_rows, _partition_size);

  rmm::device_buffer null_raw = decompress_buffer_storage(_null_mask_buffer, stream, compute_mr);
  std::vector<size_t> null_partition_sizes(num_partitions);
  for (size_t i = 0; i < num_partitions; ++i) {
    size_t const row_start  = i * _partition_size;
    size_t const row_count  = std::min(num_rows - row_start, _partition_size);
    null_partition_sizes[i] = gqe::utility::divide_round_up(row_count, 32) * 4;
  }
  out.buffers = compress_contiguous_partitions(target_config,
                                               cudf::data_type(cudf::type_id::INT32),
                                               null_raw,
                                               null_partition_sizes,
                                               out.format,
                                               stream,
                                               compute_mr,
                                               host_compute_mr);
  return out;
}

// Decompress this column's buffers and re-compress them with target_config, returning the resulting
// per-partition device buffers and selected formats. This is allocator-independent and shared by
// recompress() and recompress_into_segment().
template <class Allocator>
typename compressed_sliced_column_storage<Allocator>::recompressed_buffers
compressed_sliced_column_storage<Allocator>::recompute_buffers(
  gqe::compression::configuration const& target_config,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref compute_mr,
  rmm::device_async_resource_ref host_compute_mr) const
{
  size_t const num_rows       = _size;
  size_t const num_partitions = gqe::utility::divide_round_up(num_rows, _partition_size);

  recompressed_buffers out;

  // Data buffer: decompress to a contiguous buffer, then re-partition and compress.
  rmm::device_buffer data_raw = decompress_buffer_storage(_data_buffer, stream, compute_mr);
  std::vector<size_t> data_partition_sizes(num_partitions);
  for (size_t i = 0; i < num_partitions; ++i) {
    size_t const row_start  = i * _partition_size;
    size_t const row_count  = std::min(num_rows - row_start, _partition_size);
    data_partition_sizes[i] = row_count * cudf::size_of(_cudf_type);
  }
  out.data_buffers = compress_contiguous_partitions(target_config,
                                                    _cudf_type,
                                                    data_raw,
                                                    data_partition_sizes,
                                                    out.data_format,
                                                    stream,
                                                    compute_mr,
                                                    host_compute_mr);

  auto null_mask        = recompress_null_mask(target_config, stream, compute_mr, host_compute_mr);
  out.null_mask_buffers = std::move(null_mask.buffers);
  out.null_format       = null_mask.format;

  out.null_counts.assign(_null_counts.begin(), _null_counts.end());
  stream.sync();
  return out;
}

template <class Allocator>
compressed_sliced_column_storage<Allocator> compressed_sliced_column_storage<Allocator>::recompress(
  gqe::compression::configuration const& target_config,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref storage_mr,
  rmm::device_async_resource_ref compute_mr,
  rmm::device_async_resource_ref host_compute_mr) const
{
  auto buffers = recompute_buffers(target_config, stream, compute_mr, host_compute_mr);
  // Reuse this storage's allocator so the result matches its memory kind. Secondary compression is
  // never applied here, so the flag is false.
  allocator_type const alloc(_null_counts.get_allocator());
  return compressed_sliced_column_storage<Allocator>(_size,
                                                     _partition_size,
                                                     _cudf_type,
                                                     target_config,
                                                     buffers.data_format,
                                                     buffers.null_format,
                                                     std::move(buffers.null_counts),
                                                     std::move(buffers.data_buffers),
                                                     std::move(buffers.null_mask_buffers),
                                                     stream,
                                                     storage_mr,
                                                     alloc);
}

template <class Allocator>
compressed_sliced_column_storage<Allocator>*
compressed_sliced_column_storage<Allocator>::recompress_into_segment(
  shared_segment& segment,
  gqe::compression::configuration const& target_config,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref storage_mr,
  rmm::device_async_resource_ref compute_mr,
  rmm::device_async_resource_ref host_compute_mr) const
{
  auto buffers = recompute_buffers(target_config, stream, compute_mr, host_compute_mr);
  allocator_type const alloc(_null_counts.get_allocator());
  return segment.construct<compressed_sliced_column_storage<Allocator>>(
    boost::interprocess::anonymous_instance)(_size,
                                             _partition_size,
                                             _cudf_type,
                                             target_config,
                                             buffers.data_format,
                                             buffers.null_format,
                                             std::move(buffers.null_counts),
                                             std::move(buffers.data_buffers),
                                             std::move(buffers.null_mask_buffers),
                                             stream,
                                             storage_mr,
                                             alloc);
}

// Decompress this string column's character, offset, and null-mask buffers and re-compress them
// with target_config, returning the resulting per-partition device buffers and formats. Shared by
// recompress() and recompress_into_segment().
template <bool large_string_mode, class Allocator>
typename string_compressed_sliced_column_storage<large_string_mode, Allocator>::recompressed_buffers
string_compressed_sliced_column_storage<large_string_mode, Allocator>::recompute_buffers(
  gqe::compression::configuration const& target_config,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref compute_mr,
  rmm::device_async_resource_ref host_compute_mr) const
{
  size_t const num_rows       = this->_size;
  size_t const num_partitions = gqe::utility::divide_round_up(num_rows, this->_partition_size);

  recompressed_buffers out;

  // Characters: partition byte sizes are the per-partition uncompressed char-array sizes.
  rmm::device_buffer chars_raw =
    this->decompress_buffer_storage(this->_data_buffer, stream, compute_mr);
  std::vector<size_t> chars_partition_sizes(num_partitions);
  for (size_t i = 0; i < num_partitions; ++i) {
    chars_partition_sizes[i] = static_cast<size_t>(_partition_char_array_sizes[i]);
  }
  out.chars_buffers = compress_contiguous_partitions(target_config,
                                                     this->_data_buffer.element_type,
                                                     chars_raw,
                                                     chars_partition_sizes,
                                                     out.chars_format,
                                                     stream,
                                                     compute_mr,
                                                     host_compute_mr);

  // Offsets: one offset per row in each partition.
  rmm::device_buffer offsets_raw =
    this->decompress_buffer_storage(_offset_buffer, stream, compute_mr);
  std::vector<size_t> offset_partition_sizes(num_partitions);
  for (size_t i = 0; i < num_partitions; ++i) {
    size_t const row_start    = i * this->_partition_size;
    size_t const row_count    = std::min(num_rows - row_start, this->_partition_size);
    offset_partition_sizes[i] = row_count * sizeof(offsets_type);
  }
  out.offset_buffers = compress_contiguous_partitions(target_config,
                                                      offset_element_type,
                                                      offsets_raw,
                                                      offset_partition_sizes,
                                                      out.offsets_format,
                                                      stream,
                                                      compute_mr,
                                                      host_compute_mr);

  auto null_mask = this->recompress_null_mask(target_config, stream, compute_mr, host_compute_mr);
  out.null_mask_buffers = std::move(null_mask.buffers);
  out.null_format       = null_mask.format;

  out.null_counts.assign(this->_null_counts.begin(), this->_null_counts.end());
  out.char_array_sizes.assign(_partition_char_array_sizes.begin(),
                              _partition_char_array_sizes.end());
  stream.sync();
  return out;
}

template <bool large_string_mode, class Allocator>
string_compressed_sliced_column_storage<large_string_mode, Allocator>
string_compressed_sliced_column_storage<large_string_mode, Allocator>::recompress(
  gqe::compression::configuration const& target_config,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref storage_mr,
  rmm::device_async_resource_ref compute_mr,
  rmm::device_async_resource_ref host_compute_mr) const
{
  auto buffers = recompute_buffers(target_config, stream, compute_mr, host_compute_mr);
  // Reuse this storage's allocator so the result matches its memory kind. Secondary compression is
  // never applied here, so all is_*_secondary flags are false.
  allocator_type const alloc(this->_null_counts.get_allocator());
  return string_compressed_sliced_column_storage<large_string_mode, Allocator>(
    this->_size,
    this->_partition_size,
    target_config,
    buffers.chars_format,
    buffers.offsets_format,
    buffers.null_format,
    std::move(buffers.null_counts),
    std::move(buffers.char_array_sizes),
    std::move(buffers.chars_buffers),
    std::move(buffers.offset_buffers),
    std::move(buffers.null_mask_buffers),
    stream,
    storage_mr,
    alloc);
}

template <bool large_string_mode, class Allocator>
string_compressed_sliced_column_storage<large_string_mode, Allocator>*
string_compressed_sliced_column_storage<large_string_mode, Allocator>::recompress_into_segment(
  shared_segment& segment,
  gqe::compression::configuration const& target_config,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref storage_mr,
  rmm::device_async_resource_ref compute_mr,
  rmm::device_async_resource_ref host_compute_mr) const
{
  auto buffers = recompute_buffers(target_config, stream, compute_mr, host_compute_mr);
  allocator_type const alloc(this->_null_counts.get_allocator());
  return segment.construct<string_compressed_sliced_column_storage<large_string_mode, Allocator>>(
    boost::interprocess::anonymous_instance)(this->_size,
                                             this->_partition_size,
                                             target_config,
                                             buffers.chars_format,
                                             buffers.offsets_format,
                                             buffers.null_format,
                                             std::move(buffers.null_counts),
                                             std::move(buffers.char_array_sizes),
                                             std::move(buffers.chars_buffers),
                                             std::move(buffers.offset_buffers),
                                             std::move(buffers.null_mask_buffers),
                                             stream,
                                             storage_mr,
                                             alloc);
}

template class compressed_sliced_column_storage<std::allocator<std::byte>>;
template class compressed_sliced_column_storage<shared_memory_allocator>;
template class string_compressed_sliced_column_storage<false, std::allocator<std::byte>>;
template class string_compressed_sliced_column_storage<true, std::allocator<std::byte>>;
template class string_compressed_sliced_column_storage<false, shared_memory_allocator>;
template class string_compressed_sliced_column_storage<true, shared_memory_allocator>;

namespace {

// Reconstruct-constructor arguments read from a serialized column file, independent of where the
// resulting storage is built (process-local heap or the shared memory segment). The partition
// payloads are staging buffers in host compute memory. The reconstruct constructors copy them into
// the table's memory and free them.
struct parsed_serialized_column {
  cudf::data_type dtype;
  size_t size;
  size_t partition_size;
  bool is_string;
  bool large_string;
  // Codec each buffer actually holds, read from the header rather than inferred from the active
  // configuration.
  gqe::compression_format data_format;
  gqe::compression_format null_mask_format;
  gqe::compression_format offsets_format;             // string only
  std::vector<cudf::size_type> null_counts;           // empty when there is no null mask
  std::vector<cudf::size_type> partition_char_sizes;  // string only
  std::vector<rmm::device_buffer> data_buffers;       // character buffers for string columns
  std::vector<rmm::device_buffer> null_mask_buffers;
  std::vector<rmm::device_buffer> offset_buffers;  // string only
};

// Parse a serialized column file into reconstruct-constructor arguments. Validates the header and
// every length against the untrusted on-disk data, and reads each partition payload into a buffer
// from `mr`, which must be host-accessible and free in stream order. Shared with both the local and
// the in-segment reconstruction paths.
parsed_serialized_column parse_serialized_column(std::filesystem::path const& file_path,
                                                 cuda::stream_ref stream,
                                                 rmm::device_async_resource_ref mr)
{
  namespace u = gqe::utility;
  std::ifstream file(file_path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("deserialize_from_disk: cannot open '" + file_path.string() + "'");
  }

  // The metadata helpers work on a stream or a message and name no file, so add the path here.
  auto const with_path = [&](auto&& read) {
    try {
      return read();
    } catch (std::invalid_argument const& error) {
      throw std::invalid_argument(std::string(error.what()) + " in '" + file_path.string() + "'");
    }
  };

  auto const metadata = with_path([&] { return u::read_serialized_column_metadata(file); });

  auto const& layout = metadata.layout();
  auto const& data   = metadata.data();
  // Reading an absent submessage yields the default instance, whose arrays are empty. That is safe
  // because every use below is guarded by the corresponding presence flag.
  auto const& null_mask = metadata.null_mask();
  auto const& strings   = metadata.strings();

  auto const dtype     = with_path([&] { return gqe::rpc::deserialize_data_type(layout.type()); });
  bool const is_string = dtype.id() == cudf::type_id::STRING;
  bool const has_null_mask           = metadata.has_null_mask();
  std::int64_t const size_in         = layout.num_rows();
  std::uint64_t const partition_size = layout.partition_size();

  // A string column must carry its offset buffer, so an absent submessage is an incomplete header
  // rather than a non-string column.
  if (is_string && !metadata.has_strings()) {
    throw std::invalid_argument(
      "deserialize_from_disk: STRING column is missing its string buffers in '" +
      file_path.string() + "'");
  }

  // An absent submessage means the buffer does not exist, not that it is uncompressed, so only a
  // present submessage carries a codec name to decode.
  auto const read_format = [&](std::string const& name) {
    return with_path([&] { return gqe::from_string<gqe::compression_format>(name); });
  };
  auto const data_format = read_format(data.compression_format());
  auto const null_mask_format =
    has_null_mask ? read_format(null_mask.compression_format()) : gqe::compression_format::none;
  auto const offsets_format =
    is_string ? read_format(strings.offsets_compression_format()) : gqe::compression_format::none;

  if (size_in < 0) {
    throw std::invalid_argument("deserialize_from_disk: negative column size " +
                                std::to_string(size_in) + " in '" + file_path.string() + "'");
  }
  if (partition_size == 0) {
    throw std::invalid_argument("deserialize_from_disk: zero partition_size in '" +
                                file_path.string() + "'");
  }

  auto const num_partitions = static_cast<std::size_t>(data.partition_sizes_size());
  if (auto const expected_num_partitions =
        gqe::utility::divide_round_up(static_cast<std::uint64_t>(size_in), partition_size);
      num_partitions != expected_num_partitions) {
    throw std::invalid_argument(
      "deserialize_from_disk: partition count " + std::to_string(num_partitions) +
      " does not match ceil(size / partition_size) = " + std::to_string(expected_num_partitions) +
      " in '" + file_path.string() + "'");
  }

  // Every per-partition array must carry exactly one entry per partition.
  auto const require_len = [&](google::protobuf::RepeatedField<std::int32_t> const& arr,
                               const char* name) {
    if (static_cast<std::size_t>(arr.size()) != num_partitions) {
      throw std::invalid_argument("deserialize_from_disk: '" + std::string(name) + "' has " +
                                  std::to_string(arr.size()) + " entries, expected " +
                                  std::to_string(num_partitions) + " in '" + file_path.string() +
                                  "'");
    }
  };
  if (has_null_mask) {
    require_len(null_mask.partition_sizes(), "null_mask.partition_sizes");
    require_len(null_mask.null_counts(), "null_mask.null_counts");
  }
  if (is_string) {
    require_len(strings.offset_partition_sizes(), "strings.offset_partition_sizes");
    require_len(strings.char_array_sizes(), "strings.char_array_sizes");
  }

  auto const& data_size_bytes   = data.partition_sizes();
  auto const& null_size_bytes   = null_mask.partition_sizes();
  auto const& null_count_values = null_mask.null_counts();
  auto const& offset_size_bytes = strings.offset_partition_sizes();
  auto const& char_array_sizes  = strings.char_array_sizes();

  // Allocate every payload first, so one synchronization makes all of the stream-ordered buffers
  // usable on the host.
  auto const allocate_payload = [&](std::int32_t nbytes) {
    return rmm::device_buffer(static_cast<size_t>(std::max(nbytes, std::int32_t{0})), stream, mr);
  };
  std::vector<cudf::size_type> null_counts;
  std::vector<rmm::device_buffer> data_buffers;
  std::vector<rmm::device_buffer> null_mask_buffers;
  std::vector<rmm::device_buffer> offset_buffers;
  data_buffers.reserve(num_partitions);
  for (size_t i = 0; i < num_partitions; ++i) {
    data_buffers.push_back(allocate_payload(data_size_bytes[i]));
  }
  if (has_null_mask) {
    null_counts.resize(num_partitions);
    null_mask_buffers.reserve(num_partitions);
    for (size_t i = 0; i < num_partitions; ++i) {
      null_counts[i] = static_cast<cudf::size_type>(null_count_values[i]);
      null_mask_buffers.push_back(allocate_payload(null_size_bytes[i]));
    }
  }
  // Offset partition payloads follow the chars and null-mask payloads for string columns.
  if (is_string) {
    offset_buffers.reserve(num_partitions);
    for (size_t i = 0; i < num_partitions; ++i) {
      offset_buffers.push_back(allocate_payload(offset_size_bytes[i]));
    }
  }
  stream.sync();

  // Read the payloads in file order, straight into the buffers.
  auto const read_payloads = [&](std::vector<rmm::device_buffer>& buffers) {
    for (auto& buffer : buffers) {
      if (buffer.is_empty()) { continue; }
      auto const nbytes = static_cast<std::streamsize>(buffer.size());
      file.read(static_cast<char*>(buffer.data()), nbytes);
      if (file.gcount() != nbytes) {
        throw std::invalid_argument(
          "deserialize_from_disk: truncated partition payload (expected " + std::to_string(nbytes) +
          " bytes) in '" + file_path.string() + "'");
      }
    }
  };
  read_payloads(data_buffers);
  read_payloads(null_mask_buffers);
  read_payloads(offset_buffers);

  if (file.fail()) {
    throw std::runtime_error("deserialize_from_disk: read error for '" + file_path.string() + "'");
  }

  std::vector<cudf::size_type> partition_char_sizes;
  if (is_string) {
    partition_char_sizes.resize(num_partitions);
    for (size_t i = 0; i < num_partitions; ++i) {
      partition_char_sizes[i] = static_cast<cudf::size_type>(char_array_sizes[i]);
    }
  }

  return parsed_serialized_column{.dtype                = dtype,
                                  .size                 = static_cast<size_t>(size_in),
                                  .partition_size       = static_cast<size_t>(partition_size),
                                  .is_string            = is_string,
                                  .large_string         = strings.large_offsets(),
                                  .data_format          = data_format,
                                  .null_mask_format     = null_mask_format,
                                  .offsets_format       = offsets_format,
                                  .null_counts          = std::move(null_counts),
                                  .partition_char_sizes = std::move(partition_char_sizes),
                                  .data_buffers         = std::move(data_buffers),
                                  .null_mask_buffers    = std::move(null_mask_buffers),
                                  .offset_buffers       = std::move(offset_buffers)};
}

/**
 * @brief Build a process-local string column from a parsed snapshot, consuming @p parsed.
 *
 * @tparam large_string_mode Whether the column uses 64-bit character offsets.
 */
template <bool large_string_mode>
[[nodiscard]] std::unique_ptr<compressed_sliced_column_interface> make_local_string_column(
  parsed_serialized_column&& parsed,
  gqe::compression::configuration const& compression_config,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  return std::make_unique<string_compressed_sliced_column<large_string_mode>>(
    parsed.size,
    parsed.partition_size,
    compression_config,
    parsed.data_format,
    parsed.offsets_format,
    parsed.null_mask_format,
    std::move(parsed.null_counts),
    std::move(parsed.partition_char_sizes),
    std::move(parsed.data_buffers),
    std::move(parsed.offset_buffers),
    std::move(parsed.null_mask_buffers),
    stream,
    mr);
}

}  // namespace

std::unique_ptr<compressed_sliced_column_interface> compressed_sliced_column::deserialize_from_disk(
  std::filesystem::path const& file_path,
  std::string const& column_name,
  gqe::compression::configuration const& compression_config,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref storage_mr,
  rmm::device_async_resource_ref compute_mr,
  rmm::device_async_resource_ref host_compute_mr)
{
  parsed_serialized_column parsed = parse_serialized_column(file_path, stream, host_compute_mr);

  std::unique_ptr<compressed_sliced_column_interface> result;
  if (parsed.is_string) {
    result = parsed.large_string ? make_local_string_column<true>(
                                     std::move(parsed), compression_config, stream, storage_mr)
                                 : make_local_string_column<false>(
                                     std::move(parsed), compression_config, stream, storage_mr);
  } else {
    result = std::make_unique<compressed_sliced_column>(parsed.size,
                                                        parsed.partition_size,
                                                        parsed.dtype,
                                                        compression_config,
                                                        parsed.data_format,
                                                        parsed.null_mask_format,
                                                        std::move(parsed.null_counts),
                                                        std::move(parsed.data_buffers),
                                                        std::move(parsed.null_mask_buffers),
                                                        stream,
                                                        storage_mr);
  }

  // Secondary-compression on load: if the run enables a secondary codec, re-encode the loaded
  // (primary) column with it and keep whichever representation is smaller (subject to thresholds).
  if (compression_config.secondary_compression_format != gqe::compression_format::none) {
    gqe::compression::configuration secondary_config = compression_config;
    secondary_config.primary_compression_format   = compression_config.secondary_compression_format;
    secondary_config.secondary_compression_format = gqe::compression_format::none;

    auto recompressed =
      result->recompress_buffers(secondary_config, stream, storage_mr, compute_mr, host_compute_mr);
    double const primary_ratio   = result->get_compression_ratio();
    double const secondary_ratio = recompressed->get_compression_ratio();
    bool const secondary_passes =
      secondary_ratio > compression_config.secondary_compression_ratio_threshold;
    bool const secondary_better =
      secondary_ratio >
      (primary_ratio * compression_config.secondary_compression_multiplier_threshold);
    bool const keep_secondary = secondary_passes && secondary_better;
    GQE_LOG_TRACE(
      "deserialize recompress: column='{}' primary_ratio={:.4f} secondary_ratio={:.4f} "
      "ratio_threshold={:.4f} multiplier_threshold={:.4f} passes={} better={} -> kept {}",
      column_name,
      primary_ratio,
      secondary_ratio,
      compression_config.secondary_compression_ratio_threshold,
      compression_config.secondary_compression_multiplier_threshold,
      secondary_passes,
      secondary_better,
      keep_secondary ? "secondary" : "primary");
    if (keep_secondary) {
      result->deallocate(stream, storage_mr);
      return recompressed;
    }
    recompressed->deallocate(stream, storage_mr);
  }
  return result;
}

deserialized_column_storage deserialize_column_into_segment(
  shared_segment& segment,
  shared_memory_allocator const& alloc,
  std::filesystem::path const& file_path,
  gqe::compression::configuration const& compression_config,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref storage_mr,
  rmm::device_async_resource_ref host_compute_mr)
{
  parsed_serialized_column parsed = parse_serialized_column(file_path, stream, host_compute_mr);
  auto const num_rows             = static_cast<int64_t>(parsed.size);

  // This reconstructs the column in its on-disk (primary) codec. Secondary-compression on load for
  // shared tables is applied by the caller (shared_in_memory_table::deserialize_table_from_disk),
  // which recompresses the built segment storage and keeps whichever representation wins.

  // `storage_mr` must be segment-backed so the partition payloads live in the segment.
  if (parsed.is_string) {
    if (parsed.large_string) {
      using storage_t = shared_string_compressed_sliced_column_storage<true>;
      auto* storage   = segment.construct<storage_t>(boost::interprocess::anonymous_instance)(
        parsed.size,
        parsed.partition_size,
        compression_config,
        parsed.data_format,
        parsed.offsets_format,
        parsed.null_mask_format,
        std::move(parsed.null_counts),
        std::move(parsed.partition_char_sizes),
        std::move(parsed.data_buffers),
        std::move(parsed.offset_buffers),
        std::move(parsed.null_mask_buffers),
        stream,
        storage_mr,
        alloc);
      return {column_storage_handle(column_layout::large_string_compressed_sliced,
                                    segment.get_handle_from_address(storage)),
              num_rows};
    }
    using storage_t = shared_string_compressed_sliced_column_storage<false>;
    auto* storage   = segment.construct<storage_t>(boost::interprocess::anonymous_instance)(
      parsed.size,
      parsed.partition_size,
      compression_config,
      parsed.data_format,
      parsed.offsets_format,
      parsed.null_mask_format,
      std::move(parsed.null_counts),
      std::move(parsed.partition_char_sizes),
      std::move(parsed.data_buffers),
      std::move(parsed.offset_buffers),
      std::move(parsed.null_mask_buffers),
      stream,
      storage_mr,
      alloc);
    return {column_storage_handle(column_layout::string_compressed_sliced,
                                  segment.get_handle_from_address(storage)),
            num_rows};
  }

  using storage_t = shared_compressed_sliced_column_storage;
  auto* storage   = segment.construct<storage_t>(boost::interprocess::anonymous_instance)(
    parsed.size,
    parsed.partition_size,
    parsed.dtype,
    compression_config,
    parsed.data_format,
    parsed.null_mask_format,
    std::move(parsed.null_counts),
    std::move(parsed.data_buffers),
    std::move(parsed.null_mask_buffers),
    stream,
    storage_mr,
    alloc);
  return {column_storage_handle(column_layout::compressed_sliced,
                                segment.get_handle_from_address(storage)),
          num_rows};
}

}  // namespace storage
}  // namespace gqe
