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

#pragma once

#include <gqe/qep/shapes/bloom_filter.hpp>

#include <cuco/bloom_filter.cuh>
#include <cuco/hash_functions.cuh>
#include <cuco/utility/cuda_thread_scope.cuh>
#include <cuda/std/limits>
#include <cuda/stream>
#include <cudf/hashing/detail/hash_functions.cuh>
#include <cudf/hashing/detail/hashing.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>
#include <rmm/mr/polymorphic_allocator.hpp>
#include <rmm/resource_ref.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace gqe {
namespace qep {
namespace detail {

/**
 * @brief One key column as the Bloom filter kernels read it.
 *
 * Key columns are fixed-width and have no children, so their pointers suffice.
 */
struct bloom_filter_key_column {
  cudf::data_type type;  ///< Element type.

  void const* head;  ///< Data, before `offset` is applied.

  cudf::bitmask_type const* null_mask;  ///< Null when the column has no null elements.

  cudf::size_type offset;  ///< Index of the column's first element in `head`.

  template <typename T>
  [[nodiscard]] __device__ T element(cudf::size_type row) const noexcept
  {
    return static_cast<T const*>(head)[offset + row];
  }

  [[nodiscard]] __device__ bool is_null(cudf::size_type row) const noexcept
  {
    return null_mask != nullptr && !cudf::bit_is_set(null_mask, offset + row);
  }
};

/**
 * @brief The key columns of one key table, as descriptors in device memory.
 *
 * `bloom_filter_state`'s `# Synchronization` explains why kernels write them.
 */
struct bloom_filter_keys {
  bloom_filter_key_column const* columns;  ///< Device array of `num_columns` descriptors.

  cudf::size_type num_columns;  ///< Number of key columns.
};

/**
 * @brief Hash one key element by value.
 *
 * Floating-point keys are normalized first, as cuDF's join hashes are, so that `-0.0` and `0.0`
 * hash equally and every NaN hashes alike. Otherwise a probe key that a join would match could miss
 * the filter. Treating all NaNs as one value can only add false positives.
 */
struct bloom_filter_element_hasher {
  template <typename T>
    requires(cudf::is_numeric<T>())
  __device__ std::uint64_t operator()(bloom_filter_key_column const& column,
                                      cudf::size_type row_index) const noexcept
  {
    return cuco::xxhash_64<T>{}(
      cudf::hashing::detail::normalize_nans_and_zeros(column.element<T>(row_index)));
  }

  template <typename T>
    requires(cudf::is_chrono<T>())
  __device__ std::uint64_t operator()(bloom_filter_key_column const& column,
                                      cudf::size_type row_index) const noexcept
  {
    using rep = typename T::rep;
    if constexpr (cudf::is_timestamp<T>()) {
      return cuco::xxhash_64<rep>{}(column.element<T>(row_index).time_since_epoch().count());
    } else {
      return cuco::xxhash_64<rep>{}(column.element<T>(row_index).count());
    }
  }

  template <typename T>
    requires(!cudf::is_numeric<T>() && !cudf::is_chrono<T>())
  __device__ std::uint64_t operator()(bloom_filter_key_column const&,
                                      cudf::size_type) const noexcept
  {
    CUDF_UNREACHABLE("Unsupported datatype");
  }
};

/**
 * @brief Hash a key row, by its index, into the filter's 64-bit key.
 *
 * CuCo reads its input iterator through this functor, so no row-hash column is materialized.
 *
 * A null element hashes to `null_hash` instead of the bytes stored under it, which are
 * unspecified. Equal key rows therefore hash equally under `cudf::null_equality::EQUAL`.
 */
struct bloom_filter_row_hasher {
  static constexpr std::uint64_t null_hash = cuda::std::numeric_limits<std::uint64_t>::max();

  bloom_filter_keys keys;  ///< The key columns' descriptors in device memory.

  __device__ std::uint64_t operator()(cudf::size_type row_index) const noexcept
  {
    std::uint64_t hash = 0;
    for (cudf::size_type i = 0; i < keys.num_columns; ++i) {
      auto const& column = keys.columns[i];
      auto const element_hash =
        column.is_null(row_index)
          ? null_hash
          : cudf::type_dispatcher(column.type, bloom_filter_element_hasher{}, column, row_index);
      hash = cudf::hashing::detail::hash_combine(hash, element_hash);
    }
    return hash;
  }
};

/**
 * @brief Pass the filter's keys, which are row hashes already, to the policy unchanged.
 */
struct bloom_filter_identity_hash {
  __device__ constexpr std::uint64_t operator()(std::uint64_t hash) const noexcept { return hash; }
};

/**
 * @brief Select the key rows that take part when null key rows must be rejected.
 *
 * Used as the CuCo stencil predicate over row indices. A row is selected when its optional BOOL8
 * `mask` entry is true and none of its key columns is null.
 */
struct bloom_filter_row_predicate {
  bloom_filter_keys keys;  ///< The key columns' descriptors in device memory.

  bool const* mask;  ///< Optional device BOOL8 values. Null selects every row.

  __device__ bool operator()(cudf::size_type index) const noexcept
  {
    if (mask != nullptr && !mask[index]) { return false; }
    for (cudf::size_type i = 0; i < keys.num_columns; ++i) {
      if (keys.columns[i].is_null(index)) { return false; }
    }
    return true;
  }
};

/**
 * @brief CuCo Bloom filter aliases using the sectorized policy.
 *
 * The filter's keys are the row hashes `bloom_filter_row_hasher` computes, which the policy uses
 * as they are. Otherwise the policy is the cuCollections default: a 32-byte block of eight 4-byte
 * words with eight fingerprint bits, one per word. A block spans exactly one 32-byte sector, the
 * granularity at which the memory system moves data, so a probe costs one sector read.
 */
using bloom_filter_policy_type =
  cuco::bloom_filter_policy<std::uint64_t, bloom_filter_identity_hash>;
using bloom_filter_allocator_type = rmm::mr::polymorphic_allocator<cuda::std::byte>;
using bloom_filter_type           = cuco::bloom_filter<std::uint64_t,
                                                       cuco::extent<std::size_t>,
                                                       cuda::thread_scope_device,
                                                       bloom_filter_policy_type,
                                                       bloom_filter_allocator_type>;

/**
 * @brief Number of filter blocks that fit a byte budget, rounded down and at least one.
 *
 * @param[in] filter_bytes Byte budget for the filter storage.
 *
 * @return Block extent for the CuCo filter constructor.
 */
[[nodiscard]] inline cuco::extent<std::size_t> bloom_filter_blocks(std::size_t filter_bytes)
{
  constexpr auto block_bytes =
    sizeof(typename bloom_filter_type::word_type) * bloom_filter_type::words_per_block;
  return cuco::extent<std::size_t>{std::max<std::size_t>(filter_bytes / block_bytes, 1)};
}

/**
 * @brief The CuCo filter behind `bloom_filter_state`, and the inserts and tests that run on it.
 *
 * Each operation selects rows by an optional mask and, under `cudf::null_equality::UNEQUAL`,
 * rejects rows with a null key column. It calls the cheapest CuCo overload that applies: none of
 * the predicates when every row takes part, the mask alone when no null key needs rejecting, and
 * `bloom_filter_row_predicate` otherwise.
 */
struct bloom_filter_impl {
  bloom_filter_impl(std::size_t filter_bytes,
                    cuda::stream_ref stream,
                    rmm::device_async_resource_ref mr)
    : filter{bloom_filter_blocks(filter_bytes),
             cuco::cuda_thread_scope<cuda::thread_scope_device>{},
             bloom_filter_policy_type{},
             bloom_filter_allocator_type{mr},
             stream.get()}
  {
  }

  /**
   * @brief Insert the key rows that `mask` selects, subject to `null_equality`.
   *
   * @param[in] keys Key columns, already checked against the filter's key types.
   * @param[in] mask Optional device BOOL8 values, one entry per row. Null selects every row.
   * @param[in] null_equality The filter's null semantics.
   * @param[in] stream CUDA stream.
   * @param[in] mr Device memory resource used for temporary allocations.
   */
  void add(cudf::table_view keys,
           bool const* mask,
           cudf::null_equality null_equality,
           cuda::stream_ref stream,
           rmm::device_async_resource_ref mr);

  /**
   * @brief Test membership for the key rows that `mask` selects, subject to `null_equality`.
   *
   * Writes `false` for every row that is not selected, without hashing it.
   *
   * @param[in] keys Key columns, already checked against the filter's key types.
   * @param[in] mask Optional device BOOL8 values, one entry per row. Null selects every row.
   * @param[in] null_equality The filter's null semantics.
   * @param[out] output_begin Device BOOL8 output, one entry per row.
   * @param[in] stream CUDA stream.
   * @param[in] mr Device memory resource used for temporary allocations.
   */
  void contains(cudf::table_view keys,
                bool const* mask,
                cudf::null_equality null_equality,
                bool* output_begin,
                cuda::stream_ref stream,
                rmm::device_async_resource_ref mr) const;

  bloom_filter_type filter;  ///< The CuCo filter and its storage.
};

}  // namespace detail
}  // namespace qep
}  // namespace gqe
