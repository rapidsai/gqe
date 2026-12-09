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

#include <gqe/qep/state.hpp>
#include <gqe/query_context.hpp>

#include <cuda/stream>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace gqe {
namespace qep {

namespace detail {
struct bloom_filter_impl;
}  // namespace detail

/**
 * @brief Owned CuCo Bloom filter carried between QEP build and probe tasks.
 *
 * The build task inserts key rows into this state and emits it from `fold_task::finalize` as
 * `state_kind::bloom_filter`. The probe task receives that handle in
 * `stateful_transform_task::initialize`.
 *
 * `add` and `add_if` may run concurrently on several streams. Inserts use CuCo device atomics
 * (`cuda::thread_scope_device`), so this object takes no host lock.
 *
 * CuCo hashes each key row from its column values as it iterates, so no hash column is
 * materialized. The filter uses the default cuCollections sectorized policy, with 32-byte blocks
 * and eight fingerprint bits.
 *
 * Filter capacity is a byte budget, the same convention `mark_join` uses. It is not a key count.
 * Nothing in this path estimates build cardinality. A larger budget lowers the false-positive rate
 * for a given number of inserted keys.
 *
 * # Key Types
 *
 * The key column types are fixed at construction and must be numeric or chrono types. The hash
 * depends on the element type, so the same value in an `INT32` and an `INT64` column hashes
 * differently, and testing keys of another type would report inserted rows as absent. Every insert
 * and membership test therefore requires keys of exactly these types, and checks them on the host
 * before launching any kernel.
 *
 * # Null Keys
 *
 * A key row is null when any of its key columns is null at that row. The filter fixes its null
 * semantics at construction, so that build and probe cannot disagree.
 *
 * - `cudf::null_equality::UNEQUAL` follows SQL equality. Inserts reject null key rows, and
 *   membership tests report them as absent. A null key can never match, so rejecting it costs no
 *   result rows and keeps it from occupying filter bits.
 * - `cudf::null_equality::EQUAL` treats nulls as equal to each other. Each null key column hashes
 *   to a fixed value regardless of the bytes stored under the null, so a null key row is a member
 *   if any row with nulls in the same key columns and equal remaining keys was inserted.
 *
 * Inputs without nulls take the same unpredicated path under either setting.
 *
 * # Synchronization
 *
 * `add`, `add_if`, `contains`, and `contains_if` only enqueue work on the given stream and never
 * block the host. A `cudf::table_device_view` of the keys would synchronize the stream on every
 * call. Instead, one-thread kernels write the key columns' descriptors into a scratch buffer from
 * `mr`, eight per launch, because launch parameters have a fixed size.
 *
 * # Stream Lifetime
 *
 * The filter storage is freed on the stream it was allocated on, when the last handle is released.
 * A probe reads it from its own stream, but the `state_kind::bloom_filter` slot records no
 * deallocation streams, so `order_deallocation_after_stream_use` cannot order that free after the
 * probe's kernels. Like `keyed_accumulator`, the filter relies on the executor synchronizing every
 * stream that used it before releasing the last handle.
 *
 * The filter does not retain its allocation stream's `query_stream` either. It relies on remaining
 * QEP-owned and being destroyed before the corresponding `query_context`, and must retain the
 * capability, and record it for deallocation ordering, if it is ever allowed to escape that scope.
 *
 * Serialization and deserialization for multi-GPU and multi-node execution is deferred.
 */
class bloom_filter_state {
 public:
  /**
   * @brief Construct an empty Bloom filter occupying at most `filter_bytes` of device memory.
   *
   * @param[in] filter_bytes Byte budget for the filter storage. Rounded down to a whole number of
   *   filter blocks, and up to at least one block.
   * @param[in] key_types Key column types in hash-combine order, as described in `# Key Types`.
   * @param[in] null_equality Whether null keys compare equal, as described in `# Null Keys`.
   * @param[in] stream_handle CUDA stream lifetime capability, used for filter allocation.
   * @param[in] mr Device memory resource used for the CuCo filter storage.
   *
   * @throws std::invalid_argument If `key_types` is empty or contains an unsupported type.
   */
  explicit bloom_filter_state(
    std::size_t filter_bytes,
    std::vector<cudf::data_type> key_types,
    cudf::null_equality null_equality,
    query_stream const& stream_handle = query_stream::default_stream(),
    rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

  ~bloom_filter_state();

  // Always shared through `bloom_filter_handle`, so neither copied nor moved. Without moves,
  // `_impl` is never null.
  bloom_filter_state(bloom_filter_state const&)            = delete;
  bloom_filter_state& operator=(bloom_filter_state const&) = delete;
  bloom_filter_state(bloom_filter_state&&)                 = delete;
  bloom_filter_state& operator=(bloom_filter_state&&)      = delete;

  /**
   * @brief Insert every key row into the filter, subject to the null semantics.
   *
   * @param[in] keys Key columns in hash-combine order, of the types in `key_types()`.
   * @param[in] stream CUDA stream.
   * @param[in] mr Device memory resource used for temporary allocations.
   *
   * @throws std::invalid_argument If the key column types differ from `key_types()`.
   */
  void add(cudf::table_view keys, cuda::stream_ref stream, rmm::device_async_resource_ref mr);

  /**
   * @brief Insert the key rows that `mask` selects, subject to the null semantics.
   *
   * @param[in] keys Key columns in hash-combine order, of the types in `key_types()`.
   * @param[in] mask Device BOOL8 values, one entry per row. `true` selects the row.
   * @param[in] stream CUDA stream.
   * @param[in] mr Device memory resource used for temporary allocations.
   *
   * @throws std::invalid_argument If the key column types differ from `key_types()`.
   */
  void add_if(cudf::table_view keys,
              bool const* mask,
              cuda::stream_ref stream,
              rmm::device_async_resource_ref mr);

  /**
   * @brief Test membership for every key row.
   *
   * Writes one BOOL8-compatible result per row to `output_begin`, which is `true` if the
   * fingerprint may be present. False positives are possible. False negatives are not.
   *
   * @param[in] keys Key columns in hash-combine order, of the types in `key_types()`.
   * @param[out] output_begin Device BOOL8 output, one entry per row.
   * @param[in] stream CUDA stream.
   * @param[in] mr Device memory resource used for temporary allocations.
   *
   * @throws std::invalid_argument If the key column types differ from `key_types()`.
   */
  void contains(cudf::table_view keys,
                bool* output_begin,
                cuda::stream_ref stream,
                rmm::device_async_resource_ref mr) const;

  /**
   * @brief Test membership for the key rows that `mask` selects.
   *
   * Writes one BOOL8-compatible result per row to `output_begin`: `false` where `mask` rejects the
   * row, and otherwise the result `contains` would give. Rows the mask rejects are neither hashed
   * nor looked up.
   *
   * @param[in] keys Key columns in hash-combine order, of the types in `key_types()`.
   * @param[in] mask Device BOOL8 values, one entry per row. `true` selects the row.
   * @param[out] output_begin Device BOOL8 output, one entry per row.
   * @param[in] stream CUDA stream.
   * @param[in] mr Device memory resource used for temporary allocations.
   *
   * @throws std::invalid_argument If the key column types differ from `key_types()`.
   */
  void contains_if(cudf::table_view keys,
                   bool const* mask,
                   bool* output_begin,
                   cuda::stream_ref stream,
                   rmm::device_async_resource_ref mr) const;

  /**
   * @brief Return the key column types fixed at construction, in hash-combine order.
   */
  [[nodiscard]] std::span<cudf::data_type const> key_types() const noexcept { return _key_types; }

  /**
   * @brief Return the null semantics fixed at construction.
   */
  [[nodiscard]] cudf::null_equality null_equality() const noexcept { return _null_equality; }

 private:
  void validate_keys(cudf::table_view keys, char const* operation) const;

  std::vector<cudf::data_type> _key_types;
  cudf::null_equality _null_equality;
  std::unique_ptr<detail::bloom_filter_impl> _impl;
};

/**
 * @brief Whether `type` is supported as a Bloom filter key column.
 *
 * The filter hashes numeric and chrono values. A caller that decides whether to place a filter
 * checks its key types here, because `bloom_filter_state` rejects any other type at construction.
 *
 * @param[in] type Key column type.
 *
 * @return `true` if `type` is a numeric or chrono type.
 */
[[nodiscard]] bool is_bloom_filter_key_type(cudf::data_type type) noexcept;

/**
 * @brief Build a shared Bloom-filter state ready for insertion.
 *
 * @param[in] filter_bytes Byte budget for the filter storage.
 * @param[in] key_types Key column types in hash-combine order.
 * @param[in] null_equality Whether null keys compare equal.
 * @param[in] stream_handle CUDA stream lifetime capability, used for filter allocation.
 * @param[in] mr Device memory resource used for the CuCo filter storage.
 *
 * @return Shared ownership of a newly constructed `bloom_filter_state`.
 */
[[nodiscard]] std::shared_ptr<bloom_filter_state> make_bloom_filter(
  std::size_t filter_bytes,
  std::vector<cudf::data_type> key_types,
  cudf::null_equality null_equality,
  query_stream const& stream_handle = query_stream::default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace qep
}  // namespace gqe
