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

#include <gqe/qep/task.hpp>

#include <cudf/types.hpp>

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

namespace gqe {
namespace qep {

/**
 * @brief Build a Bloom filter from join-key columns (`fold_task`).
 *
 * Consumes a stream of logical relations, inserts the key rows that each chunk's valid mask
 * selects into one `bloom_filter_state`, and emits `[state_kind::bloom_filter]` from `finalize`.
 * Only the key columns are materialized. A row whose valid-mask entry is false or null is rejected.
 *
 * This is a pipeline breaker. The probe side must wait for `finalize` before using the filter.
 *
 * `next` may run concurrently. The executor orders `initialize` before every `next`, and every
 * `next` before `finalize`.
 *
 * The key types and the byte budget are fixed at construction. `next` throws for a chunk whose key
 * columns have other types. `initialize` allocates the filter from `filter_bytes` before any chunk
 * is seen, so the budget cannot adapt to the number of keys inserted. Hashing, key types, and null
 * semantics are described on `bloom_filter_state`.
 */
class bloom_filter_build_task : public fold_task {
 public:
  /**
   * @brief Construct a Bloom-filter build task.
   *
   * @param[in] key_indices Data-column indices of the build-side join keys.
   * @param[in] key_types Types of the key columns, one per entry of `key_indices`. Each must
   *   satisfy `is_bloom_filter_key_type`.
   * @param[in] filter_bytes Byte budget for the filter storage, forwarded to
   *   `make_bloom_filter`. Must be at least 1.
   * @param[in] null_equality Whether null keys compare equal. Pass the null equality of the join
   *   that the filter serves.
   */
  bloom_filter_build_task(std::vector<cudf::size_type> key_indices,
                          std::vector<cudf::data_type> key_types,
                          std::size_t filter_bytes,
                          cudf::null_equality null_equality = cudf::null_equality::UNEQUAL);

  /** @brief Whether the filter's null keys compare equal. */
  [[nodiscard]] cudf::null_equality null_equality() const noexcept { return _null_equality; }

  /**
   * @copydoc gqe::qep::fold_task::initialize
   */
  [[nodiscard]] state_container initialize(
    context_reference ctx_ref,
    query_stream const& stream_handle = query_stream::default_stream(),
    rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref()) const override;

  /**
   * @copydoc gqe::qep::fold_task::next
   */
  void next(
    state_container_view inputs,
    state_container_view accumulator,
    context_reference ctx_ref,
    query_stream const& stream_handle = query_stream::default_stream(),
    rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref()) const override;

  /**
   * @copydoc gqe::qep::fold_task::finalize
   */
  [[nodiscard]] state_container finalize(
    state_container&& accumulator,
    context_reference ctx_ref,
    query_stream const& stream_handle = query_stream::default_stream(),
    rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref()) const override;

  /**
   * @copydoc gqe::qep::task::clone
   */
  [[nodiscard]] std::unique_ptr<task> clone() const override;

 private:
  std::vector<cudf::size_type> _key_indices;
  std::vector<cudf::data_type> _key_types;
  std::size_t _filter_bytes;
  cudf::null_equality _null_equality;
};

/**
 * @brief Probe a Bloom filter and emit a masked table (`stateful_transform_task`).
 *
 * `initialize` receives the `[state_kind::bloom_filter]` produced by
 * `bloom_filter_build_task::finalize`. Each `next` call materializes only the configured
 * probe-side key columns, tests each row against the filter, and emits `[valid_mask, columns...]`.
 * Every input column state, plain or indirect, passes through unchanged.
 *
 * A row is selected when the filter may contain its key and, if the input has a valid mask, its
 * valid-mask entry is true. A null or false valid-mask entry stays rejected, as in `filter_task`.
 * The output valid mask has no null entries.
 *
 * Key types and null semantics come from the filter. `next` throws for a chunk whose key column
 * types differ from the filter's, as the hash join probe tasks do. The default `finalize` destroys
 * the accumulator, and the probe emits only from `next`.
 */
class bloom_filter_probe_task : public stateful_transform_task {
 public:
  /**
   * @brief Construct a Bloom-filter probe task.
   *
   * @param[in] key_indices Data-column indices of the probe-side join keys.
   */
  explicit bloom_filter_probe_task(std::vector<cudf::size_type> key_indices);

  /**
   * @copydoc gqe::qep::stateful_transform_task::initialize
   */
  [[nodiscard]] state_container initialize(
    state_container_view inputs,
    context_reference ctx_ref,
    query_stream const& stream_handle = query_stream::default_stream(),
    rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref()) const override;

  /**
   * @copydoc gqe::qep::stateful_transform_task::next
   */
  [[nodiscard]] std::optional<state_container> next(
    state_container_view inputs,
    state_container_view accumulator,
    context_reference ctx_ref,
    query_stream const& stream_handle = query_stream::default_stream(),
    rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref()) const override;

  /**
   * @copydoc gqe::qep::task::clone
   */
  [[nodiscard]] std::unique_ptr<task> clone() const override;

 private:
  std::vector<cudf::size_type> _key_indices;
};

}  // namespace qep
}  // namespace gqe
