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

#include "bloom_filter.cuh"

#include <gqe/utility/error.hpp>
#include <gqe/utility/kernel_fusion_helpers.hpp>

#include <cuda/std/array>
#include <cudf/detail/iterator.cuh>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/traits.hpp>
#include <rmm/device_buffer.hpp>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gqe {
namespace qep {
namespace {

/** @brief Descriptors per `store_keys_kernel` launch, whose parameters have a fixed size. */
constexpr cudf::size_type key_columns_per_launch = 8;

/** @brief Up to `key_columns_per_launch` key column descriptors, passed by value to a kernel. */
struct key_column_batch {
  cuda::std::array<detail::bloom_filter_key_column, key_columns_per_launch> columns;  ///< Columns.

  cudf::size_type num_columns;  ///< Number of leading entries of `columns` in use.
};

/** @brief Describe `column`, which the caller has checked is a key column. */
[[nodiscard]] detail::bloom_filter_key_column describe(cudf::column_view const& column)
{
  return detail::bloom_filter_key_column{
    .type      = column.type(),
    .head      = column.head(),
    .null_mask = column.has_nulls() ? column.null_mask() : nullptr,
    .offset    = column.offset()};
}

__global__ void store_keys_kernel(key_column_batch batch, detail::bloom_filter_key_column* out)
{
  for (cudf::size_type i = 0; i < batch.num_columns; ++i) {
    out[i] = batch.columns[i];
  }
}

/** @brief Key column descriptors in device memory, and the allocation that holds them. */
struct stored_keys {
  rmm::device_buffer storage;      ///< Holds the descriptors `keys` points to.
  detail::bloom_filter_keys keys;  ///< The descriptors, for the kernels.
};

/** @brief Copy the descriptors of `keys` to a device allocation from `mr`, in stream order. */
[[nodiscard]] stored_keys store_keys(cudf::table_view keys,
                                     cuda::stream_ref stream,
                                     rmm::device_async_resource_ref mr)
{
  auto const num_columns = keys.num_columns();
  rmm::device_buffer storage(
    static_cast<std::size_t>(num_columns) * sizeof(detail::bloom_filter_key_column), stream, mr);
  auto* const columns = static_cast<detail::bloom_filter_key_column*>(storage.data());
  for (cudf::size_type first = 0; first < num_columns; first += key_columns_per_launch) {
    key_column_batch batch{};
    batch.num_columns = std::min(key_columns_per_launch, num_columns - first);
    for (cudf::size_type i = 0; i < batch.num_columns; ++i) {
      batch.columns[i] = describe(keys.column(first + i));
    }
    store_keys_kernel<<<1, 1, 0, stream.get()>>>(batch, columns + first);
    GQE_CUDA_TRY(cudaPeekAtLastError());
  }
  return stored_keys{
    .storage = std::move(storage),
    .keys    = detail::bloom_filter_keys{.columns = columns, .num_columns = num_columns}};
}

[[nodiscard]] auto make_row_iterator(detail::bloom_filter_keys keys)
{
  return cudf::detail::make_counting_transform_iterator(0, detail::bloom_filter_row_hasher{keys});
}

[[nodiscard]] std::vector<cudf::data_type> validate_key_types(
  std::vector<cudf::data_type> key_types)
{
  GQE_EXPECTS(!key_types.empty(),
              "bloom_filter_state: at least one key type is required",
              std::invalid_argument);
  // The device hasher traps on any other type, which would leave the CUDA context unusable.
  GQE_EXPECTS(std::ranges::all_of(key_types, is_bloom_filter_key_type),
              "bloom_filter_state: key types must be numeric or chrono types",
              std::invalid_argument);
  return key_types;
}

/**
 * @brief Whether null key rows must be rejected for an operation on `keys`.
 */
[[nodiscard]] bool is_null_key_rejected(cudf::table_view keys, cudf::null_equality null_equality)
{
  return null_equality == cudf::null_equality::UNEQUAL && cudf::has_nulls(keys);
}

}  // namespace

namespace detail {

void bloom_filter_impl::add(cudf::table_view keys,
                            bool const* mask,
                            cudf::null_equality null_equality,
                            cuda::stream_ref stream,
                            rmm::device_async_resource_ref mr)
{
  if (keys.num_rows() == 0) { return; }

  auto const stored = store_keys(keys, stream, mr);
  auto const first  = make_row_iterator(stored.keys);
  auto const last   = first + keys.num_rows();
  if (is_null_key_rejected(keys, null_equality)) {
    filter.add_if_async(first,
                        last,
                        thrust::counting_iterator<cudf::size_type>{0},
                        bloom_filter_row_predicate{stored.keys, mask},
                        stream.get());
  } else if (mask != nullptr) {
    filter.add_if_async(first, last, mask, gqe::utility::identity_pred{}, stream.get());
  } else {
    filter.add_async(first, last, stream.get());
  }
}

void bloom_filter_impl::contains(cudf::table_view keys,
                                 bool const* mask,
                                 cudf::null_equality null_equality,
                                 bool* output_begin,
                                 cuda::stream_ref stream,
                                 rmm::device_async_resource_ref mr) const
{
  if (keys.num_rows() == 0) { return; }

  auto const stored = store_keys(keys, stream, mr);
  auto const first  = make_row_iterator(stored.keys);
  auto const last   = first + keys.num_rows();
  // CuCo writes `false` for every row the predicate rejects, without hashing it.
  if (is_null_key_rejected(keys, null_equality)) {
    filter.contains_if_async(first,
                             last,
                             thrust::counting_iterator<cudf::size_type>{0},
                             bloom_filter_row_predicate{stored.keys, mask},
                             output_begin,
                             stream.get());
  } else if (mask != nullptr) {
    filter.contains_if_async(
      first, last, mask, gqe::utility::identity_pred{}, output_begin, stream.get());
  } else {
    filter.contains_async(first, last, output_begin, stream.get());
  }
}

}  // namespace detail

bloom_filter_state::bloom_filter_state(std::size_t filter_bytes,
                                       std::vector<cudf::data_type> key_types,
                                       cudf::null_equality null_equality,
                                       query_stream const& stream_handle,
                                       rmm::device_async_resource_ref mr)
  : _key_types{validate_key_types(std::move(key_types))},
    _null_equality{null_equality},
    _impl{std::make_unique<detail::bloom_filter_impl>(filter_bytes, stream_handle.ref(), mr)}
{
}

bloom_filter_state::~bloom_filter_state() = default;

void bloom_filter_state::validate_keys(cudf::table_view keys, char const* operation) const
{
  // Keys of a supported type other than the filter's hash differently, so every inserted key would
  // test as absent.
  GQE_EXPECTS(std::equal(keys.begin(),
                         keys.end(),
                         _key_types.begin(),
                         _key_types.end(),
                         [](cudf::column_view const& column, cudf::data_type type) {
                           return column.type() == type;
                         }),
              std::string{"bloom_filter_state::"} + operation +
                ": key column types differ from the filter's key types",
              std::invalid_argument);
}

void bloom_filter_state::add(cudf::table_view keys,
                             cuda::stream_ref stream,
                             rmm::device_async_resource_ref mr)
{
  validate_keys(keys, "add");
  _impl->add(keys, nullptr, _null_equality, stream, mr);
}

void bloom_filter_state::add_if(cudf::table_view keys,
                                bool const* mask,
                                cuda::stream_ref stream,
                                rmm::device_async_resource_ref mr)
{
  validate_keys(keys, "add_if");
  GQE_EXPECTS(mask != nullptr || keys.num_rows() == 0,
              "bloom_filter_state::add_if: mask must not be null for a non-empty range",
              std::invalid_argument);
  _impl->add(keys, mask, _null_equality, stream, mr);
}

void bloom_filter_state::contains(cudf::table_view keys,
                                  bool* output_begin,
                                  cuda::stream_ref stream,
                                  rmm::device_async_resource_ref mr) const
{
  validate_keys(keys, "contains");
  GQE_EXPECTS(output_begin != nullptr || keys.num_rows() == 0,
              "bloom_filter_state::contains: output_begin must not be null for a non-empty range",
              std::invalid_argument);
  _impl->contains(keys, nullptr, _null_equality, output_begin, stream, mr);
}

void bloom_filter_state::contains_if(cudf::table_view keys,
                                     bool const* mask,
                                     bool* output_begin,
                                     cuda::stream_ref stream,
                                     rmm::device_async_resource_ref mr) const
{
  validate_keys(keys, "contains_if");
  GQE_EXPECTS((mask != nullptr && output_begin != nullptr) || keys.num_rows() == 0,
              "bloom_filter_state::contains_if: mask and output_begin must not be null for a "
              "non-empty range",
              std::invalid_argument);
  _impl->contains(keys, mask, _null_equality, output_begin, stream, mr);
}

bool is_bloom_filter_key_type(cudf::data_type type) noexcept
{
  return cudf::is_numeric(type) || cudf::is_chrono(type);
}

std::shared_ptr<bloom_filter_state> make_bloom_filter(std::size_t filter_bytes,
                                                      std::vector<cudf::data_type> key_types,
                                                      cudf::null_equality null_equality,
                                                      query_stream const& stream_handle,
                                                      rmm::device_async_resource_ref mr)
{
  return std::make_shared<bloom_filter_state>(
    filter_bytes, std::move(key_types), null_equality, stream_handle, mr);
}

}  // namespace qep
}  // namespace gqe
