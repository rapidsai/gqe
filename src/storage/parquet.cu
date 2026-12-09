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

#include <gqe/storage/parquet.hpp>

#include <gqe/storage/hive_partitioning.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/helpers.hpp>

#include <cuda/stream>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/type_dispatcher.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <thrust/count.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>

#include <numeric>
#include <stdexcept>
#include <string>

namespace {

// This kernel assumes the number of blocks is a multiple of the number of partitions. The behavior
// is undefined if this condition does not satisfy.
template <typename ColumnType>
__global__ void fill_key_column(ColumnType* column,
                                int64_t const* keys,
                                cudf::size_type const* offsets,
                                int num_partitions)
{
  auto const num_blocks_per_partition = gridDim.x / num_partitions;
  auto const partition_idx            = blockIdx.x / num_blocks_per_partition;
  auto const local_block_idx          = blockIdx.x % num_blocks_per_partition;
  auto const key                      = keys[partition_idx];
  auto const offset                   = offsets[partition_idx];
  auto const num_rows                 = offsets[partition_idx + 1] - offsets[partition_idx];

  for (cudf::size_type row_idx = local_block_idx * blockDim.x + threadIdx.x; row_idx < num_rows;
       row_idx += num_blocks_per_partition * blockDim.x) {
    column[offset + row_idx] = key;
  }
}

struct fill_key_column_functor {
  template <typename ColumnType, std::enable_if_t<std::is_integral_v<ColumnType>>* = nullptr>
  void operator()(cudf::mutable_column_view column,
                  int64_t const* keys,
                  cudf::size_type const* offsets,
                  int num_partitions,
                  cuda::stream_ref stream)
  {
    int constexpr target_blocks = 4000;
    int constexpr block_size    = 128;
    int num_blocks = gqe::utility::divide_round_up(target_blocks, num_partitions) * num_partitions;

    fill_key_column<<<num_blocks, block_size, 0, stream.get()>>>(
      column.data<ColumnType>(), keys, offsets, num_partitions);
  }

  template <typename ColumnType, std::enable_if_t<not std::is_integral_v<ColumnType>>* = nullptr>
  void operator()(cudf::mutable_column_view /* column */,
                  int64_t const* /* keys */,
                  cudf::size_type const* /* offsets */,
                  int /* num_partitions */,
                  cuda::stream_ref /* stream */)
  {
    throw std::logic_error("Partition key columns can only have integral types");
  }
};

// Convert a string column to INT8 holding the code of each row's character. Every non-null row must
// be exactly one ASCII character; null rows stay null.
std::unique_ptr<cudf::column> cast_string_to_int(cudf::column_view input,
                                                 cuda::stream_ref stream,
                                                 rmm::device_async_resource_ref mr)
{
  if (input.type() != cudf::data_type(cudf::type_id::STRING)) {
    throw std::invalid_argument("Expected input to have string data type");
  }

  auto const int8_type = cudf::data_type(cudf::type_id::INT8);
  auto const size      = input.size();
  if (size == 0) {
    return cudf::make_numeric_column(int8_type, 0, cudf::mask_state::UNALLOCATED, stream, mr);
  }

  auto output =
    std::make_unique<cudf::column>(int8_type,
                                   size,
                                   rmm::device_buffer{size * cudf::size_of(int8_type), stream, mr},
                                   cudf::copy_bitmask(input, stream, mr),
                                   input.null_count());
  cudf::mutable_column_view output_mutable = *output;

  // One pass over the rows. A null row gets a placeholder byte (its null mask is kept). A row that
  // is not exactly one ASCII byte gets -1, which no valid row can have, and is counted below. The
  // column device view takes care of a sliced input and of 64-bit offsets, and reads the string in
  // place.
  auto const strings = cudf::column_device_view::create(input, stream);
  thrust::transform(rmm::exec_policy_nosync(stream),
                    thrust::make_counting_iterator<cudf::size_type>(0),
                    thrust::make_counting_iterator<cudf::size_type>(size),
                    output_mutable.begin<int8_t>(),
                    [strings = *strings] __device__(cudf::size_type row) -> int8_t {
                      if (strings.is_null(row)) { return 0; }
                      auto const value = strings.element<cudf::string_view>(row);
                      if (value.size_bytes() != 1) { return -1; }
                      return static_cast<int8_t>(*value.data());  // negative if not ASCII
                    });

  auto const num_invalid = thrust::count_if(rmm::exec_policy(stream),
                                            output_mutable.begin<int8_t>(),
                                            output_mutable.end<int8_t>(),
                                            [] __device__(int8_t value) { return value < 0; });
  if (num_invalid != 0) {
    throw std::invalid_argument(
      "Expected each input string to be a single (ASCII) character, but " +
      std::to_string(num_invalid) + " of " + std::to_string(size) +
      " values are empty, longer than one byte or not ASCII");
  }

  return output;
}

}  // namespace

namespace gqe::storage {

[[nodiscard]] std::unique_ptr<cudf::column> cast(cudf::column_view input,
                                                 cudf::data_type type,
                                                 cuda::stream_ref stream,
                                                 rmm::device_async_resource_ref mr)
{
  if (input.type() == cudf::data_type(cudf::type_id::STRING) &&
      type == cudf::data_type(cudf::type_id::INT8)) {
    return cast_string_to_int(input, stream, mr);
  } else {
    return cudf::cast(input, type, stream, mr);
  }
}

std::unique_ptr<cudf::column> construct_partition_key_column(cudf::data_type dtype,
                                                             std::vector<int64_t> keys,
                                                             std::vector<cudf::size_type> num_rows,
                                                             cuda::stream_ref stream,
                                                             rmm::device_async_resource_ref mr)
{
  GQE_EXPECTS(cudf::is_numeric(dtype),
              "Only numeric types are supported for the partition key column");
  GQE_EXPECTS(keys.size() == num_rows.size(),
              "Hive partitioning emitted different number of keys and rows");
  if (num_rows.empty())
    return cudf::make_numeric_column(dtype, 0, cudf::mask_state::UNALLOCATED, stream, mr);

  // offsets is staged in pinned memory to avoid host deallocation before completion of async copy
  // Buffers allocated with the cudf pinned memory pool are safe since deallocation is deferred
  // until the stream catches up
  auto offsets_staged =
    cudf::detail::make_pinned_vector_async<cudf::size_type>(num_rows.size() + 1, stream);
  offsets_staged[0] = 0;
  std::inclusive_scan(num_rows.begin(), num_rows.end(), offsets_staged.begin() + 1);

  auto column = cudf::make_numeric_column(
    dtype, offsets_staged.back(), cudf::mask_state::UNALLOCATED, stream, mr);

  auto keys_staged = cudf::detail::make_pinned_vector_async(
    keys, stream);  // pinned memory for same reason as offsets_staged

  auto keys_dev    = cudf::detail::make_device_uvector_async(keys_staged, stream, mr);
  auto offsets_dev = cudf::detail::make_device_uvector_async(offsets_staged, stream, mr);

  cudf::type_dispatcher(dtype,
                        fill_key_column_functor{},
                        column->mutable_view(),
                        keys_dev.data(),
                        offsets_dev.data(),
                        num_rows.size(),
                        stream);

  return column;
}

}  // namespace gqe::storage
