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

#include <gqe/types.hpp>

#include <cuda/stream>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <arrow/record_batch.h>
#include <arrow/type.h>

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace gqe::utility {

/**
 * @brief Convert one or more cudf::table_view partitions to a single Arrow RecordBatch.
 * Column names default to string indices ("0", "1", "2", ...).
 *
 * Copies column data from device (GPU) to host (CPU) memory using cudf::to_arrow,
 * concatenates all partitions, and returns a single RecordBatch suitable for Flight SQL
 * streaming.
 *
 * @param views        The cudf table views (may reside on device memory).
 * @param column_names Column names for the output schema.
 * @param stream CUDA stream used for device-to-host copies.
 * @param mr Device memory resource used by the conversion.
 * @return An Arrow RecordBatch with the concatenated data on the host.
 */
[[nodiscard]] std::shared_ptr<arrow::RecordBatch> cudf_table_to_arrow(
  std::span<cudf::table_view const> views,
  std::span<std::string const> column_names = {},
  cuda::stream_ref stream                   = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr         = cudf::get_current_device_resource_ref());

/**
 * @brief Build an Arrow Schema from column names and cudf data types.
 *
 * Convenience wrapper around `cudf_schema_to_arrow` that constructs an empty
 * table_view from the given types.
 *
 * A column whose logical type is `logical_column_type::single_char` is stored as `INT8` but is
 * reported as an Arrow string, so that clients plan comparisons with string literals as string
 * comparisons.
 *
 * @param column_names Column names for the output schema.
 * @param column_types Corresponding cudf data types.
 * @param logical_types Logical type of each column; empty means no column has a logical type.
 * @return An Arrow Schema.
 * @throw std::invalid_argument if `logical_types` is neither empty nor as long as `column_names`,
 * or if a `single_char` column is not stored as `INT8`.
 */
[[nodiscard]] std::shared_ptr<arrow::Schema> build_arrow_schema(
  std::vector<std::string> const& column_names,
  std::vector<cudf::data_type> const& column_types,
  std::vector<logical_column_type> const& logical_types = {});

}  // namespace gqe::utility

namespace gqe::utility {

/**
 * @brief Convert the single-character columns of a result batch from bytes to strings.
 *
 * A column flagged in `single_char` is an Arrow `Int8` holding one ASCII character per row. It is
 * replaced by a `Utf8` column, so a client sees the same type that schema discovery reports. A
 * null stays null.
 *
 * @param batch Result batch; may be null.
 * @param single_char One flag per column of `batch`.
 * @return `batch` unchanged if it is null or no column is flagged; otherwise a new batch.
 * @throw std::invalid_argument if `single_char` does not have one flag per column, a flagged
 * column is not `Int8`, or a byte is not an ASCII character.
 */
[[nodiscard]] std::shared_ptr<arrow::RecordBatch> single_char_columns_to_strings(
  std::shared_ptr<arrow::RecordBatch> batch, std::vector<bool> const& single_char);

}  // namespace gqe::utility
