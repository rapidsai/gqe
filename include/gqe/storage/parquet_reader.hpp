/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights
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

#include <cuda/stream>
#include <cudf/table/table.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <memory>
#include <string>
#include <vector>

namespace gqe::storage {

struct table_with_metadata {
  std::unique_ptr<cudf::table> table;
  std::vector<cudf::size_type> rows_per_file;
};

/**
 * @brief Read Parquet files using cuDF's Parquet reader.
 *
 * If `column_names` is empty, the loaded table will be empty, but the rows-per-file statistics is
 * still valid.
 *
 * @param[in] file_paths List of Parquet files to read.
 * @param[in] column_names Columns to read.
 */
table_with_metadata read_parquet_cudf(
  std::vector<std::string> const& file_paths,
  std::vector<std::string> const& column_names,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = rmm::mr::get_current_device_resource_ref());

}  // namespace gqe::storage
