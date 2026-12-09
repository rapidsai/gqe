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

#include <gqe/qep/shapes/deferred_column.hpp>
#include <gqe/qep/state.hpp>
#include <gqe/query_context.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/types.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace gqe_test {

/** @brief `count` INT32 column types. */
inline std::vector<cudf::data_type> int32_types(std::size_t count)
{
  return std::vector<cudf::data_type>(count, cudf::data_type{cudf::type_id::INT32});
}

/**
 * @brief Fake deferred source recording every decode request.
 *
 * Decoding source column `i` yields `num_rows()` copies of the value `i`, so a test can tell
 * decoded columns apart and can assert how many batched decodes a consumer issued.
 */
class counting_source final : public gqe::qep::deferred_table_source_state {
 public:
  counting_source(cudf::size_type num_rows, std::vector<cudf::data_type> column_types)
    : deferred_table_source_state{num_rows, std::move(column_types)}
  {
  }

  mutable std::vector<std::vector<cudf::size_type>> requests;

 protected:
  [[nodiscard]] std::vector<std::unique_ptr<cudf::column>> materialize_columns_impl(
    std::span<cudf::size_type const> source_column_indices,
    gqe::query_stream const& stream_handle,
    rmm::device_async_resource_ref mr) const override
  {
    auto const stream = stream_handle.ref();
    requests.emplace_back(source_column_indices.begin(), source_column_indices.end());
    std::vector<std::unique_ptr<cudf::column>> columns;
    for (auto const index : source_column_indices) {
      // Allocate through the supplied stream and resource so the recorded deallocation stream is
      // the buffers' actual stream, as the contract requires.
      cudf::numeric_scalar<int32_t> const value{index, true, stream, mr};
      columns.push_back(cudf::make_column_from_scalar(value, num_rows(), stream, mr));
    }
    return columns;
  }
};

/** @brief Build a `[deferred_column...]` chunk over a fresh counting source. */
inline std::pair<std::shared_ptr<counting_source>, gqe::qep::state_container> deferred_chunk(
  cudf::size_type num_rows, std::size_t num_columns)
{
  auto source = std::make_shared<counting_source>(num_rows, int32_types(num_columns));
  auto chunk  = gqe::qep::make_deferred_column_container(source);
  return {std::move(source), std::move(chunk)};
}

}  // namespace gqe_test
