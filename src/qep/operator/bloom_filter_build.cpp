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

#include <gqe/qep/column_materialization.hpp>
#include <gqe/qep/operator/bloom_filter.hpp>
#include <gqe/qep/shapes/bloom_filter.hpp>
#include <gqe/qep/shapes/logical_table.hpp>
#include <gqe/qep/shapes/masked_table.hpp>
#include <gqe/utility/cuda.hpp>
#include <gqe/utility/error.hpp>
#include <gqe/utility/helpers.hpp>
#include <gqe/utility/kernel_fusion_helpers.hpp>
#include <gqe/utility/logger.hpp>

#include <cudf/table/table_view.hpp>

#include <algorithm>
#include <cstddef>
#include <format>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace gqe {
namespace qep {
namespace {

/** @brief Build accumulator that owns the filter until `finalize` hands it to the probe side. */
struct bloom_filter_build_accumulator : public task_private_state {
  std::shared_ptr<bloom_filter_state> filter;
};

void validate_key_indices(cudf::size_type num_columns,
                          std::vector<cudf::size_type> const& key_indices)
{
  for (auto const index : key_indices) {
    GQE_EXPECTS(index >= 0 && index < num_columns,
                "qep::bloom_filter_build_task::next: key column index out of range",
                std::invalid_argument);
  }
}

/**
 * @brief Return the accumulator that `initialize` created, checking that it holds a filter.
 *
 * @param[in] accumulator_states The task's accumulator.
 * @param[in] method Name of the calling method, for error messages.
 */
[[nodiscard]] bloom_filter_build_accumulator& accumulator_from(
  state_container_view accumulator_states, std::string_view method)
{
  GQE_EXPECTS(
    accumulator_states.size() == 1,
    std::format(
      "qep::bloom_filter_build_task::{}: accumulator must contain a single task_private state",
      method));
  GQE_EXPECTS(
    accumulator_states[0] != nullptr,
    std::format("qep::bloom_filter_build_task::{}: accumulator state slot is null", method));
  auto* private_state = std::get_if<state_kind::task_private>(accumulator_states[0].get());
  GQE_EXPECTS(
    private_state != nullptr && private_state->data != nullptr,
    std::format("qep::bloom_filter_build_task::{}: accumulator is not task_private", method));
  auto& accumulator_data = *static_cast<bloom_filter_build_accumulator*>(private_state->data.get());
  GQE_EXPECTS(accumulator_data.filter != nullptr,
              std::format("qep::bloom_filter_build_task::{}: initialize must allocate the filter "
                          "before {}",
                          method,
                          method));
  return accumulator_data;
}

}  // namespace

bloom_filter_build_task::bloom_filter_build_task(std::vector<cudf::size_type> key_indices,
                                                 std::vector<cudf::data_type> key_types,
                                                 std::size_t filter_bytes,
                                                 cudf::null_equality null_equality)
  : _key_indices{std::move(key_indices)},
    _key_types{std::move(key_types)},
    _filter_bytes{filter_bytes},
    _null_equality{null_equality}
{
  GQE_EXPECTS(!_key_indices.empty(),
              "qep::bloom_filter_build_task: at least one key column is required",
              std::invalid_argument);
  GQE_EXPECTS(_key_types.size() == _key_indices.size(),
              "qep::bloom_filter_build_task: one type is required per key",
              std::invalid_argument);
  GQE_EXPECTS(std::ranges::all_of(_key_types, is_bloom_filter_key_type),
              "qep::bloom_filter_build_task: key types must be numeric or chrono types",
              std::invalid_argument);
  GQE_EXPECTS(_filter_bytes > 0,
              "qep::bloom_filter_build_task: filter_bytes must be at least 1",
              std::invalid_argument);
}

std::unique_ptr<task> bloom_filter_build_task::clone() const
{
  return std::make_unique<bloom_filter_build_task>(
    _key_indices, _key_types, _filter_bytes, _null_equality);
}

state_container bloom_filter_build_task::initialize(context_reference /* ctx_ref */,
                                                    query_stream const& stream_handle,
                                                    rmm::device_async_resource_ref mr) const
{
  utility::nvtx_scoped_range range{"qep::bloom_filter_build_task::initialize"};

  auto accumulator_data = std::make_unique<bloom_filter_build_accumulator>();
  accumulator_data->filter =
    make_bloom_filter(_filter_bytes, _key_types, _null_equality, stream_handle, mr);
  GQE_LOG_TRACE("Initialize QEP Bloom filter build: key_columns={}, filter_bytes={}",
                _key_indices.size(),
                _filter_bytes);
  return state_container_builder()
    .add_state(state_kind::task_private{std::move(accumulator_data)})
    .build();
}

void bloom_filter_build_task::next(state_container_view inputs,
                                   state_container_view accumulator,
                                   context_reference /* ctx_ref */,
                                   query_stream const& stream_handle,
                                   rmm::device_async_resource_ref mr) const
{
  utility::nvtx_scoped_range range{"qep::bloom_filter_build_task::next"};
  auto const stream = stream_handle.ref();

  auto const logical = logical_table_view::try_from(inputs);
  GQE_EXPECTS(logical.has_value(),
              "qep::bloom_filter_build_task::next: input is not a column-bearing logical relation",
              std::invalid_argument);
  validate_key_indices(logical->num_columns(), _key_indices);
  GQE_EXPECTS(
    std::ranges::equal(
      _key_indices, _key_types, {}, [&](auto index) { return logical->column_type(index); }),
    "qep::bloom_filter_build_task::next: input key types differ from configuration",
    std::invalid_argument);

  auto const num_rows   = logical->row_count();
  auto const valid_mask = logical->valid_mask();
  GQE_LOG_TRACE(
    "Fold QEP Bloom filter build chunk: chunk_rows={}, key_columns={}, chunk_has_valid_mask={}",
    num_rows,
    _key_indices.size(),
    valid_mask.has_value());

  if (num_rows == 0) {
    order_deallocation_after_stream_use(inputs, stream_handle);
    return;
  }

  auto& accumulator_data = accumulator_from(accumulator, "next");

  // Only the key columns are materialized; the filter never needs the rest of the build input.
  column_materialization key_columns =
    materialize_columns(*logical, _key_indices, stream_handle, mr);
  auto const key_table = key_columns.table_view();
  if (valid_mask.has_value()) {
    // `add_if` reads raw BOOL8 values, so null valid-mask entries are normalized to false first.
    auto const normalized = normalize_valid_mask(*valid_mask, stream_handle, mr);
    accumulator_data.filter->add_if(key_table, normalized.view.data<bool>(), stream, mr);
    // Only the selected rows reach the filter, so the chunk row count overstates the load
    // factor. The inserted count is what determines the false-positive rate against the fixed
    // byte budget, and counting it costs a reduction, so charge that only to trace callers.
    if (utility::logger()->should_log(spdlog::level::trace)) {
      GQE_LOG_TRACE("QEP Bloom filter build inserted {} of {} chunk rows",
                    utility::get_num_active_keys(num_rows, normalized.view, stream, mr),
                    num_rows);
    }
  } else {
    accumulator_data.filter->add(key_table, stream, mr);
    GQE_LOG_TRACE("QEP Bloom filter build inserted all {} chunk rows", num_rows);
  }
  // `add` and `add_if` are ordered on `stream`, and the key columns are released with
  // stream-ordered deallocation, so no host sync is needed.
  order_deallocation_after_stream_use(key_columns.states(), stream_handle);
  order_deallocation_after_stream_use(inputs, stream_handle);
}

state_container bloom_filter_build_task::finalize(state_container&& accumulator,
                                                  context_reference /* ctx_ref */,
                                                  query_stream const& /* stream_handle */,
                                                  rmm::device_async_resource_ref /* mr */) const
{
  utility::nvtx_scoped_range range{"qep::bloom_filter_build_task::finalize"};

  auto& accumulator_data = accumulator_from(accumulator, "finalize");

  GQE_LOG_TRACE("Finalize QEP Bloom filter build");

  // Promote mutable build ownership to the const handle carried on the QEP edge.
  bloom_filter_handle handle{std::move(accumulator_data.filter)};
  return state_container_builder().add_state(state_kind::bloom_filter{std::move(handle)}).build();
}

}  // namespace qep
}  // namespace gqe
