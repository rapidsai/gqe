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
#include <gqe/utility/kernel_fusion_helpers.hpp>
#include <gqe/utility/logger.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/table/table_view.hpp>

#include <algorithm>
#include <cstddef>
#include <format>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace gqe {
namespace qep {
namespace {

void validate_key_indices(cudf::size_type num_columns,
                          std::vector<cudf::size_type> const& key_indices)
{
  for (auto const index : key_indices) {
    GQE_EXPECTS(index >= 0 && index < num_columns,
                "qep::bloom_filter_probe_task::next: key column index out of range",
                std::invalid_argument);
  }
}

/**
 * @brief Return the filter handle held by a single `state_kind::bloom_filter` slot.
 *
 * @param[in] states The build task's finalized output, or this task's accumulator.
 * @param[in] method Name of the calling method, for error messages.
 *
 * @throws std::invalid_argument If `states` is not exactly one non-null Bloom filter.
 */
[[nodiscard]] bloom_filter_handle const& filter_from_accumulator(state_container_view states,
                                                                 std::string_view method)
{
  GQE_EXPECTS(
    states.size() == 1,
    std::format("qep::bloom_filter_probe_task::{}: expected a single bloom_filter state", method),
    std::invalid_argument);
  GQE_EXPECTS(states[0] != nullptr,
              std::format("qep::bloom_filter_probe_task::{}: state slot is null", method),
              std::invalid_argument);
  auto const* bloom = std::get_if<state_kind::bloom_filter>(states[0].get());
  GQE_EXPECTS(bloom != nullptr,
              std::format("qep::bloom_filter_probe_task::{}: state is not bloom_filter", method),
              std::invalid_argument);
  GQE_EXPECTS(bloom->state() != nullptr,
              std::format("qep::bloom_filter_probe_task::{}: bloom_filter handle is null", method),
              std::invalid_argument);
  return bloom->state();
}

}  // namespace

bloom_filter_probe_task::bloom_filter_probe_task(std::vector<cudf::size_type> key_indices)
  : _key_indices{std::move(key_indices)}
{
  GQE_EXPECTS(!_key_indices.empty(),
              "qep::bloom_filter_probe_task: at least one key column is required",
              std::invalid_argument);
}

std::unique_ptr<task> bloom_filter_probe_task::clone() const
{
  return std::make_unique<bloom_filter_probe_task>(_key_indices);
}

state_container bloom_filter_probe_task::initialize(state_container_view inputs,
                                                    context_reference /* ctx_ref */,
                                                    query_stream const& /* stream_handle */,
                                                    rmm::device_async_resource_ref /* mr */) const
{
  utility::nvtx_scoped_range range{"qep::bloom_filter_probe_task::initialize"};

  std::ignore = filter_from_accumulator(inputs, "initialize");
  GQE_LOG_TRACE("Initialize QEP Bloom filter probe: key_columns={}", _key_indices.size());

  // Co-own the finalized build-side filter for the lifetime of this probe accumulator.
  return state_container_builder().add_state(inputs[0]).build();
}

std::optional<state_container> bloom_filter_probe_task::next(
  state_container_view inputs,
  state_container_view accumulator,
  context_reference /* ctx_ref */,
  query_stream const& stream_handle,
  rmm::device_async_resource_ref mr) const
{
  utility::nvtx_scoped_range range{"qep::bloom_filter_probe_task::next"};
  auto const stream = stream_handle.ref();

  auto const& filter_handle = filter_from_accumulator(accumulator, "next");
  auto const logical        = logical_table_view::try_from(inputs);
  GQE_EXPECTS(logical.has_value(),
              "qep::bloom_filter_probe_task::next: input is not a column-bearing logical relation",
              std::invalid_argument);
  validate_key_indices(logical->num_columns(), _key_indices);
  GQE_EXPECTS(std::ranges::equal(_key_indices,
                                 filter_handle->key_types(),
                                 {},
                                 [&](auto index) { return logical->column_type(index); }),
              "qep::bloom_filter_probe_task::next: build/probe key types differ",
              std::invalid_argument);

  // Only the key columns are materialized; every other column passes through in its logical form.
  column_materialization key_columns =
    materialize_columns(*logical, _key_indices, stream_handle, mr);
  auto const key_table = key_columns.table_view();
  auto const num_rows  = logical->row_count();
  auto bloom_mask      = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::BOOL8}, num_rows, cudf::mask_state::UNALLOCATED, stream, mr);

  auto const valid_mask = logical->valid_mask();
  if (num_rows > 0) {
    if (valid_mask.has_value()) {
      // `contains_if` composes the filter test with the valid mask in one pass, instead of testing
      // every row and merging the result with the valid mask afterwards. It reads raw BOOL8
      // values, so null valid-mask entries are normalized to false first.
      auto const normalized = normalize_valid_mask(*valid_mask, stream_handle, mr);
      filter_handle->contains_if(key_table,
                                 normalized.view.data<bool>(),
                                 bloom_mask->mutable_view().data<bool>(),
                                 stream,
                                 mr);
    } else {
      filter_handle->contains(key_table, bloom_mask->mutable_view().data<bool>(), stream, mr);
    }
  }

  // Counting the selected rows costs a reduction over the chunk, so only pay for it when the caller
  // has asked for trace output. Without this count there is no way to tell a filter that rejects
  // almost everything from one whose false-positive rate has collapsed to admit almost everything.
  if (utility::logger()->should_log(spdlog::level::trace)) {
    auto const selected_rows =
      utility::get_num_active_keys(num_rows, bloom_mask->view(), stream, mr);
    GQE_LOG_TRACE(
      "Execute QEP Bloom filter probe chunk: chunk_rows={}, key_columns={}, "
      "chunk_has_valid_mask={}, selected_rows={}",
      num_rows,
      _key_indices.size(),
      valid_mask.has_value(),
      selected_rows);
  }

  // Pass through each column's original `shared_state`, as filter_task does, so the output
  // co-owns upstream storage. The logical view excludes the input's valid mask, which
  // `bloom_mask` replaces.
  state_container_builder builder;
  builder.add_state(state_kind::valid_mask{std::move(bloom_mask)}, stream_handle);
  for (auto const& column_state : logical->column_states()) {
    builder.add_state(column_state);
  }
  auto output = builder.build();
  // `contains` and `contains_if` are ordered on `stream`, and the key columns are released with
  // stream-ordered deallocation, so no host sync is needed.
  order_deallocation_after_stream_use(key_columns.states(), stream_handle);
  order_deallocation_after_stream_use(inputs, stream_handle);
  // TODO(#495): Also order the filter's deallocation after this stream's kernels, with
  // `order_deallocation_after_stream_use(accumulator, stream_handle)`. The `bloom_filter` slot
  // records no deallocation streams yet, so until #495 the filter relies on the executor
  // synchronizing this stream before it releases the last handle.
  return output;
}

}  // namespace qep
}  // namespace gqe
