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

#include <gqe/qep/shapes/deferred_column.hpp>
#include <gqe/utility/error.hpp>

#include <cudf/aggregation.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gqe {
namespace qep {

namespace {

/** @brief Supported physical representation of one logical column. */
enum class physical_column_representation { direct, indirect, deferred };

/** @brief One requested logical column and its physical representation. */
struct column_request {
  cudf::size_type logical_index;
  physical_column_representation representation;
};

/**
 * @brief Validate and classify columns in request order.
 *
 * Validation completes before any GPU work. Repeated indices remain separate requests.
 */
[[nodiscard]] std::vector<column_request> make_request_plan(
  logical_table_view input, std::span<cudf::size_type const> logical_column_indices)
{
  std::vector<column_request> requests;
  requests.reserve(logical_column_indices.size());
  for (auto const logical_index : logical_column_indices) {
    GQE_EXPECTS(logical_index >= 0 && logical_index < input.num_columns(),
                "materialize_columns: logical column index is out of range",
                std::out_of_range);
    auto const& state = input.column_state(logical_index);
    physical_column_representation representation;
    if (to_column_view(state).has_value()) {
      representation = physical_column_representation::direct;
    } else if (try_get_indirect_column(state) != nullptr) {
      representation = physical_column_representation::indirect;
    } else {
      GQE_EXPECTS(try_get_deferred_column(state) != nullptr,
                  "materialize_columns: logical column has an unsupported representation");
      representation = physical_column_representation::deferred;
    }
    requests.push_back(column_request{logical_index, representation});
  }
  return requests;
}

/** @brief Requested indirect columns that share one gather-source identity. */
struct gather_group {
  indirect_gather_source source;
  std::vector<std::size_t> request_indices;
  std::vector<cudf::size_type> source_column_indices;
};

/** @brief Partition indirect requests by gather-source pointer identity. */
[[nodiscard]] std::vector<gather_group> make_gather_groups(logical_table_view input,
                                                           std::span<column_request const> requests)
{
  std::vector<gather_group> groups;
  std::unordered_map<indirect_gather_source_state const*, std::size_t> group_by_source;
  group_by_source.reserve(requests.size());

  for (std::size_t request_index = 0; request_index < requests.size(); ++request_index) {
    auto const& request = requests[request_index];
    if (request.representation != physical_column_representation::indirect) { continue; }
    auto const* indirect = try_get_indirect_column(input.column_state(request.logical_index));
    GQE_EXPECTS(indirect != nullptr,
                "materialize_columns: indirect request has no indirect descriptor");
    auto const& source         = indirect->gather_source();
    auto [entry, was_inserted] = group_by_source.emplace(source.get(), groups.size());
    if (was_inserted) { groups.push_back(gather_group{source, {}, {}}); }
    auto& group = groups[entry->second];
    group.request_indices.push_back(request_index);
    group.source_column_indices.push_back(indirect->source_column_index());
  }
  return groups;
}

/**
 * @brief Gather one group's columns by `positions` and scatter them into `states`.
 *
 * A relation member can be a deferred recipe, because a join publishes indirect columns over its
 * probe input as received. The requested members are resolved through `materialize_columns`, which
 * is zero-copy for direct members and decodes deferred ones at relation geometry, before the
 * gather. The relation caches nothing, so every materialization over a deferred member decodes it
 * again. The recursion is one level deep: relations reject indirect members, so the inner call sees
 * only direct and deferred columns.
 */
void gather_group_into(state_container& states,
                       gather_group const& group,
                       position_list_handle const& positions,
                       query_stream const& stream_handle,
                       rmm::device_async_resource_ref mr)
{
  auto const stream = stream_handle.ref();
  auto const relation =
    logical_table_view::try_from(group.source->relation_source()->column_states());
  GQE_EXPECTS(relation.has_value(), "materialize_columns: relation source is not a logical table");
  auto const members =
    materialize_columns(*relation, group.source_column_indices, stream_handle, mr);
  auto gathered =
    cudf::gather(
      members.table_view(), positions->column().view(), group.source->bounds_policy(), stream, mr)
      ->release();
  GQE_EXPECTS(gathered.size() == group.request_indices.size(),
              "materialize_columns: gathered group has unexpected column count");
  for (std::size_t i = 0; i < gathered.size(); ++i) {
    states[group.request_indices[i]] =
      make_shared_state(state_kind::cudf_column{std::move(gathered[i])}, stream_handle);
  }
}

/** @brief Requested deferred columns that share one deferred-source identity. */
struct decode_group {
  std::shared_ptr<deferred_table_source_state> source;
  std::vector<std::size_t> request_indices;
  std::vector<cudf::size_type> source_column_indices;
};

/** @brief Partition deferred requests by deferred-source pointer identity. */
[[nodiscard]] std::vector<decode_group> make_decode_groups(logical_table_view input,
                                                           std::span<column_request const> requests)
{
  std::vector<decode_group> groups;
  std::unordered_map<deferred_table_source_state const*, std::size_t> group_by_source;

  for (std::size_t request_index = 0; request_index < requests.size(); ++request_index) {
    auto const& request = requests[request_index];
    if (request.representation != physical_column_representation::deferred) { continue; }
    auto const* deferred = try_get_deferred_column(input.column_state(request.logical_index));
    GQE_EXPECTS(deferred != nullptr,
                "materialize_columns: deferred request has no deferred descriptor");
    auto const& source         = deferred->source();
    auto [entry, was_inserted] = group_by_source.emplace(source.get(), groups.size());
    if (was_inserted) { groups.push_back(decode_group{source, {}, {}}); }
    auto& group = groups[entry->second];
    group.request_indices.push_back(request_index);
    group.source_column_indices.push_back(deferred->source_column_index());
  }
  return groups;
}

/**
 * @brief Decode every deferred group into `states` at full input geometry.
 *
 * One batched decode per source. The source returns request-order states, so repeated source
 * columns within a group share one decoded state.
 */
void decode_deferred_groups(std::span<decode_group const> groups,
                            state_container& states,
                            query_stream const& stream_handle,
                            rmm::device_async_resource_ref mr)
{
  for (auto const& group : groups) {
    auto decoded =
      group.source->materialize_columns(group.source_column_indices, stream_handle, mr);
    GQE_EXPECTS(decoded.size() == group.request_indices.size(),
                "materialize_columns: decoded group has unexpected column count");
    for (std::size_t i = 0; i < decoded.size(); ++i) {
      states[group.request_indices[i]] = std::move(decoded[i]);
    }
  }
}

/** @brief Build `[0, input.num_columns())` for full materialization. */
[[nodiscard]] std::vector<cudf::size_type> all_logical_indices(logical_table_view input)
{
  std::vector<cudf::size_type> indices(static_cast<std::size_t>(input.num_columns()));
  std::iota(indices.begin(), indices.end(), cudf::size_type{0});
  return indices;
}

}  // namespace

column_materialization::column_materialization(logical_table_view input,
                                               std::vector<cudf::size_type> logical_column_indices,
                                               state_container states,
                                               cudf::size_type row_count,
                                               state_container decoded_states)
  : _input_states{input.column_states()},
    _logical_column_indices{std::move(logical_column_indices)},
    _materialized_states{std::move(states)},
    _row_count{row_count},
    _decoded_states{std::move(decoded_states)}
{
  GQE_EXPECTS(_logical_column_indices.size() == _materialized_states.size() &&
                _decoded_states.size() == _materialized_states.size(),
              "column_materialization: logical-index and state counts do not match");
  for (auto const& state : _materialized_states) {
    auto const column = to_column_view(state);
    GQE_EXPECTS(column.has_value(),
                "column_materialization: result state is not a direct cuDF column");
    GQE_EXPECTS(column->size() == _row_count,
                "column_materialization: result column row count does not match result geometry");
  }
}

cudf::table_view column_materialization::table_view() const
{
  if (_materialized_states.empty()) { return cudf::table_view{}; }

  auto const table = to_table_view(_materialized_states);
  GQE_EXPECTS(table.has_value(),
              "column_materialization::table_view: result state is not a direct cuDF column");
  return *table;
}

state_container_view column_materialization::states() const { return _materialized_states; }

state_container column_materialization::release_column_states() &&
{
  GQE_EXPECTS(!_materialized_states.empty(),
              "column_materialization::release_column_states: a zero-column result cannot be "
              "published");
  return std::move(_materialized_states);
}

shared_state const& column_materialization::publishable_state(cudf::size_type logical_index) const
{
  GQE_EXPECTS(logical_index >= 0 && static_cast<std::size_t>(logical_index) < _input_states.size(),
              "column_materialization::publishable_state: logical column index is out of range",
              std::out_of_range);
  auto const& original = _input_states[static_cast<std::size_t>(logical_index)];

  // Publishing policy: only a decoded deferred column replaces its input slot, and always as the
  // full-length decoded column. `_decoded_states` is null for every other request, and for a
  // compacted result that retained no row positions, so those publish the input slot.
  auto const found = std::ranges::find(_logical_column_indices, logical_index);
  if (found == _logical_column_indices.end()) { return original; }
  auto const& decoded =
    _decoded_states[static_cast<std::size_t>(found - _logical_column_indices.begin())];
  return decoded != nullptr ? decoded : original;
}

column_materialization materialize_columns(logical_table_view input,
                                           std::span<cudf::size_type const> logical_column_indices,
                                           query_stream const& stream_handle,
                                           rmm::device_async_resource_ref mr)
{
  auto const requests = make_request_plan(input, logical_column_indices);
  state_container states(requests.size());
  state_container asynchronous_dependencies;

  for (std::size_t request_index = 0; request_index < requests.size(); ++request_index) {
    auto const& request = requests[request_index];
    if (request.representation == physical_column_representation::direct) {
      states[request_index] = input.column_state(request.logical_index);
    }
  }

  decode_deferred_groups(make_decode_groups(input, requests), states, stream_handle, mr);

  for (auto const& group : make_gather_groups(input, requests)) {
    for (auto const request_index : group.request_indices) {
      asynchronous_dependencies.push_back(
        input.column_state(requests[request_index].logical_index));
    }
    gather_group_into(states, group, group.source->position_list(), stream_handle, mr);
  }
  order_deallocation_after_stream_use(asynchronous_dependencies, stream_handle);

  // A preserving result already has input geometry, so its decoded deferred columns publish as is.
  state_container decoded(requests.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (requests[i].representation == physical_column_representation::deferred) {
      decoded[i] = states[i];
    }
  }
  return column_materialization(
    input,
    std::vector(logical_column_indices.begin(), logical_column_indices.end()),
    std::move(states),
    input.row_count(),
    std::move(decoded));
}

column_materialization materialize_all_columns(logical_table_view input,
                                               query_stream const& stream_handle,
                                               rmm::device_async_resource_ref mr)
{
  auto const indices = all_logical_indices(input);
  return materialize_columns(input, indices, stream_handle, mr);
}

column_materialization materialize_compacted_columns(
  logical_table_view input,
  std::span<cudf::size_type const> logical_column_indices,
  query_stream const& stream_handle,
  rmm::device_async_resource_ref mr)
{
  return materialize_compacted_columns(input, logical_column_indices, false, stream_handle, mr);
}

column_materialization materialize_compacted_columns(
  logical_table_view input,
  std::span<cudf::size_type const> logical_column_indices,
  bool retain_row_positions,
  query_stream const& stream_handle,
  rmm::device_async_resource_ref mr)
{
  auto const stream = stream_handle.ref();
  auto const mask   = input.valid_mask();
  if (!mask.has_value()) {
    return materialize_columns(input, logical_column_indices, stream_handle, mr);
  }

  auto const requests = make_request_plan(input, logical_column_indices);

  auto const* mask_state = input.valid_mask_state();
  GQE_EXPECTS(mask_state != nullptr,
              "materialize_compacted_columns: validated mask has no source state");

  state_container asynchronous_dependencies{*mask_state};
  asynchronous_dependencies.reserve(requests.size() + 1);
  for (auto const& request : requests) {
    asynchronous_dependencies.push_back(input.column_state(request.logical_index));
  }

  auto const groups = make_gather_groups(input, requests);
  std::unordered_map<position_list_state const*, position_list_handle> compacted_position_lists;

  // A deferred source has no row selection, so deferred columns are decoded at full geometry and
  // then compacted together with the direct columns. The decoded owners stay with the result only
  // when the caller retains row positions, the one case in which it can publish input-geometry
  // slots; otherwise the compacted copy is the only one that outlives this call.
  state_container decoded(requests.size());
  decode_deferred_groups(make_decode_groups(input, requests), decoded, stream_handle, mr);

  state_container states(requests.size());
  std::vector<std::size_t> direct_request_indices;
  std::vector<cudf::column_view> compaction_columns;
  direct_request_indices.reserve(requests.size());
  compaction_columns.reserve(requests.size());
  for (std::size_t request_index = 0; request_index < requests.size(); ++request_index) {
    auto const& request = requests[request_index];
    if (request.representation == physical_column_representation::indirect) { continue; }
    auto const& state = request.representation == physical_column_representation::direct
                          ? input.column_state(request.logical_index)
                          : decoded[request_index];
    auto const column = to_column_view(state);
    GQE_EXPECTS(column.has_value(),
                "materialize_compacted_columns: column to compact is not a direct cuDF column");
    direct_request_indices.push_back(request_index);
    compaction_columns.push_back(*column);
  }

  // Pack direct columns first, distinct indirect position lists next, and optional logical row
  // IDs last. The unpacking below uses this order to recover each output from one mask operation.
  // Different gather-source groups can share a position list, so deduplicate position lists by
  // pointer identity independently of the groups to avoid compacting shared position lists twice.
  std::vector<position_list_state const*> position_keys;
  position_keys.reserve(groups.size());
  compacted_position_lists.reserve(groups.size());
  for (auto const& group : groups) {
    auto const& original = group.source->position_list();
    if (compacted_position_lists.emplace(original.get(), nullptr).second) {
      position_keys.push_back(original.get());
      compaction_columns.push_back(original->column().view());
    }
  }
  std::unique_ptr<cudf::column> row_ids;
  position_list_handle row_positions;
  if (retain_row_positions) {
    cudf::numeric_scalar<cudf::size_type> zero{0, true, stream, mr};
    row_ids = cudf::sequence(input.row_count(), zero, stream, mr);
    compaction_columns.push_back(row_ids->view());
  }

  std::optional<cudf::size_type> compacted_row_count;
  auto const record_row_count = [&](cudf::size_type row_count) {
    GQE_EXPECTS(!compacted_row_count.has_value() || *compacted_row_count == row_count,
                "materialize_compacted_columns: compacted column row counts do not match");
    compacted_row_count = row_count;
  };
  if (!compaction_columns.empty()) {
    auto compacted =
      cudf::apply_retention_mask(cudf::table_view{compaction_columns}, *mask, stream, mr)
        ->release();
    GQE_EXPECTS(compacted.size() == compaction_columns.size(),
                "materialize_compacted_columns: compacted table has unexpected column "
                "count");
    record_row_count(compacted.front()->size());
    for (std::size_t i = 0; i < direct_request_indices.size(); ++i) {
      auto const request_index = direct_request_indices[i];
      states[request_index] =
        make_shared_state(state_kind::cudf_column{std::move(compacted[i])}, stream_handle);
    }
    for (std::size_t i = 0; i < position_keys.size(); ++i) {
      compacted_position_lists.at(position_keys[i]) =
        make_position_list(std::move(compacted[direct_request_indices.size() + i]), stream_handle);
    }
    if (retain_row_positions) {
      row_positions = make_position_list(std::move(compacted.back()), stream_handle);
    }
  }

  for (auto const& group : groups) {
    auto const compacted = compacted_position_lists.find(group.source->position_list().get());
    GQE_EXPECTS(compacted != compacted_position_lists.end() && compacted->second != nullptr,
                "materialize_compacted_columns: missing compacted position list");
    auto const& positions = compacted->second;
    gather_group_into(states, group, positions, stream_handle, mr);
    record_row_count(positions->column().size());
  }

  if (!compacted_row_count.has_value()) {
    auto total = cudf::reduce(*mask,
                              *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
                              cudf::data_type{cudf::type_id::INT32},
                              stream,
                              mr);
    // SUM returns a null scalar for empty or all-null masks; the surviving row count is zero.
    record_row_count(
      total->is_valid(stream)
        ? static_cast<cudf::numeric_scalar<cudf::size_type> const&>(*total).value(stream)
        : 0);
  }

  order_deallocation_after_stream_use(asynchronous_dependencies, stream_handle);

  GQE_EXPECTS(compacted_row_count.has_value(),
              "materialize_compacted_columns: failed to determine compacted row count");
  if (!retain_row_positions) { decoded.assign(requests.size(), nullptr); }
  auto result = column_materialization(
    input,
    std::vector(logical_column_indices.begin(), logical_column_indices.end()),
    std::move(states),
    *compacted_row_count,
    std::move(decoded));
  result._row_positions = std::move(row_positions);
  return result;
}

column_materialization materialize_all_compacted_columns(logical_table_view input,
                                                         query_stream const& stream_handle,
                                                         rmm::device_async_resource_ref mr)
{
  auto const indices = all_logical_indices(input);
  return materialize_compacted_columns(input, indices, stream_handle, mr);
}

}  // namespace qep
}  // namespace gqe
