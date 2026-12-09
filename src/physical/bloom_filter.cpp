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

#include <gqe/physical/bloom_filter.hpp>

#include <gqe/logical/utility.hpp>
#include <gqe/utility/error.hpp>

#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace gqe::physical {

namespace {

void validate_key_indices(std::span<cudf::size_type const> indices,
                          relation const* input,
                          std::string_view side)
{
  auto const column_count = static_cast<cudf::size_type>(input->output_data_types().size());
  for (auto const index : indices) {
    GQE_EXPECTS(index >= 0 && index < column_count,
                std::string{"physical::bloom_filter_relation: "}.append(side).append(
                  " key index is outside the input columns"),
                std::out_of_range);
  }
}

}  // namespace

bloom_filter_relation::bloom_filter_relation(std::shared_ptr<relation> probe_input,
                                             std::shared_ptr<relation> build_input,
                                             std::vector<cudf::size_type> probe_key_indices,
                                             std::vector<cudf::size_type> build_key_indices,
                                             std::optional<std::size_t> filter_bytes,
                                             cudf::null_equality null_equality)
  : relation({std::move(probe_input), std::move(build_input)}, {}),
    _probe_key_indices{std::move(probe_key_indices)},
    _build_key_indices{std::move(build_key_indices)},
    _filter_bytes{filter_bytes},
    _null_equality{null_equality}
{
  auto const children = children_unsafe();
  GQE_EXPECTS(children[0] != nullptr && children[1] != nullptr,
              "physical::bloom_filter_relation: both inputs must not be null",
              std::invalid_argument);
  GQE_EXPECTS(!_probe_key_indices.empty(),
              "physical::bloom_filter_relation: at least one key column is required",
              std::invalid_argument);
  GQE_EXPECTS(_probe_key_indices.size() == _build_key_indices.size(),
              "physical::bloom_filter_relation: probe and build key counts differ",
              std::invalid_argument);
  GQE_EXPECTS(!_filter_bytes.has_value() || *_filter_bytes > 0,
              "physical::bloom_filter_relation: filter_bytes must be positive when given",
              std::invalid_argument);
  validate_key_indices(_probe_key_indices, children[0], "probe");
  validate_key_indices(_build_key_indices, children[1], "build");

  auto const& probe_types = children[0]->output_data_types();
  auto const& build_types = children[1]->output_data_types();
  for (std::size_t i = 0; i < _probe_key_indices.size(); ++i) {
    GQE_EXPECTS(probe_types[static_cast<std::size_t>(_probe_key_indices[i])] ==
                  build_types[static_cast<std::size_t>(_build_key_indices[i])],
                "physical::bloom_filter_relation: probe and build key types differ",
                std::invalid_argument);
  }
}

std::vector<cudf::data_type> bloom_filter_relation::output_data_types() const
{
  // A reducer forwards its probe input unchanged, minus rows the filter rejects.
  return children_unsafe().front()->output_data_types();
}

std::string bloom_filter_relation::to_string() const
{
  std::string result = "{\"BloomFilter\" : {\n";
  result += "\t\"probe key indices\" : " +
            logical::utility::list_to_string(_probe_key_indices.begin(), _probe_key_indices.end()) +
            ",\n";
  result += "\t\"build key indices\" : " +
            logical::utility::list_to_string(_build_key_indices.begin(), _build_key_indices.end()) +
            ",\n";
  result += "\t\"filter bytes\" : \"" +
            (_filter_bytes ? std::to_string(*_filter_bytes) : std::string{"session default"}) +
            "\",\n";
  result += "\t\"nulls equal\" : " +
            std::string{_null_equality == cudf::null_equality::EQUAL ? "true" : "false"} + ",\n";
  result +=
    "\t\"output data types\" : " + logical::utility::list_to_string(output_data_types()) + ",\n";
  result += "\t\"children\" : " + logical::utility::list_to_string(children_unsafe()) + "\n";
  result += "}}";
  return result;
}

}  // namespace gqe::physical
