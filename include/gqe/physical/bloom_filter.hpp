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

#include <gqe/physical/relation.hpp>

#include <cudf/types.hpp>

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

namespace gqe::physical {

/**
 * @brief Physical approximate semi-join reducer backed by a Bloom filter.
 *
 * Emits the rows of `probe_input` whose keys may appear in `build_input`. The filter has no false
 * negatives but may have false positives, so the output is a superset of the exact semi-join.
 *
 * A plan may place this relation only where a later exact join re-checks the keys, which the
 * relation cannot verify. Because a semi-join removes no row that would join, the relation can sit
 * directly below that join, or reduce a stream that is joined to `build_input` elsewhere in the
 * plan. A `build_input` that the plan shares with the join is lowered once, so both builds read the
 * same stream.
 *
 * Keys compare under `null_equality`, which must match the null equality of the join that re-checks
 * them. Under `cudf::null_equality::UNEQUAL`, the default, a probe row with a null key is removed.
 * The key columns must be of numeric or chrono types, which QEP lowering checks. The legacy task
 * graph does not support this relation.
 */
class bloom_filter_relation : public relation {
 public:
  /**
   * @brief Construct a Bloom filter reducer.
   *
   * @param[in] probe_input Stream to reduce. The relation's output schema is this input's.
   * @param[in] build_input Stream whose keys populate the filter.
   * @param[in] probe_key_indices Key columns within `probe_input`.
   * @param[in] build_key_indices Key columns within `build_input`, positionally matched to
   *   `probe_key_indices`.
   * @param[in] filter_bytes Byte budget for the filter. Without one, lowering uses
   *   `optimization_parameters::join_bloom_filter_bytes`. Must be positive when given.
   * @param[in] null_equality Whether null keys compare equal, as in the join that re-checks them.
   */
  bloom_filter_relation(std::shared_ptr<relation> probe_input,
                        std::shared_ptr<relation> build_input,
                        std::vector<cudf::size_type> probe_key_indices,
                        std::vector<cudf::size_type> build_key_indices,
                        std::optional<std::size_t> filter_bytes = std::nullopt,
                        cudf::null_equality null_equality       = cudf::null_equality::UNEQUAL);

  [[nodiscard]] relation_type type() const noexcept override { return relation_type::bloom_filter; }
  void accept(relation_visitor& visitor) override { visitor.visit(this); }

  [[nodiscard]] std::vector<cudf::size_type> const& probe_key_indices() const noexcept
  {
    return _probe_key_indices;
  }
  [[nodiscard]] std::vector<cudf::size_type> const& build_key_indices() const noexcept
  {
    return _build_key_indices;
  }
  [[nodiscard]] std::optional<std::size_t> filter_bytes() const noexcept { return _filter_bytes; }
  [[nodiscard]] cudf::null_equality null_equality() const noexcept { return _null_equality; }

  [[nodiscard]] std::vector<cudf::data_type> output_data_types() const override;
  [[nodiscard]] std::string to_string() const override;

 private:
  std::vector<cudf::size_type> _probe_key_indices;
  std::vector<cudf::size_type> _build_key_indices;
  std::optional<std::size_t> _filter_bytes;
  cudf::null_equality _null_equality;
};

}  // namespace gqe::physical
