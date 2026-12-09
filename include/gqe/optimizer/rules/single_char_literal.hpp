/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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

#include <gqe/optimizer/logical_optimization.hpp>

namespace gqe {
namespace optimizer {

/**
 * @brief Rewrite comparisons between a single-character column and a string literal into
 * comparisons with the character's byte value.
 *
 * A column declared `CHAR(1)` is stored as one byte (cuDF `INT8`) but clients see it as a
 * string, so their plans compare it with string literals. For `=`, `<>`, `<`, `<=`, `>` and
 * `>=` (an `IN` list is already an `OR` chain of `=`), with the column on either side, this rule
 * replaces the literal with an `INT8` literal holding the character code. A cast of the column to a
 * string (`CAST(col AS STRING)`, as an older DataFusion plans a string comparison with an `Int8`
 * column) is treated as the column itself. Ordering comparisons are
 * valid because ASCII byte order is character order. Columns are tracked through the plan with
 * `analyze_single_char_columns`, so a numeric `INT8` column is never rewritten.
 *
 * The rule throws `std::invalid_argument` for a comparison that cannot be answered on the byte:
 * a literal that is not exactly one ASCII character, and a comparison with any other string
 * expression.
 */
class single_char_literal : public optimization_rule {
 public:
  single_char_literal(catalog const* cat) : optimization_rule(cat) {}

  std::shared_ptr<logical::relation> apply(std::shared_ptr<logical::relation> root,
                                           bool& rule_applied) const override;

  [[nodiscard]] logical_optimization_rule_type type() const noexcept override
  {
    return logical_optimization_rule_type::single_char_literal;
  }

 private:
  class apply_visitor;
};

}  // namespace optimizer
}  // namespace gqe
