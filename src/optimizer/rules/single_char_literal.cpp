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

#include <gqe/optimizer/rules/single_char_literal.hpp>

#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/cast.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/expression/scalar_function.hpp>
#include <gqe/logical/filter.hpp>
#include <gqe/logical/join.hpp>
#include <gqe/logical/read.hpp>
#include <gqe/optimizer/single_char_columns.hpp>

#include <cudf/types.hpp>

#include <algorithm>
#include <cstdint>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace gqe::optimizer {

namespace {

/// Build the comparison `op` over `lhs` and `rhs`, or nullptr if `op` is not a comparison.
std::unique_ptr<expression> make_comparison(cudf::binary_operator op,
                                            std::shared_ptr<expression> lhs,
                                            std::shared_ptr<expression> rhs)
{
  switch (op) {
    case cudf::binary_operator::EQUAL:
      return std::make_unique<equal_expression>(std::move(lhs), std::move(rhs));
    case cudf::binary_operator::NOT_EQUAL:
      return std::make_unique<not_equal_expression>(std::move(lhs), std::move(rhs));
    case cudf::binary_operator::LESS:
      return std::make_unique<less_expression>(std::move(lhs), std::move(rhs));
    case cudf::binary_operator::LESS_EQUAL:
      return std::make_unique<less_equal_expression>(std::move(lhs), std::move(rhs));
    case cudf::binary_operator::GREATER:
      return std::make_unique<greater_expression>(std::move(lhs), std::move(rhs));
    case cudf::binary_operator::GREATER_EQUAL:
      return std::make_unique<greater_equal_expression>(std::move(lhs), std::move(rhs));
    default: return nullptr;
  }
}

/// Return the input of `expr` if it is a cast to a string, and `expr` otherwise. Plans made by an
/// older DataFusion against an `Int8` column compare `CAST(col AS STRING)` with a literal.
expression* peel_string_cast(expression* expr)
{
  if (expr->type() == expression::expression_type::cast &&
      dynamic_cast<cast_expression const*>(expr)->out_type() ==
        cudf::data_type(cudf::type_id::STRING)) {
    return expr->children()[0];
  }
  return expr;
}

bool is_string(expression const* expr, std::vector<cudf::data_type> const& column_types)
{
  return expr->data_type(column_types).id() == cudf::type_id::STRING;
}

}  // namespace

class single_char_literal::apply_visitor : public logical::relation_visitor {
 public:
  apply_visitor(single_char_literal const& rule,
                std::unordered_map<logical::relation const*, std::vector<bool>> const& flags,
                bool& rule_applied)
    : _rule{rule}, _flags{flags}, _rule_applied{rule_applied}
  {
  }

  void visit_relation(logical::relation* rel) override
  {
    visit_children(rel);  // post-order: the flags of all relations are known up front

    auto const input = input_flags(rel);
    if (std::none_of(input.begin(), input.end(), [](bool flag) { return flag; })) { return; }

    bool applied_here = false;
    auto modifier =
      [&](expression* expr,
          std::vector<cudf::data_type> const& column_types) -> std::unique_ptr<expression> {
      if (expr->type() != expression::expression_type::binary_op) { return nullptr; }
      auto const* op = dynamic_cast<binary_op_expression const*>(expr);
      auto children  = expr->children();
      if (children.size() != 2) { return nullptr; }

      // Find the single-character column side. If both sides are such columns, both are bytes
      // and nothing is to be rewritten.
      auto* const lhs        = peel_string_cast(children[0]);
      auto* const rhs        = peel_string_cast(children[1]);
      auto const lhs_is_char = is_single_char_value(lhs, input);
      auto const rhs_is_char = is_single_char_value(rhs, input);
      if (lhs_is_char && rhs_is_char) {
        // Both sides are bytes, so a cast of either to a string is not needed.
        if (is_comparison(op->binary_operator()) && (lhs != children[0] || rhs != children[1])) {
          applied_here = true;
          return make_comparison(op->binary_operator(),
                                 std::shared_ptr<expression>{lhs->clone()},
                                 std::shared_ptr<expression>{rhs->clone()});
        }
        return nullptr;
      }
      if (!lhs_is_char && !rhs_is_char) { return nullptr; }
      auto const char_side  = lhs_is_char ? 0 : 1;
      auto const other_side = 1 - char_side;
      auto* other           = children[other_side];

      // Only a comparison with a string is of interest; everything else is left alone.
      if (!is_comparison(op->binary_operator()) || !is_string(other, column_types)) {
        return nullptr;
      }

      auto const* literal = dynamic_cast<literal_expression<std::string> const*>(other);
      if (literal == nullptr) {
        throw std::invalid_argument(
          "A single-character (CHAR(1)) column can only be compared with a string literal or with "
          "another single-character column, but was compared with: " +
          other->to_string());
      }
      if (literal->is_null()) { return nullptr; }

      auto const value = literal->value();
      if (value.size() != 1 || static_cast<unsigned char>(value[0]) > 0x7f) {
        throw std::invalid_argument(
          std::format("A single-character (CHAR(1)) column can only be compared with a literal of "
                      "exactly one ASCII character, but was compared with '{}'",
                      value));
      }

      std::shared_ptr<expression> column{(char_side == 0 ? lhs : rhs)->clone()};
      std::shared_ptr<expression> byte =
        std::make_shared<literal_expression<int8_t>>(static_cast<int8_t>(value[0]));
      applied_here = true;
      return char_side == 0 ? make_comparison(op->binary_operator(), column, byte)
                            : make_comparison(op->binary_operator(), byte, column);
    };

    _rule.rewrite_relation_expressions(rel, std::move(modifier), transform_direction::UP);
    _rule_applied |= applied_here;

    // What is left of a single-character column can only be used as a byte. The comparisons that
    // are valid on a string have been rewritten above, so any other use needs a string.
    auto validator =
      [&](expression* expr,
          std::vector<cudf::data_type> const& column_types) -> std::unique_ptr<expression> {
      auto const children = expr->children();
      auto const has_flagged_child =
        std::any_of(children.begin(), children.end(), [&](expression* child) {
          return is_single_char_value(child, input);
        });
      if (!has_flagged_child) { return nullptr; }

      switch (expr->type()) {
        case expression::expression_type::scalar_function:
          throw std::invalid_argument(
            "A single-character (CHAR(1)) column cannot be the argument of a string function "
            "(LIKE, SUBSTR, and the like), but was used in: " +
            expr->to_string());
        case expression::expression_type::cast:
          throw std::invalid_argument(
            "A single-character (CHAR(1)) column can only be cast inside a comparison, but was "
            "used in: " +
            expr->to_string());
        case expression::expression_type::if_then_else:
        case expression::expression_type::binary_op: {
          auto const mixes_with_string =
            std::any_of(children.begin(), children.end(), [&](expression* child) {
              return !is_single_char_value(child, input) && is_string(child, column_types);
            });
          if (mixes_with_string) {
            throw std::invalid_argument(
              "A single-character (CHAR(1)) column cannot be combined with a string expression, "
              "but was used in: " +
              expr->to_string());
          }
          return nullptr;
        }
        default: return nullptr;
      }
    };
    _rule.rewrite_relation_expressions(rel, std::move(validator), transform_direction::UP);
  }

 private:
  static bool is_comparison(cudf::binary_operator op)
  {
    return op == cudf::binary_operator::EQUAL || op == cudf::binary_operator::NOT_EQUAL ||
           op == cudf::binary_operator::LESS || op == cudf::binary_operator::LESS_EQUAL ||
           op == cudf::binary_operator::GREATER || op == cudf::binary_operator::GREATER_EQUAL;
  }

  /// Flags of the columns that the expressions of `rel` refer to.
  std::vector<bool> input_flags(logical::relation* rel) const
  {
    using relation_type = logical::relation::relation_type;
    switch (rel->type()) {
      case relation_type::read:
        // A partial filter refers to the columns of the table, not to the projected output.
        return single_char_base_columns(*_rule.get_catalog(),
                                        static_cast<logical::read_relation*>(rel)->table_name());
      case relation_type::join: {
        auto children = rel->children_unsafe();
        std::vector<bool> both(_flags.at(children[0]));
        both.insert(both.end(), _flags.at(children[1]).begin(), _flags.at(children[1]).end());
        return both;
      }
      case relation_type::filter:
      case relation_type::project:
      case relation_type::aggregate:
      case relation_type::sort:
      case relation_type::top_k:
      case relation_type::window: return _flags.at(rel->children_unsafe()[0]);
      default: return {};
    }
  }

  single_char_literal const& _rule;
  std::unordered_map<logical::relation const*, std::vector<bool>> const& _flags;
  bool& _rule_applied;
};

std::shared_ptr<logical::relation> single_char_literal::apply(
  std::shared_ptr<logical::relation> root, bool& rule_applied) const
{
  auto const flags = analyze_single_char_columns(root.get(), *get_catalog());
  apply_visitor visitor{*this, flags, rule_applied};
  root->accept(visitor);
  return root;
}

}  // namespace gqe::optimizer
