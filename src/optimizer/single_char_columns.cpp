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

#include <gqe/optimizer/single_char_columns.hpp>

#include <gqe/expression/column_reference.hpp>
#include <gqe/logical/aggregate.hpp>
#include <gqe/logical/fetch.hpp>
#include <gqe/logical/filter.hpp>
#include <gqe/logical/join.hpp>
#include <gqe/logical/project.hpp>
#include <gqe/logical/read.hpp>
#include <gqe/logical/set.hpp>
#include <gqe/logical/sort.hpp>
#include <gqe/logical/top_k.hpp>
#include <gqe/logical/user_defined.hpp>
#include <gqe/logical/window.hpp>
#include <gqe/logical/write.hpp>

#include <cudf/aggregation.hpp>

#include <algorithm>
#include <cassert>
#include <cstddef>

namespace gqe::optimizer {

bool is_single_char_value(expression const* expr, std::vector<bool> const& flags)
{
  switch (expr->type()) {
    case expression::expression_type::column_reference: {
      auto const idx = static_cast<std::size_t>(
        dynamic_cast<column_reference_expression const*>(expr)->column_idx());
      return idx < flags.size() && flags[idx];
    }
    case expression::expression_type::if_then_else: {
      // The children are the condition, the `then` result and the `else` result.
      auto const children = expr->children();
      return children.size() == 3 && is_single_char_value(children[1], flags) &&
             is_single_char_value(children[2], flags);
    }
    default: return false;
  }
}

namespace {

using flag_map = std::unordered_map<logical::relation const*, std::vector<bool>>;

class analysis_visitor : public logical::relation_visitor {
 public:
  analysis_visitor(catalog const& cat, flag_map& flags) : _catalog{cat}, _flags{flags} {}

  void visit(logical::read_relation* read) override
  {
    visit_children(read);
    auto const& names = read->column_names();
    std::vector<bool> flags(names.size(), false);
    if (_catalog.has_table(read->table_name())) {
      for (std::size_t i = 0; i < names.size(); ++i) {
        flags[i] = _catalog.column_logical_type(read->table_name(), names[i]) ==
                   logical_column_type::single_char;
      }
    }
    _flags[read] = std::move(flags);
  }

  void visit(logical::filter_relation* filter) override
  {
    visit_children(filter);
    _flags[filter] = select(child_flags(filter, 0), filter->projection_indices());
  }

  void visit(logical::project_relation* project) override
  {
    visit_children(project);
    auto const& input = child_flags(project, 0);
    std::vector<bool> flags;
    for (auto const* expr : project->output_expressions_unsafe()) {
      flags.push_back(is_single_char_value(expr, input));
    }
    _flags[project] = std::move(flags);
  }

  void visit(logical::aggregate_relation* aggregate) override
  {
    visit_children(aggregate);
    auto const& input = child_flags(aggregate, 0);
    std::vector<bool> flags;
    // The group-by keys come first; a key that is a plain column reference keeps its flag.
    for (auto const* key : aggregate->keys_unsafe()) {
      flags.push_back(is_single_char_value(key, input));
    }
    // The minimum or maximum of a single-character column is one of its values; any other
    // aggregate result is a computed value.
    for (auto const& [kind, expr] : aggregate->measures_unsafe()) {
      flags.push_back((kind == cudf::aggregation::MIN || kind == cudf::aggregation::MAX) &&
                      is_single_char_value(expr, input));
    }
    _flags[aggregate] = std::move(flags);
  }

  void visit(logical::join_relation* join) override
  {
    visit_children(join);
    auto const& left  = child_flags(join, 0);
    auto const& right = child_flags(join, 1);
    std::vector<bool> both(left);
    both.insert(both.end(), right.begin(), right.end());
    _flags[join] = select(both, join->projection_indices());
  }

  void visit(logical::set_relation* set_op) override
  {
    visit_children(set_op);
    auto const& left = child_flags(set_op, 0);
    switch (set_op->set_operator()) {
      case logical::set_relation::set_union:
      case logical::set_relation::set_union_all: {
        // Only a column that is single-character in every input is one in the output.
        auto const& right = child_flags(set_op, 1);
        std::vector<bool> flags(left.size(), false);
        for (std::size_t i = 0; i < flags.size() && i < right.size(); ++i) {
          flags[i] = left[i] && right[i];
        }
        _flags[set_op] = std::move(flags);
        break;
      }
      case logical::set_relation::set_intersect:
      case logical::set_relation::set_minus:
        // The result is a subset of the left input.
        _flags[set_op] = left;
        break;
    }
  }

  void visit(logical::sort_relation* sort) override { pass_through(sort); }
  void visit(logical::fetch_relation* fetch) override { pass_through(fetch); }
  void visit(logical::top_k_relation* top_k) override { pass_through(top_k); }
  void visit(logical::write_relation* write) override { pass_through(write); }

  void visit(logical::window_relation* window) override
  {
    visit_children(window);
    // The window function result is appended after the input columns. The Substrait parser accepts
    // only the RANK and SUM window functions (parse_window_function_expression), and both compute
    // a new value, so the result is never a single-character column. If window MIN or MAX is
    // ever supported, keep the flag for them like the aggregate branch does, when the argument is
    // a single-character value (see is_single_char_value).
    std::vector<bool> flags(child_flags(window, 0));
    flags.push_back(false);
    _flags[window] = std::move(flags);
  }

  void visit(logical::user_defined_relation* user_defined) override
  {
    visit_children(user_defined);
    _flags[user_defined] = std::vector<bool>(user_defined->num_columns(), false);
  }

 private:
  void pass_through(logical::relation* rel)
  {
    visit_children(rel);
    _flags[rel] = child_flags(rel, 0);
  }

  std::vector<bool> const& child_flags(logical::relation* rel, std::size_t child_idx) const
  {
    return _flags.at(rel->children_unsafe().at(child_idx));
  }

  static std::vector<bool> select(std::vector<bool> const& input,
                                  std::vector<cudf::size_type> const& indices)
  {
    std::vector<bool> flags;
    flags.reserve(indices.size());
    for (auto const idx : indices) {
      flags.push_back(static_cast<std::size_t>(idx) < input.size() && input[idx]);
    }
    return flags;
  }

  catalog const& _catalog;
  flag_map& _flags;
};

}  // namespace

std::vector<bool> single_char_base_columns(catalog const& cat, std::string const& table_name)
{
  if (!cat.has_table(table_name)) { return {}; }
  auto const logical_types = cat.column_logical_types(table_name);
  std::vector<bool> flags;
  flags.reserve(logical_types.size());
  std::ranges::transform(logical_types, std::back_inserter(flags), [](auto type) {
    return type == logical_column_type::single_char;
  });
  return flags;
}

std::unordered_map<logical::relation const*, std::vector<bool>> analyze_single_char_columns(
  logical::relation* root, catalog const& cat)
{
  flag_map flags;
  analysis_visitor visitor{cat, flags};
  root->accept(visitor);
  return flags;
}

}  // namespace gqe::optimizer
