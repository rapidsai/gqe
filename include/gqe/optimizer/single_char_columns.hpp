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

#include <gqe/catalog.hpp>
#include <gqe/expression/expression.hpp>
#include <gqe/logical/relation.hpp>

#include <string>
#include <unordered_map>
#include <vector>

namespace gqe {
namespace optimizer {

/**
 * @brief Return which columns of a catalog table are single-character columns.
 *
 * @param cat Catalog that holds the table.
 * @param table_name Table to look up.
 * @return One flag per column of the table in catalog order; all false if the table is not
 * registered.
 */
[[nodiscard]] std::vector<bool> single_char_base_columns(catalog const& cat,
                                                         std::string const& table_name);

/**
 * @brief Whether an expression evaluates to a single-character value, given the flags of the
 * columns it reads.
 *
 * That is a reference to a flagged column, or an `if_then_else` whose `then` and `else` results are
 * both single-character values (`CASE WHEN c THEN l_returnflag ELSE l_linestatus END`, or the
 * `COALESCE` of two such columns, which DataFusion simplifies to that `CASE`).
 *
 * @param expr Expression to inspect.
 * @param flags One flag per input column of the relation that evaluates `expr`.
 * @return true if the value of `expr` is the byte of a single-character column.
 */
[[nodiscard]] bool is_single_char_value(expression const* expr, std::vector<bool> const& flags);

/**
 * @brief Find which output columns of every relation in a logical plan are single-character
 * columns, i.e. columns declared `CHAR(1)` (see `logical_column_type::single_char`).
 *
 * The flags start at the catalog columns of each `read_relation` and propagate bottom-up. A
 * column keeps its flag when a relation passes it through unchanged: a column reference in a
 * projection or group-by key, a projected column of a filter or join, or a column of a set
 * operation (only when every input has it). A conditional (`CASE`, `COALESCE`) whose result
 * branches are all single-character values keeps the flag too, see `is_single_char_value`. Any
 * other computed column and any aggregate result is not flagged.
 *
 * @param root Root of the logical plan; subquery relations are analyzed as well.
 * @param cat Catalog that holds the tables read by the plan.
 * @return A map from every relation in the plan to one flag per output column of that relation.
 */
[[nodiscard]] std::unordered_map<logical::relation const*, std::vector<bool>>
analyze_single_char_columns(logical::relation* root, catalog const& cat);

}  // namespace optimizer
}  // namespace gqe
