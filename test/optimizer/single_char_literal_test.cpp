/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights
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
#include <gqe/catalog.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/cast.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/if_then_else.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/expression/scalar_function.hpp>
#include <gqe/logical/aggregate.hpp>
#include <gqe/logical/filter.hpp>
#include <gqe/logical/join.hpp>
#include <gqe/logical/project.hpp>
#include <gqe/logical/read.hpp>
#include <gqe/logical/relation.hpp>
#include <gqe/optimizer/logical_optimization.hpp>
#include <gqe/optimizer/single_char_columns.hpp>
#include <gqe/types.hpp>
#include <gqe_test/base_fixture.hpp>

#include <gtest/gtest.h>

#include <cudf/aggregation.hpp>
#include <cudf/types.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace {

// Columns of the test table: 0 flag (INT8, single char), 1 tiny (INT8), 2 name (STRING),
// 3 flag2 (INT8, single char).
constexpr cudf::size_type flag_col  = 0;
constexpr cudf::size_type tiny_col  = 1;
constexpr cudf::size_type name_col  = 2;
constexpr cudf::size_type flag2_col = 3;

using expr_ptr = std::shared_ptr<gqe::expression>;

expr_ptr col(cudf::size_type i) { return std::make_shared<gqe::column_reference_expression>(i); }
expr_ptr str(std::string s) { return std::make_shared<gqe::literal_expression<std::string>>(s); }
expr_ptr i8(int8_t v) { return std::make_shared<gqe::literal_expression<int8_t>>(v); }

}  // namespace

class SingleCharLiteralTest : public gqe::test::BaseFixture {
 protected:
  SingleCharLiteralTest()
  {
    _catalog = std::make_unique<gqe::catalog>(get_task_manager_ctx());
    _catalog->register_table(
      "t",
      {{"flag", cudf::data_type(cudf::type_id::INT8), gqe::logical_column_type::single_char},
       {"tiny", cudf::data_type(cudf::type_id::INT8)},
       {"name", cudf::data_type(cudf::type_id::STRING)},
       {"flag2", cudf::data_type(cudf::type_id::INT8), gqe::logical_column_type::single_char}},
      gqe::storage_kind::system_memory{},
      gqe::partitioning_schema_kind::none{});
  }

  std::shared_ptr<gqe::logical::relation> read() const
  {
    return std::make_shared<gqe::logical::read_relation>(
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      std::vector<std::string>{"flag", "tiny", "name", "flag2"},
      std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::INT8),
                                   cudf::data_type(cudf::type_id::INT8),
                                   cudf::data_type(cudf::type_id::STRING),
                                   cudf::data_type(cudf::type_id::INT8)},
      "t",
      nullptr);
  }

  std::shared_ptr<gqe::logical::relation> filter(std::shared_ptr<gqe::logical::relation> input,
                                                 expr_ptr condition) const
  {
    return std::make_shared<gqe::logical::filter_relation>(
      std::move(input),
      std::vector<std::shared_ptr<gqe::logical::relation>>{},
      condition->clone(),
      std::vector<cudf::size_type>{0, 1, 2, 3});
  }

  // Optimize `filter(read, condition)` and return the resulting condition.
  gqe::expression const& optimize_filter(expr_ptr condition)
  {
    return optimize_plan(filter(read(), std::move(condition)));
  }

  gqe::expression const& optimize_plan(std::shared_ptr<gqe::logical::relation> plan)
  {
    gqe::optimizer::optimization_configuration config(
      {gqe::optimizer::logical_optimization_rule_type::single_char_literal}, {});
    gqe::optimizer::logical_optimizer optimizer(&config, _catalog.get());
    _optimized = optimizer.optimize(plan);
    auto f     = dynamic_cast<gqe::logical::filter_relation const*>(_optimized.get());
    EXPECT_NE(f, nullptr);
    return *f->condition();
  }

  std::unique_ptr<gqe::catalog> _catalog;
  std::shared_ptr<gqe::logical::relation> _optimized;
};

TEST_F(SingleCharLiteralTest, Equal)
{
  EXPECT_EQ(gqe::equal_expression(col(flag_col), i8('R')),
            optimize_filter(std::make_shared<gqe::equal_expression>(col(flag_col), str("R"))));
}

TEST_F(SingleCharLiteralTest, LiteralOnTheLeft)
{
  EXPECT_EQ(gqe::equal_expression(i8('R'), col(flag_col)),
            optimize_filter(std::make_shared<gqe::equal_expression>(str("R"), col(flag_col))));
}

TEST_F(SingleCharLiteralTest, NotEqual)
{
  EXPECT_EQ(gqe::not_equal_expression(col(flag_col), i8('A')),
            optimize_filter(std::make_shared<gqe::not_equal_expression>(col(flag_col), str("A"))));
}

TEST_F(SingleCharLiteralTest, Ordering)
{
  EXPECT_EQ(gqe::less_expression(col(flag_col), i8('N')),
            optimize_filter(std::make_shared<gqe::less_expression>(col(flag_col), str("N"))));
  EXPECT_EQ(gqe::less_equal_expression(col(flag_col), i8('N')),
            optimize_filter(std::make_shared<gqe::less_equal_expression>(col(flag_col), str("N"))));
  EXPECT_EQ(gqe::greater_expression(col(flag_col), i8('N')),
            optimize_filter(std::make_shared<gqe::greater_expression>(col(flag_col), str("N"))));
  EXPECT_EQ(
    gqe::greater_equal_expression(col(flag_col), i8('N')),
    optimize_filter(std::make_shared<gqe::greater_equal_expression>(col(flag_col), str("N"))));
}

TEST_F(SingleCharLiteralTest, OrChainFromInList)
{
  auto make = [](expr_ptr a, expr_ptr b) {
    return std::make_shared<gqe::logical_or_expression>(
      std::make_shared<gqe::equal_expression>(col(flag_col), std::move(a)),
      std::make_shared<gqe::equal_expression>(col(flag_col), std::move(b)));
  };
  EXPECT_EQ(*make(i8('A'), i8('R')), optimize_filter(make(str("A"), str("R"))));
}

TEST_F(SingleCharLiteralTest, NumericInt8ColumnIsUnchanged)
{
  auto cond = std::make_shared<gqe::equal_expression>(col(tiny_col), str("R"));
  EXPECT_EQ(*cond, optimize_filter(cond));
}

TEST_F(SingleCharLiteralTest, StringColumnIsUnchanged)
{
  auto cond = std::make_shared<gqe::equal_expression>(col(name_col), str("R"));
  EXPECT_EQ(*cond, optimize_filter(cond));
}

TEST_F(SingleCharLiteralTest, TwoSingleCharColumnsAreUnchanged)
{
  auto cond = std::make_shared<gqe::equal_expression>(col(flag_col), col(flag2_col));
  EXPECT_EQ(*cond, optimize_filter(cond));
}

TEST_F(SingleCharLiteralTest, InvalidLiteralsThrow)
{
  for (std::string literal : {"", "ab", "\xc3\xa9"}) {
    EXPECT_THROW(static_cast<void>(optimize_filter(
                   std::make_shared<gqe::equal_expression>(col(flag_col), str(literal)))),
                 std::invalid_argument)
      << "literal of size " << literal.size();
  }
}

TEST_F(SingleCharLiteralTest, ComparisonWithStringColumnThrows)
{
  EXPECT_THROW(static_cast<void>(optimize_filter(
                 std::make_shared<gqe::equal_expression>(col(flag_col), col(name_col)))),
               std::invalid_argument);
}

TEST_F(SingleCharLiteralTest, PropagatesThroughProject)
{
  // Project swaps the columns: output 0 = tiny, output 1 = flag.
  std::vector<std::unique_ptr<gqe::expression>> outputs;
  outputs.push_back(std::make_unique<gqe::column_reference_expression>(tiny_col));
  outputs.push_back(std::make_unique<gqe::column_reference_expression>(flag_col));
  auto project = std::make_shared<gqe::logical::project_relation>(
    read(), std::vector<std::shared_ptr<gqe::logical::relation>>{}, std::move(outputs));
  auto cond = std::make_shared<gqe::logical::filter_relation>(
    project,
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    std::make_unique<gqe::equal_expression>(col(1), str("R")),
    std::vector<cudf::size_type>{0, 1});

  gqe::optimizer::optimization_configuration config(
    {gqe::optimizer::logical_optimization_rule_type::single_char_literal}, {});
  gqe::optimizer::logical_optimizer optimizer(&config, _catalog.get());
  auto optimized = optimizer.optimize(cond);
  auto f         = dynamic_cast<gqe::logical::filter_relation const*>(optimized.get());
  ASSERT_NE(f, nullptr);
  EXPECT_EQ(gqe::equal_expression(col(1), i8('R')), *f->condition());
}

namespace {
// Wrap `input` in a filter on `condition` that keeps every column of `width`.
std::shared_ptr<gqe::logical::relation> filter_on(std::shared_ptr<gqe::logical::relation> input,
                                                  expr_ptr condition,
                                                  cudf::size_type width)
{
  std::vector<cudf::size_type> all(width);
  for (cudf::size_type i = 0; i < width; ++i) {
    all[i] = i;
  }
  return std::make_shared<gqe::logical::filter_relation>(
    std::move(input),
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    condition->clone(),
    std::move(all));
}
}  // namespace

TEST_F(SingleCharLiteralTest, PropagatesThroughJoin)
{
  // Join output = {left.tiny, right.flag2}: column 0 is numeric, column 1 is single-character.
  // The right input's columns follow the left's, so right.flag2 is at index 4 + 3.
  auto join = std::make_shared<gqe::logical::join_relation>(
    read(),
    read(),
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    std::make_unique<gqe::equal_expression>(col(tiny_col), col(4 + tiny_col)),
    gqe::join_type_type::inner,
    std::vector<cudf::size_type>{tiny_col, 4 + flag2_col});
  auto cond = std::make_shared<gqe::logical_or_expression>(
    std::make_shared<gqe::equal_expression>(col(0), str("R")),
    std::make_shared<gqe::equal_expression>(col(1), str("R")));

  auto const& rewritten = optimize_plan(filter_on(join, cond, 2));
  EXPECT_EQ(gqe::logical_or_expression(std::make_shared<gqe::equal_expression>(col(0), str("R")),
                                       std::make_shared<gqe::equal_expression>(col(1), i8('R'))),
            rewritten);
}

TEST_F(SingleCharLiteralTest, PropagatesThroughAggregateKeys)
{
  // Keys {flag, tiny} then one measure: output 0 is single-character, 1 is numeric, 2 is computed.
  std::vector<std::unique_ptr<gqe::expression>> keys;
  keys.push_back(std::make_unique<gqe::column_reference_expression>(flag_col));
  keys.push_back(std::make_unique<gqe::column_reference_expression>(tiny_col));
  std::vector<std::pair<cudf::aggregation::Kind, std::unique_ptr<gqe::expression>>> measures;
  measures.emplace_back(cudf::aggregation::COUNT_ALL,
                        std::make_unique<gqe::column_reference_expression>(flag_col));
  auto aggregate = std::make_shared<gqe::logical::aggregate_relation>(
    read(),
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    std::move(keys),
    std::move(measures));
  auto cond = std::make_shared<gqe::logical_or_expression>(
    std::make_shared<gqe::equal_expression>(col(0), str("R")),
    std::make_shared<gqe::equal_expression>(col(1), str("R")));

  auto const& rewritten = optimize_plan(filter_on(aggregate, cond, 3));
  EXPECT_EQ(gqe::logical_or_expression(std::make_shared<gqe::equal_expression>(col(0), i8('R')),
                                       std::make_shared<gqe::equal_expression>(col(1), str("R"))),
            rewritten);
}

TEST_F(SingleCharLiteralTest, ReadPartialFilterUsesBaseTableIndices)
{
  // The read projects {tiny, flag}, but its partial filter refers to the table's columns, where
  // `flag` is column 0 and `tiny` is column 1.
  auto partial = std::make_unique<gqe::logical_or_expression>(
    std::make_shared<gqe::equal_expression>(col(flag_col), str("R")),
    std::make_shared<gqe::equal_expression>(col(tiny_col), str("R")));
  auto read_rel = std::make_shared<gqe::logical::read_relation>(
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    std::vector<std::string>{"tiny", "flag"},
    std::vector<cudf::data_type>{cudf::data_type(cudf::type_id::INT8),
                                 cudf::data_type(cudf::type_id::INT8)},
    "t",
    std::move(partial));

  gqe::optimizer::optimization_configuration config(
    {gqe::optimizer::logical_optimization_rule_type::single_char_literal}, {});
  gqe::optimizer::logical_optimizer optimizer(&config, _catalog.get());
  auto optimized = optimizer.optimize(read_rel);
  auto r         = dynamic_cast<gqe::logical::read_relation const*>(optimized.get());
  ASSERT_NE(r, nullptr);
  ASSERT_NE(r->partial_filter_unsafe(), nullptr);
  EXPECT_EQ(
    gqe::logical_or_expression(std::make_shared<gqe::equal_expression>(col(flag_col), i8('R')),
                               std::make_shared<gqe::equal_expression>(col(tiny_col), str("R"))),
    *r->partial_filter_unsafe());
}

TEST_F(SingleCharLiteralTest, MinAndMaxMeasuresKeepTheMarker)
{
  // Measures {min(flag), max(tiny), count}: only the first is single-character.
  std::vector<std::pair<cudf::aggregation::Kind, std::unique_ptr<gqe::expression>>> measures;
  measures.emplace_back(cudf::aggregation::MIN,
                        std::make_unique<gqe::column_reference_expression>(flag_col));
  measures.emplace_back(cudf::aggregation::MAX,
                        std::make_unique<gqe::column_reference_expression>(tiny_col));
  measures.emplace_back(cudf::aggregation::COUNT_ALL,
                        std::make_unique<gqe::column_reference_expression>(flag_col));
  auto aggregate = std::make_shared<gqe::logical::aggregate_relation>(
    read(),
    std::vector<std::shared_ptr<gqe::logical::relation>>{},
    std::vector<std::unique_ptr<gqe::expression>>{},
    std::move(measures));
  auto make = [](expr_ptr a, expr_ptr b) {
    return std::make_shared<gqe::logical_or_expression>(
      std::make_shared<gqe::equal_expression>(col(0), std::move(a)),
      std::make_shared<gqe::equal_expression>(col(1), std::move(b)));
  };

  EXPECT_EQ(*make(i8('R'), str("R")),
            optimize_plan(filter_on(aggregate, make(str("R"), str("R")), 3)));
}

TEST_F(SingleCharLiteralTest, CastToStringOfTheColumnIsPeeled)
{
  // A plan made by an older DataFusion against an Int8 column compares CAST(flag AS STRING).
  auto cast =
    std::make_shared<gqe::cast_expression>(col(flag_col), cudf::data_type(cudf::type_id::STRING));
  EXPECT_EQ(gqe::equal_expression(col(flag_col), i8('R')),
            optimize_filter(std::make_shared<gqe::equal_expression>(cast, str("R"))));
  EXPECT_EQ(gqe::equal_expression(i8('R'), col(flag_col)),
            optimize_filter(std::make_shared<gqe::equal_expression>(str("R"), cast)));

  // The cast of a numeric INT8 column is left alone.
  auto numeric = std::make_shared<gqe::equal_expression>(
    std::make_shared<gqe::cast_expression>(col(tiny_col), cudf::data_type(cudf::type_id::STRING)),
    str("R"));
  EXPECT_EQ(*numeric, optimize_filter(numeric));
}

TEST_F(SingleCharLiteralTest, StringFunctionsOnTheColumnThrow)
{
  auto like = std::make_shared<gqe::like_expression>(col(flag_col), "R%", "");
  EXPECT_THROW(static_cast<void>(optimize_filter(like)), std::invalid_argument);

  auto substr = std::make_shared<gqe::equal_expression>(
    std::make_shared<gqe::substr_expression>(col(flag_col), 1, 1), str("R"));
  EXPECT_THROW(static_cast<void>(optimize_filter(substr)), std::invalid_argument);

  // The same functions on a plain string column are not affected.
  auto on_string = std::make_shared<gqe::like_expression>(col(name_col), "R%", "");
  EXPECT_EQ(*on_string, optimize_filter(on_string));
}

TEST_F(SingleCharLiteralTest, CastOutsideAComparisonThrows)
{
  auto cast =
    std::make_shared<gqe::cast_expression>(col(flag_col), cudf::data_type(cudf::type_id::STRING));
  auto cond = std::make_shared<gqe::equal_expression>(cast, col(name_col));
  EXPECT_THROW(static_cast<void>(optimize_filter(cond)), std::invalid_argument);

  auto to_int = std::make_shared<gqe::equal_expression>(
    std::make_shared<gqe::cast_expression>(col(flag_col), cudf::data_type(cudf::type_id::INT32)),
    std::make_shared<gqe::literal_expression<int32_t>>(1));
  EXPECT_THROW(static_cast<void>(optimize_filter(to_int)), std::invalid_argument);
}

TEST_F(SingleCharLiteralTest, MixingWithAStringInABranchThrows)
{
  // COALESCE(flag, '?') compares as a bytes column with a string.
  auto branch = std::make_shared<gqe::equal_expression>(
    std::make_shared<gqe::if_then_else_expression>(
      std::make_shared<gqe::equal_expression>(col(tiny_col), col(tiny_col)),
      col(flag_col),
      str("?")),
    str("R"));
  EXPECT_THROW(static_cast<void>(optimize_filter(branch)), std::invalid_argument);
}

TEST_F(SingleCharLiteralTest, CastsOfTwoSingleCharColumnsAreDropped)
{
  auto cast = [](cudf::size_type i) {
    return std::make_shared<gqe::cast_expression>(col(i), cudf::data_type(cudf::type_id::STRING));
  };
  EXPECT_EQ(
    gqe::equal_expression(col(flag_col), col(flag2_col)),
    optimize_filter(std::make_shared<gqe::equal_expression>(cast(flag_col), cast(flag2_col))));
}

TEST_F(SingleCharLiteralTest, ErrorsInAProjectListPropagateToTheCaller)
{
  // The select list is rewritten through a different path than a filter. An exception from it
  // must reach the caller, so that the node manager can report it, instead of ending the process.
  std::vector<std::unique_ptr<gqe::expression>> outputs;
  outputs.push_back(std::make_unique<gqe::substr_expression>(col(flag_col), 1, 1));
  auto project = std::make_shared<gqe::logical::project_relation>(
    read(), std::vector<std::shared_ptr<gqe::logical::relation>>{}, std::move(outputs));

  gqe::optimizer::optimization_configuration config(
    {gqe::optimizer::logical_optimization_rule_type::single_char_literal}, {});
  gqe::optimizer::logical_optimizer optimizer(&config, _catalog.get());
  EXPECT_THROW(static_cast<void>(optimizer.optimize(project)), std::invalid_argument);
}

namespace {
// CASE WHEN tiny = tiny THEN `then_expr` ELSE `else_expr` END
expr_ptr conditional(expr_ptr then_expr, expr_ptr else_expr)
{
  return std::make_shared<gqe::if_then_else_expression>(
    std::make_shared<gqe::equal_expression>(col(tiny_col), col(tiny_col)),
    std::move(then_expr),
    std::move(else_expr));
}
}  // namespace

TEST_F(SingleCharLiteralTest, ConditionalOfSingleCharColumnsKeepsTheMarker)
{
  // The select list is {CASE .. flag .. flag2, CASE .. flag .. tiny, nested CASE of flags}. Only
  // the first and the last return the byte of a single-character column. This is what
  // `COALESCE(flag, flag2)` looks like after DataFusion has simplified it.
  std::vector<std::unique_ptr<gqe::expression>> outputs;
  outputs.push_back(conditional(col(flag_col), col(flag2_col))->clone());
  outputs.push_back(conditional(col(flag_col), col(tiny_col))->clone());
  outputs.push_back(
    conditional(col(flag_col), conditional(col(flag2_col), col(flag_col)))->clone());
  auto project = std::make_shared<gqe::logical::project_relation>(
    read(), std::vector<std::shared_ptr<gqe::logical::relation>>{}, std::move(outputs));

  auto const flags = gqe::optimizer::analyze_single_char_columns(project.get(), *_catalog);
  EXPECT_EQ(std::vector<bool>({true, false, true}), flags.at(project.get()));

  // A comparison of such a CASE with a literal is rewritten like one of the column.
  auto const& rewritten = optimize_filter(
    std::make_shared<gqe::equal_expression>(conditional(col(flag_col), col(flag2_col)), str("R")));
  EXPECT_EQ(gqe::equal_expression(conditional(col(flag_col), col(flag2_col)), i8('R')), rewritten);
}

TEST_F(SingleCharLiteralTest, ConditionalOfSingleCharColumnsInAStringFunctionThrows)
{
  auto substr =
    std::make_shared<gqe::substr_expression>(conditional(col(flag_col), col(flag2_col)), 1, 1);
  EXPECT_THROW(
    static_cast<void>(optimize_filter(std::make_shared<gqe::equal_expression>(substr, str("R")))),
    std::invalid_argument);
}
