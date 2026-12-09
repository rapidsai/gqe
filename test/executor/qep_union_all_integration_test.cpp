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

#include "../utility.hpp"
#include "utilities.hpp"

#include <gqe/executor/qep_task_graph_transformation.hpp>
#include <gqe/executor/task_graph.hpp>
#include <gqe/expression/binary_op.hpp>
#include <gqe/expression/column_reference.hpp>
#include <gqe/expression/literal.hpp>
#include <gqe/physical/filter.hpp>
#include <gqe/physical/read.hpp>
#include <gqe/physical/set.hpp>
#include <gqe/qep/operator/union_all.hpp>
#include <gqe/qep/physical_qep_transformation.hpp>
#include <gqe/qep/pipeline_normalization.hpp>
#include <gqe/qep/state.hpp>
#include <gqe/storage/parquet.hpp>
#include <gqe/storage/table_provider.hpp>
#include <gqe_test/base_fixture.hpp>

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <cudf/types.hpp>

#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

auto const temp_env = static_cast<cudf::test::TempDirTestEnvironment*>(
  ::testing::AddGlobalTestEnvironment(new cudf::test::TempDirTestEnvironment));

namespace {

namespace physical = gqe::physical;
namespace qep      = gqe::qep;
namespace storage  = gqe::storage;

using int64_column_wrapper = cudf::test::fixed_width_column_wrapper<int64_t>;

class two_table_provider final : public storage::table_provider {
 public:
  two_table_provider(std::shared_ptr<storage::table> left, std::shared_ptr<storage::table> right)
    : _left(std::move(left)), _right(std::move(right))
  {
  }

  [[nodiscard]] std::shared_ptr<storage::table> get_table(
    std::string_view table_name) const override
  {
    if (table_name == "left") { return _left; }
    if (table_name == "right") { return _right; }
    throw std::logic_error("two_table_provider: unknown table " + std::string{table_name});
  }

 private:
  std::shared_ptr<storage::table> _left;
  std::shared_ptr<storage::table> _right;
};

std::shared_ptr<physical::read_relation> make_read(std::string table_name)
{
  auto const int64_type = cudf::data_type{cudf::type_id::INT64};
  return std::make_shared<physical::read_relation>(
    std::vector<std::shared_ptr<physical::relation>>{},
    std::vector<std::string>{"value"},
    std::move(table_name),
    nullptr,
    std::vector<cudf::data_type>{int64_type});
}

}  // namespace

class QepUnionAllIntegrationTest : public gqe::test::BaseFixture {
 protected:
  QepUnionAllIntegrationTest() : ctx_ref{get_task_manager_ctx(), get_query_ctx()}
  {
    // One adapter per file, so sequential execution preserves the chained partition order.
    get_query_ctx()->parameters.num_partitions = 1;
  }

  void expect_union(std::shared_ptr<physical::relation> root,
                    two_table_provider const& provider,
                    int64_column_wrapper const& expected)
  {
    auto identified_plan = gqe_test::make_borrowed_identified_plan(root.get());
    auto lowered =
      qep::physical_qep_transformation(identified_plan, &provider, get_query_ctx()->parameters);
    auto normalized = qep::pipeline_normalization(
      lowered.plan, lowered.output_data_types, lowered.stable_keys, lowered.physical_relations);
    ASSERT_EQ(gqe::test::tasks_of_type<qep::union_all_task>(normalized.plan()).size(), 1);

    auto graph = gqe::qep_task_graph_transform(ctx_ref, normalized);
    ASSERT_NE(graph, nullptr);
    ASSERT_EQ(graph->stage_root_tasks.at(0).size(), 2);
    gqe::test::execute_stage_roots(*graph);

    ASSERT_EQ(graph->root_tasks.size(), 1);
    auto result = graph->root_tasks.front()->qep_state_result();
    ASSERT_TRUE(result.has_value());
    auto table = qep::to_table_view(*result);
    ASSERT_TRUE(table.has_value());
    ASSERT_EQ(table->num_columns(), 1);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(table->column(0), expected);
  }

  gqe::context_reference ctx_ref;
};

TEST_F(QepUnionAllIntegrationTest, ExecutesPhysicalUnionAll)
{
  auto left_table       = make_table_from_columns(int64_column_wrapper{1, 2, 2}.release());
  auto right_table      = make_table_from_columns(int64_column_wrapper{2, 3}.release());
  auto const left_path  = temp_env->get_temp_filepath("union_all_left.parquet");
  auto const right_path = temp_env->get_temp_filepath("union_all_right.parquet");
  write_table_to_file(left_table->view(), {"value"}, left_path);
  write_table_to_file(right_table->view(), {"value"}, right_path);
  two_table_provider provider{
    std::make_shared<storage::parquet_table>(std::vector<std::string>{left_path}),
    std::make_shared<storage::parquet_table>(std::vector<std::string>{right_path})};

  auto union_all =
    std::make_shared<physical::union_all_relation>(make_read("left"), make_read("right"));
  expect_union(union_all, provider, int64_column_wrapper{1, 2, 2, 2, 3});
}

TEST_F(QepUnionAllIntegrationTest, ExecutesFilteredInputWithoutPairingBranches)
{
  auto left_table       = make_table_from_columns(int64_column_wrapper{1, 2, 3}.release());
  auto right_table      = make_table_from_columns(int64_column_wrapper{3, 4}.release());
  auto const left_path  = temp_env->get_temp_filepath("union_all_filtered_left.parquet");
  auto const right_path = temp_env->get_temp_filepath("union_all_filtered_right.parquet");
  write_table_to_file(left_table->view(), {"value"}, left_path);
  write_table_to_file(right_table->view(), {"value"}, right_path);
  two_table_provider provider{
    std::make_shared<storage::parquet_table>(std::vector<std::string>{left_path}),
    std::make_shared<storage::parquet_table>(std::vector<std::string>{right_path})};

  auto left_read = make_read("left");
  auto condition = std::make_unique<gqe::greater_expression>(
    std::make_shared<gqe::column_reference_expression>(0),
    std::make_shared<gqe::literal_expression<int64_t>>(1));
  auto filtered =
    std::make_shared<physical::filter_relation>(std::move(left_read),
                                                std::vector<std::shared_ptr<physical::relation>>{},
                                                std::move(condition),
                                                std::vector<cudf::size_type>{0});
  auto union_all =
    std::make_shared<physical::union_all_relation>(std::move(filtered), make_read("right"));

  // The filter keeps a masked table. Each branch is gathered on its own, so the mask is applied
  // without concatenating the two inputs first. Duplicates from both sides remain.
  expect_union(std::move(union_all), provider, int64_column_wrapper{2, 3, 3, 4});
}

TEST_F(QepUnionAllIntegrationTest, ExecutesSharedChildTwice)
{
  auto table      = make_table_from_columns(int64_column_wrapper{1, 2, 2}.release());
  auto const path = temp_env->get_temp_filepath("union_all_shared.parquet");
  write_table_to_file(table->view(), {"value"}, path);
  auto const parquet = std::make_shared<storage::parquet_table>(std::vector<std::string>{path});
  two_table_provider provider{parquet, parquet};

  // One physical read is both inputs. The pass-through gives the right input its own stream, so
  // each row is emitted twice.
  auto const shared = make_read("left");
  auto union_all    = std::make_shared<physical::union_all_relation>(shared, shared);
  auto identified   = gqe_test::make_borrowed_identified_plan(union_all.get());
  auto lowered =
    qep::physical_qep_transformation(identified, &provider, get_query_ctx()->parameters);
  ASSERT_EQ(gqe::test::tasks_of_type<qep::union_all_pass_through_task>(lowered.plan).size(), 1);

  auto normalized = qep::pipeline_normalization(
    lowered.plan, lowered.output_data_types, lowered.stable_keys, lowered.physical_relations);
  auto graph = gqe::qep_task_graph_transform(ctx_ref, normalized);
  ASSERT_NE(graph, nullptr);
  gqe::test::execute_stage_roots(*graph);

  ASSERT_EQ(graph->root_tasks.size(), 1);
  auto result = graph->root_tasks.front()->qep_state_result();
  ASSERT_TRUE(result.has_value());
  auto table_view = qep::to_table_view(*result);
  ASSERT_TRUE(table_view.has_value());
  ASSERT_EQ(table_view->num_columns(), 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table_view->column(0), int64_column_wrapper{1, 2, 2, 1, 2, 2});
}

TEST_F(QepUnionAllIntegrationTest, ExecutesSharedChildBesideDifferentInput)
{
  auto shared_table      = make_table_from_columns(int64_column_wrapper{1, 2, 2}.release());
  auto other_table       = make_table_from_columns(int64_column_wrapper{3, 4}.release());
  auto const shared_path = temp_env->get_temp_filepath("union_all_mixed_shared.parquet");
  auto const other_path  = temp_env->get_temp_filepath("union_all_mixed_other.parquet");
  write_table_to_file(shared_table->view(), {"value"}, shared_path);
  write_table_to_file(other_table->view(), {"value"}, other_path);
  two_table_provider provider{
    std::make_shared<storage::parquet_table>(std::vector<std::string>{shared_path}),
    std::make_shared<storage::parquet_table>(std::vector<std::string>{other_path})};

  // `(shared UNION ALL shared) UNION ALL other`. The repeated input is emitted twice, then the
  // other input is appended once.
  auto const shared = make_read("left");
  auto const inner  = std::make_shared<physical::union_all_relation>(shared, shared);
  auto const outer  = std::make_shared<physical::union_all_relation>(inner, make_read("right"));
  auto identified   = gqe_test::make_borrowed_identified_plan(outer.get());
  auto lowered =
    qep::physical_qep_transformation(identified, &provider, get_query_ctx()->parameters);
  ASSERT_EQ(gqe::test::tasks_of_type<qep::union_all_task>(lowered.plan).size(), 2);
  ASSERT_EQ(gqe::test::tasks_of_type<qep::union_all_pass_through_task>(lowered.plan).size(), 1);

  auto normalized = qep::pipeline_normalization(
    lowered.plan, lowered.output_data_types, lowered.stable_keys, lowered.physical_relations);
  auto graph = gqe::qep_task_graph_transform(ctx_ref, normalized);
  ASSERT_NE(graph, nullptr);
  gqe::test::execute_stage_roots(*graph);

  ASSERT_EQ(graph->root_tasks.size(), 1);
  auto result = graph->root_tasks.front()->qep_state_result();
  ASSERT_TRUE(result.has_value());
  auto table_view = qep::to_table_view(*result);
  ASSERT_TRUE(table_view.has_value());
  ASSERT_EQ(table_view->num_columns(), 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(table_view->column(0),
                                 int64_column_wrapper{1, 2, 2, 1, 2, 2, 3, 4});
}
