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

#include <gqe/node_manager/result_batches.hpp>

#include <gtest/gtest.h>

#include <arrow/api.h>

#include <memory>
#include <stdexcept>
#include <vector>

namespace {

/// Build a worker result with a sum column, optionally containing a NULL.
std::shared_ptr<arrow::RecordBatch> sum_batch(bool is_nullable, bool is_empty)
{
  arrow::Int64Builder builder;
  if (!is_empty) {
    EXPECT_TRUE(builder.Append(42).ok());
    if (is_nullable) { EXPECT_TRUE(builder.AppendNull().ok()); }
  }
  auto values = builder.Finish().ValueOrDie();
  auto schema = arrow::schema({arrow::field("sum", arrow::int64(), is_nullable)});
  return arrow::RecordBatch::Make(schema, values->length(), {values});
}

}  // namespace

TEST(ResultBatchesTest, CombinesNullableRowsWithEmptyPeerInEitherOrder)
{
  auto const populated = sum_batch(true, false);
  auto const empty     = sum_batch(false, true);
  for (bool is_empty_first : {false, true}) {
    SCOPED_TRACE(is_empty_first);
    auto combined = gqe::node_manager::combine_result_batches(
      is_empty_first ? std::vector{empty, populated} : std::vector{populated, empty});

    ASSERT_NE(combined, nullptr);
    ASSERT_TRUE(combined->ValidateFull().ok());
    EXPECT_TRUE(combined->schema()->field(0)->nullable());
    EXPECT_EQ(combined->num_rows(), 2);
    EXPECT_TRUE(combined->column(0)->Equals(populated->column(0)));
  }
}

TEST(ResultBatchesTest, CombinesPopulatedWorkersAndPreservesNulls)
{
  auto const non_nullable = sum_batch(false, false);
  auto const nullable     = sum_batch(true, false);
  auto combined           = gqe::node_manager::combine_result_batches({non_nullable, nullable});

  ASSERT_NE(combined, nullptr);
  ASSERT_TRUE(combined->ValidateFull().ok());
  EXPECT_TRUE(combined->schema()->field(0)->nullable());
  ASSERT_EQ(combined->num_rows(), 3);
  auto values = std::static_pointer_cast<arrow::Int64Array>(combined->column(0));
  EXPECT_EQ(values->Value(0), 42);
  EXPECT_EQ(values->Value(1), 42);
  EXPECT_TRUE(values->IsNull(2));
}

TEST(ResultBatchesTest, PreservesTypedEmptyResult)
{
  auto combined =
    gqe::node_manager::combine_result_batches({sum_batch(false, true), sum_batch(true, true)});

  ASSERT_NE(combined, nullptr);
  EXPECT_TRUE(combined->ValidateFull().ok());
  EXPECT_EQ(combined->num_rows(), 0);
  EXPECT_TRUE(
    combined->schema()->Equals(arrow::schema({arrow::field("sum", arrow::int64(), true)})));
}

TEST(ResultBatchesTest, KeepsNonNullableFieldsNonNullable)
{
  auto combined =
    gqe::node_manager::combine_result_batches({sum_batch(false, false), sum_batch(false, true)});

  ASSERT_NE(combined, nullptr);
  EXPECT_FALSE(combined->schema()->field(0)->nullable());
  EXPECT_EQ(combined->num_rows(), 1);
}

TEST(ResultBatchesTest, NoWorkerResultsReturnsNoBatch)
{
  EXPECT_EQ(gqe::node_manager::combine_result_batches({}), nullptr);
}

TEST(ResultBatchesTest, RejectsNullWorkerResults)
{
  auto const valid = sum_batch(false, false);
  EXPECT_THROW((void)gqe::node_manager::combine_result_batches({nullptr}), std::logic_error);
  EXPECT_THROW((void)gqe::node_manager::combine_result_batches({nullptr, valid}), std::logic_error);
  EXPECT_THROW((void)gqe::node_manager::combine_result_batches({valid, nullptr}), std::logic_error);
}

TEST(ResultBatchesTest, RejectsDifferentColumnCounts)
{
  auto different =
    arrow::RecordBatch::MakeEmpty(
      arrow::schema({arrow::field("sum", arrow::int64()), arrow::field("count", arrow::int64())}))
      .ValueOrDie();
  EXPECT_THROW((void)gqe::node_manager::combine_result_batches({sum_batch(true, true), different}),
               std::runtime_error);
}

TEST(ResultBatchesTest, RejectsDifferentNamesAndTypes)
{
  for (auto const& field :
       {arrow::field("count", arrow::int64()), arrow::field("sum", arrow::int32())}) {
    SCOPED_TRACE(field->ToString());
    auto different = arrow::RecordBatch::MakeEmpty(arrow::schema({field})).ValueOrDie();
    EXPECT_THROW(
      (void)gqe::node_manager::combine_result_batches({sum_batch(true, true), different}),
      std::runtime_error);
  }
}

TEST(ResultBatchesTest, RejectsDifferentColumnOrder)
{
  auto sum    = arrow::field("sum", arrow::int64());
  auto count  = arrow::field("count", arrow::int64());
  auto first  = arrow::RecordBatch::MakeEmpty(arrow::schema({sum, count})).ValueOrDie();
  auto second = arrow::RecordBatch::MakeEmpty(arrow::schema({count, sum})).ValueOrDie();
  EXPECT_THROW((void)gqe::node_manager::combine_result_batches({first, second}),
               std::runtime_error);
}
