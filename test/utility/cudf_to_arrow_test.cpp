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

#include <gqe/utility/cudf_to_arrow.hpp>

#include <gqe/types.hpp>

#include <gtest/gtest.h>

#include <cudf/types.hpp>

#include <arrow/api.h>
#include <arrow/type.h>
#include <arrow/util/key_value_metadata.h>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

// Test code must live in the global namespace (repo guideline); bring gqe names into scope.
using namespace gqe;

namespace {

cudf::data_type type_of(cudf::type_id id) { return cudf::data_type{id}; }

}  // namespace

TEST(CudfToArrowTest, SingleCharColumnIsReportedAsString)
{
  auto const schema = utility::build_arrow_schema({"flag", "tiny", "name", "key"},
                                                  {type_of(cudf::type_id::INT8),
                                                   type_of(cudf::type_id::INT8),
                                                   type_of(cudf::type_id::STRING),
                                                   type_of(cudf::type_id::INT32)},
                                                  {logical_column_type::single_char,
                                                   logical_column_type::none,
                                                   logical_column_type::none,
                                                   logical_column_type::none});

  ASSERT_EQ(schema->num_fields(), 4);
  // The single-character column is a plain string.
  EXPECT_EQ(schema->field(0)->name(), "flag");
  EXPECT_TRUE(schema->field(0)->type()->Equals(arrow::utf8()));
  // A numeric TINYINT with the same storage type stays an integer.
  EXPECT_TRUE(schema->field(1)->type()->Equals(arrow::int8()));
  // A plain string column is also a string.
  EXPECT_TRUE(schema->field(2)->type()->Equals(arrow::utf8()));
  EXPECT_TRUE(schema->field(3)->type()->Equals(arrow::int32()));
}

TEST(CudfToArrowTest, NoLogicalTypesKeepsTheStorageTypes)
{
  auto const names = std::vector<std::string>{"flag", "key"};
  auto const types =
    std::vector<cudf::data_type>{type_of(cudf::type_id::INT8), type_of(cudf::type_id::INT32)};

  for (auto const& schema :
       {utility::build_arrow_schema(names, types), utility::build_arrow_schema(names, types, {})}) {
    ASSERT_EQ(schema->num_fields(), 2);
    EXPECT_TRUE(schema->field(0)->type()->Equals(arrow::int8()));
    EXPECT_TRUE(schema->field(1)->type()->Equals(arrow::int32()));
  }
}

TEST(CudfToArrowTest, RejectsInconsistentLogicalTypes)
{
  // One logical type for two columns.
  EXPECT_THROW(static_cast<void>(utility::build_arrow_schema(
                 {"a", "b"},
                 {type_of(cudf::type_id::INT8), type_of(cudf::type_id::INT8)},
                 {logical_column_type::single_char})),
               std::invalid_argument);
  // A single-character column must be stored as INT8.
  EXPECT_THROW(static_cast<void>(utility::build_arrow_schema(
                 {"a"}, {type_of(cudf::type_id::INT32)}, {logical_column_type::single_char})),
               std::invalid_argument);
}

namespace {

std::shared_ptr<arrow::RecordBatch> make_batch(std::vector<std::optional<int8_t>> const& bytes)
{
  arrow::Int8Builder flag_builder;
  arrow::Int32Builder key_builder;
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    EXPECT_TRUE((bytes[i] ? flag_builder.Append(*bytes[i]) : flag_builder.AppendNull()).ok());
    EXPECT_TRUE(key_builder.Append(static_cast<int32_t>(i)).ok());
  }
  return arrow::RecordBatch::Make(
    arrow::schema({arrow::field("flag", arrow::int8()), arrow::field("key", arrow::int32())}),
    static_cast<int64_t>(bytes.size()),
    {flag_builder.Finish().ValueOrDie(), key_builder.Finish().ValueOrDie()});
}

}  // namespace

TEST(CudfToArrowTest, SingleCharResultColumnBecomesString)
{
  auto const batch =
    utility::single_char_columns_to_strings(make_batch({'R', std::nullopt, 'A'}), {true, false});

  ASSERT_EQ(batch->num_columns(), 2);
  EXPECT_TRUE(batch->schema()->field(0)->type()->Equals(arrow::utf8()));
  auto const& flags = static_cast<arrow::StringArray const&>(*batch->column(0));
  EXPECT_EQ(flags.GetString(0), "R");
  EXPECT_TRUE(flags.IsNull(1));
  EXPECT_EQ(flags.GetString(2), "A");
  // The other column is untouched.
  EXPECT_TRUE(batch->schema()->field(1)->type()->Equals(arrow::int32()));
}

TEST(CudfToArrowTest, UnflaggedResultIsReturnedAsIs)
{
  auto const input = make_batch({'R'});
  EXPECT_EQ(utility::single_char_columns_to_strings(input, {false, false}), input);
  EXPECT_EQ(utility::single_char_columns_to_strings(nullptr, {}), nullptr);
}

TEST(CudfToArrowTest, RejectsInvalidSingleCharResult)
{
  // Wrong number of flags.
  EXPECT_THROW(
    static_cast<void>(utility::single_char_columns_to_strings(make_batch({'R'}), {true})),
    std::invalid_argument);
  // A flagged column that is not int8.
  EXPECT_THROW(
    static_cast<void>(utility::single_char_columns_to_strings(make_batch({'R'}), {false, true})),
    std::invalid_argument);
  // A byte that is not ASCII.
  EXPECT_THROW(static_cast<void>(
                 utility::single_char_columns_to_strings(make_batch({int8_t{-61}}), {true, false})),
               std::invalid_argument);
}
