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
#include <gqe/storage/parquet.hpp>

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <gtest/gtest.h>

#include <cudf/types.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

auto const int8_type   = cudf::data_type(cudf::type_id::INT8);
auto const string_type = cudf::data_type(cudf::type_id::STRING);

}  // namespace

// Loading a string column into a single-character (INT8) column converts each character to its
// code.
TEST(ParquetCastTest, SingleCharStringsBecomeBytes)
{
  cudf::test::strings_column_wrapper input({"R", "A", "N"});
  auto const output = gqe::storage::cast(input, int8_type);
  cudf::test::fixed_width_column_wrapper<int8_t> expected({'R', 'A', 'N'});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, output->view());
}

TEST(ParquetCastTest, NullsStayNullWhateverTheirPosition)
{
  // A null row may have no character at all, which must not shift the rows after it.
  cudf::test::strings_column_wrapper input({"R", "", "N", "", "A"},
                                           {true, false, true, false, true});
  auto const output = gqe::storage::cast(input, int8_type);
  std::vector<int8_t> const values{'R', 0, 'N', 0, 'A'};
  std::vector<bool> const validity{true, false, true, false, true};
  cudf::test::fixed_width_column_wrapper<int8_t> expected(
    values.begin(), values.end(), validity.begin());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, output->view());
}

TEST(ParquetCastTest, SlicedColumn)
{
  cudf::test::strings_column_wrapper input({"X", "R", "A", "N", "Y"});
  auto const sliced = cudf::slice(input, {1, 4})[0];
  auto const output = gqe::storage::cast(sliced, int8_type);
  cudf::test::fixed_width_column_wrapper<int8_t> expected({'R', 'A', 'N'});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, output->view());
}

TEST(ParquetCastTest, SlicedColumnWithNulls)
{
  // The rows and the null mask of a slice start in the middle of the parent column.
  cudf::test::strings_column_wrapper input({"X", "R", "", "N", "Y"},
                                           {true, true, false, true, true});
  auto const sliced = cudf::slice(input, {1, 4})[0];
  auto const output = gqe::storage::cast(sliced, int8_type);
  std::vector<int8_t> const values{'R', 0, 'N'};
  std::vector<bool> const validity{true, false, true};
  cudf::test::fixed_width_column_wrapper<int8_t> expected(
    values.begin(), values.end(), validity.begin());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, output->view());
}

TEST(ParquetCastTest, EmptyColumn)
{
  std::vector<std::string> const no_rows;
  cudf::test::strings_column_wrapper input(no_rows.begin(), no_rows.end());
  auto const output = gqe::storage::cast(input, int8_type);
  EXPECT_EQ(output->type(), int8_type);
  EXPECT_EQ(output->size(), 0);
}

TEST(ParquetCastTest, ValuesThatAreNotOneAsciiCharacterAreRejected)
{
  // The total number of bytes equals the number of rows here, so a count of bytes alone would
  // accept it.
  cudf::test::strings_column_wrapper mixed_lengths({"R", "AB", "", "N", "\xC3\xA9"});
  EXPECT_THROW(static_cast<void>(gqe::storage::cast(mixed_lengths, int8_type)),
               std::invalid_argument);

  cudf::test::strings_column_wrapper too_long({"AB"});
  EXPECT_THROW(static_cast<void>(gqe::storage::cast(too_long, int8_type)), std::invalid_argument);

  cudf::test::strings_column_wrapper empty_value({"R", ""});
  EXPECT_THROW(static_cast<void>(gqe::storage::cast(empty_value, int8_type)),
               std::invalid_argument);

  // A single byte of a multi-byte character is not ASCII.
  cudf::test::strings_column_wrapper non_ascii({"\xC3"});
  EXPECT_THROW(static_cast<void>(gqe::storage::cast(non_ascii, int8_type)), std::invalid_argument);
}

TEST(ParquetCastTest, OtherCastsAreUnchanged)
{
  cudf::test::fixed_width_column_wrapper<int32_t> input({1, 2, 3});
  auto const output = gqe::storage::cast(input, int8_type);
  cudf::test::fixed_width_column_wrapper<int8_t> expected({1, 2, 3});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, output->view());
}
