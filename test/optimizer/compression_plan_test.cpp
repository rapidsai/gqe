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

#include <gqe/optimizer/compression_plan.hpp>

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using gqe::column_part;
using gqe::compression_format;
using gqe::decompression_backend;
using gqe::optimizer::compression_plan;

namespace {

std::vector<std::string> const lineitem_columns{"l_orderkey", "l_comment"};
int64_t const unit_bytes = 800;

}  // namespace

/// A unit is found by its column position, part and row group, whatever the order of the plan.
TEST(CompressionPlanTest, UnitsAreFoundByIdentity)
{
  auto const plan     = compression_plan::parse(R"({"units": [
    {"table": "lineitem", "column": "l_comment", "part": "chars", "row_group": 1,
     "format": "lz4", "backend": "de"},
    {"table": "lineitem", "column": "l_orderkey", "part": "value", "row_group": 0,
     "format": "lz4", "backend": "sm"},
    {"table": "orders", "column": "o_orderkey", "part": "value", "row_group": 0,
     "format": "ans", "backend": "sm"},
    {"table": "lineitem", "column": "l_comment", "part": "offsets", "row_group": 0,
     "format": "none"}]})");
  auto const lineitem = plan.table("lineitem", lineitem_columns);

  auto const chars = lineitem.at(1, column_part::chars, 1, unit_bytes);
  EXPECT_EQ(chars.format, compression_format::lz4);
  EXPECT_EQ(chars.backend, decompression_backend::de);
  EXPECT_EQ(lineitem.at(0, column_part::value, 0, unit_bytes).backend, decompression_backend::sm);
  EXPECT_EQ(lineitem.at(1, column_part::offsets, 0, unit_bytes).format, compression_format::none);
  EXPECT_THROW(std::ignore = lineitem.at(1, column_part::offsets, 1, unit_bytes),
               std::invalid_argument);
  EXPECT_THROW(std::ignore = lineitem.at(0, column_part::value, 1, unit_bytes),
               std::invalid_argument);
}

/// An entry without a row group covers every row group of its column part, and one that names the
/// row group takes precedence.
TEST(CompressionPlanTest, ColumnPartEntryCoversEveryRowGroup)
{
  auto const plan     = compression_plan::parse(R"({"units": [
    {"table": "lineitem", "column": "l_orderkey", "part": "value", "format": "cascaded",
     "backend": "sm"},
    {"table": "lineitem", "column": "l_orderkey", "part": "value", "row_group": 2,
     "format": "lz4", "backend": "de"}]})");
  auto const lineitem = plan.table("lineitem", lineitem_columns);
  EXPECT_EQ(lineitem.at(0, column_part::value, 0, unit_bytes).format, compression_format::cascaded);
  EXPECT_EQ(lineitem.at(0, column_part::value, 7, unit_bytes).format, compression_format::cascaded);
  EXPECT_EQ(lineitem.at(0, column_part::value, 2, unit_bytes).format, compression_format::lz4);
  EXPECT_THROW(std::ignore = lineitem.at(1, column_part::chars, 0, unit_bytes),
               std::invalid_argument);
}

/// A table the plan does not name has no units, so every lookup is an error.
TEST(CompressionPlanTest, UnplannedTableHasNoUnits)
{
  auto const plan = compression_plan::parse(R"({"units": []})");
  EXPECT_THROW(
    std::ignore = plan.table("lineitem", lineitem_columns).at(0, column_part::value, 0, unit_bytes),
    std::invalid_argument);
}

TEST(CompressionPlanTest, InvalidPlansAreRejected)
{
  auto const parse = [](std::string const& unit) {
    return compression_plan::parse(R"({"units": [)" + unit + "]}");
  };
  std::string const valid =
    R"({"table": "t", "column": "c", "part": "value", "row_group": 0, "format": "ans",
        "backend": "sm"})";
  EXPECT_NO_THROW(std::ignore = parse(valid));
  EXPECT_THROW(std::ignore = parse(valid + "," + valid), std::invalid_argument);
  EXPECT_THROW(std::ignore = compression_plan::parse("not json"), std::invalid_argument);
  // ANS does not decode on the engine, and the backend has to be named.
  EXPECT_THROW(std::ignore = parse(R"({"table": "t", "column": "c", "part": "value",
    "row_group": 0, "format": "ans", "backend": "de"})"),
               std::invalid_argument);
  EXPECT_THROW(std::ignore = parse(R"({"table": "t", "column": "c", "part": "value",
    "row_group": 0, "format": "ans", "backend": "auto"})"),
               std::invalid_argument);
  // A unit stored uncompressed names no backend.
  EXPECT_THROW(std::ignore = parse(R"({"table": "t", "column": "c", "part": "value",
    "row_group": 0, "format": "none", "backend": "sm"})"),
               std::invalid_argument);
  EXPECT_THROW(std::ignore = parse(R"({"table": "t", "column": "c", "part": "values",
    "row_group": 0, "format": "ans", "backend": "sm"})"),
               std::invalid_argument);
  // A size needs a row group and has to be positive.
  EXPECT_THROW(std::ignore = parse(R"({"table": "t", "column": "c", "part": "value",
    "format": "ans", "backend": "sm", "uncompressed_size": 8})"),
               std::invalid_argument);
  EXPECT_THROW(std::ignore = parse(R"({"table": "t", "column": "c", "part": "value",
    "row_group": 0, "format": "ans", "backend": "sm", "uncompressed_size": 0})"),
               std::invalid_argument);
  // A column that the write does not write.
  EXPECT_THROW(std::ignore = parse(valid).table("t", lineitem_columns), std::invalid_argument);
}

/// A unit whose entry gives its uncompressed size is checked against it; other units are not.
TEST(CompressionPlanTest, UncompressedSizeIsChecked)
{
  auto const plan     = compression_plan::parse(R"({"units": [
    {"table": "lineitem", "column": "l_orderkey", "part": "value", "row_group": 0,
     "format": "ans", "backend": "sm", "uncompressed_size": 800},
    {"table": "lineitem", "column": "l_orderkey", "part": "value", "format": "ans",
     "backend": "sm"}]})");
  auto const lineitem = plan.table("lineitem", lineitem_columns);
  EXPECT_EQ(lineitem.at(0, column_part::value, 0, 800).format, compression_format::ans);
  EXPECT_THROW(std::ignore = lineitem.at(0, column_part::value, 0, 808), std::invalid_argument);
  EXPECT_EQ(lineitem.at(0, column_part::value, 1, 808).format, compression_format::ans);
}

TEST(CompressionPlanTest, UnreadableFileIsAnError)
{
  EXPECT_THROW(std::ignore = compression_plan::read("/nonexistent/plan.json"), std::runtime_error);
}
