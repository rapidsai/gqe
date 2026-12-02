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

#include <gqe/optimizer/compression_plan.hpp>

#include <gqe/optimizer/compression_cost_model.hpp>

#include <proto/compression_plan.pb.h>

#include <google/protobuf/util/json_util.h>

#include <algorithm>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>

namespace gqe::optimizer {

namespace {

/// The format and backend of @p unit, checked against the candidates of automatic selection. A
/// unit stored uncompressed names no backend.
planned_format parse_planned_format(proto::CompressionPlanUnit const& unit)
{
  auto const format = from_string<gqe::compression_format>(unit.format());
  if (format == gqe::compression_format::none) {
    if (!unit.backend().empty()) {
      throw std::invalid_argument(
        std::format("Compression plan: format none has no backend, not {}", unit.backend()));
    }
    return {format, gqe::decompression_backend::auto_};
  }
  planned_format const planned{format, from_string<gqe::decompression_backend>(unit.backend())};
  auto const contains = [&](auto const& formats) {
    return std::ranges::find(formats, planned.format) != formats.end();
  };
  bool const is_candidate =
    planned.backend == gqe::decompression_backend::de   ? contains(automatic_de_formats)
    : planned.backend == gqe::decompression_backend::sm ? contains(automatic_sm_formats)
                                                        : false;
  if (!is_candidate) {
    throw std::invalid_argument(
      std::format("Compression plan: {} on backend {} is not a candidate of automatic selection",
                  unit.format(),
                  unit.backend()));
  }
  return planned;
}

}  // namespace

planned_format table_compression_plan::at(std::size_t column_position,
                                          gqe::column_part part,
                                          std::size_t row_group,
                                          int64_t uncompressed_size) const
{
  auto unit = _units.find({column_position, part, row_group});
  if (unit == _units.end()) { unit = _units.find({column_position, part, std::nullopt}); }
  if (unit == _units.end()) {
    throw std::invalid_argument(
      std::format("Compression plan has no format for table {}, column {}, part {}, row group {}",
                  _table,
                  _column_names.at(column_position),
                  to_string(part),
                  row_group));
  }
  auto const& planned_size = unit->second.uncompressed_size;
  if (planned_size && *planned_size != uncompressed_size) {
    throw std::invalid_argument(
      std::format("Compression plan was made for {} uncompressed bytes of table {}, column {}, "
                  "part {}, row group {}, which has {}; the plan is for another load",
                  *planned_size,
                  _table,
                  _column_names.at(column_position),
                  to_string(part),
                  row_group,
                  uncompressed_size));
  }
  return unit->second.planned;
}

compression_plan compression_plan::read(std::string const& path)
{
  std::ifstream stream(path);
  if (!stream) { throw std::runtime_error("Cannot read the compression plan " + path); }
  std::string const json{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
  return parse(json);
}

compression_plan compression_plan::parse(std::string_view json)
{
  proto::CompressionPlan message;
  auto const status = google::protobuf::util::JsonStringToMessage(json, &message);
  if (!status.ok()) {
    throw std::invalid_argument("Malformed compression plan: " + std::string(status.message()));
  }

  compression_plan plan;
  std::set<std::tuple<std::string, std::string, gqe::column_part, std::optional<std::size_t>>> seen;
  for (auto const& unit : message.units()) {
    auto const part = from_string<gqe::column_part>(unit.part());
    auto const row_group =
      unit.has_row_group() ? std::optional<std::size_t>{unit.row_group()} : std::nullopt;
    if (!seen.emplace(unit.table(), unit.column(), part, row_group).second) {
      throw std::invalid_argument(
        std::format("Compression plan names table {}, column {}, part {}, row group {} twice",
                    unit.table(),
                    unit.column(),
                    unit.part(),
                    row_group ? std::to_string(*row_group) : "(every)"));
    }
    std::optional<int64_t> uncompressed_size;
    if (unit.has_uncompressed_size()) {
      if (!row_group || unit.uncompressed_size() == 0 ||
          unit.uncompressed_size() > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        throw std::invalid_argument(std::format(
          "Compression plan gives table {}, column {}, part {} an uncompressed size {}; a size "
          "needs a row group and must be positive",
          unit.table(),
          unit.column(),
          unit.part(),
          unit.uncompressed_size()));
      }
      uncompressed_size = static_cast<int64_t>(unit.uncompressed_size());
    }
    plan._units_by_table[unit.table()].push_back(
      {unit.column(), part, row_group, parse_planned_format(unit), uncompressed_size});
  }
  return plan;
}

table_compression_plan compression_plan::table(std::string const& table,
                                               std::span<std::string const> column_names) const
{
  table_compression_plan result;
  result._table = table;
  result._column_names.assign(column_names.begin(), column_names.end());
  auto const units = _units_by_table.find(table);
  if (units == _units_by_table.end()) { return result; }
  for (auto const& unit : units->second) {
    auto const column = std::ranges::find(column_names, unit.column);
    if (column == column_names.end()) {
      throw std::invalid_argument(std::format(
        "Compression plan names column {} of table {}, which is not written", unit.column, table));
    }
    result._units.emplace(
      std::tuple{
        static_cast<std::size_t>(column - column_names.begin()), unit.part, unit.row_group},
      table_compression_plan::planned_unit{unit.planned, unit.uncompressed_size});
  }
  return result;
}

}  // namespace gqe::optimizer
