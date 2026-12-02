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

#include <gqe/types.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

/**
 * @file
 * @brief Formats an offline planner gives the compression units of a load.
 *
 * A plan is a JSON object with one entry per compression unit:
 *
 *     {"units": [{"table": "lineitem", "column": "l_comment", "part": "chars", "row_group": 0,
 *                 "format": "ans", "backend": "sm"}, ...]}
 *
 * A unit is named as in the compression unit statistics: its table, its column, its part and the
 * position of its row group among those its write produced. An entry without `row_group` gives
 * every row group of the column part its format, unless an entry names the row group. The backend
 * is `de` with a format of `automatic_de_formats` or `sm` with one of `automatic_sm_formats`; LZ4
 * and Snappy decode on either, so the format alone does not say which side chose it. A unit of
 * format `none` is stored uncompressed and names no backend.
 *
 * An entry that names its row group may also give `uncompressed_size`, the bytes of the unit the
 * plan was made for. Writing a unit of another size is an error, so a plan made for one load is not
 * replayed on a load of other data or another row group layout.
 */
namespace gqe::optimizer {

/// The format a plan gives a compression unit and the backend it was chosen for.
struct planned_format {
  gqe::compression_format format;
  gqe::decompression_backend backend;  ///< `auto_` for a unit stored uncompressed.
};

/// The formats a plan gives the compression units of one table.
class table_compression_plan {
 public:
  /**
   * @brief The format of a unit of @p uncompressed_size bytes, before it is compressed.
   *
   * @param column_position Position of the column among the written columns.
   * @throws std::invalid_argument if the plan names neither the unit nor its column part, or was
   * made for a unit of another size.
   */
  [[nodiscard]] planned_format at(std::size_t column_position,
                                  gqe::column_part part,
                                  std::size_t row_group,
                                  int64_t uncompressed_size) const;

 private:
  friend class compression_plan;

  struct planned_unit {
    planned_format planned;
    std::optional<int64_t> uncompressed_size;
  };

  std::string _table;
  std::vector<std::string> _column_names;
  /// Keyed by column position, part and row group; no row group stands for every row group.
  std::map<std::tuple<std::size_t, gqe::column_part, std::optional<std::size_t>>, planned_unit>
    _units;
};

/// The formats a plan gives the compression units of every table of a load.
class compression_plan {
 public:
  /**
   * @brief Read the plan in the file at @p path.
   *
   * @throws std::runtime_error if the file cannot be read.
   * @throws std::invalid_argument if the plan is malformed, names a unit twice, or gives a unit a
   * format that automatic selection does not use on its backend.
   */
  [[nodiscard]] static compression_plan read(std::string const& path);

  /// Parse the plan in @p json. Throws as `read`.
  [[nodiscard]] static compression_plan parse(std::string_view json);

  /**
   * @brief The units of @p table, whose written columns are @p column_names, in write order.
   *
   * @throws std::invalid_argument if the plan names a column that is not written.
   */
  [[nodiscard]] table_compression_plan table(std::string const& table,
                                             std::span<std::string const> column_names) const;

 private:
  struct unit {
    std::string column;
    gqe::column_part part;
    std::optional<std::size_t> row_group;
    planned_format planned;
    std::optional<int64_t> uncompressed_size;
  };

  std::map<std::string, std::vector<unit>, std::less<>> _units_by_table;
};

}  // namespace gqe::optimizer
