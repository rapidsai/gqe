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

#pragma once

#include <gqe/physical/relation.hpp>

#include <string>
#include <vector>

namespace gqe::physical {

/**
 * @brief Loads an in-memory table from, or exports it to, a serialized snapshot.
 *
 * A snapshot already holds the table's compressed row groups, so neither direction goes through a
 * task graph. The task manager runs the relation as one call on rank 0, which publishes the rows.
 * It is a leaf with no output columns, and it is always the root of its plan.
 */
class snapshot_relation : public relation {
 public:
  /// Whether the snapshot is read into the table or written from it.
  enum class direction { load, save };

  /**
   * @brief Construct a snapshot relation.
   *
   * @param[in] dir Whether to load the table from the snapshot or export it to the snapshot.
   * @param[in] table_name Table to load into, which must be empty, or to export.
   * @param[in] snapshot_root Layout leaf directory of the snapshot, as returned by
   * `utility::serialized_table_root`.
   */
  snapshot_relation(direction dir, std::string table_name, std::string snapshot_root)
    : relation({}, {}),
      _direction(dir),
      _table_name(std::move(table_name)),
      _snapshot_root(std::move(snapshot_root))
  {
  }

  [[nodiscard]] relation_type type() const noexcept override { return relation_type::snapshot; }

  /**
   * @copydoc gqe::physical::relation::accept(relation_visitor&)
   */
  void accept(relation_visitor& visitor) override { visitor.visit(this); }

  /// Whether the snapshot is loaded or exported.
  [[nodiscard]] direction snapshot_direction() const noexcept { return _direction; }

  /// Table to load into or to export.
  [[nodiscard]] std::string const& table_name() const noexcept { return _table_name; }

  /// Layout leaf directory of the snapshot.
  [[nodiscard]] std::string const& snapshot_root() const noexcept { return _snapshot_root; }

  /**
   * @copydoc relation::output_data_types()
   */
  [[nodiscard]] std::vector<cudf::data_type> output_data_types() const override { return {}; }

  /**
   * @copydoc relation::to_string()
   */
  [[nodiscard]] std::string to_string() const override;

 private:
  direction _direction;
  std::string _table_name;
  std::string _snapshot_root;
};

}  // namespace gqe::physical
