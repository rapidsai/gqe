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

#include <gqe/rpc/serialization/statistics.hpp>

#include <gqe/utility/error.hpp>
#include <gqe/utility/helpers.hpp>

#include <format>
#include <optional>
#include <utility>

namespace gqe::rpc {

namespace {

proto::FixedWidthCompressionStatistics serialize_fixed_width(
  fixed_width_compression_statistics const& stats)
{
  proto::FixedWidthCompressionStatistics out;
  out.set_num_compressed_row_groups(stats.num_compressed_row_groups);
  out.set_compressed_size(stats.compressed_size);
  out.set_uncompressed_size(stats.uncompressed_size);
  return out;
}

fixed_width_compression_statistics deserialize_fixed_width(
  proto::FixedWidthCompressionStatistics const& pb)
{
  return {pb.num_compressed_row_groups(), pb.compressed_size(), pb.uncompressed_size()};
}

proto::ColumnCompressionStatistics serialize_column_compression(
  column_compression_statistics const& stats)
{
  proto::ColumnCompressionStatistics out;
  std::visit(
    utility::overloaded{[&](fixed_width_compression_statistics const& fw) {
                          *out.mutable_fixed_width() = serialize_fixed_width(fw);
                        },
                        [&](string_compression_statistics const& str) {
                          auto* msg                     = out.mutable_string();
                          *msg->mutable_offsets_stats() = serialize_fixed_width(str.offsets_stats);
                          *msg->mutable_chars_stats()   = serialize_fixed_width(str.chars_stats);
                        }},
    stats);
  return out;
}

column_compression_statistics deserialize_column_compression(
  proto::ColumnCompressionStatistics const& pb)
{
  switch (pb.stats_case()) {
    case proto::ColumnCompressionStatistics::kFixedWidth:
      return deserialize_fixed_width(pb.fixed_width());
    case proto::ColumnCompressionStatistics::kString:
      return string_compression_statistics{deserialize_fixed_width(pb.string().offsets_stats()),
                                           deserialize_fixed_width(pb.string().chars_stats())};
    default: return fixed_width_compression_statistics{};
  }
}

proto::CompressionUnitStatistics serialize_unit(compression_unit_statistics const& unit)
{
  proto::CompressionUnitStatistics out;
  out.set_column_id(unit.column_id);
  out.set_part(static_cast<int32_t>(unit.part));
  out.set_row_group(unit.row_group);
  out.set_element_type(static_cast<int32_t>(unit.element_type));
  out.set_format(static_cast<int32_t>(unit.format));
  if (unit.backend) { out.set_backend(static_cast<int32_t>(*unit.backend)); }
  out.set_uncompressed_size(unit.uncompressed_size);
  out.set_compressed_size(unit.compressed_size);
  for (auto const& candidate : unit.candidates) {
    auto* pb_candidate = out.add_candidates();
    pb_candidate->set_format(static_cast<int32_t>(candidate.format));
    pb_candidate->set_compressed_size(candidate.compressed_size);
    pb_candidate->set_backend(static_cast<int32_t>(candidate.backend));
  }
  return out;
}

compression_unit_statistics deserialize_unit(proto::CompressionUnitStatistics const& pb)
{
  compression_unit_statistics out{
    .column_id    = pb.column_id(),
    .part         = static_cast<column_part>(pb.part()),
    .row_group    = pb.row_group(),
    .element_type = static_cast<cudf::type_id>(pb.element_type()),
    .format       = static_cast<compression_format>(pb.format()),
    .backend = pb.has_backend() ? std::optional{static_cast<decompression_backend>(pb.backend())}
                                : std::nullopt,
    .uncompressed_size = pb.uncompressed_size(),
    .compressed_size   = pb.compressed_size()};
  out.candidates.reserve(pb.candidates_size());
  for (auto const& candidate : pb.candidates()) {
    out.candidates.push_back({.format  = static_cast<compression_format>(candidate.format()),
                              .backend = static_cast<decompression_backend>(candidate.backend()),
                              .compressed_size = candidate.compressed_size()});
  }
  return out;
}

}  // namespace

proto::TableStatistics serialize_table_statistics(table_statistics const& stats)
{
  proto::TableStatistics out;
  out.set_num_rows(stats.num_rows);
  out.set_num_row_groups(stats.num_row_groups);
  out.set_num_columns(stats.num_columns);
  for (auto const& col : stats.column_stats) {
    auto* pb_col = out.add_column_stats();
    pb_col->set_column_id(col.column_id);
    *pb_col->mutable_compression_stats() = serialize_column_compression(col.compression_stats);
  }
  for (auto const& unit : stats.unit_stats) {
    *out.add_unit_stats() = serialize_unit(unit);
  }
  return out;
}

table_statistics deserialize_table_statistics(proto::TableStatistics const& pb)
{
  // Establish `num_columns == column_stats.size()`, which every consumer indexes on.
  GQE_EXPECTS(std::cmp_equal(pb.num_columns(), pb.column_stats_size()),
              std::format("Table statistics declare {} columns but carry {} column statistics",
                          pb.num_columns(),
                          pb.column_stats_size()));

  table_statistics out;
  out.num_rows       = pb.num_rows();
  out.num_row_groups = pb.num_row_groups();
  out.num_columns    = pb.num_columns();
  out.column_stats.reserve(pb.column_stats_size());
  for (auto const& col : pb.column_stats()) {
    out.column_stats.push_back(
      {col.column_id(), deserialize_column_compression(col.compression_stats())});
  }
  out.unit_stats.reserve(pb.unit_stats_size());
  for (auto const& unit : pb.unit_stats()) {
    out.unit_stats.push_back(deserialize_unit(unit));
  }
  return out;
}

}  // namespace gqe::rpc
