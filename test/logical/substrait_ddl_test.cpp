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

// Unit tests for parse_ddl_command (CreateTableExtension decoding, storage_kind parsing).

#include <gqe/catalog.hpp>
#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/logical/from_substrait.hpp>
#include <gqe/logical/read.hpp>
#include <gqe/logical/write.hpp>
#include <gqe/task_manager_context.hpp>
#include <gqe/utility/serialization.hpp>

#include <gtest/gtest.h>

#include <cudf/types.hpp>
#include <proto/copy_extension.pb.h>
#include <proto/ddl_extension.pb.h>

#include <google/protobuf/any.pb.h>
#include <substrait/algebra.pb.h>
#include <unistd.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

constexpr std::string_view kTypeUrl = "type.googleapis.com/gqe.proto.CreateTableExtension";

// Build a DdlRel with a 3-column INT64 schema and no AdvancedExtension.
substrait::DdlRel make_ddl_rel(std::string const& table_name,
                               int num_cols,
                               substrait::DdlRel::DdlOp op = substrait::DdlRel::DDL_OP_CREATE)
{
  substrait::DdlRel ddl;
  ddl.mutable_named_object()->add_names(table_name);
  ddl.set_op(op);
  auto* schema = ddl.mutable_table_schema();
  for (int i = 0; i < num_cols; ++i) {
    schema->add_names("col" + std::to_string(i));
    schema->mutable_struct_()->add_types()->mutable_i64()->set_nullability(
      substrait::Type::NULLABILITY_REQUIRED);
  }
  return ddl;
}

// Pack a CreateTableExtension into the DdlRel's AdvancedExtension.
void attach_extension(substrait::DdlRel& ddl, gqe::proto::CreateTableExtension const& ext)
{
  std::string encoded;
  ASSERT_TRUE(ext.SerializeToString(&encoded));
  auto* enh = ddl.mutable_advanced_extension()->mutable_enhancement();
  enh->set_type_url(std::string(kTypeUrl));
  enh->set_value(encoded);
}

}  // namespace

class SubstraitDdlTest : public ::testing::Test {
 protected:
  // parse_ddl_command doesn't require registered tables for these tests, but substrait_parser
  // requires a non-null catalog.
  gqe::task_manager_context task_manager_ctx{};
  gqe::catalog catalog_{&task_manager_ctx};
  gqe::optimization_parameters opt_params = gqe::make_optimization_parameters(true);
  gqe::substrait_parser parser{&catalog_, &opt_params};
};

// ---------------------------------------------------------------------------
// No extension → empty unique_keys
// ---------------------------------------------------------------------------

TEST_F(SubstraitDdlTest, NoExtensionReturnsEmptyUniqueKeys)
{
  auto ddl = make_ddl_rel("t", 3);
  auto cmd = parser.parse_ddl_command(ddl);
  EXPECT_TRUE(cmd.unique_keys.empty());
}

// ---------------------------------------------------------------------------
// CHAR(1) columns
// ---------------------------------------------------------------------------

namespace {

// Build a DdlRel with columns (flag CHAR(1), tiny TINYINT, name STRING).
substrait::DdlRel make_char1_ddl_rel(int fixed_char_length = 1)
{
  substrait::DdlRel ddl;
  ddl.mutable_named_object()->add_names("t");
  ddl.set_op(substrait::DdlRel::DDL_OP_CREATE);
  auto* schema = ddl.mutable_table_schema();
  schema->add_names("flag");
  auto* flag = schema->mutable_struct_()->add_types()->mutable_fixed_char();
  flag->set_length(fixed_char_length);
  flag->set_nullability(substrait::Type::NULLABILITY_REQUIRED);
  schema->add_names("tiny");
  schema->mutable_struct_()->add_types()->mutable_i8()->set_nullability(
    substrait::Type::NULLABILITY_REQUIRED);
  schema->add_names("name");
  schema->mutable_struct_()->add_types()->mutable_string()->set_nullability(
    substrait::Type::NULLABILITY_REQUIRED);
  return ddl;
}

}  // namespace

TEST_F(SubstraitDdlTest, FixedCharOneIsStoredAsInt8WithSingleCharLogicalType)
{
  auto const cmd = parser.parse_ddl_command(make_char1_ddl_rel());

  ASSERT_EQ(cmd.column_types.size(), 3);
  EXPECT_EQ(cmd.column_types[0], cudf::data_type{cudf::type_id::INT8});
  EXPECT_EQ(cmd.column_types[1], cudf::data_type{cudf::type_id::INT8});
  EXPECT_EQ(cmd.column_types[2], cudf::data_type{cudf::type_id::STRING});

  // Only the CHAR(1) column carries the logical type; a TINYINT with the same storage type does
  // not.
  ASSERT_EQ(cmd.column_logical_types.size(), 3);
  EXPECT_EQ(cmd.column_logical_types[0], gqe::logical_column_type::single_char);
  EXPECT_EQ(cmd.column_logical_types[1], gqe::logical_column_type::none);
  EXPECT_EQ(cmd.column_logical_types[2], gqe::logical_column_type::none);
}

TEST_F(SubstraitDdlTest, FixedCharOtherThanOneIsRejected)
{
  EXPECT_THROW(parser.parse_ddl_command(make_char1_ddl_rel(2)), std::invalid_argument);
  EXPECT_THROW(parser.parse_ddl_command(make_char1_ddl_rel(0)), std::invalid_argument);
}

TEST_F(SubstraitDdlTest, PlainColumnsHaveNoLogicalType)
{
  auto const cmd = parser.parse_ddl_command(make_ddl_rel("t", 3));
  ASSERT_EQ(cmd.column_logical_types.size(), 3);
  for (auto const type : cmd.column_logical_types) {
    EXPECT_EQ(type, gqe::logical_column_type::none);
  }
}

// ---------------------------------------------------------------------------
// Single-column unique key
// ---------------------------------------------------------------------------

TEST_F(SubstraitDdlTest, SingleColumnUniqueKeyRoundTrips)
{
  auto ddl = make_ddl_rel("t", 3);
  gqe::proto::CreateTableExtension ext;
  ext.add_unique_keys()->add_column_indices(1);  // UNIQUE (col1)
  attach_extension(ddl, ext);

  auto cmd = parser.parse_ddl_command(ddl);
  ASSERT_EQ(cmd.unique_keys.size(), 1u);
  ASSERT_EQ(cmd.unique_keys[0].size(), 1u);
  EXPECT_EQ(cmd.unique_keys[0][0], 1u);
}

// ---------------------------------------------------------------------------
// Composite unique key
// ---------------------------------------------------------------------------

TEST_F(SubstraitDdlTest, CompositeUniqueKeyRoundTrips)
{
  auto ddl = make_ddl_rel("t", 3);
  gqe::proto::CreateTableExtension ext;
  auto* uk = ext.add_unique_keys();
  uk->add_column_indices(0);
  uk->add_column_indices(1);
  attach_extension(ddl, ext);

  auto cmd = parser.parse_ddl_command(ddl);
  ASSERT_EQ(cmd.unique_keys.size(), 1u);
  ASSERT_EQ(cmd.unique_keys[0].size(), 2u);
  EXPECT_EQ(cmd.unique_keys[0][0], 0u);
  EXPECT_EQ(cmd.unique_keys[0][1], 1u);
}

// ---------------------------------------------------------------------------
// Multiple keys — order preserved
// ---------------------------------------------------------------------------

TEST_F(SubstraitDdlTest, MultipleKeysOrderPreserved)
{
  auto ddl = make_ddl_rel("t", 4);
  gqe::proto::CreateTableExtension ext;
  // key 0: singleton {2}
  ext.add_unique_keys()->add_column_indices(2);
  // key 1: composite {0, 1}
  auto* uk = ext.add_unique_keys();
  uk->add_column_indices(0);
  uk->add_column_indices(1);
  attach_extension(ddl, ext);

  auto cmd = parser.parse_ddl_command(ddl);
  ASSERT_EQ(cmd.unique_keys.size(), 2u);
  ASSERT_EQ(cmd.unique_keys[0], (std::vector<std::size_t>{2u}));
  ASSERT_EQ(cmd.unique_keys[1], (std::vector<std::size_t>{0u, 1u}));
}

// ---------------------------------------------------------------------------
// Out-of-bounds column index → throws std::invalid_argument
// ---------------------------------------------------------------------------

TEST_F(SubstraitDdlTest, IndexOutOfBoundsThrows)
{
  auto ddl = make_ddl_rel("t", 3);  // columns 0, 1, 2
  gqe::proto::CreateTableExtension ext;
  ext.add_unique_keys()->add_column_indices(99);  // column 99 doesn't exist
  attach_extension(ddl, ext);

  EXPECT_THROW(parser.parse_ddl_command(ddl), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Empty column_indices in a key → throws std::invalid_argument
// ---------------------------------------------------------------------------

TEST_F(SubstraitDdlTest, EmptyColumnIndicesThrows)
{
  auto ddl = make_ddl_rel("t", 3);
  gqe::proto::CreateTableExtension ext;
  ext.add_unique_keys();  // no column_indices
  attach_extension(ddl, ext);

  EXPECT_THROW(parser.parse_ddl_command(ddl), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Wrong type_url → extension silently ignored
// ---------------------------------------------------------------------------

TEST_F(SubstraitDdlTest, WrongTypeUrlIgnoredSilently)
{
  auto ddl = make_ddl_rel("t", 3);
  gqe::proto::CreateTableExtension ext;
  ext.add_unique_keys()->add_column_indices(0);
  std::string encoded;
  ASSERT_TRUE(ext.SerializeToString(&encoded));

  auto* enh = ddl.mutable_advanced_extension()->mutable_enhancement();
  enh->set_type_url("type.googleapis.com/some.other.Message");
  enh->set_value(encoded);

  auto cmd = parser.parse_ddl_command(ddl);
  EXPECT_TRUE(cmd.unique_keys.empty());
}

// ---------------------------------------------------------------------------
// Malformed Any payload → silently ignored (ParseFromString returns false)
// ---------------------------------------------------------------------------

TEST_F(SubstraitDdlTest, MalformedPayloadIgnoredSilently)
{
  auto ddl  = make_ddl_rel("t", 3);
  auto* enh = ddl.mutable_advanced_extension()->mutable_enhancement();
  enh->set_type_url(std::string(kTypeUrl));
  enh->set_value("not-valid-protobuf-bytes\xff\xfe");

  auto cmd = parser.parse_ddl_command(ddl);
  EXPECT_TRUE(cmd.unique_keys.empty());
}

// ---------------------------------------------------------------------------
// CREATE OR REPLACE also parses extension
// ---------------------------------------------------------------------------

TEST_F(SubstraitDdlTest, CreateOrReplaceAlsoDecodesExtension)
{
  auto ddl = make_ddl_rel("t", 2, substrait::DdlRel::DDL_OP_CREATE_OR_REPLACE);
  gqe::proto::CreateTableExtension ext;
  auto* uk = ext.add_unique_keys();
  uk->add_column_indices(0);
  uk->add_column_indices(1);
  attach_extension(ddl, ext);

  auto cmd = parser.parse_ddl_command(ddl);
  ASSERT_EQ(cmd.unique_keys.size(), 1u);
  EXPECT_EQ(cmd.unique_keys[0], (std::vector<std::size_t>{0u, 1u}));
}

// ---------------------------------------------------------------------------
// DROP TABLE: schema branch is never entered → empty unique_keys
// ---------------------------------------------------------------------------

TEST_F(SubstraitDdlTest, DropTableNoExtensionParsed)
{
  substrait::DdlRel ddl;
  ddl.mutable_named_object()->add_names("t");
  ddl.set_op(substrait::DdlRel::DDL_OP_DROP);

  auto cmd = parser.parse_ddl_command(ddl);
  EXPECT_TRUE(cmd.unique_keys.empty());
}

// ===========================================================================
// storage_kind tests
// ===========================================================================

namespace {

gqe::proto::StorageOptionValue str_opt(std::string s)
{
  gqe::proto::StorageOptionValue v;
  v.set_string_val(std::move(s));
  return v;
}

gqe::proto::StorageOptionValue int_opt(int64_t n)
{
  gqe::proto::StorageOptionValue v;
  v.set_int_val(n);
  return v;
}

gqe::proto::StorageOptionValue int_list_opt(std::initializer_list<int64_t> ns)
{
  gqe::proto::StorageOptionValue v;
  for (auto n : ns)
    v.mutable_int_list_val()->add_values(n);
  return v;
}

// Build a DdlRel with typed storage_options packed into the extension.
substrait::DdlRel make_ddl_with_storage(
  std::map<std::string, gqe::proto::StorageOptionValue> const& storage_options)
{
  auto ddl = make_ddl_rel("t", 1);
  gqe::proto::CreateTableExtension ext;
  for (auto const& [k, v] : storage_options)
    (*ext.mutable_storage_options())[k] = v;
  attach_extension(ddl, ext);
  return ddl;
}

}  // namespace

// ---------------------------------------------------------------------------
// Default: no extension → shared_segment_memory
// ---------------------------------------------------------------------------

TEST_F(SubstraitDdlTest, NoExtensionDefaultsToSharedSegmentMemory)
{
  auto ddl = make_ddl_rel("t", 1);
  auto cmd = parser.parse_ddl_command(ddl);
  EXPECT_TRUE(std::holds_alternative<gqe::storage_kind::shared_segment_memory>(cmd.storage));
}

// ---------------------------------------------------------------------------
// device_memory — requires device_id
// ---------------------------------------------------------------------------

TEST_F(SubstraitDdlTest, StorageKindDeviceMemory)
{
  auto ddl =
    make_ddl_with_storage({{"storage_kind", str_opt("device_memory")}, {"device_id", int_opt(2)}});
  auto cmd = parser.parse_ddl_command(ddl);
  ASSERT_TRUE(std::holds_alternative<gqe::storage_kind::device_memory>(cmd.storage));
  EXPECT_EQ(std::get<gqe::storage_kind::device_memory>(cmd.storage).device_id.value(), 2);
}

// ---------------------------------------------------------------------------
// numa_pool_memory / shared_numa_pool_memory — require numa_node_id
// ---------------------------------------------------------------------------

TEST_F(SubstraitDdlTest, StorageKindNumaPoolMemory)
{
  auto ddl = make_ddl_with_storage(
    {{"storage_kind", str_opt("numa_pool_memory")}, {"numa_node_id", int_opt(1)}});
  auto cmd = parser.parse_ddl_command(ddl);
  ASSERT_TRUE(std::holds_alternative<gqe::storage_kind::numa_pool_memory>(cmd.storage));
  EXPECT_EQ(std::get<gqe::storage_kind::numa_pool_memory>(cmd.storage).numa_node_id, 1);
}

TEST_F(SubstraitDdlTest, StorageKindSharedNumaPoolMemory)
{
  auto ddl = make_ddl_with_storage(
    {{"storage_kind", str_opt("shared_numa_pool_memory")}, {"numa_node_id", int_opt(3)}});
  auto cmd = parser.parse_ddl_command(ddl);
  ASSERT_TRUE(std::holds_alternative<gqe::storage_kind::shared_numa_pool_memory>(cmd.storage));
  EXPECT_EQ(std::get<gqe::storage_kind::shared_numa_pool_memory>(cmd.storage).numa_node_id, 3);
}

// ---------------------------------------------------------------------------
// numa_memory / numa_pinned_memory — require numa_node_set, optional page_kind
// ---------------------------------------------------------------------------

TEST_F(SubstraitDdlTest, StorageKindNumaMemoryDefaultPageKind)
{
  auto ddl = make_ddl_with_storage(
    {{"storage_kind", str_opt("numa_memory")}, {"numa_node_set", int_list_opt({0, 1, 2})}});
  auto cmd = parser.parse_ddl_command(ddl);
  ASSERT_TRUE(std::holds_alternative<gqe::storage_kind::numa_memory>(cmd.storage));
  auto const& m = std::get<gqe::storage_kind::numa_memory>(cmd.storage);
  EXPECT_TRUE(m.numa_node_set.contains(0));
  EXPECT_TRUE(m.numa_node_set.contains(1));
  EXPECT_TRUE(m.numa_node_set.contains(2));
  EXPECT_EQ(m.page_kind, gqe::page_kind::system_default);
}

TEST_F(SubstraitDdlTest, StorageKindNumaPinnedMemoryWithPageKind)
{
  auto ddl = make_ddl_with_storage({{"storage_kind", str_opt("numa_pinned_memory")},
                                    {"numa_node_set", int_list_opt({0, 1})},
                                    {"page_kind", str_opt("huge2mb")}});
  auto cmd = parser.parse_ddl_command(ddl);
  ASSERT_TRUE(std::holds_alternative<gqe::storage_kind::numa_pinned_memory>(cmd.storage));
  auto const& m = std::get<gqe::storage_kind::numa_pinned_memory>(cmd.storage);
  EXPECT_TRUE(m.numa_node_set.contains(0));
  EXPECT_TRUE(m.numa_node_set.contains(1));
  EXPECT_EQ(m.page_kind, gqe::page_kind::huge2mb);
}

// ---------------------------------------------------------------------------
// Case insensitivity (page_kind only; storage_kind covered by integration tests)
// ---------------------------------------------------------------------------

TEST_F(SubstraitDdlTest, PageKindCaseInsensitive)
{
  auto ddl = make_ddl_with_storage({{"storage_kind", str_opt("numa_pinned_memory")},
                                    {"numa_node_set", int_list_opt({0})},
                                    {"page_kind", str_opt("HUGE2MB")}});
  auto cmd = parser.parse_ddl_command(ddl);
  ASSERT_TRUE(std::holds_alternative<gqe::storage_kind::numa_pinned_memory>(cmd.storage));
  EXPECT_EQ(std::get<gqe::storage_kind::numa_pinned_memory>(cmd.storage).page_kind,
            gqe::page_kind::huge2mb);
}

// ---------------------------------------------------------------------------
// Range validation for narrowed int values
// ---------------------------------------------------------------------------

TEST_F(SubstraitDdlTest, StorageKindOverflowDeviceIdRejected)
{
  auto ddl = make_ddl_with_storage(
    {{"storage_kind", str_opt("device_memory")},
     {"device_id", int_opt(static_cast<int64_t>(std::numeric_limits<int>::max()) + 1)}});
  EXPECT_THROW(parser.parse_ddl_command(ddl), std::invalid_argument);
}

TEST_F(SubstraitDdlTest, NumaNodeSetNegativeEntryRejected)
{
  auto ddl = make_ddl_with_storage(
    {{"storage_kind", str_opt("numa_memory")}, {"numa_node_set", int_list_opt({0, -1})}});
  EXPECT_THROW(parser.parse_ddl_command(ddl), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// parquet_file storage_kind
// ---------------------------------------------------------------------------

TEST_F(SubstraitDdlTest, StorageKindParquetFileEmptyDirectoryRejected)
{
  // A unique, freshly-emptied temp directory so get_parquet_files finds no files and throws.
  // The PID keeps concurrent test processes from sharing a directory; remove_all clears any
  // stale leftovers from a previous run.
  auto const tmp_dir = std::filesystem::temp_directory_path() /
                       ("gqe_substrait_ddl_test_parquet_" + std::to_string(::getpid()));
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  auto ddl = make_ddl_with_storage(
    {{"storage_kind", str_opt("parquet_file")}, {"location", str_opt(tmp_dir.string())}});
  EXPECT_THROW(parser.parse_ddl_command(ddl), std::invalid_argument);

  std::filesystem::remove_all(tmp_dir);
}

TEST_F(SubstraitDdlTest, StorageKindParquetFileMissingLocationRejected)
{
  auto ddl = make_ddl_with_storage({{"storage_kind", str_opt("parquet_file")}});
  EXPECT_THROW(parser.parse_ddl_command(ddl), std::invalid_argument);
}

namespace {

// Build a COPY of table "t" from @p path whose source format is set by @p set_format.
template <typename SetFormat>
substrait::Plan make_copy_plan(std::string const& path, SetFormat set_format)
{
  substrait::Plan copy;
  auto* write = copy.add_relations()->mutable_rel()->mutable_write();
  write->set_op(substrait::WriteRel::WRITE_OP_INSERT);
  write->mutable_named_table()->add_names("t");
  *write->mutable_table_schema() = make_ddl_rel("t", 1).table_schema();
  auto* file = write->mutable_input()->mutable_read()->mutable_local_files()->add_items();
  file->set_uri_path(path);
  set_format(*file);
  return copy;
}

}  // namespace

namespace {

// Build `COPY t TO '<path>' (FORMAT snapshot)` as gqe-cli encodes it.
substrait::Plan make_export_plan(std::string const& path)
{
  substrait::Plan plan;
  auto* write = plan.add_relations()->mutable_rel()->mutable_write();
  write->set_op(substrait::WriteRel::WRITE_OP_CTAS);
  write->set_create_mode(substrait::WriteRel::CREATE_MODE_ERROR_IF_EXISTS);
  write->set_output(substrait::WriteRel::OUTPUT_MODE_NO_OUTPUT);
  *write->mutable_table_schema() = make_ddl_rel("t", 1).table_schema();
  gqe::proto::SnapshotWriteOptions options;
  options.set_output_directory(path);
  write->mutable_extension_table()->mutable_detail()->PackFrom(options);
  auto* read = write->mutable_input()->mutable_read();
  read->mutable_named_table()->add_names("t");
  *read->mutable_base_schema() = make_ddl_rel("t", 1).table_schema();
  return plan;
}

// A unique, empty snapshot path, removed when the guard goes out of scope.
struct snapshot_path_guard {
  std::filesystem::path path = std::filesystem::temp_directory_path() /
                               ("gqe_substrait_snapshot_" + std::to_string(::getpid()));
  snapshot_path_guard() { std::filesystem::remove_all(path); }
  ~snapshot_path_guard()
  {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

}  // namespace

TEST_F(SubstraitDdlTest, CopyFormatSnapshotLoadsWithoutAReadWritePlan)
{
  substrait::Plan create;
  *create.add_relations()->mutable_rel()->mutable_ddl() =
    make_ddl_with_storage({{"storage_kind", str_opt("system_memory")}});
  auto bytes = create.SerializeAsString();
  EXPECT_TRUE(parser.from_binary(bytes.data(), bytes.size()).empty());

  snapshot_path_guard const snapshot;
  auto const root = gqe::utility::serialized_table_root(snapshot.path, opt_params);
  std::filesystem::create_directories(root);

  auto const copy = make_copy_plan(snapshot.path.string(), [](auto& file) {
    file.mutable_extension()->PackFrom(gqe::proto::SnapshotReadOptions{});
  });
  bytes           = copy.SerializeAsString();
  auto queries    = parser.from_binary(bytes.data(), bytes.size());
  ASSERT_EQ(queries.size(), 1U);
  EXPECT_EQ(queries[0].relation, nullptr);
  ASSERT_NE(queries[0].snapshot, nullptr);
  EXPECT_EQ(queries[0].snapshot->snapshot_direction(),
            gqe::physical::snapshot_relation::direction::load);
  EXPECT_EQ(queries[0].snapshot->table_name(), "t");
  EXPECT_EQ(queries[0].snapshot->snapshot_root(), root.string());
}

TEST_F(SubstraitDdlTest, CopyFormatSnapshotWithOtherLayoutNamesAvailableLayouts)
{
  substrait::Plan create;
  *create.add_relations()->mutable_rel()->mutable_ddl() =
    make_ddl_with_storage({{"storage_kind", str_opt("system_memory")}});
  auto bytes = create.SerializeAsString();
  EXPECT_TRUE(parser.from_binary(bytes.data(), bytes.size()).empty());

  // A complete snapshot exported under another zone-map partition size.
  snapshot_path_guard const snapshot;
  auto other_params                    = opt_params;
  other_params.zone_map_partition_size = opt_params.zone_map_partition_size + 1;
  auto const other_root = gqe::utility::serialized_table_root(snapshot.path, other_params);
  std::filesystem::create_directories(other_root);
  std::ofstream{gqe::utility::serialized_snapshot_marker_path(other_root)};

  auto const copy = make_copy_plan(snapshot.path.string(), [](auto& file) {
    file.mutable_extension()->PackFrom(gqe::proto::SnapshotReadOptions{});
  });
  bytes           = copy.SerializeAsString();
  try {
    std::ignore = parser.from_binary(bytes.data(), bytes.size());
    FAIL() << "a snapshot under another layout must not load";
  } catch (std::invalid_argument const& error) {
    auto const layout = other_root.lexically_relative(snapshot.path / "serialized_data").string();
    EXPECT_NE(std::string{error.what()}.find(layout), std::string::npos) << error.what();
  }
}

TEST_F(SubstraitDdlTest, CopyToSnapshotExportsTheNamedTable)
{
  substrait::Plan create;
  *create.add_relations()->mutable_rel()->mutable_ddl() =
    make_ddl_with_storage({{"storage_kind", str_opt("system_memory")}});
  auto bytes = create.SerializeAsString();
  EXPECT_TRUE(parser.from_binary(bytes.data(), bytes.size()).empty());

  snapshot_path_guard const snapshot;
  bytes        = make_export_plan(snapshot.path.string()).SerializeAsString();
  auto queries = parser.from_binary(bytes.data(), bytes.size());
  ASSERT_EQ(queries.size(), 1U);
  EXPECT_EQ(queries[0].relation, nullptr);
  ASSERT_NE(queries[0].snapshot, nullptr);
  EXPECT_EQ(queries[0].snapshot->snapshot_direction(),
            gqe::physical::snapshot_relation::direction::save);
  EXPECT_EQ(queries[0].snapshot->table_name(), "t");
  EXPECT_EQ(queries[0].snapshot->snapshot_root(),
            gqe::utility::serialized_table_root(snapshot.path, opt_params).string());
}

TEST_F(SubstraitDdlTest, CopyToRejectsRequestPartsItWouldIgnore)
{
  substrait::Plan create;
  *create.add_relations()->mutable_rel()->mutable_ddl() =
    make_ddl_with_storage({{"storage_kind", str_opt("system_memory")}});
  auto bytes = create.SerializeAsString();
  EXPECT_TRUE(parser.from_binary(bytes.data(), bytes.size()).empty());
  snapshot_path_guard const snapshot;

  auto const read = [](substrait::WriteRel& write) {
    return write.mutable_input()->mutable_read();
  };
  std::vector<std::pair<std::string, std::function<void(substrait::WriteRel&)>>> const cases{
    {"replace if exists",
     [](auto& write) {
       write.set_create_mode(substrait::WriteRel::CREATE_MODE_REPLACE_IF_EXISTS);
     }},
    {"named-table destination",
     [](auto& write) { write.mutable_named_table()->add_names("other"); }},
    {"unknown destination",
     [](auto& write) { write.mutable_extension_table()->mutable_detail()->set_type_url("x"); }},
    {"two source names", [&](auto& write) { read(write)->mutable_named_table()->add_names("u"); }},
    {"filter", [&](auto& write) { read(write)->mutable_filter(); }},
    {"projection", [&](auto& write) { read(write)->mutable_projection(); }},
    {"missing table",
     [&](auto& write) { read(write)->mutable_named_table()->set_names(0, "missing"); }},
    {"partial schema",
     [](auto& write) { *write.mutable_table_schema() = make_ddl_rel("t", 0).table_schema(); }},
  };
  for (auto const& [name, mutate] : cases) {
    auto plan = make_export_plan(snapshot.path.string());
    mutate(*plan.mutable_relations(0)->mutable_rel()->mutable_write());
    bytes = plan.SerializeAsString();
    EXPECT_THROW(parser.from_binary(bytes.data(), bytes.size()), std::invalid_argument) << name;
  }

  // An export never replaces a snapshot.
  std::filesystem::create_directories(
    gqe::utility::serialized_table_root(snapshot.path, opt_params));
  bytes = make_export_plan(snapshot.path.string()).SerializeAsString();
  EXPECT_THROW(parser.from_binary(bytes.data(), bytes.size()), std::invalid_argument);
}

TEST_F(SubstraitDdlTest, CopyFormatSnapshotIntoNonEmptyTableRejected)
{
  substrait::Plan create;
  *create.add_relations()->mutable_rel()->mutable_ddl() =
    make_ddl_with_storage({{"storage_kind", str_opt("system_memory")}});
  auto bytes = create.SerializeAsString();
  EXPECT_TRUE(parser.from_binary(bytes.data(), bytes.size()).empty());
  std::vector<cudf::data_type> const types{catalog_.column_types("t")};
  catalog_.append_table_statistics("t", gqe::table_statistics{int64_t{5}, types});

  // Loading appends, so a snapshot into a table that already holds rows would duplicate them.
  auto const copy = make_copy_plan("/nonexistent/dataset", [](auto& file) {
    file.mutable_extension()->PackFrom(gqe::proto::SnapshotReadOptions{});
  });
  bytes           = copy.SerializeAsString();
  EXPECT_THROW(parser.from_binary(bytes.data(), bytes.size()), std::invalid_argument);
}

TEST_F(SubstraitDdlTest, CopyUnknownFormatExtensionRejected)
{
  substrait::Plan create;
  *create.add_relations()->mutable_rel()->mutable_ddl() =
    make_ddl_with_storage({{"storage_kind", str_opt("system_memory")}});
  auto bytes = create.SerializeAsString();
  EXPECT_TRUE(parser.from_binary(bytes.data(), bytes.size()).empty());

  auto const copy = make_copy_plan("/nonexistent/dataset", [](auto& file) {
    file.mutable_extension()->set_type_url("type.googleapis.com/gqe.proto.Unknown");
  });
  bytes           = copy.SerializeAsString();
  EXPECT_THROW(parser.from_binary(bytes.data(), bytes.size()), std::invalid_argument);
}

TEST_F(SubstraitDdlTest, CopyRejectsRequestPartsItWouldIgnore)
{
  substrait::Plan create;
  *create.add_relations()->mutable_rel()->mutable_ddl() =
    make_ddl_with_storage({{"storage_kind", str_opt("system_memory")}});
  auto bytes = create.SerializeAsString();
  EXPECT_TRUE(parser.from_binary(bytes.data(), bytes.size()).empty());

  auto const file = [](substrait::WriteRel& write) {
    return write.mutable_input()->mutable_read()->mutable_local_files()->mutable_items(0);
  };
  std::vector<std::pair<std::string, std::function<void(substrait::WriteRel&)>>> const cases{
    {"non-INSERT op", [](auto& write) { write.set_op(substrait::WriteRel::WRITE_OP_DELETE); }},
    {"create mode",
     [](auto& write) {
       write.set_create_mode(substrait::WriteRel::CREATE_MODE_REPLACE_IF_EXISTS);
     }},
    {"returning modified records",
     [](auto& write) { write.set_output(substrait::WriteRel::OUTPUT_MODE_MODIFIED_RECORDS); }},
    {"multi-part table name", [](auto& write) { write.mutable_named_table()->add_names("t2"); }},
    {"second file",
     [](auto& write) {
       auto const first = write.input().read().local_files().items(0);
       *write.mutable_input()->mutable_read()->mutable_local_files()->add_items() = first;
     }},
    {"glob path", [&](auto& write) { file(write)->set_uri_path_glob("/data/*.parquet"); }},
    {"byte range", [&](auto& write) { file(write)->set_length(10); }},
    {"filter", [](auto& write) { write.mutable_input()->mutable_read()->mutable_filter(); }},
    {"projection",
     [](auto& write) { write.mutable_input()->mutable_read()->mutable_projection(); }},
    {"unknown column", [](auto& write) { write.mutable_table_schema()->set_names(0, "other"); }},
    {"missing column",
     [](auto& write) { *write.mutable_table_schema() = make_ddl_rel("t", 0).table_schema(); }},
  };

  for (auto const& [name, mutate] : cases) {
    auto copy = make_copy_plan("/nonexistent/parquet", [](auto& item) { item.mutable_parquet(); });
    mutate(*copy.mutable_relations(0)->mutable_rel()->mutable_write());
    bytes = copy.SerializeAsString();
    EXPECT_THROW(parser.from_binary(bytes.data(), bytes.size()), std::invalid_argument) << name;
  }
}
