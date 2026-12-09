/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights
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

#include "utilities.hpp"

#include <gqe/communicator.hpp>
#include <gqe/context_reference.hpp>
#include <gqe/query_context.hpp>
#include <gqe/rpc/serialization/storage.hpp>
#include <gqe/rpc/task_migration.hpp>
#include <gqe/storage/descriptor.hpp>
#include <gqe/task_manager_context.hpp>

#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <cudf/column/column.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <nvshmemx.h>
#include <proto/task.pb.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

class SerdesTest : public ::testing::Test {
 protected:
  SerdesTest()
    : task_manager_ctx{[] {
        nvshmemx_uniqueid_t uid;
        nvshmemx_get_uniqueid(&uid);
        gqe::nvshmem_peer_info self_peer{.peer                  = {.rank = 0, .grpc_address = ""},
                                         .nvshmem_pool_base_ptr = nullptr};
        return gqe::multi_process_task_manager_context::default_init(
          0, 1, uid, rmm::cuda_device_id{0}, std::span{&self_peer, 1});
      }()},
      query_ctx(gqe::make_optimization_parameters(true)),
      ctx_ref{task_manager_ctx.get(), &query_ctx}
  {
    query_ctx.query_id = gqe::utility::uuid::generate();
  }
  void TearDown() override { task_manager_ctx->finalize(); }

  std::unique_ptr<gqe::multi_process_task_manager_context> task_manager_ctx;
  gqe::query_context query_ctx;
  gqe::context_reference ctx_ref;
};

TEST_F(SerdesTest, FixedWidthColumns)
{
  cudf::test::fixed_width_column_wrapper<int64_t> col_wrap_0({0, 1, 2, 3, 4, 5},
                                                             {1, 0, 1, 0, 1, 0});
  cudf::test::fixed_width_column_wrapper<float> col_wrap_1({0.0, 1.0, 2.0, 3.0, 4.0, 5.0});
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(col_wrap_0.release());
  columns.push_back(col_wrap_1.release());
  auto table = std::make_unique<cudf::table>(std::move(columns));

  auto& col_0 = table->get_column(0);
  auto& col_1 = table->get_column(1);

  auto col_0_data_location      = reinterpret_cast<uint64_t>(col_0.view().data<std::byte>());
  auto col_0_null_mask_location = reinterpret_cast<uint64_t>(col_0.view().null_mask());
  auto col_1_data_location      = reinterpret_cast<uint64_t>(col_1.view().data<std::byte>());
  auto col_1_null_mask_location = reinterpret_cast<uint64_t>(col_1.view().null_mask());
  gqe::test::executed_task task(ctx_ref, 0, 0, std::move(table));

  auto metadata = task_manager_ctx->migration_service->to_proto(task);

  EXPECT_EQ(metadata.id().id(), "0");
  EXPECT_EQ(metadata.status(), proto::TaskStatus::finished);
  EXPECT_EQ(metadata.result().table().num_rows(), 6);
  EXPECT_EQ(metadata.result().table().columns_size(), 2);
  EXPECT_EQ(metadata.result().table().columns(0).type().type_id(), proto::DataType::INT64);
  EXPECT_EQ(metadata.result().table().columns(0).data_location(), col_0_data_location);
  EXPECT_EQ(metadata.result().table().columns(0).null_mask_location(), col_0_null_mask_location);
  EXPECT_EQ(metadata.result().table().columns(0).null_count(), 3);
  EXPECT_EQ(metadata.result().table().columns(1).type().type_id(), proto::DataType::FLOAT32);
  EXPECT_EQ(metadata.result().table().columns(1).data_location(), col_1_data_location);
  EXPECT_EQ(metadata.result().table().columns(1).null_mask_location(), col_1_null_mask_location);
  EXPECT_EQ(metadata.result().table().columns(1).null_count(), 0);
}

TEST_F(SerdesTest, StringColumn)
{
  std::vector<std::string> strings{"", "this", "is", "a", "column", "of", "strings"};
  cudf::test::strings_column_wrapper strings_column(strings.begin(), strings.end());
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(strings_column.release());
  auto table            = std::make_unique<cudf::table>(std::move(columns));
  auto& string_col      = table->get_column(0);
  auto chars_location   = reinterpret_cast<uint64_t>(string_col.view().data<std::byte>());
  auto offsets_location = reinterpret_cast<uint64_t>(string_col.view().child(0).data<std::byte>());
  gqe::test::executed_task task(ctx_ref, 0, 0, std::move(table));

  auto metadata = task_manager_ctx->migration_service->to_proto(task);
  EXPECT_EQ(metadata.id().id(), "0");
  EXPECT_EQ(metadata.status(), proto::TaskStatus::finished);
  EXPECT_EQ(metadata.result().table().num_rows(), 7);
  EXPECT_EQ(metadata.result().table().columns_size(), 1);
  EXPECT_EQ(metadata.result().table().columns(0).type().type_id(), proto::DataType::STRING);
  EXPECT_EQ(metadata.result().table().columns(0).children_size(), 1);
  EXPECT_EQ(metadata.result().table().columns(0).data_bytes(), 22);
  EXPECT_EQ(metadata.result().table().columns(0).data_location(), chars_location);
  EXPECT_EQ(metadata.result().table().columns(0).children(0).data_location(), offsets_location);
}

TEST_F(SerdesTest, DecimalColumnPreservesScale)
{
  auto const scale = numeric::scale_type{-4};
  cudf::test::fixed_point_column_wrapper<int64_t> col_wrap({12345, -67890}, scale);
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(col_wrap.release());
  auto table = std::make_unique<cudf::table>(std::move(columns));
  gqe::test::executed_task task(ctx_ref, 0, 0, std::move(table));

  auto metadata = task_manager_ctx->migration_service->to_proto(task);

  ASSERT_EQ(metadata.result().table().columns_size(), 1);
  auto const& type = metadata.result().table().columns(0).type();
  EXPECT_EQ(type.type_id(), proto::DataType::DECIMAL64);
  ASSERT_TRUE(type.has_scale());
  EXPECT_EQ(type.scale(), -4);

  gqe::nvshmem_peer_info self_peer{
    .peer = {.rank = 0, .grpc_address = task_manager_ctx->migration_grpc_address()},
    .nvshmem_pool_base_ptr = task_manager_ctx->nvshmem_pool_base_ptr()};
  gqe::nvshmem_task_migration_client client(
    static_cast<gqe::nvshmem_communicator*>(task_manager_ctx->comm.get()),
    std::span{&self_peer, 1});
  task_manager_ctx->migration_service->register_task(&task);
  gqe::test::no_op_task received_task(ctx_ref, 0, 0);
  client.migrate_result(&received_task, {0});
  task_manager_ctx->migration_service->unregister_task(task);

  auto const result = received_task.result();
  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->num_columns(), 1);
  EXPECT_EQ(result->column(0).type().id(), cudf::type_id::DECIMAL64);
  EXPECT_EQ(result->column(0).type().scale(), scale);
  CUDF_TEST_EXPECT_TABLES_EQUAL(*result, *task.result());
}

TEST(StorageDescriptorSerdesTest, SharedMemoryRoundTrips)
{
  auto const table_id = gqe::utility::uuid::from_string("550e8400-e29b-41d4-a716-446655440000");
  gqe::storage::descriptor desc = gqe::storage::shared_memory_descriptor{
    "t1", table_id, 7, {"a"}, {cudf::data_type{cudf::type_id::INT32}}, 1234};

  EXPECT_EQ(gqe::rpc::deserialize_storage_descriptor(gqe::rpc::serialize_storage_descriptor(desc)),
            desc);
}

TEST(StorageDescriptorSerdesTest, ParquetRoundTripsCommonMetadata)
{
  auto const table_id = gqe::utility::uuid::from_string("550e8400-e29b-41d4-a716-446655440001");
  gqe::storage::descriptor desc =
    gqe::storage::parquet_file_descriptor{"t1", table_id, 9, {"/data/t1.parquet"}};

  EXPECT_EQ(gqe::rpc::deserialize_storage_descriptor(gqe::rpc::serialize_storage_descriptor(desc)),
            desc);
}

TEST(StorageDescriptorSerdesTest, SharedMemoryRejectsMissingTableId)
{
  gqe::proto::StorageDescriptor descriptor;
  descriptor.mutable_shared_segment_memory()->set_table_handle(1234);
  EXPECT_THROW(std::ignore = gqe::rpc::deserialize_storage_descriptor(descriptor),
               std::invalid_argument);
}

int main(int argc, char** argv)
{
  ::testing::InitGoogleTest(&argc, argv);

  int result = RUN_ALL_TESTS();
  return result;
}
