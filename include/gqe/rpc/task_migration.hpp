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

#pragma once

#include <gqe/communicator.hpp>
#include <gqe/context_reference.hpp>
#include <gqe/executor/task.hpp>
#include <gqe/rpc/nvshmem_peer_info.hpp>
#include <gqe/utility/uuid.hpp>

#include <grpcpp/grpcpp.h>
#include <proto/task.grpc.pb.h>
#include <proto/task.pb.h>
#include <rmm/cuda_stream.hpp>

#include <shared_mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace gqe {

/**
 * @brief Serves metadata for tasks whose results are available for migration.
 *
 * The metadata identifies the task and describes the device buffers that hold its result.
 * The migration client transfers the buffers separately. The service borrows registered tasks,
 * so the owner must keep them alive until they are unregistered and retain their result buffers
 * until dependent ranks finish reading them.
 */
class task_migration_service final : public ::proto::TaskMigration::Service {
 public:
  /**
   * @brief Create a task migration service for one CUDA device.
   *
   * @param[in] device_id CUDA device on which the registered task results reside.
   */
  task_migration_service(rmm::cuda_device_id device_id) : _device_id(device_id) {}

  /**
   * @brief Look up a registered task by query ID and task ID.
   *
   * @param[in] context gRPC server context for the request.
   * @param[in] task_id Query ID and task ID to look up.
   * @param[out] task_metadata Serialized metadata on success.
   * @return `OK` on success or `NOT_FOUND` if the query or task is unregistered.
   */
  grpc::Status FetchTaskMetadata(grpc::ServerContext* context,
                                 const ::proto::TaskId* task_id,
                                 ::proto::TaskMetadata* task_metadata) override;

  /**
   * @brief Register a task under its query ID and task ID.
   *
   * @param[in] t Task to register.
   */
  void register_task(task* t);

  /**
   * @brief Unregister a single task after its stage completes.
   *
   * @param[in] t Task to unregister.
   */
  void unregister_task(task const& t);

  /**
   * @brief Unregister all tasks for a query. Called after query execution completes
   *        as a cleanup sweep (catches error paths and root tasks).
   *
   * @param[in] query_id Query to unregister.
   */
  void unregister_query(utility::uuid query_id);

  /**
   * @brief Serialize task metadata to protobuf.
   *
   * @param[in] t Task to serialize.
   * @return ::proto::TaskMetadata Serialized task metadata.
   */
  ::proto::TaskMetadata to_proto(task const& t);

 private:
  std::shared_mutex
    _task_map_mutex;  // mutex to allow multiple readers and one writer access to the task map
  std::unordered_map<utility::uuid, std::unordered_map<std::string, task*>>
    _task_map;  // map of query_id -> task_id -> task

  /**
   * @brief Convert cudf::column_view to ::proto::Column
   *
   * @param[in] col cudf::column_view to convert
   * @return ::proto::Column Converted protobuf column
   */
  ::proto::Column to_proto(cudf::column_view const& col);

  /**
   * @brief Convert cudf::table_view to ::proto::Table
   *
   * @param[in] table cudf::table_view to convert
   * @return ::proto::Table Converted protobuf table
   */
  ::proto::Table to_proto(cudf::table_view const& table);
  rmm::cuda_device_id _device_id;
};

/**
 * @brief Abstract class for task migration client
 */
class task_migration_client {
 public:
  virtual ~task_migration_client() = default;
  /**
   * @brief Migrate the result of a task from any of the given candidate ranks to the current rank
   *
   * @param[in] t Task to migrate
   * @param[in] candidate_ranks Candidate ranks to migrate from
   */
  virtual void migrate_result(gqe::task* t, std::unordered_set<int32_t> candidate_ranks) = 0;

 protected:
  /**
   * @brief Set the owned result of a task
   *
   * @note This function is required to allow inheriting classes to access members of task
   *
   * @param[in] t Task to set the result for
   * @param[in] result Result to set
   */
  void set_owned_result(gqe::task* t, std::unique_ptr<cudf::table> result);
  /**
   * @brief Set the borrowed result of a task
   *
   * @note This function is required to allow inheriting classes to access members of task
   *
   * @param[in] t Task to set the result for
   * @param[in] result Result to set
   */
  void set_borrowed_result(gqe::task* t, cudf::table_view result);
};

/**
 * @brief Fetches task metadata over gRPC and copies the result buffers via NVSHMEM.
 */
class nvshmem_task_migration_client : public task_migration_client {
 public:
  /**
   * @brief Create an NVSHMEM migration client with a gRPC channel per peer.
   *
   * @param[in] comm NVSHMEM communicator. It must outlive the client.
   * @param[in] peers Peer list supplied by the node manager, including the local rank. The client
   *                  uses the local and source NVSHMEM pool base pointers to translate buffer
   * addresses.
   */
  nvshmem_task_migration_client(nvshmem_communicator* comm,
                                std::span<nvshmem_peer_info const> peers);

  /**
   * @brief Fetch a finished result from a candidate rank and install it on the local task.
   *
   * @param[in,out] t Local task identified by the same query ID and task ID as the source task.
   * @param[in] candidate_ranks Ranks to try for the source result.
   * @throws std::logic_error If a source reports that the task is pending or in progress, or if a
   *                          required NVSHMEM pool base pointer is missing.
   * @throws std::runtime_error If no candidate rank provides a usable result.
   */
  void migrate_result(gqe::task* t, std::unordered_set<int32_t> candidate_ranks) override;

 private:
  std::unordered_map<int32_t, std::unique_ptr<::proto::TaskMigration::Stub>>
    _stubs;  // map of rank to gRPC stub
  std::unordered_map<int32_t, void*>
    _nvshmem_pool_base_ptrs;  // Map of rank to NVSHMEM pool base pointer.
  nvshmem_communicator* _comm;

  /**
   * @brief gRPC function to fetch task metadata
   *
   * @param[in] stub gRPC stub to use for the request
   * @param[in] t Task to fetch metadata for
   * @return ::proto::TaskMetadata Task metadata
   */
  ::proto::TaskMetadata FetchTaskMetadata(::proto::TaskMigration::Stub* stub, gqe::task const* t);
  /**
   * @brief Convert a ::proto::Table to a cudf::table
   *
   * @param[in] proto_table Protobuf table to convert
   * @param[in] source_rank Source rank for the table
   * @return std::unique_ptr<cudf::table> Converted cudf::table
   */
  std::unique_ptr<cudf::table> from_proto(::proto::Table const& proto_table, int32_t source_rank);
  /**
   * @brief Convert a ::proto::Column to a cudf::column
   *
   * @param[in] proto_col Protobuf column to convert
   * @param[in] source_rank Source rank for the column
   * @return std::unique_ptr<cudf::column> Converted cudf::column
   */
  std::unique_ptr<cudf::column> from_proto(::proto::Column const& proto_col, int32_t source_rank);

  /**
   * @brief Translate a pointer from a given rank to that on the current rank
   *
   * @param[in] ptr Pointer on the given rank
   * @param[in] source_rank Source rank for ptr translation
   * @return void* Translated pointer
   */
  void* get_translated_ptr(const void* ptr, const int32_t source_rank);
  /**
   * @brief Migrate a buffer from a given rank to the current rank
   *
   * @param[in] local_buffer Buffer to migrate
   * @param[in] remote_ptr Pointer to the buffer on the remote rank
   * @param[in] size Size of the buffer
   * @param[in] source_rank Source rank of the buffer
   */
  void migrate_buffer(void* local_buffer, void* remote_ptr, size_t size, int32_t source_rank);
};

}  // namespace gqe
