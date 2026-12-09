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

#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/physical/plan.hpp>
#include <gqe/physical/snapshot.hpp>
#include <gqe/storage/descriptor.hpp>
#include <gqe/task_manager/remote_table_cache.hpp>
#include <gqe/task_manager/service.hpp>

#include <cudf/table/table_view.hpp>

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace gqe {
class task_manager_context;
}

namespace gqe::task_manager {

/**
 * @brief Common task-manager contract for executing deserialized physical plans.
 *
 * Owns the remote table cache shared by query execution and statistics refresh. Concrete
 * implementations select the execution machinery when the task-manager runtime starts rather than
 * dispatching on a runtime mode for every query.
 *
 * ## Profiling
 *
 * Every implementation must wrap each query execution in an NVTX range named `execute_plan` and
 * wrap each execution phase in its own named NVTX range within it. These ranges let external
 * tooling measure total query time and the time spent in individual phases.
 *
 * The gqe-bench NVTX plugin keys on `execute_plan` and the task-graph phase names
 * `build_task_graph`, `execute_task_graph`, and `collect_results`.
 *
 * ## Thread Safety
 *
 * Calls are not synchronized and must not overlap. The calling thread must have run
 * `utility::enter_device_thread` for the context's device. The plan executor does not select the
 * device itself.
 */
class plan_executor {
 public:
  virtual ~plan_executor() = default;

  /**
   * @brief Execute a physical plan.
   *
   * @param[in] plan        The physical relation graph and its query-scoped node IDs.
   * @param[in] query_id    Unique identifier for this query.
   * @param[in] descriptors Storage descriptors for the tables referenced by the plan.
   * @param[in] opt_params  Optimization parameters forwarded from the node manager for this query.
   * @return The execution result, containing Arrow IPC bytes for SELECT queries.
   * @throws std::invalid_argument If the requested execution backend is incompatible with the
   *         task-manager runtime, or if that backend does not support the runtime's process count.
   */
  virtual service::execution_result operator()(physical::identified_plan plan,
                                               utility::uuid query_id,
                                               std::vector<storage::descriptor> descriptors,
                                               gqe::optimization_parameters opt_params) = 0;

  /**
   * @brief Overwrite the contents of shared_segment_memory statistics tables from projected Arrow
   * data.
   *
   * Updates the remote table cache with the stats tables' descriptors, then for each write
   * deserializes its Arrow IPC payload into a device table and replaces the corresponding table's
   * row group on rank 0. Other ranks reattach when a dependent query supplies the updated
   * descriptor. Uses the persistent cache so the row groups written here are visible to a
   * subsequent read of the same table.
   *
   * @param[in] writes      Per-table projected contents (Arrow IPC; empty payload clears the
   * table).
   * @param[in] query_id    Unique identifier for this refresh.
   * @param[in] descriptors Storage descriptors for the statistics tables.
   * @param[in] epoch       Monotonic value mixed into shared-object names.
   */
  void refresh_stats(std::vector<service::stats_table_write> writes,
                     utility::uuid query_id,
                     std::vector<storage::descriptor> descriptors,
                     std::uint64_t epoch);

 protected:
  /**
   * @brief Construct shared plan-execution state.
   *
   * @param[in] ctx  The task-manager context owned by the enclosing task manager.
   */
  explicit plan_executor(task_manager_context* ctx);

  /** @brief Serialize one or more result table views to an Arrow IPC stream. */
  static std::string serialize_to_arrow_ipc(std::span<cudf::table_view const> result_views,
                                            cuda::stream_ref stream,
                                            rmm::device_async_resource_ref mr);

  /**
   * @brief Update the remote table cache and execute snapshot I/O.
   *
   * Updates the cache on every rank. Only executor rank zero performs I/O.
   *
   * @param[in] snapshot Snapshot operation and target table.
   * @param[in] params Query parameters describing the compressed table layout.
   * @param[in] descriptors Storage descriptors for the tables referenced by the plan.
   * @return Write statistics for a load, or an empty result for an export or a non-writer rank.
   */
  service::execution_result execute_snapshot(physical::snapshot_relation const& snapshot,
                                             optimization_parameters const& params,
                                             std::vector<storage::descriptor> descriptors);

  remote_table_cache _cache;
  task_manager_context* _ctx = nullptr;
};

/**
 * @brief Execute physical plans with the task-graph runtime.
 *
 * Supports direct legacy task-graph lowering and QEP-to-task-graph lowering.
 */
class task_graph_plan_executor final : public plan_executor {
 public:
  /**
   * @brief Construct a task-graph plan executor.
   *
   * @param[in] ctx           The task-manager context.
   * @param[in] multi_process Whether to use multi-process task-graph execution.
   */
  task_graph_plan_executor(task_manager_context* ctx, bool multi_process);

  service::execution_result operator()(physical::identified_plan plan,
                                       utility::uuid query_id,
                                       std::vector<storage::descriptor> descriptors,
                                       gqe::optimization_parameters opt_params) override;

 private:
  bool _multi_process = false;
};

}  // namespace gqe::task_manager
