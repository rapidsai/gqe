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

#include <gqe/qep/task.hpp>

#include <memory>

namespace gqe {
namespace qep {

/**
 * @brief Chain pipelined inputs into one pipeline for SQL `UNION ALL`.
 *
 * # Semantics
 *
 * `UNION ALL` appends the rows of each input and keeps duplicates. `UNION` is a separate operator
 * that removes duplicates. This task implements only `UNION ALL`.
 *
 * The task has no row-computation kernel. Its predecessors are independent pipelined streams, and
 * its output is one pipelined stream. The output stream contains each predecessor stream, in
 * predecessor order. Each output partition is one input partition, forwarded by shared ownership.
 * Branches are not aligned, so emitting one partition does not wait for the other branch.
 *
 * The result is unordered. Predecessor order decides which partitions make up the output pipeline.
 * It does not establish a cross-partition row sequence. Partitions of the chained pipeline may run
 * concurrently, under the same scheduling rule as any other pipeline. A later materialization
 * boundary may concatenate the resulting chunks. That copy belongs to the boundary.
 *
 * The task stores no parameters and no execution state. The executor does not call it.
 *
 * # Rejected alternative
 *
 * A stateless transform whose `next` concatenates every pipelined input would zip the branches.
 * Each output chunk would retain every branch until all of them had produced a chunk. Both
 * sub-pipelines would therefore be live together. `cudf::concatenate` would also materialize
 * non-materialized columns and copy both sides.
 *
 * # Lowering
 *
 * Task-graph lowering concatenates the predecessors' adapter lists. The number of output
 * partitions is the sum of the input partition counts. For `P` input partitions the concatenation
 * takes `O(P)` time and `O(P)` auxiliary space. No column data is copied.
 *
 * A pipeline-breaker input is materialized state, so it is not yet a stream. Normalization inserts
 * a reader that re-streams the breaker. A streaming predecessor stays streaming when a sibling is a
 * breaker, which keeps that branch from being copied.
 *
 * # Constraints
 *
 * The task has at least two predecessors. Physical lowering supplies the two children of a
 * `union_all_relation`, with the left child first. Those children must already have identical
 * output column types. `LIST` and `STRUCT` are rejected there because `cudf::data_type` does not
 * carry their child schema.
 *
 * A physical relation is lowered once. When both children are that same relation, the second edge
 * onto this task would repeat one successor, which the builder rejects, and one edge would append
 * the rows only once. Lowering inserts a `union_all_pass_through_task` for the right input so
 * both copies stay in the chain.
 */
class union_all_task : public task {
 public:
  /** @brief Construct a task that chains its pipelined predecessors. */
  union_all_task() : task(task_ordering::unordered) {}

  /**
   * @copydoc task::accept
   */
  void accept(qep_visitor& visitor) const override;

  /**
   * @copydoc task::clone
   */
  [[nodiscard]] std::unique_ptr<task> clone() const override;
};

/**
 * @brief Re-emit one shared `UNION ALL` input as a separate stream.
 *
 * # Design
 *
 * `lower` caches a physical relation by pointer. Both inputs of `UNION ALL` on one shared child
 * are therefore the same terminal. `query_execution_plan_builder::add_successor` rejects a
 * successor that is already recorded, so the second edge cannot be stored. SQL `UNION ALL` still
 * has to emit every row of that input twice.
 *
 * This task is that second predecessor. It is a successor of the shared terminal, and the union's
 * right predecessor. `next` shallow-copies the input container. The underlying columns stay
 * shared, so this task does not copy column data. Task-graph lowering builds one adapter per
 * input partition and the union chains those adapters after the original stream.
 *
 * Recording the same edge twice was rejected. Normalization and task-graph lowering treat
 * successor lists as sets of distinct tasks. A repeated adapter pointer would also leave two
 * consumers reading one adapter object. A separate task gives the second input its own adapters
 * without changing that contract.
 */
class union_all_pass_through_task : public stateless_transform_task {
 public:
  /** @brief Construct a task that forwards one pipelined input. */
  union_all_pass_through_task() : stateless_transform_task(task_ordering::unordered) {}

  /**
   * @copydoc task::accept
   */
  void accept(qep_visitor& visitor) const override;

  /**
   * @copydoc stateless_transform_task::next
   */
  [[nodiscard]] std::optional<state_container> next(
    state_container_view inputs,
    context_reference ctx_ref,
    query_stream const& stream_handle = query_stream::default_stream(),
    rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref()) const override;

  /**
   * @copydoc task::clone
   */
  [[nodiscard]] std::unique_ptr<task> clone() const override;
};

}  // namespace qep
}  // namespace gqe
