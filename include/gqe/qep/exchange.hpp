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

#include <gqe/utility/error.hpp>

#include <cudf/types.hpp>

#include <cstddef>
#include <optional>
#include <stdexcept>

namespace gqe {
namespace qep {

/**
 * @brief Logical distribution kind for a cross-rank exchange.
 *
 * Each value corresponds to a standard collective operation. The executor selects the backend
 * and may use any conforming implementation (ring, tree, point-to-point, etc.).
 *
 * - In a `uniform_allgather`, every rank contributes its local shard and every rank receives the
 *   complete union. Each rank holds a different shard because sources are partitioned across
 *   ranks. Every rank must contribute the same amount of data (see "Uniform" below).
 * - In a `uniform_gather`, every rank contributes its local shard and one designated root rank
 *   receives the complete union. The exchange returns an empty table with the input schema on
 *   non-root ranks. Every rank must contribute the same amount of data (see "Uniform" below).
 * - In a `variable_gather`, every rank contributes its local shard, which may have a different
 *   row count, including zero. Only the designated root receives the complete union. Non-root
 *   ranks receive an empty table with the same schema.
 * - In a `variable_allgather`, every rank contributes its local shard, which may have a different
 *   row count, including zero. Every rank receives the complete union.
 *
 * ## Schema and placement
 *
 * The caller guarantees that all ranks use the same ordered column schema, including column
 * count and logical types such as decimal scales. Empty contributors retain that schema.
 * Allocated validity-mask presence and null counts may differ between ranks. The caller also
 * guarantees agreement on the exchange kind and root, with any root inside the communicator's
 * rank range.
 *
 * ## Uniform
 *
 * `uniform_allgather` and `uniform_gather` require every rank to contribute the same amount of
 * data (row count, for fixed-width columns). QEP code that assembles an `exchange_task` with
 * one of these kinds is responsible for only doing so where uniformity is actually guaranteed.
 * For example, gathering single-row partial-aggregate results for a global reduction meets this
 * requirement. The variable exchange kinds have separate contracts and do not relax the uniform
 * exchanges' equal-size precondition.
 *
 * Compatible scalar reductions (such as a global sum) are expressed as `uniform_gather` followed
 * by an explicit QEP merge stage, which keeps the reduction logic in the operator layer. A native
 * reduce collective may be introduced as a future optimization once root-placement semantics
 * (reduce-to-root vs. all-reduce) are settled.
 *
 * ## Variable
 *
 * `variable_gather` and `variable_allgather` permit unequal row counts. All ranks, including
 * empty contributors, must participate with the same ordered column schema supplied by the
 * caller. Results concatenate contributions in rank order, preserving each rank's local row
 * order. This does not imply SQL ordering.
 *
 * Nullable columns are supported by the contract. The presence of an allocated validity mask
 * may differ across ranks and is not a schema mismatch. An empty contributor retains its schema.
 *
 * ## Key-partitioned exchange
 *
 * No kind redistributes rows by key. QEP lowering therefore rejects `physical::shuffle_relation`
 * and `physical::shuffle_join_relation`, and a distributed plan cannot repartition both inputs of
 * a join or a grouped aggregate by key.
 *
 * TODO: Add an all-to-all kind to support shuffles. Its `exchange_spec` factory must describe the
 * partitioning, not only the key columns. Every rank must route equal keys to the same destination
 * rank, so the spec needs the key column indices, the hash function and seed, and the mapping from
 * hash value to rank. The QEP lowering, the pipeline normalization tests, and each exchange backend
 * must then handle the new kind.
 */
enum class exchange_kind {
  uniform_allgather,
  uniform_gather,
  variable_allgather,
  variable_gather,
};

/** @brief A zero-based index of a rank in the exchange communicator. */
struct rank_index {
  /** @brief Construct a rank index from its numeric value. */
  explicit constexpr rank_index(std::size_t index) noexcept : value{index} {}

  /** @brief Numeric rank index. */
  std::size_t value;

  /** @brief Compare rank indices by value. */
  [[nodiscard]] constexpr bool operator==(rank_index const&) const noexcept = default;
};

/**
 * @brief Backend-independent description of one cross-rank exchange.
 *
 * # Design
 *
 * The QEP carries an `exchange_spec` on every `exchange_task` to describe what data-movement
 * semantics are required. The executor reads the spec and selects a concrete communication
 * backend. This keeps the QEP free of NCCL, NVSHMEM, or any other transport dependency.
 *
 * Each `exchange_kind` has one named factory, and each factory accepts only the fields that its
 * kind uses. Fields that a kind does not use are `std::nullopt`.
 *
 * - `uniform_allgather` carries an optional `rows_per_rank`.
 * - `uniform_gather` carries a root and an optional `rows_per_rank`.
 * - `variable_allgather` carries no fields.
 * - `variable_gather` carries a root.
 *
 * ## Root Rank
 *
 * Gather factories require a `rank_index` for the destination. The caller that assembles the
 * `exchange_task` must ensure that the index is less than the communicator size at execution.
 */
class exchange_spec {
 public:
  /** @brief Parameters for a gather of equal-size contributions. */
  struct uniform_gather_options {
    /** @brief Destination rank. */
    rank_index root;

    /** @brief Row count every rank contributes, if the plan knows it. */
    std::optional<cudf::size_type> rows_per_rank = std::nullopt;
  };

  /**
   * @brief Describe an all-gather of equal-size contributions.
   *
   * @param[in] rows_per_rank Row count every rank contributes, if the plan knows it.
   *
   * @throws std::invalid_argument If `rows_per_rank` is negative.
   */
  [[nodiscard]] static exchange_spec uniform_allgather(
    std::optional<cudf::size_type> rows_per_rank = std::nullopt)
  {
    return exchange_spec{exchange_kind::uniform_allgather, std::nullopt, rows_per_rank};
  }

  /**
   * @brief Describe a gather of equal-size contributions to one root rank.
   *
   * @param[in] options Destination rank and optional row count per rank.
   *
   * @throws std::invalid_argument If `rows_per_rank` is negative.
   */
  [[nodiscard]] static exchange_spec uniform_gather(uniform_gather_options const& options)
  {
    return exchange_spec{exchange_kind::uniform_gather, options.root, options.rows_per_rank};
  }

  /** @brief Describe an all-gather of contributions with varying row counts. */
  [[nodiscard]] static exchange_spec variable_allgather()
  {
    return exchange_spec{exchange_kind::variable_allgather, std::nullopt, {}};
  }

  /**
   * @brief Describe a gather of contributions with varying row counts to one root rank.
   *
   * @param[in] root Destination rank.
   */
  [[nodiscard]] static exchange_spec variable_gather(rank_index root)
  {
    return exchange_spec{exchange_kind::variable_gather, root, {}};
  }

  /** @brief Return the required data-movement pattern. */
  [[nodiscard]] exchange_kind kind() const noexcept { return _kind; }

  /**
   * @brief Return the destination rank of a `uniform_gather` or `variable_gather` exchange.
   *
   * The result is `std::nullopt` for every other kind.
   */
  [[nodiscard]] std::optional<rank_index> root() const noexcept { return _root; }

  /**
   * @brief Return the row count every rank contributes to a `uniform_*` exchange, when known.
   *
   * The uniform exchanges require identical row counts and column types on every rank.
   * `std::nullopt` means the plan makes no row-count claim. It is always `std::nullopt` for
   * the variable exchange kinds.
   */
  [[nodiscard]] std::optional<cudf::size_type> rows_per_rank() const noexcept
  {
    return _rows_per_rank;
  }

  /** @brief Compare every field of two specifications. */
  [[nodiscard]] bool operator==(exchange_spec const&) const = default;

 private:
  exchange_spec(exchange_kind kind,
                std::optional<rank_index> root,
                std::optional<cudf::size_type> const& rows_per_rank)
    : _kind{kind}, _root{root}
  {
    // Avoid copying disengaged optional storage, which GCC can flag as uninitialized.
    if (rows_per_rank.has_value()) { _rows_per_rank.emplace(*rows_per_rank); }
    GQE_EXPECTS(!_rows_per_rank.has_value() || *_rows_per_rank >= 0,
                "exchange_spec rows_per_rank must be non-negative",
                std::invalid_argument);
  }

  exchange_kind _kind;
  std::optional<rank_index> _root;
  std::optional<cudf::size_type> _rows_per_rank;
};

}  // namespace qep
}  // namespace gqe
