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

/**
 * @file bloom_filter_task_test.cpp
 *
 * Unit tests for the QEP Bloom filter operator pair:
 *   - bloom_filter_build_task  (fold_task): insert key rows into a CuCo filter
 *   - bloom_filter_probe_task  (stateful_transform_task): emit a masked_table
 *
 * Correctness model under test:
 *   - No false negatives: every probe key that was inserted on the build side must have
 *     mask == true.
 *   - False positives are allowed: individual absent keys are not required to have mask == false.
 *     A distribution-level test checks that the false-positive rate stays below the repository's
 *     3% target.
 *   - Probe output is a masked table `[valid_mask, columns...]` with data-column
 *     shared_state pass-through (no gather / no deep copy of payloads).
 *   - Both tasks accept indirect logical columns and test the gathered rows.
 *   - Under `UNEQUAL` null semantics, a probe row with a null key is false. Under `EQUAL`, null
 *     keys are members.
 *   - Build and probe keys must have the key types the build task was constructed with.
 *     Floating-point keys that compare equal, such as `-0` and `0`, are members of each other.
 */

#include <gqe/qep/operator/bloom_filter.hpp>
#include <gqe/qep/shapes/bloom_filter.hpp>
#include <gqe/qep/shapes/indirect_table.hpp>
#include <gqe/qep/shapes/logical_table.hpp>
#include <gqe/qep/shapes/masked_table.hpp>
#include <gqe/qep/state.hpp>
#include <gqe/query_context.hpp>

#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/table_utilities.hpp>
#include <gtest/gtest.h>

#include <cuda/memory_resource>
#include <cuda/std/chrono>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/type_dispatcher.hpp>
#include <cudf/wrappers/timestamps.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <future>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

namespace qep        = gqe::qep;
namespace state_kind = gqe::qep::state_kind;

using bool_column_wrapper    = cudf::test::fixed_width_column_wrapper<bool>;
using int32_column_wrapper   = cudf::test::fixed_width_column_wrapper<int32_t>;
using int64_column_wrapper   = cudf::test::fixed_width_column_wrapper<int64_t>;
using timestamp_days_wrapper = cudf::test::fixed_width_column_wrapper<cudf::timestamp_D>;

// Constructor byte budget, not a key count: 64 bytes is two default 32-byte filter blocks. Most
// tests assert absence of false negatives, which holds at any budget, so the value only has to be
// non-zero.
constexpr std::size_t k_filter_bytes = 64;

cudf::data_type const k_int64{cudf::type_id::INT64};

/** Build a plain-table state container from owning columns. */
template <typename... Columns>
[[nodiscard]] qep::state_container make_table(Columns&&... input_columns)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.reserve(sizeof...(input_columns));
  (columns.push_back(std::forward<Columns>(input_columns)), ...);
  return qep::state_container_builder()
    .add_state(cudf::table{std::move(columns)}, gqe::query_stream::default_stream())
    .build();
}

/**
 * Build a masked-table state container: `[valid_mask, data columns...]`.
 *
 * @param[in] mask BOOL8 valid-row mask (ownership transferred).
 * @param[in] data Plain-table states to append after the mask (shared ownership retained).
 */
[[nodiscard]] qep::state_container make_masked_table(std::unique_ptr<cudf::column> mask,
                                                     qep::state_container const& data)
{
  qep::state_container_builder builder;
  builder.add_state(state_kind::valid_mask{std::move(mask)}, gqe::query_stream::default_stream());
  for (auto const& state : data) {
    builder.add_state(state);
  }
  return builder.build();
}

/**
 * Build `[valid_mask?, key, payload]` as indirect columns over one source relation.
 *
 * Source rows are keys {10, 20, 30, 40} with payloads {1, 2, 3, 4}. Positions {3, 2} select the
 * logical keys {40, 30}. A task that read source rows by logical index would see {10, 20}
 * instead. The optional mask is {false, true}.
 */
[[nodiscard]] qep::state_container make_indirect_input(bool is_masked)
{
  auto source =
    qep::state_container_builder()
      .add_state(state_kind::cudf_column{int64_column_wrapper{10, 20, 30, 40}.release()},
                 gqe::query_stream::default_stream())
      .add_state(state_kind::cudf_column{int64_column_wrapper{1, 2, 3, 4}.release()},
                 gqe::query_stream::default_stream())
      .build();
  auto relation      = qep::indirect_table_source_state::make(std::move(source));
  auto gather_source = qep::indirect_gather_source_state::make(
    std::move(relation),
    qep::make_position_list(int32_column_wrapper{3, 2}.release(),
                            gqe::query_stream::default_stream()));
  auto key     = qep::indirect_column_state::make(gather_source, 0);
  auto payload = qep::indirect_column_state::make(std::move(gather_source), 1);
  if (!is_masked) { return {std::move(key), std::move(payload)}; }
  return qep::state_container_builder()
    .add_state(state_kind::valid_mask{bool_column_wrapper{false, true}.release()},
               gqe::query_stream::default_stream())
    .add_state(std::move(key))
    .add_state(std::move(payload))
    .build();
}

/**
 * Run the full build fold lifecycle: initialize → next(chunk)* → finalize.
 *
 * @return A state container shaped `[state_kind::bloom_filter]`.
 */
[[nodiscard]] qep::state_container build_bloom_filter(
  qep::bloom_filter_build_task const& task, std::vector<qep::state_container> const& chunks)
{
  gqe::context_reference ctx_ref{};
  auto accumulator = task.initialize(ctx_ref);
  for (auto const& chunk : chunks) {
    task.next(chunk, accumulator, ctx_ref);
  }
  return task.finalize(std::move(accumulator), ctx_ref);
}

/**
 * Run one probe: initialize(bloom) → next(probe_input).
 *
 * @param[out] probe_result Owns the returned masked-table state container for the caller.
 * @return A non-owning view into `probe_result` as a masked table.
 */
[[nodiscard]] qep::masked_table_view probe_bloom_filter(qep::bloom_filter_probe_task const& task,
                                                        qep::state_container const& bloom,
                                                        qep::state_container_view probe_input,
                                                        qep::state_container& probe_result)
{
  gqe::context_reference ctx_ref{};
  auto accumulator = task.initialize(bloom, ctx_ref);
  auto result      = task.next(probe_input, accumulator, ctx_ref);
  EXPECT_TRUE(result.has_value());
  probe_result = std::move(*result);
  auto masked  = qep::masked_table_view::try_from(probe_result);
  EXPECT_TRUE(masked.has_value());
  return *masked;
}

/**
 * Assert that the Bloom / composed output mask is true (and non-null) at each index.
 *
 * Reads BOOL8 *values* via `to_host`. Does not inspect the packed null bitmask: `to_host`
 * returns `bitmask_type` words, not per-row validity flags. Null-as-invalid is checked
 * with `apply_retention_mask` in `ProbeComposesNullUpstreamMaskAsInvalid`.
 *
 * Intentionally does not assert false at other indices: false positives are legal for Bloom.
 */
void expect_mask_true_at(cudf::column_view mask, std::initializer_list<cudf::size_type> indices)
{
  auto const [host_mask, host_validity] = cudf::test::to_host<bool>(mask);
  (void)host_validity;
  for (auto const index : indices) {
    ASSERT_LT(index, static_cast<cudf::size_type>(host_mask.size()));
    EXPECT_TRUE(host_mask[index]) << "expected Bloom mask true at index " << index;
  }
}

}  // namespace

// -----------------------------------------------------------------------------
// Correctness: membership + masked-table shape
// -----------------------------------------------------------------------------

/**
 * Happy path: one build chunk, one probe chunk, hashed key is column 0.
 *
 * Build table:
 *
 *   index | key | payload
 *   ------+-----+--------
 *   0     | 10  | 1
 *   1     | 20  | 2
 *   2     | 30  | 3
 *
 * Probe table:
 *
 *   index | key | payload | vs build
 *   ------+-----+---------+------------------------------
 *   0     | 20  | 100     | present → mask true
 *   1     | 99  | 200     | absent; do not assert false
 *   2     | 10  | 300     | present → mask true
 *
 * Also checks:
 *   - `finalize` emits a single `state_kind::bloom_filter` slot (not a table)
 *   - probe output is a masked table with 2 data columns
 *   - those data-column `shared_state` pointers are the same objects as the probe
 *     input (pass-through, no gather / no deep copy)
 */
TEST(QepBloomFilterTaskTest, NoFalseNegativesAndPassesColumnsThrough)
{
  qep::bloom_filter_build_task build{{0}, {k_int64}, k_filter_bytes};
  auto bloom = build_bloom_filter(build,
                                  {make_table(int64_column_wrapper{10, 20, 30}.release(),
                                              int64_column_wrapper{1, 2, 3}.release())});
  ASSERT_EQ(bloom.size(), 1);
  EXPECT_TRUE(std::holds_alternative<state_kind::bloom_filter>(*bloom[0]));

  auto probe_input         = make_table(int64_column_wrapper{20, 99, 10}.release(),
                                int64_column_wrapper{100, 200, 300}.release());
  auto const* key_slot     = probe_input[0].get();
  auto const* payload_slot = probe_input[1].get();

  qep::bloom_filter_probe_task probe{{0}};
  qep::state_container probe_result;
  auto masked = probe_bloom_filter(probe, bloom, probe_input, probe_result);

  // Indices 0 and 2 correspond to build keys 20 and 10.
  expect_mask_true_at(masked.mask, {0, 2});
  EXPECT_EQ(masked.columns.num_columns(), 2);
  EXPECT_EQ(probe_result[1].get(), key_slot);
  EXPECT_EQ(probe_result[2].get(), payload_slot);
}

TEST(QepBloomFilterTaskTest, FalsePositiveRateIsBelowThreePercent)
{
  constexpr cudf::size_type num_keys = 4096;
  constexpr std::size_t filter_bytes = 8192;

  std::vector<std::int64_t> build_keys(num_keys);
  std::vector<std::int64_t> probe_keys(num_keys);
  for (cudf::size_type i = 0; i < num_keys; ++i) {
    build_keys[i] = i;
    probe_keys[i] = num_keys + i;
  }

  qep::bloom_filter_build_task build{{0}, {k_int64}, filter_bytes};
  auto bloom = build_bloom_filter(
    build, {make_table(int64_column_wrapper(build_keys.begin(), build_keys.end()).release())});

  auto probe_input =
    make_table(int64_column_wrapper(probe_keys.begin(), probe_keys.end()).release());
  qep::bloom_filter_probe_task probe{{0}};
  qep::state_container probe_result;
  auto const masked = probe_bloom_filter(probe, bloom, probe_input, probe_result);
  auto const [host_mask, host_validity] = cudf::test::to_host<bool>(masked.mask);
  (void)host_validity;

  auto const false_positives = std::ranges::count(host_mask, true);
  EXPECT_LT(false_positives, num_keys * 3 / 100);
}

/**
 * A fold sees a *stream* of build chunks, not one table. Each `next` must insert into the
 * same CuCo filter, which `initialize` allocates once from the constructor's byte budget.
 *
 *   chunk 0 → keys {1, 2}
 *   chunk 1 → keys {3, 4}
 *
 * Probe {2, 4, 1, 3} (all four inserted keys, shuffled) must have mask true at every
 * index. If the second chunk were dropped or a new empty filter were allocated, some of
 * these would be false negatives.
 */
TEST(QepBloomFilterTaskTest, MultiChunkBuildInsertsAllKeys)
{
  qep::bloom_filter_build_task build{{0}, {k_int64}, k_filter_bytes};
  auto bloom = build_bloom_filter(build,
                                  {make_table(int64_column_wrapper{1, 2}.release()),
                                   make_table(int64_column_wrapper{3, 4}.release())});

  auto probe_input = make_table(int64_column_wrapper{2, 4, 1, 3}.release());
  qep::bloom_filter_probe_task probe{{0}};
  qep::state_container probe_result;
  auto masked = probe_bloom_filter(probe, bloom, probe_input, probe_result);

  expect_mask_true_at(masked.mask, {0, 1, 2, 3});
}

/**
 * An empty first chunk must not skip later inserts. Capacity comes from the constructor's
 * byte budget, not from chunk row counts.
 *
 *   chunk 0 → 0 rows (schema-bearing empty INT64 column)
 *   chunk 1 → keys {10, 20, 30}
 *
 * Probe {20, 10, 30} must be true at every index.
 */
TEST(QepBloomFilterTaskTest, EmptyFirstBuildChunkDoesNotPreventLaterInserts)
{
  qep::bloom_filter_build_task build{{0}, {k_int64}, k_filter_bytes};
  auto empty_chunk = make_table(cudf::make_empty_column(cudf::data_type{cudf::type_id::INT64}));
  auto bloom       = build_bloom_filter(
    build, {std::move(empty_chunk), make_table(int64_column_wrapper{10, 20, 30}.release())});

  auto probe_input = make_table(int64_column_wrapper{20, 10, 30}.release());
  qep::bloom_filter_probe_task probe{{0}};
  qep::state_container probe_result;
  auto masked = probe_bloom_filter(probe, bloom, probe_input, probe_result);

  expect_mask_true_at(masked.mask, {0, 1, 2});
}

/**
 * Perfect-hash join accepts TIMESTAMP_DAYS keys. Bloom is inserted on that path, so date keys
 * must hash (not `CUDF_UNREACHABLE`) and must not false-negative.
 *
 * Build dates: 1970-01-01, 2023-01-01, 2023-01-02.
 * Probe those three values (shuffled) plus a date that was not inserted.
 */
TEST(QepBloomFilterTaskTest, TimestampDaysKeysHaveNoFalseNegatives)
{
  auto t0 = cudf::timestamp_D{cuda::std::chrono::duration<int, cuda::std::ratio<86400>>{0}};
  auto t1 = cudf::timestamp_D{cuda::std::chrono::duration<int, cuda::std::ratio<86400>>{19358}};
  auto t2 = cudf::timestamp_D{cuda::std::chrono::duration<int, cuda::std::ratio<86400>>{19359}};
  auto t_absent = cudf::timestamp_D{cuda::std::chrono::duration<int, cuda::std::ratio<86400>>{100}};

  qep::bloom_filter_build_task build{
    {0}, {cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}}, k_filter_bytes};
  auto bloom =
    build_bloom_filter(build, {make_table(timestamp_days_wrapper{t0, t1, t2}.release())});

  auto probe_input = make_table(timestamp_days_wrapper{t1, t_absent, t0, t2}.release());
  qep::bloom_filter_probe_task probe{{0}};
  qep::state_container probe_result;
  auto masked = probe_bloom_filter(probe, bloom, probe_input, probe_result);

  expect_mask_true_at(masked.mask, {0, 2, 3});
}

/**
 * Join keys may span more than one column, and need not start at column 0.
 *
 * All earlier tests hash `_key_indices = {0}` (the first data column). Real joins often
 * key on later columns or on a composite, e.g. `(partkey, suppkey)`. Both build and probe
 * must hash the same column subset in the same order, otherwise membership is meaningless.
 *
 * Build table (3 columns; keys are columns 1 and 2):
 *
 *   col0 (payload) | col1 (k0) | col2 (k1) | hashed pair
 *   ---------------+-----------+-----------+-------------
 *   1              | 10        | 100       | (10, 100)
 *   2              | 20        | 200       | (20, 200)
 *
 * Probe table:
 *
 *   index | col1 | col2 | pair      | expected vs build
 *   ------+------+------+-----------+-------------------
 *   0     | 10   | 100  | (10, 100) | present → mask true (no false negative)
 *   1     | 10   | 200  | (10, 200) | not inserted; do not assert false (FP allowed)
 *   2     | 20   | 200  | (20, 200) | present → mask true
 *
 * Also checks that the probe still emits all three data columns (payload + both keys).
 */
TEST(QepBloomFilterTaskTest, CompositeKeysNeedNotStartAtColumnZero)
{
  qep::bloom_filter_build_task build{{1, 2}, {k_int64, k_int64}, k_filter_bytes};
  auto bloom = build_bloom_filter(build,
                                  {make_table(int64_column_wrapper{1, 2}.release(),
                                              int64_column_wrapper{10, 20}.release(),
                                              int64_column_wrapper{100, 200}.release())});

  auto probe_input = make_table(int64_column_wrapper{9, 8, 7}.release(),
                                int64_column_wrapper{10, 10, 20}.release(),
                                int64_column_wrapper{100, 200, 200}.release());
  qep::bloom_filter_probe_task probe{{1, 2}};
  qep::state_container probe_result;
  auto masked = probe_bloom_filter(probe, bloom, probe_input, probe_result);

  expect_mask_true_at(masked.mask, {0, 2});
  EXPECT_EQ(masked.columns.num_columns(), 3);
}

/**
 * fold_task::next must be safe to call concurrently on the same accumulator.
 *
 * The QEP contract allows multiple executor workers to call `next` on one fold accumulator,
 * often on different CUDA streams. Build allocates the CuCo filter in `initialize`. Concurrent
 * `next` inserts rely on device atomics rather than a host mutex or stream sync. This test
 * uses one stream per worker and synchronizes those streams before `finalize`, matching the
 * executor's initialize / next / finalize ordering.
 *
 * Three host threads each insert a disjoint two-key chunk:
 *
 *   thread 0 → {1, 2}
 *   thread 1 → {3, 4}
 *   thread 2 → {5, 6}
 *
 * After `finalize`, probing {1,2,3,4,5,6} must have mask true at every index (no lost
 * inserts).
 *
 * `std::async` + `get()` both launches the workers and rethrows any exception from `next`.
 */
TEST(QepBloomFilterTaskTest, ConcurrentBuildNextInsertsAllKeys)
{
  // Declared first, so that the streams it owns outlive every state that used them.
  gqe::query_context stream_context{gqe::make_optimization_parameters(true)};
  qep::bloom_filter_build_task build{{0}, {k_int64}, k_filter_bytes};
  gqe::context_reference ctx_ref{};
  std::vector<qep::state_container> chunks;
  chunks.push_back(make_table(int64_column_wrapper{1, 2}.release()));
  chunks.push_back(make_table(int64_column_wrapper{3, 4}.release()));
  chunks.push_back(make_table(int64_column_wrapper{5, 6}.release()));

  auto accumulator = build.initialize(ctx_ref);
  // Acting as the executor: order the chunks' producers and `initialize`, which allocates and
  // clears the filter on the default stream, before every worker's `next`. The worker streams do
  // not implicitly wait for the per-thread default stream.
  cudf::get_default_stream().sync();
  std::vector<gqe::query_stream> streams;
  streams.reserve(chunks.size());
  for (std::size_t chunk_idx = 0; chunk_idx < chunks.size(); ++chunk_idx) {
    streams.push_back(stream_context.create_stream("test/bloom-build-worker"));
  }

  std::vector<std::future<void>> calls;
  calls.reserve(chunks.size());
  for (std::size_t chunk_idx = 0; chunk_idx < chunks.size(); ++chunk_idx) {
    calls.push_back(std::async(
      std::launch::async, [&build, &chunks, &accumulator, &ctx_ref, &streams, chunk_idx] {
        build.next(chunks[chunk_idx], accumulator, ctx_ref, streams[chunk_idx]);
      }));
  }
  for (auto& call : calls) {
    call.get();
  }
  for (auto const& stream : streams) {
    stream.ref().sync();
  }

  auto bloom       = build.finalize(std::move(accumulator), ctx_ref);
  auto probe_input = make_table(int64_column_wrapper{1, 2, 3, 4, 5, 6}.release());
  qep::bloom_filter_probe_task probe{{0}};
  qep::state_container probe_result;
  auto masked = probe_bloom_filter(probe, bloom, probe_input, probe_result);
  expect_mask_true_at(masked.mask, {0, 1, 2, 3, 4, 5});
}

/**
 * Build-side QEP valid_mask gates which rows are inserted (`add_if`), distinct from
 * probe-side mask composition (`ProbeComposesWithUpstreamMask`).
 *
 * Build table {10, 20, 30} with mask {true, false, true}:
 *
 *   index | key | build mask | inserted?
 *   ------+-----+------------+----------
 *   0     | 10  | true       | yes
 *   1     | 20  | false      | no
 *   2     | 30  | true       | yes
 *
 * Probe is an *unmasked* table {10, 20, 30}:
 *
 *   index | key | expected
 *   ------+-----+------------------------------------------
 *   0     | 10  | true (inserted)
 *   1     | 20  | not asserted false (never inserted; FP ok)
 *   2     | 30  | true (inserted)
 *
 * This is membership of the *filter contents*, not AND with a probe mask.
 */
TEST(QepBloomFilterTaskTest, MaskedBuildSkipsRejectedRows)
{
  qep::bloom_filter_build_task build{{0}, {k_int64}, k_filter_bytes};
  auto data         = make_table(int64_column_wrapper{10, 20, 30}.release());
  auto masked_build = make_masked_table(bool_column_wrapper{true, false, true}.release(), data);
  auto bloom        = build_bloom_filter(build, {masked_build});

  auto probe_input = make_table(int64_column_wrapper{10, 20, 30}.release());
  qep::bloom_filter_probe_task probe{{0}};
  qep::state_container probe_result;
  auto masked = probe_bloom_filter(probe, bloom, probe_input, probe_result);

  expect_mask_true_at(masked.mask, {0, 2});
}

/**
 * Probe composes Bloom membership with the input's valid mask (same as `filter_task`).
 *
 * Contrast with `MaskedBuildSkipsRejectedRows`: here the mask is on the *probe* input.
 * Build inserts all of {10, 20, 30} with no mask, so Bloom membership is true for every
 * probe row. The probe table also carries `{true, false, true}`:
 *
 *   index | key | Bloom | valid mask    | composed output
 *   ------+-----+-------+---------------+----------------
 *   0     | 10  | true  | true          | true
 *   1     | 20  | true  | false         | false
 *   2     | 30  | true  | true          | true
 *
 * Asserting false at index 1 is valid here because the valid mask *forces* it; Bloom
 * cannot resurrect a row that was already invalid. Also checks the output shape
 * `[valid_mask, key, payload]` (3 slots).
 *
 * Null-in-mask is a separate test (`ProbeComposesNullUpstreamMaskAsInvalid`).
 */
TEST(QepBloomFilterTaskTest, ProbeComposesWithUpstreamMask)
{
  qep::bloom_filter_build_task build{{0}, {k_int64}, k_filter_bytes};
  auto bloom = build_bloom_filter(build, {make_table(int64_column_wrapper{10, 20, 30}.release())});

  auto data =
    make_table(int64_column_wrapper{10, 20, 30}.release(), int64_column_wrapper{1, 2, 3}.release());
  auto probe_input = make_masked_table(bool_column_wrapper{true, false, true}.release(), data);

  qep::bloom_filter_probe_task probe{{0}};
  qep::state_container probe_result;
  auto masked = probe_bloom_filter(probe, bloom, probe_input, probe_result);

  auto const [host_mask, host_validity] = cudf::test::to_host<bool>(masked.mask);
  ASSERT_EQ(host_mask.size(), 3u);
  EXPECT_TRUE(host_mask[0]);
  EXPECT_FALSE(host_mask[1]);
  EXPECT_TRUE(host_mask[2]);
  // Shape: [valid_mask, key column, payload column]
  EXPECT_EQ(probe_result.size(), 3);
}

/**
 * A null entry in the probe valid_mask is invalid, same as false.
 *
 * `ProbeComposesWithUpstreamMask` uses an explicit `false` in the input's valid mask.
 * Masked tables also allow nulls in that column, and QEP treats a null mask entry as "does not
 * survive" (same as false). The Bloom probe writes such rows as false without testing them, so
 * its output mask carries no nulls.
 *
 * Wrapper `{ {true, true, true}, {true, false, true} }` means values are all true, but the
 * middle row's validity bit is clear → mask[1] is null.
 *
 * All three probe keys {10,20,30} are in the build set, so Bloom membership is true everywhere.
 * After composition:
 *
 *   index | key | Bloom | valid mask    | composed
 *   ------+-----+-------+---------------+----------------
 *   0     | 10  | true  | true          | true (valid)
 *   1     | 20  | true  | null          | false
 *   2     | 30  | true  | true          | true (valid)
 *
 * The point is that a null valid-mask entry must not be resurrected by a true Bloom hit. Indices 0
 * and 2 stay true.
 *
 * `cudf::test::to_host` returns packed `bitmask_type` words, not per-row validity, so this
 * test materializes with `apply_retention_mask` (null and false both drop the row), matching
 * `QepFilterTaskTest.NullPredicateRowsDoNotSurviveMaterialization`.
 */
TEST(QepBloomFilterTaskTest, ProbeComposesNullUpstreamMaskAsInvalid)
{
  qep::bloom_filter_build_task build{{0}, {k_int64}, k_filter_bytes};
  auto bloom = build_bloom_filter(build, {make_table(int64_column_wrapper{10, 20, 30}.release())});

  auto data = make_table(int64_column_wrapper{10, 20, 30}.release());
  // Validity is 1/0 ints (not bools): middle row is null.
  auto probe_input =
    make_masked_table(bool_column_wrapper{{true, true, true}, {1, 0, 1}}.release(), data);

  qep::bloom_filter_probe_task probe{{0}};
  qep::state_container probe_result;
  auto masked = probe_bloom_filter(probe, bloom, probe_input, probe_result);

  EXPECT_EQ(masked.mask.null_count(), 0);
  auto materialized = cudf::apply_retention_mask(masked.columns, masked.mask);
  int64_column_wrapper expected_keys{10, 30};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(materialized->view().column(0), expected_keys);
}

// -----------------------------------------------------------------------------
// Logical inputs
// -----------------------------------------------------------------------------

/**
 * Build accepts indirect key columns and inserts the gathered logical rows.
 *
 * The indirect input's logical keys are {40, 30}. Probing them must not false-negative. With the
 * mask {false, true}, only logical row 1 (key 30) is inserted, so only that probe is asserted.
 */
TEST(QepBloomFilterTaskTest, IndirectBuildInsertsGatheredRows)
{
  for (bool const is_masked : {false, true}) {
    qep::bloom_filter_build_task build{{0}, {k_int64}, k_filter_bytes};
    auto bloom = build_bloom_filter(build, {make_indirect_input(is_masked)});

    auto probe_input = make_table(int64_column_wrapper{40, 30}.release());
    qep::bloom_filter_probe_task probe{{0}};
    qep::state_container probe_result;
    auto masked = probe_bloom_filter(probe, bloom, probe_input, probe_result);

    if (is_masked) {
      expect_mask_true_at(masked.mask, {1});
    } else {
      expect_mask_true_at(masked.mask, {0, 1});
    }
  }
}

/**
 * Probe accepts indirect columns, tests the gathered keys, and passes both columns through as the
 * same indirect states.
 *
 * The build inserts {40, 30}, which are the probe's logical keys. Without a mask both rows
 * survive. With the valid mask {false, true}, the composed mask is exactly {false, true}.
 */
TEST(QepBloomFilterTaskTest, IndirectProbeTestsGatheredRowsAndPassesColumnsThrough)
{
  qep::bloom_filter_build_task build{{0}, {k_int64}, k_filter_bytes};
  auto bloom = build_bloom_filter(build, {make_table(int64_column_wrapper{40, 30}.release())});

  for (bool const is_masked : {false, true}) {
    auto probe_input         = make_indirect_input(is_masked);
    auto const column_offset = is_masked ? std::size_t{1} : std::size_t{0};

    qep::bloom_filter_probe_task probe{{0}};
    gqe::context_reference ctx_ref{};
    auto accumulator = probe.initialize(bloom, ctx_ref);
    auto result      = probe.next(probe_input, accumulator, ctx_ref);
    ASSERT_TRUE(result.has_value());
    auto const logical = qep::logical_table_view::try_from(*result);
    ASSERT_TRUE(logical.has_value());
    ASSERT_TRUE(logical->valid_mask().has_value());
    ASSERT_EQ(logical->num_columns(), 2);
    for (cudf::size_type column = 0; column < 2; ++column) {
      EXPECT_EQ(logical->column_state(column), probe_input[column_offset + column]);
      EXPECT_NE(qep::try_get_indirect_column(logical->column_state(column)), nullptr);
    }

    if (is_masked) {
      CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*logical->valid_mask(), bool_column_wrapper{false, true});
    } else {
      expect_mask_true_at(*logical->valid_mask(), {0, 1});
    }
  }
}

// -----------------------------------------------------------------------------
// Null keys
// -----------------------------------------------------------------------------

/**
 * Under the default `UNEQUAL` semantics, a probe row with a null key is false.
 *
 * Build and probe keys are both {10, null, 30}. A null key never satisfies an `UNEQUAL` join.
 * The probe rejects it before testing the filter, so asserting false does not depend on the
 * false-positive rate.
 */
TEST(QepBloomFilterTaskTest, UnequalNullProbeKeysAreNotMembers)
{
  qep::bloom_filter_build_task build{{0}, {k_int64}, k_filter_bytes};
  auto bloom = build_bloom_filter(
    build, {make_table(int64_column_wrapper{{10, 20, 30}, {1, 0, 1}}.release())});

  auto probe_input = make_table(int64_column_wrapper{{10, 20, 30}, {1, 0, 1}}.release());
  qep::bloom_filter_probe_task probe{{0}};
  qep::state_container probe_result;
  auto masked = probe_bloom_filter(probe, bloom, probe_input, probe_result);

  auto const [host_mask, host_validity] = cudf::test::to_host<bool>(masked.mask);
  (void)host_validity;
  ASSERT_EQ(host_mask.size(), 3u);
  EXPECT_TRUE(host_mask[0]);
  EXPECT_FALSE(host_mask[1]);
  EXPECT_TRUE(host_mask[2]);
}

/**
 * A masked build with null keys inserts exactly the rows that are both masked in and non-null.
 *
 *   index | key  | build mask | inserted?
 *   ------+------+------------+------------------
 *   0     | 10   | true       | yes
 *   1     | null | true       | no (null key)
 *   2     | 30   | false      | no (masked out)
 *   3     | 40   | true       | yes
 *
 * Probing {10, 40} must not false-negative, which checks that the null-rejecting stencil keeps
 * honoring the mask.
 */
TEST(QepBloomFilterTaskTest, UnequalMaskedBuildSkipsNullAndRejectedRows)
{
  qep::bloom_filter_build_task build{{0}, {k_int64}, k_filter_bytes};
  auto data = make_table(int64_column_wrapper{{10, 20, 30, 40}, {1, 0, 1, 1}}.release());
  auto masked_build =
    make_masked_table(bool_column_wrapper{true, true, false, true}.release(), data);
  auto bloom = build_bloom_filter(build, {masked_build});

  auto probe_input = make_table(int64_column_wrapper{10, 40}.release());
  qep::bloom_filter_probe_task probe{{0}};
  qep::state_container probe_result;
  auto masked = probe_bloom_filter(probe, bloom, probe_input, probe_result);

  expect_mask_true_at(masked.mask, {0, 1});
}

/**
 * A masked probe with null keys reports membership only for rows both masked in and non-null.
 *
 *   index | key  | valid mask    | output
 *   ------+------+---------------+------------------------
 *   0     | 10   | true          | true
 *   1     | null | true          | false (null key)
 *   2     | 30   | false         | false (masked out)
 *   3     | 20   | null          | false (masked out)
 *
 * Every non-null key is in the build set, so each false is forced by the mask or the null key,
 * and does not depend on the false-positive rate.
 */
TEST(QepBloomFilterTaskTest, UnequalMaskedProbeSkipsNullAndRejectedRows)
{
  qep::bloom_filter_build_task build{{0}, {k_int64}, k_filter_bytes};
  auto bloom = build_bloom_filter(build, {make_table(int64_column_wrapper{10, 20, 30}.release())});

  auto data = make_table(int64_column_wrapper{{10, 99, 30, 20}, {1, 0, 1, 1}}.release());
  auto probe_input =
    make_masked_table(bool_column_wrapper{{true, true, false, true}, {1, 1, 1, 0}}.release(), data);
  qep::bloom_filter_probe_task probe{{0}};
  qep::state_container probe_result;
  auto masked = probe_bloom_filter(probe, bloom, probe_input, probe_result);

  EXPECT_EQ(masked.mask.null_count(), 0);
  auto const [host_mask, host_validity] = cudf::test::to_host<bool>(masked.mask);
  (void)host_validity;
  ASSERT_EQ(host_mask.size(), 4u);
  EXPECT_TRUE(host_mask[0]);
  EXPECT_FALSE(host_mask[1]);
  EXPECT_FALSE(host_mask[2]);
  EXPECT_FALSE(host_mask[3]);
}

/**
 * Under `EQUAL` semantics, null keys are members, independent of the bytes stored under the null.
 *
 * The key is the composite `(k0, k1)`. The build's null `k0` stores 77 and the probe's stores 99.
 * Both must hash as the same null, so the probe row `(null, 2)` matches the build row `(null, 2)`.
 */
TEST(QepBloomFilterTaskTest, EqualNullKeysAreMembers)
{
  qep::bloom_filter_build_task build{
    {0, 1}, {k_int64, k_int64}, k_filter_bytes, cudf::null_equality::EQUAL};
  auto bloom = build_bloom_filter(build,
                                  {make_table(int64_column_wrapper{{10, 77}, {1, 0}}.release(),
                                              int64_column_wrapper{1, 2}.release())});

  auto probe_input = make_table(int64_column_wrapper{{99, 10}, {0, 1}}.release(),
                                int64_column_wrapper{2, 1}.release());
  qep::bloom_filter_probe_task probe{{0, 1}};
  qep::state_container probe_result;
  auto masked = probe_bloom_filter(probe, bloom, probe_input, probe_result);

  expect_mask_true_at(masked.mask, {0, 1});
}

// -----------------------------------------------------------------------------
// Edge cases: empty inputs / schema preservation
// -----------------------------------------------------------------------------

/**
 * `finalize` with no preceding `next` must still emit a usable `bloom_filter` state.
 *
 * Pipelines can produce zero build chunks (empty child). Probe `initialize` requires
 * exactly one `state_kind::bloom_filter` slot; a missing/wrong kind would throw.
 * `initialize` has already allocated the filter at its full byte budget, so `finalize`
 * emits it even though nothing was inserted.
 *
 * This test only checks the emitted state kind. Probing that empty filter is not
 * asserted: every probe key would be a non-member, and false positives make "all
 * false" flaky.
 */
TEST(QepBloomFilterTaskTest, EmptyBuildFinalizeEmitsBloomFilter)
{
  qep::bloom_filter_build_task build{{0}, {k_int64}, k_filter_bytes};
  gqe::context_reference ctx_ref{};
  auto accumulator = build.initialize(ctx_ref);
  auto bloom       = build.finalize(std::move(accumulator), ctx_ref);

  ASSERT_EQ(bloom.size(), 1);
  EXPECT_TRUE(std::holds_alternative<state_kind::bloom_filter>(*bloom[0]));
}

/**
 * A zero-row probe chunk must remain schema-bearing (late-materialization contract).
 *
 * Downstream operators need column types and slot count even when `num_rows == 0`.
 * Probe input is two empty INT64 columns. Output must be a masked table:
 *
 *   - `row_count == 0`
 *   - two data columns (same schema as input)
 *   - container size 3: `[valid_mask, col0, col1]`
 *
 * Build still needs a real filter so `initialize` succeeds; the keys {1,2,3} are
 * otherwise unused.
 */
TEST(QepBloomFilterTaskTest, EmptyProbeRowsRemainSchemaBearing)
{
  qep::bloom_filter_build_task build{{0}, {k_int64}, k_filter_bytes};
  auto bloom = build_bloom_filter(build, {make_table(int64_column_wrapper{1, 2, 3}.release())});

  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(cudf::make_empty_column(cudf::data_type{cudf::type_id::INT64}));
  columns.push_back(cudf::make_empty_column(cudf::data_type{cudf::type_id::INT64}));
  auto probe_input =
    qep::state_container_builder()
      .add_state(cudf::table{std::move(columns)}, gqe::query_stream::default_stream())
      .build();

  qep::bloom_filter_probe_task probe{{0}};
  qep::state_container probe_result;
  auto masked = probe_bloom_filter(probe, bloom, probe_input, probe_result);

  EXPECT_EQ(masked.row_count, 0);
  EXPECT_EQ(masked.columns.num_columns(), 2);
  EXPECT_EQ(probe_result.size(), 3);
}

// -----------------------------------------------------------------------------
// Validation / API contracts
// -----------------------------------------------------------------------------

/**
 * Probe `initialize` is the materialized edge from build `finalize`. It must be
 * `[state_kind::bloom_filter]` — not a table, not `task_private`, not empty.
 *
 * Passing a plain three-row table (the shape `next` consumes) must throw
 * `std::invalid_argument`. This catches wiring mistakes where the probe's
 * initialize predecessor is the probe pipeline instead of the build fold.
 */
TEST(QepBloomFilterTaskTest, ProbeInitializeRejectsWrongStateKind)
{
  qep::bloom_filter_probe_task probe{{0}};
  auto not_bloom = make_table(int64_column_wrapper{1, 2, 3}.release());
  gqe::context_reference ctx_ref{};
  EXPECT_THROW(std::ignore = probe.initialize(not_bloom, ctx_ref), std::invalid_argument);
}

/**
 * Both tasks require at least one key column index at construction.
 *
 * An empty `_key_indices` would hash a zero-column table and is never a valid join
 * key list. Fail at the ctor rather than later in `next`.
 */
TEST(QepBloomFilterTaskTest, EmptyKeyIndicesRejected)
{
  EXPECT_THROW(std::ignore = qep::bloom_filter_build_task(
                 std::vector<cudf::size_type>{}, std::vector<cudf::data_type>{}, k_filter_bytes),
               std::invalid_argument);
  EXPECT_THROW(std::ignore = qep::bloom_filter_probe_task(std::vector<cudf::size_type>{}),
               std::invalid_argument);
}

/**
 * `filter_bytes` is the storage budget. Zero would request an empty extent and is rejected at
 * construction so lowering cannot pass an unset budget by accident.
 */
TEST(QepBloomFilterTaskTest, ZeroFilterBytesRejected)
{
  EXPECT_THROW(std::ignore = qep::bloom_filter_build_task(
                 std::vector<cudf::size_type>{0}, std::vector<cudf::data_type>{k_int64}, 0),
               std::invalid_argument);
}

/**
 * Key indices are data-column indices into the *unmasked* table view (mask, if present,
 * is slot 0 of the container and is not counted).
 *
 * Build is constructed with `{1}` but the chunk has only column 0 (keys {1,2,3}).
 * `next` must throw `std::invalid_argument` rather than indexing off the end.
 */
TEST(QepBloomFilterTaskTest, KeyIndexOutOfRangeRejected)
{
  qep::bloom_filter_build_task build{{1}, {k_int64}, k_filter_bytes};
  gqe::context_reference ctx_ref{};
  auto accumulator = build.initialize(ctx_ref);
  auto chunk       = make_table(int64_column_wrapper{1, 2, 3}.release());
  EXPECT_THROW(build.next(chunk, accumulator, ctx_ref), std::invalid_argument);
}

/**
 * Key columns must be numeric or chrono types. A string key type is rejected on the host when the
 * build task or the filter is constructed, before a kernel could reach the hasher's
 * unsupported-type trap. A string probe key differs from the filter's key type and is rejected too.
 */
TEST(QepBloomFilterTaskTest, UnsupportedKeyTypeRejected)
{
  cudf::data_type const string_type{cudf::type_id::STRING};
  EXPECT_TRUE(qep::is_bloom_filter_key_type(k_int64));
  EXPECT_TRUE(qep::is_bloom_filter_key_type(cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}));
  EXPECT_FALSE(qep::is_bloom_filter_key_type(string_type));
  EXPECT_FALSE(qep::is_bloom_filter_key_type(cudf::data_type{cudf::type_id::DECIMAL64, -2}));

  EXPECT_THROW(std::ignore = qep::bloom_filter_build_task({0}, {string_type}, k_filter_bytes),
               std::invalid_argument);
  EXPECT_THROW(std::ignore = qep::make_bloom_filter(
                 k_filter_bytes, {string_type}, cudf::null_equality::UNEQUAL),
               std::invalid_argument);

  qep::bloom_filter_build_task build{{0}, {k_int64}, k_filter_bytes};
  auto bloom = build_bloom_filter(build, {make_table(int64_column_wrapper{1}.release())});
  qep::bloom_filter_probe_task probe{{0}};
  gqe::context_reference ctx_ref{};
  auto probe_accumulator = probe.initialize(bloom, ctx_ref);
  auto strings           = make_table(cudf::test::strings_column_wrapper{"a", "b"}.release());
  EXPECT_THROW(std::ignore = probe.next(strings, probe_accumulator, ctx_ref),
               std::invalid_argument);
}

/**
 * The build task takes exactly one key type per key index.
 */
TEST(QepBloomFilterTaskTest, KeyTypeCountMustMatchKeyIndices)
{
  EXPECT_THROW(std::ignore = qep::bloom_filter_build_task({0, 1}, {k_int64}, k_filter_bytes),
               std::invalid_argument);
  EXPECT_THROW(std::ignore = qep::bloom_filter_build_task({0}, {k_int64, k_int64}, k_filter_bytes),
               std::invalid_argument);
}

/**
 * A build chunk whose key type differs from the configured type is rejected, even when it is empty.
 *
 * An `INT32` value hashes differently from the same `INT64` value, so inserting it would leave the
 * probe of that value in an `INT64` column without a match.
 */
TEST(QepBloomFilterTaskTest, BuildRejectsKeyTypesThatDifferFromConfiguration)
{
  qep::bloom_filter_build_task build{{0}, {k_int64}, k_filter_bytes};
  gqe::context_reference ctx_ref{};
  auto accumulator = build.initialize(ctx_ref);

  auto int32_chunk = make_table(int32_column_wrapper{1, 2, 3}.release());
  EXPECT_THROW(build.next(int32_chunk, accumulator, ctx_ref), std::invalid_argument);
  auto empty_int32_chunk =
    make_table(cudf::make_empty_column(cudf::data_type{cudf::type_id::INT32}));
  EXPECT_THROW(build.next(empty_int32_chunk, accumulator, ctx_ref), std::invalid_argument);
}

/**
 * A probe chunk whose key types differ from the filter's is rejected, as in the hash join probe
 * tasks. This covers a different type for the same key count, and a different key count.
 */
TEST(QepBloomFilterTaskTest, ProbeRejectsKeyTypesThatDifferFromBuild)
{
  qep::bloom_filter_build_task build{{0}, {k_int64}, k_filter_bytes};
  auto bloom = build_bloom_filter(build, {make_table(int64_column_wrapper{1, 2, 3}.release())});
  gqe::context_reference ctx_ref{};

  qep::bloom_filter_probe_task probe{{0}};
  auto accumulator = probe.initialize(bloom, ctx_ref);
  auto int32_input = make_table(int32_column_wrapper{1, 2, 3}.release());
  EXPECT_THROW(std::ignore = probe.next(int32_input, accumulator, ctx_ref), std::invalid_argument);

  qep::bloom_filter_probe_task composite_probe{{0, 1}};
  auto composite_accumulator = composite_probe.initialize(bloom, ctx_ref);
  auto composite_input =
    make_table(int64_column_wrapper{1, 2}.release(), int64_column_wrapper{3, 4}.release());
  EXPECT_THROW(std::ignore = composite_probe.next(composite_input, composite_accumulator, ctx_ref),
               std::invalid_argument);
}

namespace {

/**
 * Build `{0, NaN, 1.5}` and probe `{-0, -NaN, 1.5}`, where `-NaN` differs from the inserted NaN in
 * its sign bit. Joins compare `-0 == 0` and treat NaNs alike, so every probe row must be a member.
 * Without normalization, the bit patterns of `-0` and `-NaN` would hash differently and miss.
 */
template <typename T>
void expect_signed_zeros_and_nans_are_members()
{
  using column_wrapper = cudf::test::fixed_width_column_wrapper<T>;
  T const nan          = std::numeric_limits<T>::quiet_NaN();
  T const negative_nan = -nan;
  T const negative_zero{-T{0}};
  ASSERT_TRUE(std::signbit(negative_zero) && std::signbit(negative_nan));

  qep::bloom_filter_build_task build{{0}, {cudf::data_type{cudf::type_to_id<T>()}}, k_filter_bytes};
  auto bloom = build_bloom_filter(build, {make_table(column_wrapper{T{0}, nan, T{1.5}}.release())});

  auto probe_input = make_table(column_wrapper{negative_zero, negative_nan, T{1.5}}.release());
  qep::bloom_filter_probe_task probe{{0}};
  qep::state_container probe_result;
  auto masked = probe_bloom_filter(probe, bloom, probe_input, probe_result);

  expect_mask_true_at(masked.mask, {0, 1, 2});
}

}  // namespace

TEST(QepBloomFilterTaskTest, FloatingPointSignedZerosAndNaNsAreMembers)
{
  expect_signed_zeros_and_nans_are_members<float>();
  expect_signed_zeros_and_nans_are_members<double>();
}

// -----------------------------------------------------------------------------
// Memory resources
// -----------------------------------------------------------------------------

namespace {

/** Install `resource` as the current device resource, and restore the previous one on exit. */
class current_device_resource_guard {
 public:
  explicit current_device_resource_guard(
    cuda::mr::any_resource<cuda::mr::device_accessible> resource)
    : _previous{rmm::mr::set_current_device_resource(std::move(resource))}
  {
  }

  current_device_resource_guard(current_device_resource_guard const&)            = delete;
  current_device_resource_guard& operator=(current_device_resource_guard const&) = delete;

  ~current_device_resource_guard() { rmm::mr::set_current_device_resource(std::move(_previous)); }

 private:
  cuda::mr::any_resource<cuda::mr::device_accessible> _previous;
};

}  // namespace

/**
 * The filter allocates only from the supplied resource, including the scratch copy of the key
 * table's column descriptors that each insert and membership test makes. A resource installed as
 * the current device resource must see no allocations.
 *
 * The inputs and the membership output are allocated before the guard installs that resource, and
 * the filter is destroyed before the guard restores the previous one.
 */
TEST(QepBloomFilterTaskTest, FilterStateAllocatesOnlyFromSuppliedResource)
{
  auto const stream_handle = gqe::query_stream::default_stream();
  auto const stream        = stream_handle.ref();
  auto const keys_column   = int64_column_wrapper{10, 20, 30}.release();
  auto const mask          = bool_column_wrapper{true, false, true}.release();
  cudf::table_view const keys{{keys_column->view()}};
  rmm::device_uvector<bool> contained(keys.num_rows(), stream);

  rmm::mr::statistics_resource_adaptor supplied_mr{rmm::mr::cuda_memory_resource{}};
  rmm::mr::statistics_resource_adaptor current_mr{rmm::mr::cuda_memory_resource{}};
  {
    current_device_resource_guard guard{current_mr};
    auto filter = qep::make_bloom_filter(
      k_filter_bytes, {k_int64}, cudf::null_equality::UNEQUAL, stream_handle, supplied_mr);
    filter->add(keys, stream, supplied_mr);
    filter->add_if(keys, mask->view().data<bool>(), stream, supplied_mr);
    filter->contains(keys, contained.data(), stream, supplied_mr);
    stream.sync();
  }

  EXPECT_EQ(current_mr.get_allocations_counter().total, 0);
  EXPECT_GT(supplied_mr.get_allocations_counter().total, 0);
}

/**
 * `clone()` must deep-copy configuration so the clone remains usable after the original
 * is destroyed. The executor / QEP lowering clone tasks when building graphs; a clone
 * that aliases `_key_indices` into a freed object would be use-after-free.
 *
 * Sequence: construct build+probe → clone both → `reset()` originals → run a small
 * build/probe on the clones only.
 *
 * Build keys {7, 8}. Probe {8, 9, 7}:
 *
 *   index | key | expected
 *   ------+-----+---------------------------
 *   0     | 8   | true (inserted)
 *   1     | 9   | not asserted false (FP ok)
 *   2     | 7   | true (inserted)
 */
TEST(QepBloomFilterTaskTest, ClonePreservesBuildAndProbeBehavior)
{
  auto build_original = std::make_unique<qep::bloom_filter_build_task>(
    std::vector<cudf::size_type>{0}, std::vector<cudf::data_type>{k_int64}, k_filter_bytes);
  auto probe_original =
    std::make_unique<qep::bloom_filter_probe_task>(std::vector<cudf::size_type>{0});
  auto build_clone = build_original->clone();
  auto probe_clone = probe_original->clone();
  build_original.reset();
  probe_original.reset();

  auto* build = dynamic_cast<qep::bloom_filter_build_task*>(build_clone.get());
  auto* probe = dynamic_cast<qep::bloom_filter_probe_task*>(probe_clone.get());
  ASSERT_NE(build, nullptr);
  ASSERT_NE(probe, nullptr);

  auto bloom       = build_bloom_filter(*build, {make_table(int64_column_wrapper{7, 8}.release())});
  auto probe_input = make_table(int64_column_wrapper{8, 9, 7}.release());
  qep::state_container probe_result;
  auto masked = probe_bloom_filter(*probe, bloom, probe_input, probe_result);
  // Probe keys 8 and 7 (indices 0 and 2) were in the build set.
  expect_mask_true_at(masked.mask, {0, 2});
}

namespace {

constexpr cudf::size_type k_many_keys = 17;  // Three batches of eight key column descriptors.

/**
 * Two rows of `k_many_keys` INT64 key columns. Column `i` holds `2 * i` and `2 * i + 1`, plus
 * `offset` in column `changed`, and column `null_column` has a null second row.
 */
[[nodiscard]] qep::state_container make_many_keys(cudf::size_type changed     = -1,
                                                  std::int64_t offset         = 0,
                                                  cudf::size_type null_column = -1)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  for (cudf::size_type i = 0; i < k_many_keys; ++i) {
    std::int64_t const first = 2 * std::int64_t{i} + (i == changed ? offset : 0);
    columns.push_back(i == null_column ? int64_column_wrapper{{first, first + 1}, {1, 0}}.release()
                                       : int64_column_wrapper{first, first + 1}.release());
  }
  return qep::state_container_builder()
    .add_state(cudf::table{std::move(columns)}, gqe::query_stream::default_stream())
    .build();
}

[[nodiscard]] std::vector<cudf::size_type> many_key_indices()
{
  std::vector<cudf::size_type> indices(k_many_keys);
  std::iota(indices.begin(), indices.end(), 0);
  return indices;
}

}  // namespace

/**
 * Every key column takes part in the row hash, including the first of the second and third
 * descriptor batches. A 64-byte filter of two rows makes a false positive negligible.
 */
TEST(QepBloomFilterTaskTest, HashesEveryKeyColumnAcrossDescriptorBatches)
{
  auto const indices = many_key_indices();
  qep::bloom_filter_build_task build{
    indices, std::vector<cudf::data_type>(indices.size(), k_int64), k_filter_bytes};
  auto bloom = build_bloom_filter(build, {make_many_keys()});

  qep::bloom_filter_probe_task probe{indices};
  auto const members = make_many_keys();
  qep::state_container member_result;
  expect_mask_true_at(probe_bloom_filter(probe, bloom, members, member_result).mask, {0, 1});

  for (cudf::size_type const changed : {8, 16}) {
    auto const others = make_many_keys(changed, 1000);
    qep::state_container other_result;
    auto const other_mask         = probe_bloom_filter(probe, bloom, others, other_result).mask;
    auto const [values, validity] = cudf::test::to_host<bool>(other_mask);
    EXPECT_FALSE(values[0]) << "key column " << changed;
    EXPECT_FALSE(values[1]) << "key column " << changed;
  }
}

/**
 * Under null-unequal semantics, a null key past the first descriptor batch keeps its row out of the
 * filter and makes a probe row a non-member.
 */
TEST(QepBloomFilterTaskTest, UnequalNullKeysPastTheFirstDescriptorBatchAreNotMembers)
{
  auto const indices = many_key_indices();
  qep::bloom_filter_build_task build{
    indices, std::vector<cudf::data_type>(indices.size(), k_int64), k_filter_bytes};
  auto bloom = build_bloom_filter(build, {make_many_keys(-1, 0, 16)});

  qep::bloom_filter_probe_task probe{indices};
  auto const with_null = make_many_keys(-1, 0, 16);
  qep::state_container null_result;
  auto const null_mask = probe_bloom_filter(probe, bloom, with_null, null_result).mask;
  auto const [null_values, null_validity] = cudf::test::to_host<bool>(null_mask);
  EXPECT_TRUE(null_values[0]);
  EXPECT_FALSE(null_values[1]);

  auto const without_null = make_many_keys();
  qep::state_container plain_result;
  auto const plain_mask = probe_bloom_filter(probe, bloom, without_null, plain_result).mask;
  auto const [plain_values, plain_validity] = cudf::test::to_host<bool>(plain_mask);
  EXPECT_TRUE(plain_values[0]);
  EXPECT_FALSE(plain_values[1]);
}

/**
 * Sliced key columns hash the elements and null bits at their offset, in every descriptor batch.
 * Of four rows over `k_many_keys` columns, whose last is null in rows 0 and 2, the filter is built
 * from rows 2 and 3 and probed with rows 1 to 3. Reading the data or the null bits from the start
 * of their storage would change a membership below.
 */
TEST(QepBloomFilterTaskTest, SlicedKeyColumnsHashFromTheirOffset)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  for (cudf::size_type i = 0; i < k_many_keys; ++i) {
    std::int64_t const first = 4 * std::int64_t{i};
    columns.push_back(
      i == k_many_keys - 1
        ? int64_column_wrapper{{first, first + 1, first + 2, first + 3}, {0, 1, 0, 1}}.release()
        : int64_column_wrapper{first, first + 1, first + 2, first + 3}.release());
  }
  cudf::table const keys{std::move(columns)};
  auto const build = cudf::slice(keys.view(), {2, 4}).front();
  auto const probe = cudf::slice(keys.view(), {1, 4}).front();

  auto const stream_handle = gqe::query_stream::default_stream();
  auto const stream        = stream_handle.ref();
  auto const mr            = rmm::mr::get_current_device_resource_ref();
  std::vector<cudf::data_type> const types(k_many_keys, k_int64);
  for (auto const null_equality : {cudf::null_equality::EQUAL, cudf::null_equality::UNEQUAL}) {
    bool const nulls_equal = null_equality == cudf::null_equality::EQUAL;
    SCOPED_TRACE(nulls_equal ? "nulls equal" : "nulls unequal");
    auto filter = qep::make_bloom_filter(k_filter_bytes, types, null_equality, stream_handle, mr);
    filter->add(build, stream, mr);
    rmm::device_uvector<bool> contained(probe.num_rows(), stream, mr);
    filter->contains(probe, contained.data(), stream, mr);
    EXPECT_FALSE(contained.element(0, stream));            // Row 1, which was not inserted.
    EXPECT_EQ(contained.element(1, stream), nulls_equal);  // Row 2, null in the last key.
    EXPECT_TRUE(contained.element(2, stream));             // Row 3.
  }
}
