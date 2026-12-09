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

#include <gqe/node_manager/result_batches.hpp>

#include <gqe/utility/error.hpp>

#include <arrow/chunked_array.h>
#include <arrow/record_batch.h>
#include <arrow/table.h>
#include <arrow/type.h>

#include <algorithm>
#include <format>
#include <stdexcept>
#include <utility>

namespace gqe::node_manager {

std::shared_ptr<arrow::RecordBatch> combine_result_batches(
  std::vector<std::shared_ptr<arrow::RecordBatch>> partial_results)
{
  if (partial_results.empty()) { return nullptr; }
  GQE_EXPECTS(
    std::ranges::all_of(partial_results, [](auto const& partial) { return partial != nullptr; }),
    "Task-manager result batches must be non-null");

  // cuDF exports nullability from each partition's allocated masks. In particular, an empty
  // non-root result can have no mask while the root's grouped sums contain nulls. Keep the
  // ordered types identical, but allow a field to be nullable if any rank makes it nullable.
  auto fields = partial_results.front()->schema()->fields();
  for (auto const& partial : partial_results) {
    if (partial->num_columns() != static_cast<int>(fields.size())) {
      throw std::runtime_error("Task-manager result schemas have different column counts");
    }
    for (std::size_t i = 0; i < fields.size(); ++i) {
      auto const& field = partial->schema()->field(static_cast<int>(i));
      if (!fields[i]->WithNullable(true)->Equals(field->WithNullable(true))) {
        throw std::runtime_error("Task-manager result schemas have different ordered fields");
      }
      fields[i] = fields[i]->WithNullable(fields[i]->nullable() || field->nullable());
    }
  }
  auto schema = arrow::schema(std::move(fields), partial_results.front()->schema()->metadata());
  for (auto& partial : partial_results) {
    partial = arrow::RecordBatch::Make(schema, partial->num_rows(), partial->columns());
  }
  auto table    = arrow::Table::FromRecordBatches(partial_results).ValueOrDie();
  auto combined = table->CombineChunks().ValueOrDie();
  // Large string/binary columns can retain multiple chunks to avoid offset overflow.
  // The result boundary requires a single batch, so reject these rather than truncate them.
  for (auto const& column : combined->columns()) {
    if (column->num_chunks() > 1) {
      throw std::runtime_error(
        "Cannot return query result as a single Arrow batch: a string/binary column exceeds "
        "the supported chunk size");
    }
  }
  auto reader = std::make_shared<arrow::TableBatchReader>(*combined);
  std::shared_ptr<arrow::RecordBatch> batch;
  auto st = reader->ReadNext(&batch);
  if (!st.ok()) {
    throw std::runtime_error(std::format("Failed to read combined batch: {}", st.ToString()));
  }
  if (!batch) { batch = arrow::RecordBatch::MakeEmpty(combined->schema()).ValueOrDie(); }
  return batch;
}

}  // namespace gqe::node_manager
