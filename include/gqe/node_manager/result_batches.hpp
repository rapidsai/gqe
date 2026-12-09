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

#include <arrow/type_fwd.h>

#include <memory>
#include <vector>

namespace gqe::node_manager {

/**
 * @brief Combine worker results, allowing differences in field nullability.
 *
 * Columns must have matching names, order, and types. A column in the combined schema is
 * nullable if any worker marks it nullable. Existing column data is preserved. If all batches
 * have zero rows, the result is an explicit empty batch with the combined schema. An empty
 * input vector returns nullptr, indicating that no worker returned a result.
 *
 * Schema and field metadata are not checked for consistency across batches. The combined
 * schema retains the schema and field metadata from the first batch.
 *
 * Schema validation takes O(B * C) time for B batches of C columns. Combining chunks may copy
 * the input data. Incompatible fields or column counts, or string/binary columns that remain
 * split across chunks after combining, throw std::runtime_error.
 *
 * @pre Every batch must be non-null, enforced by `GQE_EXPECTS` with `std::logic_error`.
 *
 * @param partial_results Non-null worker batches, consumed by this function.
 * @return The combined batch, or nullptr when there are no worker batches.
 */
[[nodiscard]] std::shared_ptr<arrow::RecordBatch> combine_result_batches(
  std::vector<std::shared_ptr<arrow::RecordBatch>> partial_results);

}  // namespace gqe::node_manager
