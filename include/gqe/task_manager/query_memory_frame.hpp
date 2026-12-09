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

#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <algorithm>
#include <cstdint>

namespace gqe::task_manager {

/**
 * @brief One query's counter frame on the query memory statistics adaptor.
 *
 * The constructor pushes a frame of zero counters and the destructor pops it, also when the query
 * throws, so frames never accumulate. RMM folds a popped frame into the one below it. The frame's
 * peak is the query's peak above the bytes allocated when it started. If the query frees
 * allocations that predate it and reuses the space, the peak understates the query's own
 * allocations by the freed bytes.
 *
 * The frames live on one stack shared by all queries on the resource. Concurrent queries therefore
 * read and pop each other's frames, so the peak is attributed to one query only while it runs
 * alone. Pushes and pops stay balanced, so a pop never underflows the stack.
 *
 * A null adaptor, which means tracking is off, makes the frame a no-op.
 */
class query_memory_frame {
 public:
  explicit query_memory_frame(rmm::mr::statistics_resource_adaptor* statistics)
    : _statistics{statistics}
  {
    if (_statistics != nullptr) { _statistics->push_counters(); }
  }

  ~query_memory_frame()
  {
    if (_statistics != nullptr) { _statistics->pop_counters(); }
  }

  query_memory_frame(query_memory_frame const&)            = delete;
  query_memory_frame& operator=(query_memory_frame const&) = delete;
  query_memory_frame(query_memory_frame&&)                 = delete;
  query_memory_frame& operator=(query_memory_frame&&)      = delete;

  /**
   * @brief Return whether a frame was pushed, i.e. whether peak tracking is on.
   */
  [[nodiscard]] bool is_tracking() const noexcept { return _statistics != nullptr; }

  /**
   * @brief Return the peak bytes allocated since the frame was pushed.
   *
   * @pre `is_tracking()`, which the caller checks.
   */
  [[nodiscard]] std::uint64_t peak_bytes() const noexcept
  {
    return static_cast<std::uint64_t>(
      std::max<std::int64_t>(_statistics->get_bytes_counter().peak, 0));
  }

 private:
  rmm::mr::statistics_resource_adaptor* _statistics;  ///< Null when peak tracking is off.
};

}  // namespace gqe::task_manager
