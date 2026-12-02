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

#include <gqe/context_reference.hpp>
#include <gqe/executor/optimization_parameters.hpp>
#include <gqe/executor/task.hpp>
#include <gqe/executor/task_graph.hpp>
#include <gqe_test/base_fixture.hpp>

#include <gtest/gtest.h>

#include <sys/syscall.h>
#include <unistd.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

/**
 * @brief A task that records the operating system thread that executes it.
 *
 * Linux hands out thread IDs from the system-wide process ID space and reuses one only after the
 * counter wraps, unlike `std::thread::id`. A recorded ID that is missing from `/proc/self/task`
 * therefore belongs to a thread that has exited.
 */
class thread_recording_task final : public gqe::task {
 public:
  thread_recording_task(gqe::context_reference ctx_ref,
                        int32_t task_id,
                        std::mutex& mutex,
                        std::set<long>& thread_ids,
                        bool is_failing)
    : gqe::task(ctx_ref, task_id, 0, {}, {}),
      _mutex(mutex),
      _thread_ids(thread_ids),
      _is_failing(is_failing)
  {
    assign_pipeline(task_id);
  }

  void execute() override
  {
    {
      std::lock_guard<std::mutex> guard(_mutex);
      _thread_ids.insert(syscall(SYS_gettid));
    }
    // Long enough for the executor to hand the other tasks to further threads.
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    if (_is_failing) { throw std::runtime_error("Injected task failure"); }
  }

 private:
  std::mutex& _mutex;
  std::set<long>& _thread_ids;
  bool _is_failing;
};

class TaskGraphExecutionTest : public gqe::test::BaseFixture {
 protected:
  static constexpr std::size_t num_workers = 4;
  static constexpr std::size_t num_tasks   = 2 * num_workers;

  void SetUp() override
  {
    auto params        = gqe::make_optimization_parameters(false);
    params.num_workers = num_workers;
    initialize_contexts(params);
  }

  /**
   * @brief Execute a task graph with one stage of `num_tasks` tasks.
   *
   * @param[in] failing_task Index of a task that throws, if any.
   *
   * @return The operating system threads that executed the tasks.
   */
  std::set<long> execute_stage(std::optional<std::size_t> failing_task = std::nullopt)
  {
    gqe::context_reference ctx_ref{get_task_manager_ctx(), get_query_ctx()};
    std::mutex mutex;
    std::set<long> thread_ids;

    gqe::task_graph graph;
    std::vector<std::weak_ptr<gqe::task>> stage;
    for (std::size_t task_idx = 0; task_idx < num_tasks; task_idx++) {
      auto task = std::make_shared<thread_recording_task>(
        ctx_ref, static_cast<int32_t>(task_idx), mutex, thread_ids, failing_task == task_idx);
      stage.push_back(task);
      graph.root_tasks.push_back(std::move(task));
    }
    graph.stage_root_tasks.push_back(std::move(stage));

    try {
      gqe::execute_task_graph_single_gpu(ctx_ref, &graph);
    } catch (...) {
      _last_thread_ids = thread_ids;
      throw;
    }
    return thread_ids;
  }

  /**
   * @brief Return whether every thread in `thread_ids` is still running.
   */
  static bool are_running(std::set<long> const& thread_ids)
  {
    for (auto const thread_id : thread_ids) {
      if (!std::filesystem::exists("/proc/self/task/" + std::to_string(thread_id))) {
        return false;
      }
    }
    return true;
  }

  std::set<long> _last_thread_ids;  ///< Threads of the last stage that threw.
};

}  // namespace

// Starting new threads for every stage grows the number of free lists in the RMM pool with every
// query, which slows down allocations over the lifetime of the process. The threads that run a
// stage must therefore outlive it.
TEST_F(TaskGraphExecutionTest, WorkerThreadsOutliveStages)
{
  for (int stage = 0; stage < 2; stage++) {
    auto const thread_ids = execute_stage();
    EXPECT_FALSE(thread_ids.empty());
    EXPECT_TRUE(are_running(thread_ids));
  }
}

TEST_F(TaskGraphExecutionTest, WorkerThreadsSurviveTaskFailure)
{
  EXPECT_THROW(execute_stage(0), std::runtime_error);
  EXPECT_TRUE(are_running(_last_thread_ids));
  EXPECT_TRUE(are_running(execute_stage()));
}
