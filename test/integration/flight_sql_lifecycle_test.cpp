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
 * Tests that launch their own node manager instance. These cannot share a
 * server with the main integration tests because they need exclusive access
 * to the shared memory segment (or test shutdown/crash behaviour).
 *
 * Parameterized by GPU count (1 and 2). 2-GPU tests are automatically
 * skipped on hosts with fewer than 2 GPUs.
 */

#include "flight_sql_test_utils.hpp"

#include <gqe/node_manager/exit_code.hpp>
#include <gqe/storage/shared_segment.hpp>

#include <gtest/gtest.h>

#include <boost/interprocess/sync/interprocess_mutex.hpp>

#include <sys/wait.h>

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>

namespace gqe_test {

namespace {

/**
 * Poison the allocator lock of the node manager's shared-memory segment.
 *
 * Forks a child that maps the segment, takes the allocator lock of its first arena, and dies with
 * SIGKILL while holding it. Every later allocation or deallocation in that arena then fails. The
 * node manager creates the segment with a single arena.
 */
void poison_segment_allocator_lock()
{
  pid_t const pid = fork();
  ASSERT_NE(pid, -1) << "fork failed";
  if (pid == 0) {
    try {
      gqe::shared_segment segment(gqe::open_only, "gqe_shared_memory");
      segment.get_segment_manager()->arena_lock_for_testing(0).lock();
      // Die while the segment is still mapped. The kernel marks a dead holder's robust mutexes
      // only if it can reach them, so unmapping first would leave the lock held forever.
      kill(getpid(), SIGKILL);
    } catch (...) {
      _exit(1);
    }
    _exit(2);
  }
  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);
  ASSERT_TRUE(WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL)
    << "The child poisoning the segment did not die from SIGKILL, status " << status;
}

/** Whether @p pid is a live process, as opposed to absent or a zombie. */
bool is_process_running(pid_t pid)
{
  std::ifstream stat(std::format("/proc/{}/stat", pid));
  std::string line;
  if (!std::getline(stat, line)) { return false; }
  // The state follows the parenthesized command name, which may itself contain spaces.
  auto const state_pos = line.rfind(") ");
  return state_pos != std::string::npos && state_pos + 2 < line.size() &&
         line[state_pos + 2] != 'Z';
}

/**
 * Whether @p pid is a live process running @p binary.
 *
 * Checking the executable guards against PID reuse: once a process exits, an unrelated process may
 * get its PID.
 */
bool is_process_running_binary(pid_t pid, char const* binary)
{
  if (!is_process_running(pid)) { return false; }
  std::error_code error;
  auto const executable = std::filesystem::read_symlink(std::format("/proc/{}/exe", pid), error);
  return !error && std::filesystem::equivalent(executable, binary, error) && !error;
}

}  // namespace

// ---------------------------------------------------------------------------
// Test fixture — each test launches its own node manager.
// Parameterized by GPU count.
// ---------------------------------------------------------------------------

class FlightSqlLifecycleTest : public ::testing::TestWithParam<int> {
 protected:
  void SetUp() override
  {
    // Remove any stale shared memory segment left by a previous test binary.
    if (std::remove("/dev/shm/gqe_shared_memory") == 0) {
      std::fprintf(stderr,
                   "Warning: removed stale shared memory segment /dev/shm/gqe_shared_memory\n");
    }

    nm_bin_ =
      env_or("GQE_NODE_MANAGER", GQE_PROJECT_BINARY_DIR "/src/node_manager/gqe_node_manager");
    tm_bin_ =
      env_or("GQE_TASK_MANAGER", GQE_PROJECT_BINARY_DIR "/src/task_manager/gqe_task_manager");
    client_bin_  = env_or("GQE_CLI", GQE_PROJECT_BINARY_DIR "/cargo-target/release/gqe-cli");
    load_script_ = env_or("GQE_LOAD_SCRIPT", GQE_PROJECT_SOURCE_DIR "/scripts/load_tpch.py");
    run_script_  = env_or("GQE_RUN_SCRIPT", GQE_PROJECT_SOURCE_DIR "/scripts/run_tpch.py");
    // Export the resolved cli path so child Python processes inherit it via
    // os.environ["GQE_CLI"].
    setenv("GQE_CLI", client_bin_, /*overwrite=*/0);
    data_path_   = std::getenv("TPCH_DATA_PATH");
    queries_dir_ = std::getenv("TPCH_QUERIES");

    num_gpus_ = GetParam();
    if (num_gpus_ > detect_gpu_count()) {
      GTEST_SKIP() << "Test requires " << num_gpus_ << " GPUs but host has " << detect_gpu_count();
    }
  }

  void TearDown() override
  {
    if (nm_pid_ > 0) {
      // Send SIGTERM first to allow graceful shutdown (shared memory cleanup).
      kill(nm_pid_, SIGTERM);
      int status;
      auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
      bool exited   = false;
      while (std::chrono::steady_clock::now() < deadline) {
        if (waitpid(nm_pid_, &status, WNOHANG) > 0) {
          exited = true;
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
      if (!exited) {
        kill(nm_pid_, SIGKILL);
        waitpid(nm_pid_, &status, 0);
      }
    }
    // Safety net: if the node manager didn't clean up (e.g. after SIGKILL),
    // remove the stale segment so the next test can start fresh.
    if (std::remove("/dev/shm/gqe_shared_memory") == 0) {
      std::fprintf(stderr,
                   "Warning: removed stale shared memory segment /dev/shm/gqe_shared_memory\n");
    }
  }

  /** Launch a node manager with num_gpus_ GPUs. Sets nm_pid_ and port_. */
  void launch_node_manager()
  {
    port_ = find_free_port();

    nm_pid_ = fork();
    ASSERT_NE(nm_pid_, -1);
    if (nm_pid_ == 0) {
      auto port_str     = std::to_string(port_);
      auto num_gpus_str = std::to_string(num_gpus_);
      setenv("GQE_MAX_QUERY_MEMORY", "1073741824", /*overwrite=*/0);
      setenv("GQE_MAX_TASK_MANAGER_MEMORY", "1073741824", /*overwrite=*/0);
      execl(nm_bin_,
            nm_bin_,
            "--address",
            "127.0.0.1",
            "--port",
            port_str.c_str(),
            "--num-gpus",
            num_gpus_str.c_str(),
            "--task-manager-binary",
            tm_bin_,
            nullptr);
      _exit(127);
    }

    ASSERT_TRUE(wait_for_port(port_, 180)) << "Node manager did not start";
  }

  /** Load TPC-H data into the running server. */
  void load_data()
  {
    ASSERT_NE(load_script_, nullptr) << "GQE_LOAD_SCRIPT must be set";
    ASSERT_NE(data_path_, nullptr) << "TPCH_DATA_PATH must be set";
    auto cmd =
      std::format("{} --server-url http://127.0.0.1:{} {}", load_script_, port_, data_path_);
    auto [exit_code, output] = run_command_with_output(cmd);
    ASSERT_EQ(exit_code, 0) << "load_tpch.py failed. Output:\n" << output;
  }

  /** Run @p sql against the running server and assert that it succeeds. */
  void run_sql_or_fail(std::string_view sql)
  {
    auto [exit_code, output] = run_sql(client_bin_, port_, sql);
    ASSERT_EQ(exit_code, 0) << sql << " failed. Output:\n" << output;
  }

  /**
   * Poison the segment allocator lock, run @p sql, and check that the node tears down.
   *
   * The statement must fail with the node-teardown error. The node manager must then exit with
   * status 101 without a signal, leaving neither the segment nor any task manager behind.
   */
  void expect_teardown_after_poisoning(std::string_view sql)
  {
    auto const children = find_child_pids(nm_pid_);
    ASSERT_FALSE(children.empty()) << "No task manager children found";

    ASSERT_NO_FATAL_FAILURE(poison_segment_allocator_lock());

    auto [exit_code, output] = run_sql(client_bin_, port_, sql);
    EXPECT_NE(exit_code, 0) << sql << " succeeded on a poisoned segment. Output:\n" << output;
    EXPECT_NE(output.find("shutting down because the shared memory is unrecoverable"),
              std::string::npos)
      << sql << " did not report the node teardown. Output:\n"
      << output;

    int status          = 0;
    pid_t result        = 0;
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (result == 0 && std::chrono::steady_clock::now() < deadline) {
      result = waitpid(nm_pid_, &status, WNOHANG);
      if (result == 0) { std::this_thread::sleep_for(std::chrono::milliseconds(100)); }
    }
    ASSERT_EQ(result, nm_pid_) << "Node manager did not exit within 60 seconds of the poisoning";
    nm_pid_ = -1;  // Reaped, so TearDown must not signal it.

    ASSERT_TRUE(WIFEXITED(status)) << "Node manager did not exit normally, status " << status;
    EXPECT_EQ(WEXITSTATUS(status), gqe::node_manager::exit_code::shared_memory_unrecoverable);
    EXPECT_FALSE(std::filesystem::exists("/dev/shm/gqe_shared_memory"))
      << "The node manager did not remove the shared-memory segment";
    for (auto child : children) {
      if (is_process_running_binary(child, tm_bin_)) {
        kill(child, SIGKILL);
        ADD_FAILURE() << "Task manager (pid " << child << ") survived the node teardown";
      }
    }
  }

  const char* nm_bin_      = nullptr;
  const char* tm_bin_      = nullptr;
  const char* client_bin_  = nullptr;
  const char* load_script_ = nullptr;
  const char* run_script_  = nullptr;
  const char* data_path_   = nullptr;
  const char* queries_dir_ = nullptr;
  pid_t nm_pid_            = -1;
  int port_                = 0;
  int num_gpus_            = 0;
};

// ---------------------------------------------------------------------------
// Instantiations
// ---------------------------------------------------------------------------

INSTANTIATE_TEST_SUITE_P(SingleGpu,
                         FlightSqlLifecycleTest,
                         ::testing::Values(1),
                         [](::testing::TestParamInfo<int> const& info) {
                           return std::format("{}GPU", info.param);
                         });

INSTANTIATE_TEST_SUITE_P(MultiGpu,
                         FlightSqlLifecycleTest,
                         ::testing::Values(2),
                         [](::testing::TestParamInfo<int> const& info) {
                           return std::format("{}GPU", info.param);
                         });

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/** Verify that SIGINT triggers graceful shutdown with no orphan task managers. */
TEST_P(FlightSqlLifecycleTest, GracefulShutdown)
{
  launch_node_manager();

  // Find task manager children before shutdown.
  auto children = find_child_pids(nm_pid_);
  EXPECT_FALSE(children.empty()) << "Expected at least one task manager child process";

  // Send SIGINT for graceful shutdown.
  kill(nm_pid_, SIGINT);

  int status;
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
  pid_t result  = 0;
  while (std::chrono::steady_clock::now() < deadline) {
    result = waitpid(nm_pid_, &status, WNOHANG);
    if (result > 0) break;
    usleep(100'000);
  }

  if (result > 0) {
    nm_pid_ = -1;  // Prevent TearDown from killing again.
  }
  ASSERT_GT(result, 0) << "Node manager did not exit within 15 seconds after SIGINT";

  // Verify no orphan task manager processes remain.
  usleep(500'000);
  for (auto child : children) {
    int child_status;
    pid_t r = waitpid(child, &child_status, WNOHANG);
    // If waitpid returns 0, the process is still running (orphan).
    // If it returns -1 with ECHILD, the process no longer exists (good).
    if (r == 0) {
      kill(child, SIGKILL);
      waitpid(child, &child_status, 0);
      ADD_FAILURE() << "Orphan task manager (pid " << child << ") found after shutdown";
    }
  }
}

/**
 * Kill a task manager during query execution. The in-flight query should fail
 * (not hang), and a subsequent query after recovery should succeed.
 * @note Currently disabled because restart_task_managers() does not reconnect
 * the gRPC channels to the new task manager ports. The first part of the test
 * (crash detection, prompt error) works; recovery does not. Re-enable once the
 * restart logic rebuilds gRPC channels.
 */
TEST_P(FlightSqlLifecycleTest, DISABLED_TaskManagerCrash)
{
  if (!data_path_ || !queries_dir_) {
    GTEST_SKIP() << "TPCH_DATA_PATH and TPCH_QUERIES must be set";
  }

  launch_node_manager();
  load_data();

  // Find a task manager child process.
  auto children = find_child_pids(nm_pid_);
  ASSERT_FALSE(children.empty()) << "No task manager children found";

  // Kill the task manager.
  kill(children[0], SIGKILL);

  // A query issued shortly after should fail (not hang).
  auto start        = std::chrono::steady_clock::now();
  auto [rc, output] = run_tpch_query(run_script_, InputFormat::Sql, port_, queries_dir_, 6);
  auto elapsed      = std::chrono::steady_clock::now() - start;

  EXPECT_LT(elapsed, std::chrono::seconds(120))
    << "Query should complete promptly after task manager crash, not hang";

  // Wait for the node manager to restart task managers and retry.
  // The restart may take several seconds; retry up to 30s.
  bool recovered = false;
  for (int attempt = 0; attempt < 6; ++attempt) {
    usleep(5'000'000);
    auto [rc2, output2] = run_tpch_query(run_script_, InputFormat::Sql, port_, queries_dir_, 6);
    if (rc2 == 0) {
      recovered = true;
      break;
    }
  }
  EXPECT_TRUE(recovered) << "Query should succeed after recovery (tried for 30s)";
}

/** Sets an environment variable for the lifetime of the object, then unsets it. */
class scoped_env {
 public:
  scoped_env(char const* name, char const* value) : _name(name) { setenv(name, value, 1); }
  ~scoped_env() { unsetenv(_name); }
  scoped_env(scoped_env const&)            = delete;
  scoped_env& operator=(scoped_env const&) = delete;

 private:
  char const* _name;
};

/** Removes a file when the object goes out of scope, including when an `ASSERT_*` returns early. */
class scoped_file_removal {
 public:
  explicit scoped_file_removal(std::filesystem::path path) : _path(std::move(path)) {}
  ~scoped_file_removal()
  {
    std::error_code ignored;
    std::filesystem::remove(_path, ignored);
  }
  scoped_file_removal(scoped_file_removal const&)            = delete;
  scoped_file_removal& operator=(scoped_file_removal const&) = delete;

 private:
  std::filesystem::path _path;
};

/**
 * Make every task-manager restart fail after the ranks have received their peer info, and query
 * while restarts are pending. The failed group must not serve the query: it is rejected promptly
 * with the restart error, also while a restart attempt is in progress. Once a restart succeeds,
 * queries must work again.
 *
 * The failure comes from the task manager's `GQE_TEST_FAIL_SET_PEER_INFO_FILE` hook, which fails
 * `SetPeerInfo` on the listed ranks after applying the peer info. Listing the last rank means
 * every rank has its peer info when bootstrap fails, because the node manager sends `SetPeerInfo`
 * to the ranks in order. The hook first sleeps for `attempt_delay`, so each failing restart attempt
 * holds the node manager's task-manager mutex for that long, and a rejection that waited for the
 * attempt would exceed `rejection_bound`.
 *
 * The hook is compiled only with the CMake option `GQE_ENABLE_FAULT_INJECTION`, which is off by
 * default, and the test skips without it. To run the test locally, reconfigure the build with
 * `cmake -DGQE_ENABLE_FAULT_INJECTION=ON .` and rebuild.
 */
TEST_P(FlightSqlLifecycleTest, QueryRejectedWhileRestartPending)
{
#ifndef GQE_ENABLE_FAULT_INJECTION
  GTEST_SKIP() << "Needs a build configured with -DGQE_ENABLE_FAULT_INJECTION=ON";
#endif
  auto const trigger_file =
    std::filesystem::temp_directory_path() / std::format("gqe_fail_set_peer_info_{}", getpid());
  std::filesystem::remove(trigger_file);
  scoped_file_removal remove_trigger_file(trigger_file);
  scoped_env fault_injection("GQE_TEST_FAIL_SET_PEER_INFO_FILE", trigger_file.c_str());

  launch_node_manager();

  auto const query = [&] { return run_sql(client_bin_, port_, "SELECT x FROM restart_probe"); };
  {
    auto [exit_code, output] =
      run_sql(client_bin_, port_, "CREATE TABLE restart_probe (x BIGINT);");
    ASSERT_EQ(exit_code, 0) << "CREATE TABLE failed. Output:\n" << output;
  }
  {
    auto [exit_code, output] = query();
    ASSERT_EQ(exit_code, 0) << "Query before the fault failed. Output:\n" << output;
  }

  // From now on, every restart attempt takes `attempt_delay` and then fails.
  constexpr auto attempt_delay   = std::chrono::seconds(15);
  constexpr auto rejection_bound = std::chrono::seconds(5);
  std::ofstream(trigger_file) << num_gpus_ - 1 << ' ' << attempt_delay.count() << '\n';

  auto children = find_child_pids(nm_pid_);
  ASSERT_FALSE(children.empty()) << "No task manager children found";
  kill(children[0], SIGKILL);

  // No query may succeed while every restart fails. Before the monitor notices the crash, a query
  // fails against the killed task manager. Afterwards, it must fail fast with the restart error,
  // including during an attempt. Keep querying until several rejections were seen, so that some
  // of them land during an attempt rather than between two.
  int rejections = 0;
  std::string last_output;
  auto deadline = std::chrono::steady_clock::now() + attempt_delay * 4;
  while (rejections < 10 && std::chrono::steady_clock::now() < deadline) {
    auto const start         = std::chrono::steady_clock::now();
    auto [exit_code, output] = query();
    auto const elapsed       = std::chrono::steady_clock::now() - start;

    ASSERT_NE(exit_code, 0) << "Query succeeded although every restart was failing. Output:\n"
                            << output;
    EXPECT_LT(elapsed, rejection_bound)
      << "Query should fail promptly while a restart is pending, not wait for the attempt";
    if (output.find("Task managers are restarting") != std::string::npos) { ++rejections; }
    last_output = std::move(output);
    std::this_thread::sleep_for(std::chrono::seconds(1));
  }
  EXPECT_GE(rejections, 10) << "Too few restart-pending rejections. Last output:\n" << last_output;

  // Let the next retry succeed.
  std::filesystem::remove(trigger_file);

  // An attempt in progress still fails after its delay, so allow for one more attempt.
  bool is_recovered = false;
  deadline = std::chrono::steady_clock::now() + attempt_delay * 2 + std::chrono::seconds(60);
  while (!is_recovered && std::chrono::steady_clock::now() < deadline) {
    auto [exit_code, output] = query();
    is_recovered             = exit_code == 0;
    last_output              = std::move(output);
    if (!is_recovered) { std::this_thread::sleep_for(std::chrono::milliseconds(500)); }
  }
  EXPECT_TRUE(is_recovered) << "Query should succeed once a restart succeeds. Last output:\n"
                            << last_output;
}

/**
 * A DROP TABLE after the segment allocator lock was poisoned. The node manager's own deallocation
 * observes the unrecoverable lock, and the node tears down. Needs no TPC-H data.
 */
TEST_P(FlightSqlLifecycleTest, DropTearsDownNodeOnPoisonedSharedMemory)
{
  launch_node_manager();
  ASSERT_NO_FATAL_FAILURE(run_sql_or_fail("CREATE TABLE poison_probe (x BIGINT);"));

  expect_teardown_after_poisoning("DROP TABLE poison_probe;");
}

/**
 * A COPY after the segment allocator lock was poisoned. The task managers observe the unrecoverable
 * lock and report `node_fatal`, and the node tears down.
 */
TEST_P(FlightSqlLifecycleTest, CopyTearsDownNodeOnPoisonedSharedMemory)
{
  if (!data_path_) { GTEST_SKIP() << "TPCH_DATA_PATH must be set"; }

  launch_node_manager();
  ASSERT_NO_FATAL_FAILURE(
    run_sql_or_fail("CREATE TABLE region (r_regionkey BIGINT NOT NULL, r_name VARCHAR NOT NULL, "
                    "r_comment VARCHAR NOT NULL);"));

  expect_teardown_after_poisoning(
    std::format("COPY region FROM '{}/region' (FORMAT parquet);", data_path_));
}

}  // namespace gqe_test
