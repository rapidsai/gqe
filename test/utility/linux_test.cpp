/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights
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

#include <gqe/utility/linux.hpp>

#include <gqe/types.hpp>

#include <gtest/gtest.h>

#include <fcntl.h>
#include <numa.h>
#include <numaif.h>
#include <sched.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <tuple>
#include <vector>

namespace gqe {
namespace {

/**
 * @brief Returns the first CPU available to the current process affinity mask.
 */
int first_allowed_cpu()
{
  cpu_set_t allowed;
  CPU_ZERO(&allowed);

  EXPECT_EQ(sched_getaffinity(0, sizeof(allowed), &allowed), 0);

  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (CPU_ISSET(cpu, &allowed)) { return cpu; }
  }

  return -1;
}

/**
 * @brief Test that set_thread_affinity works.
 */
TEST(LinuxUtilityTest, SetThreadAffinity)
{
  // Choose one CPU from the allowed cpuset
  auto const cpu = first_allowed_cpu();
  ASSERT_GE(cpu, 0);
  cpu_set affinity(cpu);

  std::atomic<bool> success{false};
  std::thread worker([&]() {
    try {
      utility::set_thread_affinity(affinity);
      success = true;
    } catch (...) {
      success = false;
    }
  });
  worker.join();

  EXPECT_TRUE(success.load());
}

/**
 * @brief Test that get_thread_affinity works.
 */
TEST(LinuxUtilityTest, GetThreadAffinity)
{
  // Choose one CPU from the allowed cpuset
  auto const cpu = first_allowed_cpu();
  ASSERT_GE(cpu, 0);
  cpu_set affinity(cpu);

  std::atomic<bool> success{false};
  std::thread worker([&]() {
    try {
      cpu_set new_affinity;
      utility::set_thread_affinity(affinity);
      utility::get_thread_affinity(new_affinity);
      success = (affinity == new_affinity);
    } catch (...) {
      success = false;
    }
  });
  worker.join();

  EXPECT_TRUE(success.load());
}

/**
 * @brief Test that set_thread_affinity_fullmask works.
 */
TEST(LinuxUtilityTest, SetThreadAffinityFullmask)
{
  cpu_set fullmask;
  sched_getaffinity(0, cpu_set::byte_count, reinterpret_cast<cpu_set_t*>(fullmask.bits()));

  std::atomic<bool> success{false};
  std::thread worker([&]() {
    try {
      cpu_set new_affinity;
      utility::set_thread_affinity_fullmask();
      utility::get_thread_affinity(new_affinity);
      success = (new_affinity == fullmask);
    } catch (...) {
      success = false;
    }
  });
  worker.join();

  EXPECT_TRUE(success.load());
}

/**
 * @brief Test that a thread pinned after the startup capture can widen to the captured mask.
 *
 * The captured mask is cached once per process, and earlier tests in this binary already fill the
 * cache. The scenario therefore runs in a fresh process: the "threadsafe" death-test style
 * re-executes this test binary for the statement, so the child starts with an empty cache. Nothing
 * before `EXPECT_EXIT` may touch the cache, because the child re-runs the test body up to there.
 *
 * Without the capture, the first read would happen after pinning and cache the one-CPU mask, so
 * the child would exit with code 1.
 */
TEST(LinuxUtilityTest, CaptureProcessAffinityBeforePinning)
{
  auto const cpu = first_allowed_cpu();
  ASSERT_GE(cpu, 0);

  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
    {
      cpu_set fullmask;
      utility::get_thread_affinity(fullmask);
      utility::capture_process_affinity();

      utility::set_thread_affinity(cpu_set(cpu));
      utility::set_thread_affinity_fullmask();

      cpu_set new_affinity;
      utility::get_thread_affinity(new_affinity);
      std::_Exit(new_affinity == fullmask ? 0 : 1);
    },
    ::testing::ExitedWithCode(0),
    "");
}

/**
 * @brief Test that cpu_set.zero() works.
 */
TEST(LinuxUtilityTest, CpuSetZero)
{
  cpu_set_t zero;
  CPU_ZERO(&zero);

  cpu_set mask;
  mask.zero();

  EXPECT_TRUE(CPU_EQUAL(&zero, reinterpret_cast<cpu_set_t*>(mask.bits())));
}

/**
 * @brief Test that scoped_cpu_affinity works as intended.
 */
TEST(LinuxUtilityTest, ScopedCpuAffinity)
{
  auto const cpu = first_allowed_cpu();
  ASSERT_GE(cpu, 0);
  cpu_set one_core(cpu);
  cpu_set fullmask;
  sched_getaffinity(0, cpu_set::byte_count, reinterpret_cast<cpu_set_t*>(fullmask.bits()));

  std::atomic<bool> success{false};
  std::thread worker([&]() {
    try {
      utility::set_thread_affinity(one_core);

      // see if mask matches what we set
      cpu_set local_affinity;
      utility::get_thread_affinity(local_affinity);
      success = (local_affinity == one_core);
      {
        scoped_cpu_affinity sca;
        // see if mask is the full mask
        utility::get_thread_affinity(local_affinity);
        success = success && (local_affinity == fullmask);
      }
      // see if mask is successfully restored when we exit scope
      utility::get_thread_affinity(local_affinity);
      success = success && (local_affinity == one_core);
    } catch (...) {
      success = false;
    }
  });
  worker.join();

  EXPECT_TRUE(success.load());
}

TEST(PidfdTest, SupportIsAvailable) { EXPECT_NO_THROW(utility::check_pidfd_support()); }

TEST(PidfdTest, OpenFailsForAProcessThatDoesNotExist)
{
  // PIDs are limited to 2^22, so this one is never in use.
  try {
    std::ignore = utility::pidfd_open(0x7fffffff);
    FAIL() << "pidfd_open should have failed";
  } catch (std::system_error const& e) {
    EXPECT_EQ(e.code().value(), ESRCH);
  }
}

TEST(PidfdTest, BecomesReadableWhenTheProcessExits)
{
  pid_t const child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    pause();
    _exit(0);
  }
  auto const pidfd = utility::pidfd_open(child);
  std::array const fds{pidfd.get()};
  EXPECT_TRUE(utility::poll_readable(fds, std::chrono::milliseconds(0)).empty());

  kill(child, SIGKILL);

  EXPECT_EQ(utility::poll_readable(fds, std::chrono::seconds(10)).size(), 1);
  int status = 0;
  EXPECT_EQ(waitpid(child, &status, 0), child);
}

TEST(UniqueFdTest, ClosesOnDestructionAndDuplicatesSurvive)
{
  int raw[2];
  ASSERT_EQ(pipe(raw), 0);
  utility::unique_fd read_end(raw[0]);
  utility::unique_fd write_end(raw[1]);
  auto copy = read_end.duplicate();
  EXPECT_NE(copy.get(), read_end.get());

  read_end.reset();

  EXPECT_FALSE(read_end.valid());
  EXPECT_EQ(fcntl(raw[0], F_GETFD), -1);      // The original is closed ...
  EXPECT_NE(fcntl(copy.get(), F_GETFD), -1);  // ... and the duplicate is not.
  auto moved = std::move(copy);
  EXPECT_FALSE(copy.valid());  // NOLINT(bugprone-use-after-move)
  EXPECT_TRUE(moved.valid());
}

TEST(EventFdTest, IsReadableFromSignalUntilCleared)
{
  utility::event_fd const event;
  std::array const fds{event.fd()};
  EXPECT_TRUE(utility::poll_readable(fds, std::chrono::milliseconds(0)).empty());

  event.signal();
  event.signal();
  EXPECT_EQ(utility::poll_readable(fds, std::chrono::milliseconds(0)).size(), 1);

  event.clear();  // One clear resets the counter, however many signals came before.
  EXPECT_TRUE(utility::poll_readable(fds, std::chrono::milliseconds(0)).empty());
}

TEST(PollReadableTest, ReportsEveryReadableDescriptorAndTimesOut)
{
  utility::event_fd const first;
  utility::event_fd const second;
  utility::event_fd const third;
  std::array const fds{first.fd(), second.fd(), third.fd()};

  auto const start = std::chrono::steady_clock::now();
  EXPECT_TRUE(utility::poll_readable(fds, std::chrono::milliseconds(100)).empty());
  EXPECT_GE(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(90));

  first.signal();
  third.signal();
  EXPECT_EQ(utility::poll_readable(fds, std::chrono::seconds(1)), (std::vector<std::size_t>{0, 2}));
}

TEST(PollReadableTest, WithoutATimeoutWaitsUntilADescriptorIsReadable)
{
  utility::event_fd const event;
  std::array const fds{event.fd()};

  auto const start = std::chrono::steady_clock::now();
  std::jthread signaller([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    event.signal();
  });
  EXPECT_EQ(utility::poll_readable(fds), std::vector<std::size_t>{0});
  EXPECT_GE(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(90));
}

TEST(ExitWhenParentExitsTest, RejectsAProcessThatIsNotTheParent)
{
  // This process is not its own parent.
  EXPECT_THROW(utility::exit_when_parent_exits(getpid(), 1), std::runtime_error);
  EXPECT_THROW(utility::exit_when_parent_exits(0x7fffffff, 1), std::runtime_error);
}

TEST(ExitWhenParentExitsTest, ChildExitsWhenItsParentDiesWhileItsMainThreadIsBlocked)
{
  // test process -> parent -> worker. The worker blocks its main thread, so only the watcher
  // thread can end it. This process becomes a subreaper to adopt the worker and see how it ended.
  ASSERT_EQ(prctl(PR_SET_CHILD_SUBREAPER, 1), 0);
  int report[2];
  ASSERT_EQ(pipe(report), 0);
  pid_t const parent = fork();
  ASSERT_GE(parent, 0);
  if (parent == 0) {
    // The worker gets the parent's PID as an argument, as a task manager gets `--parent-pid`.
    // Asking `getppid()` in the worker would race with the parent's exit.
    pid_t const parent_pid = getpid();
    int armed[2];
    if (pipe(armed) != 0) { _exit(4); }
    pid_t const worker = fork();
    if (worker == 0) {
      try {
        utility::exit_when_parent_exits(parent_pid, 77);
      } catch (...) {
        _exit(2);
      }
      char const ready = 1;
      (void)!write(armed[1], &ready, 1);
      pause();  // Nothing but the watcher can end this process, apart from a signal.
      _exit(3);
    }
    // Die only once the worker watches this process, then tell the test which process to check.
    // The write end is closed here, so that a worker that exits without arming ends the read with
    // end of file. Otherwise this process would stay blocked, and the test process behind it.
    close(armed[1]);
    char ready = 0;
    if (read(armed[0], &ready, 1) != 1) { _exit(5); }
    (void)!write(report[1], &worker, sizeof(worker));
    _exit(0);
  }
  close(report[1]);
  pid_t worker = 0;
  ASSERT_EQ(read(report[0], &worker, sizeof(worker)), static_cast<ssize_t>(sizeof(worker)))
    << "The worker did not start watching its parent";
  close(report[0]);
  int status = 0;
  ASSERT_EQ(waitpid(parent, &status, 0), parent);

  // The worker was re-parented to this process, its subreaper, so the status is available. 77 is
  // the watcher's exit; 2 and 3 are the failure paths of the child.
  // Bounded, so that a watcher that never fires fails the test instead of hanging it.
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  pid_t reaped        = 0;
  while ((reaped = waitpid(worker, &status, WNOHANG)) == 0 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  if (reaped == 0) {
    kill(worker, SIGKILL);
    waitpid(worker, &status, 0);
    FAIL() << "The child outlived its parent";
  }
  ASSERT_EQ(reaped, worker);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 77);
}

}  // namespace
}  // namespace gqe

TEST(LinuxUtilityTest, RelativeMembindIsUnsupported)
{
  if (numa_available() < 0) { GTEST_SKIP() << "NUMA policy is unavailable"; }
  // The worker's memory policy is discarded when the thread exits.
  std::jthread worker([] {
    int mode                = MPOL_DEFAULT;
    auto const query_result = ::get_mempolicy(&mode, nullptr, 0, nullptr, 0);
    if (query_result != 0 && (errno == EPERM || errno == ENOSYS)) {
      GTEST_SKIP() << "Reading NUMA memory policy is denied or unavailable";
    }
    ASSERT_EQ(query_result, 0) << std::strerror(errno);

    std::unique_ptr<bitmask, decltype(&numa_bitmask_free)> binding{numa_allocate_nodemask(),
                                                                   numa_bitmask_free};
    ASSERT_NE(binding, nullptr);
    numa_bitmask_setbit(binding.get(), 0);
    auto const result =
      ::set_mempolicy(MPOL_BIND | MPOL_F_RELATIVE_NODES, binding->maskp, binding->size);
    if (result != 0 && (errno == EPERM || errno == ENOSYS)) {
      GTEST_SKIP() << "Setting NUMA memory policy is denied or unavailable";
    }
    ASSERT_EQ(result, 0) << std::strerror(errno);

    try {
      static_cast<void>(gqe::utility::cpu_bearing_numa_nodes());
      FAIL() << "Relative membind must be rejected";
    } catch (std::system_error const& error) {
      FAIL() << "NUMA policy discovery failed: " << error.what();
    } catch (std::runtime_error const& error) {
      EXPECT_STREQ(error.what(),
                   "Cannot discover usable NUMA nodes under a relative membind policy");
    } catch (...) {
      FAIL() << "Unexpected exception from NUMA policy discovery";
    }
  });
}
