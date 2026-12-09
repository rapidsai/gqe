/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights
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

#include <gqe/types.hpp>

#include <sys/types.h>

#include <chrono>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gqe {

namespace utility {

/**
 * @brief Bind the current thread to the specified CPU affinity.
 *
 * @param affinity The CPU set specifying which CPUs the thread can run on.
 */
void set_thread_affinity(cpu_set const& affinity);

/**
 * @brief Capture the process-wide CPU mask used by `set_thread_affinity_fullmask`.
 *
 * The mask is read from the calling thread via `sched_getaffinity` on the first call to this
 * function or to `set_thread_affinity_fullmask`, and cached for the lifetime of the process.
 * Later calls have no effect.
 *
 * Executables call this at startup, before any thread is pinned. If the first read happens on an
 * already-pinned thread, the cached mask is that thread's narrow mask, and
 * `set_thread_affinity_fullmask` can never widen affinity again.
 *
 * If the read fails, a warning is logged and the cached mask stays empty.
 */
void capture_process_affinity();

/**
 * @brief Set the current thread's affinity to the process-wide CPU mask.
 *
 * The mask is the one cached by `capture_process_affinity`. If it has not been captured yet, it
 * is captured from the calling thread first. If the capture failed, the thread keeps its current
 * affinity.
 */
void set_thread_affinity_fullmask();

/**
 * @brief Get the current thread cpu affinity mask.
 *
 * @param affinity Output parameter set to the current cpu affinity mask.
 */
void get_thread_affinity(cpu_set& affinity);

/**
 * @brief Return CPU-bearing NUMA nodes allowed by the memory cpuset and membind policy.
 *
 * Excludes CPU-less GPU memory nodes. CPU affinity does not narrow the result because
 * memory on nodes outside the execution affinity remains usable.
 *
 * @return The matching nodes, or an empty set if NUMA is unavailable or no permitted nodes have
 * CPUs.
 * @throw std::system_error if an allowed-memory or membind query fails.
 * @throw std::runtime_error if the strict membind policy uses relative node IDs.
 */
[[nodiscard]] cpu_set cpu_bearing_numa_nodes();

/**
 * @brief Return the Linux meminfo map.
 *
 * @throw std::logic_error if the meminfo file cannot be parsed.
 *
 * Linux provides meminfo for the system in `/proc/meminfo` and per NUMA node in
 * `/sys/devices/system/node/NODE_ID/meminfo`. This function parses a meminfo file and returns the
 * contents as a name-to-value map.
 */
std::unordered_map<std::string, std::size_t> get_meminfo(const std::string& meminfo_path);

/**
 * @brief Owner of a file descriptor, which closes it on destruction.
 */
class unique_fd {
 public:
  unique_fd() = default;
  explicit unique_fd(int fd) noexcept : _fd(fd) {}
  ~unique_fd() { reset(); }

  unique_fd(unique_fd&& other) noexcept : _fd(std::exchange(other._fd, -1)) {}
  unique_fd& operator=(unique_fd&& other) noexcept
  {
    if (this != &other) {
      reset();
      _fd = std::exchange(other._fd, -1);
    }
    return *this;
  }
  unique_fd(unique_fd const&)            = delete;
  unique_fd& operator=(unique_fd const&) = delete;

  /** @brief Return the descriptor, or -1 if this owns none. */
  [[nodiscard]] int get() const noexcept { return _fd; }

  /** @brief Return whether this owns a descriptor. */
  [[nodiscard]] bool valid() const noexcept { return _fd >= 0; }

  /** @brief Close the descriptor, if any. */
  void reset() noexcept;

  /**
   * @brief Duplicate the descriptor, so that the copy stays valid when this is closed.
   *
   * @throw std::system_error if `dup` fails.
   */
  [[nodiscard]] unique_fd duplicate() const;

 private:
  int _fd = -1;
};

/**
 * @brief Open a pidfd for a process, a descriptor that becomes readable when the process exits.
 *
 * Unlike a PID, a pidfd cannot refer to another process after the process it was opened for has
 * been reaped. The descriptor is close-on-exec.
 *
 * @param pid The process to watch.
 * @return The pidfd.
 * @throw std::system_error if the call fails. `ENOSYS` means that the kernel does not provide the
 * call, for example because it is too old, or that a seccomp profile blocks it.
 */
[[nodiscard]] unique_fd pidfd_open(pid_t pid);

/**
 * @brief Check that the kernel supports pidfds, by opening one for the calling process.
 *
 * Reports an unsupported kernel, which has no `pidfd_open` before Linux 5.3, in one clear error at
 * startup instead of the failure of a later spawn. The kernel version is not parsed, because
 * distributions backport features.
 *
 * @throw std::runtime_error if pidfds are not available.
 */
void check_pidfd_support();

/**
 * @brief Make this process exit as soon as its parent process exits.
 *
 * Starts a detached thread that waits on a pidfd of the parent, then calls `_exit(exit_status)`, so
 * that no cleanup can block the exit. The process is the parent's child, so the pidfd cannot refer
 * to a recycled PID. `PR_SET_PDEATHSIG` is not used, because it fires when the parent's spawning
 * thread exits, and not when the parent process does.
 *
 * Race-free against a parent that has already died: after the pidfd is open, `getppid()` still
 * returning @p parent_pid proves that the pidfd belongs to the parent. If the parent died before
 * that, this process was re-parented and the call fails.
 *
 * @param parent_pid The expected parent.
 * @param exit_status The status to exit with.
 * @throw std::runtime_error if the parent is not @p parent_pid or has gone, or the pidfd cannot be
 * opened.
 */
void exit_when_parent_exits(pid_t parent_pid, int exit_status);

/**
 * @brief A counter descriptor that a thread can signal to wake another thread out of @ref
 * poll_readable.
 *
 * Signaling is async-signal-safe and may be done from any thread. The descriptor stays readable
 * until @ref clear is called.
 */
class event_fd {
 public:
  /** @throw std::system_error if the descriptor cannot be created. */
  event_fd();

  /** @brief Make the descriptor readable. Failure is ignored, as the counter cannot overflow. */
  void signal() const noexcept;

  /** @brief Make the descriptor not readable again. */
  void clear() const noexcept;

  /** @brief Return the descriptor, for @ref poll_readable. */
  [[nodiscard]] int fd() const noexcept { return _fd.get(); }

 private:
  unique_fd _fd;
};

/**
 * @brief Block until a descriptor is readable, or until a timeout elapses, if there is one.
 *
 * A descriptor with an error or hang-up condition counts as readable, so that the caller finds out
 * when it reads. Interruption by a signal is retried for the time that is left.
 *
 * @param fds The descriptors to watch.
 * @param timeout How long to wait at most. If not set, waits until a descriptor is readable.
 * @return The indices into @p fds of the descriptors that are readable. Empty on timeout.
 * @throw std::system_error if `poll` fails.
 */
[[nodiscard]] std::vector<std::size_t> poll_readable(
  std::span<int const> fds, std::optional<std::chrono::milliseconds> timeout = std::nullopt);

}  // namespace utility

}  // namespace gqe
