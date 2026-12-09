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

#include <gqe/storage/shared_memory.hpp>

#include <gqe/utility/logger.hpp>

#include <array>
#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstring>
#include <format>
#include <mutex>
#include <stdexcept>

namespace gqe {

namespace {

std::atomic<bool> poisoned{false};

// The flag shared through the attached segment (see `shared_segment_manager::poisoned_flag`).
using segment_flag_type = std::atomic<std::uint32_t>;
std::atomic<segment_flag_type*> segment_flag{nullptr};

// The untrusted flag shared through the attached segment (see `untrusted_flag`), and the number of
// operations that run in this process.
std::atomic<segment_flag_type*> untrusted_segment_flag{nullptr};
std::atomic<int> operations_running{0};

void set_segment_flag() noexcept
{
  if (auto* flag = segment_flag.load(std::memory_order_acquire)) {
    flag->store(1, std::memory_order_release);
  }
}

// Guards `poison_cause`. Only the first poisoning stores a cause, so the lock is taken at most once
// per failure report and never on the fast path of `is_shared_memory_poisoned`.
std::mutex poison_cause_mutex;
std::string poison_cause;

std::string describe_lock_exception(std::string_view operation,
                                    boost::interprocess::lock_exception const& error)
{
  auto const* const reason = error.get_error_code() == boost::interprocess::not_recoverable
                               ? "a process died while holding a lock in the shared-memory segment"
                               : "a lock in the shared-memory segment failed";
  return std::format("{}: {} ({}, error code {})",
                     operation,
                     reason,
                     error.what(),
                     static_cast<int>(error.get_error_code()));
}

}  // namespace

bool is_shared_memory_poisoned() noexcept
{
  if (poisoned.load(std::memory_order_acquire)) { return true; }
  auto const* flag = segment_flag.load(std::memory_order_acquire);
  return flag != nullptr && flag->load(std::memory_order_acquire) != 0;
}

std::string shared_memory_poison_cause()
{
  {
    std::scoped_lock guard(poison_cause_mutex);
    if (!poison_cause.empty()) { return poison_cause; }
  }
  if (is_shared_memory_poisoned()) {
    return "another process recorded an unrecoverable shared-memory error in the segment";
  }
  return {};
}

void attach_shared_memory_poison_flag(shared_segment& segment) noexcept
{
  segment_flag.store(&segment.get_segment_manager()->poisoned_flag(), std::memory_order_release);
  untrusted_segment_flag.store(&segment.get_segment_manager()->untrusted_flag(),
                               std::memory_order_release);
  if (poisoned.load(std::memory_order_acquire)) { set_segment_flag(); }
}

void detach_shared_memory_poison_flag(shared_segment const& segment) noexcept
{
  auto* flag = &segment.get_segment_manager()->poisoned_flag();
  segment_flag.compare_exchange_strong(flag, nullptr, std::memory_order_acq_rel);
  auto* untrusted = &segment.get_segment_manager()->untrusted_flag();
  untrusted_segment_flag.compare_exchange_strong(untrusted, nullptr, std::memory_order_acq_rel);
}

void mark_shared_memory_poisoned(std::string_view cause) noexcept
{
  try {
    {
      std::scoped_lock guard(poison_cause_mutex);
      if (poisoned.load(std::memory_order_relaxed)) {
        GQE_LOG_ERROR("Shared memory is unrecoverable (already reported): {}", cause);
        return;
      }
      poison_cause.assign(cause);
      poisoned.store(true, std::memory_order_release);
      set_segment_flag();
    }
    GQE_LOG_CRITICAL("Shared memory is unrecoverable: {}", cause);
  } catch (...) {
    // Recording the cause or logging failed. The flag is what matters, so set it regardless.
    poisoned.store(true, std::memory_order_release);
    set_segment_flag();
  }
}

bool record_if_shared_memory_unrecoverable(std::exception_ptr error,
                                           std::string_view operation) noexcept
{
  if (error == nullptr) { return false; }
  try {
    std::rethrow_exception(error);
  } catch (boost::interprocess::lock_exception const& lock_error) {
    try {
      mark_shared_memory_poisoned(describe_lock_exception(operation, lock_error));
    } catch (...) {
      mark_shared_memory_poisoned(operation);
    }
    return true;
  } catch (shared_memory_unrecoverable_error const& unrecoverable) {
    // `throw_shared_memory_unrecoverable` has already set the flag. Mark only if the error was
    // raised some other way, so the cause is not logged twice.
    if (!poisoned.load(std::memory_order_acquire)) {
      mark_shared_memory_poisoned(unrecoverable.what());
    }
    return true;
  } catch (...) {
    return false;
  }
}

void throw_shared_memory_unrecoverable(std::string_view operation,
                                       boost::interprocess::lock_exception const& error)
{
  auto message = describe_lock_exception(operation, error);
  mark_shared_memory_poisoned(message);
  throw shared_memory_unrecoverable_error(
    std::format("Shared memory is unrecoverable: {}", message));
}

bool is_shared_memory_untrusted() noexcept
{
  auto const* flag = untrusted_segment_flag.load(std::memory_order_acquire);
  return flag != nullptr && flag->load(std::memory_order_acquire) != 0;
}

shared_memory_operation_guard::shared_memory_operation_guard() noexcept
{
  operations_running.fetch_add(1, std::memory_order_acq_rel);
}

shared_memory_operation_guard::~shared_memory_operation_guard()
{
  operations_running.fetch_sub(1, std::memory_order_acq_rel);
}

namespace {

constexpr std::array<int, 5> crash_signals{SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT};

// The handlers that were installed for the crash signals when ours was. Written by
// `install_crash_handlers`, which holds `install_mutex`, and read by the handler.
std::array<struct sigaction, NSIG> previous_actions{};
std::mutex install_mutex;

// Runs in a crashing process, so it does only what is safe in a signal handler.
void crash_handler(int signal_number, siginfo_t* info, void* context)
{
  if (operations_running.load(std::memory_order_acquire) > 0) {
    if (auto* flag = untrusted_segment_flag.load(std::memory_order_acquire)) {
      flag->store(1, std::memory_order_release);
    }
  }

  // The handler that was installed before ours decides what happens next, if there was one.
  auto const& previous = previous_actions[static_cast<std::size_t>(signal_number)];
  if ((previous.sa_flags & SA_SIGINFO) != 0) {
    if (previous.sa_sigaction != nullptr) {
      previous.sa_sigaction(signal_number, info, context);
      return;
    }
  } else if (previous.sa_handler != SIG_DFL && previous.sa_handler != SIG_IGN) {
    previous.sa_handler(signal_number);
    return;
  }

  // No other handler took the signal. Our own disposition was reset to the default when this
  // handler started (SA_RESETHAND), and the signal is not blocked (SA_NODEFER), so this ends the
  // process from the signal, whether it came from a fault or from `kill`.
  raise(signal_number);
}

}  // namespace

void install_crash_handlers() noexcept
{
  std::scoped_lock guard(install_mutex);
  for (auto const signal_number : crash_signals) {
    struct sigaction current{};
    if (sigaction(signal_number, nullptr, &current) != 0) {
      GQE_LOG_WARN("Cannot read the handler for signal {}, so a crash with it is not recorded: {}",
                   signal_number,
                   std::strerror(errno));
      continue;
    }
    if ((current.sa_flags & SA_SIGINFO) != 0 && current.sa_sigaction == crash_handler) { continue; }

    previous_actions[static_cast<std::size_t>(signal_number)] = current;

    struct sigaction ours{};
    ours.sa_sigaction = crash_handler;
    sigemptyset(&ours.sa_mask);
    ours.sa_flags = SA_SIGINFO | SA_NODEFER | SA_RESETHAND;
    if (sigaction(signal_number, &ours, nullptr) != 0) {
      GQE_LOG_WARN(
        "Cannot install the crash handler for signal {}, so a crash with it is not "
        "recorded: {}",
        signal_number,
        std::strerror(errno));
    }
  }
}

#ifdef GQE_ENABLE_FAULT_INJECTION
namespace detail {

void reset_shared_memory_poisoned_for_testing() noexcept
{
  std::scoped_lock guard(poison_cause_mutex);
  poison_cause.clear();
  poisoned.store(false, std::memory_order_release);
  if (auto* flag = segment_flag.load(std::memory_order_acquire)) {
    flag->store(0, std::memory_order_release);
  }
  if (auto* flag = untrusted_segment_flag.load(std::memory_order_acquire)) {
    flag->store(0, std::memory_order_release);
  }
}

}  // namespace detail
#endif

}  // namespace gqe
