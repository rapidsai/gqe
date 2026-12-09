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

/**
 * @file
 * @brief The fault boundary: how operations report and react to failures that outlive them.
 *
 * # Design
 *
 * Some failures leave state that later operations must not use. A rank whose CUDA context has a
 * sticky error cannot serve further queries (*rank-fatal*). A shared-memory segment with an
 * unrecoverable lock cannot be trusted by any process on the node (*node-fatal*, see
 * @ref gqe::shared_memory_unrecoverable_error). Every operation that crosses a process boundary
 * must detect these failures, report them to the other side, and stop new operations once the node
 * is being torn down.
 *
 * This module is the only place that does so, so that a new operation gets the behavior by using
 * the module rather than by repeating checks. It has one component per boundary.
 *
 * - @ref respond_to_operation runs a task-manager operation and builds its response. It reports
 *   node-fatal and rank-fatal errors in the response's `node_fatal` and `rank_fatal` fields.
 * - @ref task_manager_client sends operations from the node manager to a task manager. It is the
 *   only code that reads those fields, and classifies each response as a @ref rank_outcome.
 * - @ref rank_fan_in sends one operation to every rank and collects the answers in the order the
 *   ranks finish. It acts on a fatal answer at once, by cancelling the other ranks, instead of
 *   waiting for them first.
 * - @ref teardown_state holds whether node teardown has begun. Its @ref teardown_state::guard runs
 *   the node manager's Flight SQL operations, and @ref teardown_gate rejects every Flight SQL call
 *   once teardown has begun.
 *
 * Code outside this module never reads the poisoned flag, the untrusted flag (which a task manager
 * sets when it crashes during an operation) or the response fields directly. A pre-commit hook
 * enforces this for the node manager and the task manager.
 *
 * Poisoning can also happen outside any operation, for example in a destructor that frees shared
 * memory. The node manager's monitor thread therefore polls both flags through
 * @ref teardown_state::begin_if_poisoned. The components above detect poisoning promptly, and the
 * monitor is the backstop. A crash sets the untrusted flag only while an operation runs.
 *
 * # Node teardown
 *
 * Once the shared memory is unrecoverable, the node does not try to keep serving the surviving
 * tables. The node also tears down when its task managers cannot be brought back, because a node
 * manager without task managers serves nothing, and staying up would hide the failure from a
 * harness that restarts a dead server. Both causes follow the same steps, and differ in the exit
 * status and in the exception that handlers get (see @ref teardown_reason). Teardown proceeds as
 * follows.
 *
 * 1. @ref teardown_state::begin records the first cause and wakes the monitor thread. From then on,
 *    @ref teardown_gate rejects every new Flight SQL call with the cause.
 * 2. The monitor thread stops the Flight SQL server, so the node manager's `serve()` returns. If
 *    teardown begins before the server is initialized, `serve()` finds it after initializing and
 *    does not serve. If stopping fails, the monitor thread terminates the task managers, removes
 *    the segment, and exits itself.
 * 3. The node manager terminates the task managers. The segment is unlinked when the context is
 *    destroyed, without traversing any storage that a poisoned lock protects.
 * 4. The process exits with the status of the first cause, see @ref teardown_state::exit_status.
 *
 * Recreating the segment in-process instead would reach the same state with more code to get
 * right, and the data must be reloaded either way.
 */

#pragma once

#include <gqe/node_manager/exit_code.hpp>
#include <gqe/storage/shared_memory_poison.hpp>
#include <gqe/utility/linux.hpp>

#include <grpcpp/grpcpp.h>
#include <proto/node_task_manager.grpc.pb.h>

#include <arrow/flight/server_middleware.h>
#include <arrow/status.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace gqe::node_manager {

// ============================================================================
// Task manager side
// ============================================================================

namespace detail {

/**
 * @brief Return the node-fatal error message if the shared memory is poisoned, and log it.
 *
 * @param operation_error The operation's own error, kept in the message, or empty if it succeeded.
 * @param rank The task manager's rank, used in the log message.
 */
[[nodiscard]] std::optional<std::string> node_fatal_message(std::string_view operation_error,
                                                            int rank);

/**
 * @brief Record a failed operation's exception, and return the rank-fatal error message if the
 * CUDA context has a sticky error.
 *
 * Records the current exception as shared-memory poisoning if it is an unrecoverable lock error
 * (see @ref gqe::record_if_shared_memory_unrecoverable).
 *
 * @pre Called from a `catch` block.
 * @param operation_name Name of the operation, used in the log messages.
 * @param error The exception's message.
 * @param rank The task manager's rank, used in the log messages.
 */
[[nodiscard]] std::optional<std::string> record_operation_error(std::string_view operation_name,
                                                                std::string_view error,
                                                                int rank);

/**
 * @brief Turn @p response into a node-fatal error if the shared memory is poisoned.
 *
 * A node-fatal error takes precedence over a rank-fatal error and over the operation's own error,
 * which is kept in the message. A result computed from the segment is not trusted, so it is
 * cleared.
 *
 * @return Whether the response was turned into a node-fatal error.
 */
template <typename Response>
bool report_if_node_fatal(Response& response, int rank)
{
  auto message =
    node_fatal_message(response.success() ? std::string_view{} : response.error_message(), rank);
  if (!message) { return false; }
  response.set_success(false);
  response.set_node_fatal(true);
  response.set_error_message(std::move(*message));
  response.set_rank_fatal(false);
  if constexpr (requires { response.clear_arrow_ipc_result(); }) {
    response.clear_arrow_ipc_result();
  }
  if constexpr (requires { response.clear_write_statistics(); }) {
    response.clear_write_statistics();
  }
  return true;
}

}  // namespace detail

/**
 * @brief Run a task-manager operation and build its response.
 *
 * Every task-manager RPC that reads or writes the shared memory builds its response through this
 * function, which handles the response's `success`, `error_message`, `rank`, `rank_fatal`, and
 * `node_fatal` fields.
 *
 * - If the shared memory is already poisoned, the operation does not run, and the response is
 *   node-fatal.
 * - Otherwise @p operation runs, including deserializing its request, and fills the response's
 *   result fields. If it throws, the response carries the error, and is rank-fatal if the CUDA
 *   context has a sticky error. An unrecoverable lock error poisons the shared memory.
 * - Afterwards the shared memory is checked again, whether the operation succeeded or failed.
 *   Cleanup can poison it without throwing, so a success is not evidence that it is still usable.
 *
 * The task manager's gRPC handler returns OK after this, so the response always reaches the node
 * manager. A request rejected with a gRPC error status, for example because the task manager is
 * busy, carries no response, so the node manager checks the poisoned flag itself after such a call.
 *
 * @tparam Response `proto::ExecutePlanResponse` or `proto::RefreshStatsResponse`.
 * @tparam Operation Callable with signature `void()`.
 * @param response The response to build.
 * @param rank This task manager's rank.
 * @param operation_name Name of the operation, used in log messages.
 * @param operation The operation to run.
 */
template <typename Response, typename Operation>
void respond_to_operation(Response& response,
                          int rank,
                          std::string_view operation_name,
                          Operation&& operation)
{
  response.set_rank(rank);
  // Do not run an operation on a segment already known to be unrecoverable.
  if (detail::report_if_node_fatal(response, rank)) { return; }
  try {
    std::forward<Operation>(operation)();
    response.set_success(true);
  } catch (std::exception const& error) {
    auto rank_fatal_message = detail::record_operation_error(operation_name, error.what(), rank);
    response.set_success(false);
    response.set_error_message(error.what());
    if (rank_fatal_message) {
      response.set_error_message(std::move(*rank_fatal_message));
      response.set_rank_fatal(true);
    }
  }
  detail::report_if_node_fatal(response, rank);
}

// ============================================================================
// Node manager side: calls to task managers
// ============================================================================

/** @brief Classification of one task manager's answer to an operation. */
enum class rank_outcome {
  /// The operation succeeded.
  success,
  /// The operation failed, and the rank can serve further operations.
  error,
  /// The call failed in transport, for example because its deadline expired or it was cancelled.
  /// The rank did not confirm that it finished, so it may still be running the operation.
  transport_failure,
  /// The rank cannot serve further operations, so every task manager must be restarted.
  rank_fatal,
  /// The shared memory is unrecoverable, so the node must be torn down.
  node_fatal,
};

/** @brief One task manager's answer to an operation. */
template <typename Response>
struct rank_result {
  rank_outcome outcome;

  /// Description of the failure, naming the rank, or empty on success.
  std::string message;

  /// The response. Its result fields are meaningful only on success.
  Response response;

  /// Whether the rank confirmed that it finished, by returning a response.
  [[nodiscard]] bool is_confirmed() const noexcept
  {
    return outcome != rank_outcome::transport_failure;
  }
};

/**
 * @brief Sends operations to one task manager and classifies its answers.
 *
 * The only node-manager code that reads the `rank_fatal` and `node_fatal` fields of a response.
 * Callers act on the @ref rank_outcome, for example by restarting the task managers or by
 * beginning node teardown.
 *
 * ## Thread Safety
 * One instance serves one call at a time.
 */
class task_manager_client {
 public:
  /**
   * @param channel Channel to the task manager.
   * @param rank The task manager's rank, used in messages.
   */
  task_manager_client(std::shared_ptr<grpc::Channel> channel, int rank);

  /** @brief Execute a plan. */
  [[nodiscard]] rank_result<proto::ExecutePlanResponse> execute_plan(
    grpc::ClientContext& context, proto::ExecutePlanRequest const& request);

  /** @brief Refresh the statistics tables. */
  [[nodiscard]] rank_result<proto::RefreshStatsResponse> refresh_stats(
    grpc::ClientContext& context, proto::RefreshStatsRequest const& request);

 private:
  std::unique_ptr<proto::TaskManagerService::Stub> _stub;
  int _rank;
};

/**
 * @brief Sends one operation to every rank and collects the answers in the order the ranks finish.
 *
 * # Design
 *
 * The ranks of a node share one collective, so one rank's failure can leave the others unable to
 * finish. A rank that cannot serve any more reports a rank-fatal error at once, but a rank that
 * waits for it in a collective does not return until the node manager gives up on it, which is the
 * RPC deadline. If the answers were read in rank order, a fatal error on a high rank would sit
 * unread behind a lower rank that waits for it, and the failure would surface only at the
 * deadline, which for a benchmark run can be hours.
 *
 * This class reads each answer as soon as its rank finishes. When a rank reports a rank-fatal or
 * node-fatal error, it calls the cancel callback once for that kind of error, so that the node
 * manager can cancel the other ranks' RPCs, and goes on collecting the answers, which then return
 * promptly. The ranks that were cancelled did not confirm that they finished, see
 * @ref rank_result::is_confirmed, and the caller decides what that means.
 *
 * An ordinary error from one rank does not cancel the others. The other ranks usually fail the same
 * way within moments, and cancelling them would turn every query error into a group restart.
 *
 * The collected results are indexed by rank, so the caller can use them in rank order whatever the
 * order of completion.
 *
 * ## Thread Safety
 * @ref dispatch and @ref collect are called from one thread. The cancel callback runs on that
 * thread, inside @ref collect, and the dispatched tasks run on their own threads.
 *
 */
class rank_fan_in {
 public:
  /// The answers of every dispatched rank.
  struct collected {
    /// The response of each rank that succeeded, indexed by rank.
    std::vector<std::optional<proto::ExecutePlanResponse>> successes;

    /// The first ordinary error or transport failure, in completion order. Empty if none.
    std::string first_error;

    /// The first rank-fatal error, in completion order. Empty if none.
    std::string rank_fatal_error;

    /// The first node-fatal error, in completion order. Empty if none.
    std::string node_fatal_error;

    /// The number of ranks that were sent the operation.
    std::size_t num_dispatched = 0;

    /// The number of ranks that confirmed that they finished.
    std::size_t num_confirmed = 0;
  };

  /// Called with the rank that reported the fatal error, to cancel the other ranks.
  using cancel_callback = std::function<void(std::size_t kept_rank)>;

  /**
   * @param num_ranks The number of ranks, which bounds the ranks that @ref dispatch accepts.
   * @param cancel Called when a rank reports a rank-fatal or node-fatal error, once per kind.
   */
  rank_fan_in(std::size_t num_ranks, cancel_callback cancel);

  /** @brief Wait for every dispatched task, because the tasks use this object. */
  ~rank_fan_in() = default;

  rank_fan_in(rank_fan_in const&)            = delete;
  rank_fan_in& operator=(rank_fan_in const&) = delete;

  /**
   * @brief Run @p task on its own thread, as the operation of @p rank.
   *
   * @param rank The rank, smaller than the number of ranks. Each rank is dispatched at most once.
   * @param task Sends the operation and returns the rank's answer.
   */
  void dispatch(std::size_t rank, std::function<rank_result<proto::ExecutePlanResponse>()> task);

  /**
   * @brief Wait for every dispatched rank, and classify the answers.
   *
   * @return The answers. Cancelled ranks answer with a transport failure, so this returns
   * promptly after a fatal error.
   * @throw Whatever a dispatched task threw, after which the remaining ranks are still running.
   */
  [[nodiscard]] collected collect();

 private:
  void announce_finished(std::size_t rank);
  [[nodiscard]] std::size_t wait_for_next_finished();

  cancel_callback _cancel;
  std::size_t _num_dispatched = 0;

  // The mutex, the condition variable and the queue of finished ranks, which the tasks signal
  // through, are declared before the futures, so that they outlive the tasks that the futures'
  // destructors wait for.
  std::mutex _mutex;
  std::condition_variable _finished_cv;
  std::deque<std::size_t> _finished;  ///< Guarded by @c _mutex.

  std::vector<std::future<rank_result<proto::ExecutePlanResponse>>> _futures;
};

// ============================================================================
// Node manager side: node teardown
// ============================================================================

/**
 * @brief Why the node is tearing down.
 *
 * The reason decides the exit status (see @ref teardown_state::exit_status) and the type of the
 * exception that handlers inside the node manager get (see @ref teardown_state::throw_error). The
 * type does not cross the Flight SQL boundary: a client gets the error as `UnknownError` for every
 * reason, and tells the reasons apart only by the message.
 */
enum class teardown_reason {
  /// The shared memory can no longer be trusted. Reported as
  /// @ref gqe::shared_memory_unrecoverable_error.
  shared_memory_unrecoverable,
  /// The task managers failed and could not be restarted. Reported as
  /// @ref task_managers_unavailable_error.
  task_managers_unavailable,
  /// A task manager crashed during an operation, which may have corrupted the shared memory, see
  /// @ref gqe::install_crash_handlers. The memory is not known to be damaged, but
  /// nothing can rule it out, so the node tears down as it does for unrecoverable memory. The exit
  /// status and the error type are their own, so that a client or a supervisor can tell the two
  /// apart. Reported as @ref shared_memory_untrusted_error.
  shared_memory_untrusted,
};

/**
 * @brief Describe why the node is tearing down, as a clause that follows "because".
 *
 * For example "the shared memory is unrecoverable". Used in the node manager's log. The function
 * switches over every enumerator without a default, so that the compiler reports a reason that is
 * added without a description.
 *
 * @param reason The reason.
 * @return A static string.
 */
[[nodiscard]] std::string_view teardown_reason_description(teardown_reason reason) noexcept;

/**
 * @brief The error that clients get when the node is shutting down because its task managers could
 * not be brought back.
 */
class task_managers_unavailable_error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/**
 * @brief The error that clients get when the node is shutting down because a task manager died
 * during an operation in a way that may have corrupted the shared memory.
 *
 * Not a @ref gqe::shared_memory_unrecoverable_error: nothing is known to be damaged, and a handler
 * of that type reacts to a poisoned segment.
 */
class shared_memory_untrusted_error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/**
 * @brief Whether node teardown has begun, and why.
 *
 * Teardown begins at most once, and never ends. The first reason and cause win. See the file's
 * "Node teardown" section.
 *
 * ## Thread Safety
 * All member functions may be called concurrently.
 */
class teardown_state {
 public:
  /**
   * @brief Begin node teardown, unless it has begun already, and wake @ref wait.
   *
   * @param reason Why the node is tearing down. Ignored if teardown has begun already.
   * @param cause Description of the error, naming the process and operation that observed it.
   * Ignored if teardown has begun already.
   */
  void begin(teardown_reason reason, std::string cause);

  /**
   * @brief Begin node teardown as @ref begin does, then throw the error for the first cause.
   *
   * @throw gqe::shared_memory_unrecoverable_error, @ref shared_memory_untrusted_error or
   * @ref task_managers_unavailable_error, according to the first reason.
   */
  [[noreturn]] void begin_and_throw(teardown_reason reason, std::string cause);

  /**
   * @brief Begin node teardown if the shared memory is poisoned, or a task manager marked it
   * untrusted.
   *
   * Poisoning is checked first, so a task manager that poisons the segment and then crashes is
   * reported as unrecoverable, see @ref gqe::is_shared_memory_untrusted.
   *
   * @param observer Who found the flag set, prefixed to the cause.
   * @return Whether teardown has begun, for this or an earlier reason.
   */
  bool begin_if_poisoned(std::string_view observer);

  /** @brief Return whether node teardown has begun. */
  [[nodiscard]] bool has_begun() const noexcept;

  /** @brief Return the first cause of node teardown, or nullopt if it has not begun. */
  [[nodiscard]] std::optional<std::string> cause() const;

  /** @brief Return the first reason for node teardown, or nullopt if it has not begun. */
  [[nodiscard]] std::optional<teardown_reason> reason() const;

  /**
   * @brief Return the exit status of the node manager for the first reason.
   *
   * @pre Teardown has begun. Not checked: the result is then @ref exit_code::failure.
   */
  [[nodiscard]] exit_code::value exit_status() const;

  /**
   * @brief Return the message of the error to report to clients, or nullopt if teardown has not
   * begun.
   */
  [[nodiscard]] std::optional<std::runtime_error> error() const;

  /**
   * @brief Throw the error to report to clients for the first reason.
   *
   * @pre Teardown has begun. Not checked: otherwise this throws a `std::logic_error`.
   * @throw gqe::shared_memory_unrecoverable_error, @ref shared_memory_untrusted_error or
   * @ref task_managers_unavailable_error, according to the first reason.
   */
  [[noreturn]] void throw_error() const;

  /**
   * @brief Throw the teardown error if teardown has begun or the shared memory is poisoned or
   * untrusted.
   *
   * Begins teardown first if a flag is set but teardown has not begun.
   *
   * @throw gqe::shared_memory_unrecoverable_error If the node can no longer serve operations
   * because of the shared memory, @ref shared_memory_untrusted_error if a task manager died in a
   * way that makes the memory untrusted, or @ref task_managers_unavailable_error if it can no
   * longer serve because of its task managers.
   */
  void throw_if_begun();

  /**
   * @brief Begin teardown and throw its error if the shared memory is poisoned or untrusted.
   *
   * For a point where poisoning must take precedence over an otherwise successful result.
   *
   * @param observer Who found the flag set, prefixed to the cause.
   * @throw gqe::shared_memory_unrecoverable_error If the poisoned flag is set, and
   * @ref shared_memory_untrusted_error if only the untrusted flag is set, unless teardown began
   * earlier for another reason, in which case that reason's error.
   */
  void throw_if_poisoned(std::string_view observer);

  /**
   * @brief Run one node-manager operation and check the shared memory afterwards.
   *
   * Fails immediately if teardown has begun. Otherwise runs @p operation. If the shared memory is
   * poisoned afterwards, or a task manager marked it untrusted, whether the operation succeeded or
   * failed, teardown begins and the operation fails with the teardown error, see
   * @ref throw_if_poisoned. This covers poisoning in the node manager's own process, such as during
   * CREATE or DROP TABLE, and a task manager's crash.
   *
   * @tparam Operation Callable with signature `R()`, where `R` is neither `void` nor a reference.
   * @param operation The operation to run.
   * @return The result of @p operation.
   */
  template <typename Operation>
  auto guard(Operation&& operation) -> decltype(operation());

  /**
   * @brief Enable signaling: from now on, @p event is signaled whenever teardown begins, so that
   * a thread blocked on it wakes up.
   *
   * The call itself signals nothing. Until it is made, teardown begins without signaling any
   * event. Call it before any other thread uses this object.
   */
  void enable_signal_on_begin(std::shared_ptr<utility::event_fd const> event);

  /**
   * @brief Sleep until teardown begins, @p token is stopped, or @p timeout elapses.
   */
  void wait(std::stop_token const& token, std::chrono::milliseconds timeout);

 private:
  [[nodiscard]] static std::string make_message(teardown_reason reason, std::string const& cause);

  mutable std::mutex _mutex;
  std::condition_variable_any _cv;
  std::shared_ptr<utility::event_fd const> _begin_event;

  /// Set once under @c _mutex together with @c _cause, and never cleared. Read without the mutex
  /// to fail new operations quickly.
  std::atomic<bool> _has_begun{false};
  teardown_reason _reason =
    teardown_reason::shared_memory_unrecoverable;  ///< Guarded by @c _mutex.
  std::string _cause;                              ///< Guarded by @c _mutex.
};

template <typename Operation>
auto teardown_state::guard(Operation&& operation) -> decltype(operation())
{
  static_assert(!std::is_void_v<decltype(operation())>, "The operation must return a value");
  // The result is held in a local variable, so a returned reference would dangle.
  static_assert(!std::is_reference_v<decltype(operation())>,
                "The operation must return a value, not a reference");
  constexpr std::string_view observer = "node manager";
  throw_if_begun();
  try {
    auto result = std::forward<Operation>(operation)();
    throw_if_poisoned(observer);
    return result;
  } catch (shared_memory_unrecoverable_error const&) {
    // Thrown just above, by begin() in a callee, or raised in this process by a shared-memory lock.
    // In the last case the poisoned flag is already set.
    if (!has_begun()) { throw_if_poisoned(observer); }
    throw;
  } catch (...) {
    record_if_shared_memory_unrecoverable(std::current_exception(), "node manager operation");
    throw_if_poisoned(observer);
    throw;
  }
}

/**
 * @brief Flight SQL middleware that rejects every call once node teardown has begun.
 *
 * Covers every Flight SQL endpoint, including ones that do not touch the shared memory, such as
 * getting and setting session options. Also begins teardown if the shared memory is poisoned or
 * marked untrusted, see @ref teardown_state::begin_if_poisoned. A call already running when
 * teardown begins is not affected, and
 * @ref teardown_state::guard fails it if it touches the shared memory.
 */
class teardown_gate : public arrow::flight::ServerMiddlewareFactory {
 public:
  /** @param teardown The node's teardown state, which must outlive the server. */
  explicit teardown_gate(teardown_state& teardown);

  arrow::Status StartCall(arrow::flight::CallInfo const& info,
                          arrow::flight::ServerCallContext const& context,
                          std::shared_ptr<arrow::flight::ServerMiddleware>* middleware) override;

 private:
  teardown_state& _teardown;
};

}  // namespace gqe::node_manager
