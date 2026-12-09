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

// Tests for the fault boundary between the node manager and the task managers. The task-manager
// service's own poisoning tests cover respond_to_operation through real RPCs.

#include <gqe/node_manager/fault_boundary.hpp>

#include <gqe/storage/shared_memory.hpp>
#include <gqe/storage/shared_memory_poison.hpp>

#include <gtest/gtest.h>

#include <boost/interprocess/exceptions.hpp>
#include <boost/interprocess/shared_memory_object.hpp>
#include <grpcpp/grpcpp.h>
#include <proto/node_task_manager.grpc.pb.h>

#include <arrow/flight/server.h>
#include <arrow/flight/server_middleware.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <format>
#include <future>
#include <memory>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

using gqe::node_manager::rank_outcome;

/** @brief Reset the poisoned flag around each test. */
class FaultBoundaryTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
#ifdef GQE_ENABLE_FAULT_INJECTION
    gqe::detail::reset_shared_memory_poisoned_for_testing();
#endif
  }
  void TearDown() override
  {
#ifdef GQE_ENABLE_FAULT_INJECTION
    gqe::detail::reset_shared_memory_poisoned_for_testing();
#endif
  }
};

/**
 * @brief A fixture for the tests that poison the segment.
 *
 * Poisoning is sticky for the process, and only a build with the CMake option
 * `GQE_ENABLE_FAULT_INJECTION` can clear it between tests, so without the option these tests skip.
 */
class FaultBoundaryPoisoningTest : public FaultBoundaryTest {
 protected:
  void SetUp() override
  {
#ifndef GQE_ENABLE_FAULT_INJECTION
    GTEST_SKIP() << "Needs a build configured with -DGQE_ENABLE_FAULT_INJECTION=ON";
#endif
    FaultBoundaryTest::SetUp();
  }
};

// ----- respond_to_operation -----

TEST_F(FaultBoundaryTest, RespondToOperationReportsSuccess)
{
  gqe::proto::ExecutePlanResponse response;
  gqe::node_manager::respond_to_operation(
    response, 3, "test", [&] { response.set_arrow_ipc_result("result"); });
  EXPECT_TRUE(response.success());
  EXPECT_EQ(response.rank(), 3);
  EXPECT_EQ(response.arrow_ipc_result(), "result");
  EXPECT_FALSE(response.rank_fatal());
  EXPECT_FALSE(response.node_fatal());
}

TEST_F(FaultBoundaryTest, RespondToOperationReportsError)
{
  gqe::proto::ExecutePlanResponse response;
  gqe::node_manager::respond_to_operation(
    response, 0, "test", [] { throw std::runtime_error("original failure"); });
  EXPECT_FALSE(response.success());
  EXPECT_EQ(response.error_message(), "original failure");
  EXPECT_FALSE(response.rank_fatal());
  EXPECT_FALSE(response.node_fatal());
}

TEST_F(FaultBoundaryPoisoningTest, RespondToOperationSkipsOperationOnPoisonedSegment)
{
  gqe::mark_shared_memory_poisoned("earlier operation");
  bool ran = false;
  gqe::proto::RefreshStatsResponse response;
  gqe::node_manager::respond_to_operation(response, 0, "test", [&] { ran = true; });
  EXPECT_FALSE(ran);
  EXPECT_FALSE(response.success());
  EXPECT_TRUE(response.node_fatal());
  EXPECT_NE(response.error_message().find("earlier operation"), std::string::npos);
}

TEST_F(FaultBoundaryPoisoningTest, RespondToOperationDiscardsResultsOfPoisonedSuccess)
{
  gqe::proto::ExecutePlanResponse response;
  gqe::node_manager::respond_to_operation(response, 0, "test", [&] {
    response.set_arrow_ipc_result("result");
    gqe::mark_shared_memory_poisoned("cleanup in test");
  });
  EXPECT_FALSE(response.success());
  EXPECT_TRUE(response.node_fatal());
  EXPECT_TRUE(response.arrow_ipc_result().empty());
}

TEST_F(FaultBoundaryPoisoningTest, RespondToOperationRecordsLockException)
{
  gqe::proto::RefreshStatsResponse response;
  gqe::node_manager::respond_to_operation(response, 0, "test", [] {
    throw boost::interprocess::lock_exception(boost::interprocess::not_recoverable);
  });
  EXPECT_TRUE(gqe::is_shared_memory_poisoned());
  EXPECT_TRUE(response.node_fatal());
}

// ----- task_manager_client -----

/** @brief A task manager that answers every operation with a scripted status and response. */
class scripted_task_manager final : public gqe::proto::TaskManagerService::Service {
 public:
  grpc::Status status = grpc::Status::OK;
  gqe::proto::ExecutePlanResponse execute_response;
  gqe::proto::RefreshStatsResponse refresh_response;

  grpc::Status ExecutePlan(grpc::ServerContext*,
                           gqe::proto::ExecutePlanRequest const*,
                           gqe::proto::ExecutePlanResponse* response) override
  {
    *response = execute_response;
    return status;
  }

  grpc::Status RefreshStatsTables(grpc::ServerContext*,
                                  gqe::proto::RefreshStatsRequest const*,
                                  gqe::proto::RefreshStatsResponse* response) override
  {
    *response = refresh_response;
    return status;
  }
};

class TaskManagerClientTest : public FaultBoundaryTest {
 protected:
  void SetUp() override
  {
    FaultBoundaryTest::SetUp();
    grpc::ServerBuilder builder;
    builder.RegisterService(&task_manager);
    server = builder.BuildAndStart();
    client =
      std::make_unique<gqe::node_manager::task_manager_client>(server->InProcessChannel({}), 2);
  }

  void TearDown() override
  {
    server->Shutdown();
    FaultBoundaryTest::TearDown();
  }

  gqe::node_manager::rank_result<gqe::proto::ExecutePlanResponse> execute()
  {
    grpc::ClientContext context;
    return client->execute_plan(context, gqe::proto::ExecutePlanRequest{});
  }

  scripted_task_manager task_manager;
  std::unique_ptr<grpc::Server> server;
  std::unique_ptr<gqe::node_manager::task_manager_client> client;
};

TEST_F(TaskManagerClientTest, ClassifiesSuccess)
{
  task_manager.execute_response.set_success(true);
  task_manager.execute_response.set_arrow_ipc_result("result");
  auto const result = execute();
  EXPECT_EQ(result.outcome, rank_outcome::success);
  EXPECT_TRUE(result.is_confirmed());
  EXPECT_TRUE(result.message.empty());
  EXPECT_EQ(result.response.arrow_ipc_result(), "result");
}

TEST_F(TaskManagerClientTest, ClassifiesError)
{
  task_manager.execute_response.set_error_message("original failure");
  auto const result = execute();
  EXPECT_EQ(result.outcome, rank_outcome::error);
  EXPECT_TRUE(result.is_confirmed());
  EXPECT_EQ(result.message, "Task manager rank 2 failed: original failure");
}

TEST_F(TaskManagerClientTest, ClassifiesRankFatal)
{
  task_manager.execute_response.set_rank_fatal(true);
  EXPECT_EQ(execute().outcome, rank_outcome::rank_fatal);
}

TEST_F(TaskManagerClientTest, NodeFatalTakesPrecedenceOverRankFatal)
{
  task_manager.execute_response.set_rank_fatal(true);
  task_manager.execute_response.set_node_fatal(true);
  EXPECT_EQ(execute().outcome, rank_outcome::node_fatal);
}

TEST_F(TaskManagerClientTest, ClassifiesTransportFailureAsUnconfirmed)
{
  task_manager.status = grpc::Status(grpc::StatusCode::UNAVAILABLE, "busy");
  auto const result   = execute();
  EXPECT_EQ(result.outcome, rank_outcome::transport_failure);
  EXPECT_FALSE(result.is_confirmed());
  EXPECT_EQ(result.message, "Task manager rank 2 failed: busy");
}

TEST_F(TaskManagerClientTest, ClassifiesStatsRefreshNodeFatal)
{
  task_manager.refresh_response.set_node_fatal(true);
  task_manager.refresh_response.set_error_message("unrecoverable");
  grpc::ClientContext context;
  auto const result = client->refresh_stats(context, gqe::proto::RefreshStatsRequest{});
  EXPECT_EQ(result.outcome, rank_outcome::node_fatal);
  EXPECT_EQ(result.message, "Task manager rank 2 stats refresh failed: unrecoverable");
}

TEST_F(TaskManagerClientTest, ClassifiesStatsRefreshRankFatal)
{
  task_manager.refresh_response.set_rank_fatal(true);
  grpc::ClientContext context;
  EXPECT_EQ(client->refresh_stats(context, gqe::proto::RefreshStatsRequest{}).outcome,
            rank_outcome::rank_fatal);
}

// ----- teardown_state -----

TEST_F(FaultBoundaryTest, TeardownKeepsFirstCause)
{
  gqe::node_manager::teardown_state teardown;
  EXPECT_FALSE(teardown.has_begun());
  EXPECT_FALSE(teardown.error().has_value());

  teardown.begin(gqe::node_manager::teardown_reason::shared_memory_unrecoverable, "first");
  teardown.begin(gqe::node_manager::teardown_reason::shared_memory_unrecoverable, "second");
  EXPECT_TRUE(teardown.has_begun());
  EXPECT_EQ(teardown.cause(), "first");
  EXPECT_NE(std::string(teardown.error()->what()).find("first"), std::string::npos);
  EXPECT_NE(std::string(teardown.error()->what())
              .find("shutting down because the shared memory is unrecoverable"),
            std::string::npos);
  EXPECT_THROW(teardown.throw_error(), gqe::shared_memory_unrecoverable_error);
  EXPECT_EQ(teardown.exit_status(), gqe::node_manager::exit_code::shared_memory_unrecoverable);
}

TEST_F(FaultBoundaryTest, TeardownForTaskManagersReportsItsOwnErrorAndExitStatus)
{
  using gqe::node_manager::teardown_reason;
  gqe::node_manager::teardown_state teardown;

  EXPECT_THROW(teardown.begin_and_throw(teardown_reason::task_managers_unavailable, "no bootstrap"),
               gqe::node_manager::task_managers_unavailable_error);
  EXPECT_EQ(teardown.reason(), teardown_reason::task_managers_unavailable);
  EXPECT_EQ(teardown.exit_status(), gqe::node_manager::exit_code::task_managers_unavailable);
  EXPECT_NE(std::string(teardown.error()->what())
              .find("shutting down because the task managers could not be restarted"),
            std::string::npos);
  EXPECT_NE(std::string(teardown.error()->what()).find("no bootstrap"), std::string::npos);

  // Later operations get the same error, not a shared-memory one.
  EXPECT_THROW(teardown.throw_if_begun(), gqe::node_manager::task_managers_unavailable_error);
  EXPECT_THROW(teardown.guard([] { return 7; }),
               gqe::node_manager::task_managers_unavailable_error);
}

TEST_F(FaultBoundaryTest, UntrustedSharedMemoryTearsDownWithItsOwnStatusAndError)
{
  using gqe::node_manager::teardown_reason;
  gqe::node_manager::teardown_state teardown;

  EXPECT_THROW(teardown.begin_and_throw(teardown_reason::shared_memory_untrusted,
                                        "rank 0 killed by signal 11"),
               gqe::node_manager::shared_memory_untrusted_error);
  EXPECT_EQ(teardown.reason(), teardown_reason::shared_memory_untrusted);
  // Its own exit status and error type, so that it can be told from poisoned memory.
  EXPECT_EQ(teardown.exit_status(), gqe::node_manager::exit_code::shared_memory_untrusted);
  // The message names the real cause, which is not a poisoned lock.
  auto const message = std::string(teardown.error()->what());
  EXPECT_NE(message.find("a task manager died during an operation"), std::string::npos);
  EXPECT_NE(message.find("rank 0 killed by signal 11"), std::string::npos);
  EXPECT_EQ(message.find("is unrecoverable"), std::string::npos);
}

TEST_F(FaultBoundaryPoisoningTest, TheSegmentsFlagsDecideTheReasonAndPoisoningWins)
{
  using gqe::node_manager::teardown_reason;
  auto const name = std::format("gqe_fault_boundary_test_{}", getpid());
  boost::interprocess::shared_memory_object::remove(name.c_str());
  auto segment = std::make_unique<gqe::shared_segment>(
    gqe::create_only, name, 32 << 20, gqe::segment_layout_policy_type::single_arena_unplaced);
  gqe::attach_shared_memory_poison_flag(*segment);
  auto& manager = *segment->get_segment_manager();

  gqe::node_manager::teardown_state clean;
  EXPECT_FALSE(clean.begin_if_poisoned("observer"));

  // A task manager that crashed during an operation marked the segment untrusted.
  manager.untrusted_flag().store(1);
  gqe::node_manager::teardown_state untrusted;
  EXPECT_TRUE(untrusted.begin_if_poisoned("observer"));
  EXPECT_EQ(untrusted.reason(), teardown_reason::shared_memory_untrusted);
  EXPECT_EQ(untrusted.exit_status(), gqe::node_manager::exit_code::shared_memory_untrusted);
  gqe::node_manager::teardown_state untrusted_throwing;
  EXPECT_THROW(untrusted_throwing.throw_if_poisoned("observer"),
               gqe::node_manager::shared_memory_untrusted_error);

  // A task manager that poisoned the segment and then crashed set both flags. Whichever the node
  // manager looks at first, poisoning wins, because it is the stronger statement.
  manager.poisoned_flag().store(1);
  gqe::node_manager::teardown_state both;
  EXPECT_TRUE(both.begin_if_poisoned("observer"));
  EXPECT_EQ(both.reason(), teardown_reason::shared_memory_unrecoverable);
  EXPECT_EQ(both.exit_status(), gqe::node_manager::exit_code::shared_memory_unrecoverable);
  gqe::node_manager::teardown_state both_throwing;
  EXPECT_THROW(both_throwing.throw_if_poisoned("observer"), gqe::shared_memory_unrecoverable_error);

  gqe::detach_shared_memory_poison_flag(*segment);
  segment.reset();
  boost::interprocess::shared_memory_object::remove(name.c_str());
}

TEST_F(FaultBoundaryPoisoningTest, FirstTeardownReasonWinsAcrossReasons)
{
  using gqe::node_manager::teardown_reason;
  gqe::node_manager::teardown_state teardown;

  teardown.begin(teardown_reason::task_managers_unavailable, "first");
  // Poisoning observed afterwards does not change the reason, the exit status or the error type.
  gqe::mark_shared_memory_poisoned("in test");
  EXPECT_THROW(teardown.throw_if_poisoned("node manager"),
               gqe::node_manager::task_managers_unavailable_error);
  EXPECT_EQ(teardown.reason(), teardown_reason::task_managers_unavailable);
  EXPECT_EQ(teardown.cause(), "first");
  EXPECT_EQ(teardown.exit_status(), gqe::node_manager::exit_code::task_managers_unavailable);
}

TEST_F(FaultBoundaryTest, ThrowErrorBeforeTeardownIsALogicError)
{
  gqe::node_manager::teardown_state teardown;
  EXPECT_THROW(teardown.throw_error(), std::logic_error);
  EXPECT_FALSE(teardown.reason().has_value());
}

TEST_F(FaultBoundaryPoisoningTest, ThrowIfBegunBeginsTeardownOnPoisonedSegment)
{
  gqe::node_manager::teardown_state teardown;
  EXPECT_NO_THROW(teardown.throw_if_begun());

  gqe::mark_shared_memory_poisoned("in test");
  EXPECT_THROW(teardown.throw_if_begun(), gqe::shared_memory_unrecoverable_error);
  EXPECT_TRUE(teardown.has_begun());
}

TEST_F(FaultBoundaryTest, GuardPassesThroughResultAndError)
{
  gqe::node_manager::teardown_state teardown;
  EXPECT_EQ(teardown.guard([] { return 7; }), 7);
  EXPECT_THROW(teardown.guard([]() -> int { throw std::invalid_argument("bad"); }),
               std::invalid_argument);
  EXPECT_FALSE(teardown.has_begun());
}

TEST_F(FaultBoundaryPoisoningTest, GuardFailsOperationThatPoisonedTheSegment)
{
  gqe::node_manager::teardown_state teardown;
  EXPECT_THROW(teardown.guard([] {
    gqe::mark_shared_memory_poisoned("cleanup in test");
    return 7;
  }),
               gqe::shared_memory_unrecoverable_error);
  EXPECT_TRUE(teardown.has_begun());
  EXPECT_THROW(teardown.guard([] { return 7; }), gqe::shared_memory_unrecoverable_error);
}

TEST_F(FaultBoundaryPoisoningTest, GuardBeginsTeardownOnLockException)
{
  gqe::node_manager::teardown_state teardown;
  EXPECT_THROW(teardown.guard([]() -> int {
    throw boost::interprocess::lock_exception(boost::interprocess::not_recoverable);
  }),
               gqe::shared_memory_unrecoverable_error);
  EXPECT_TRUE(teardown.has_begun());
}

TEST_F(FaultBoundaryTest, WaitReturnsWhenTeardownBegins)
{
  gqe::node_manager::teardown_state teardown;
  std::stop_source stop;
  auto waiter = std::async(std::launch::async, [&] {
    auto const start = std::chrono::steady_clock::now();
    teardown.wait(stop.get_token(), std::chrono::minutes(1));
    return std::chrono::steady_clock::now() - start;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  teardown.begin(gqe::node_manager::teardown_reason::shared_memory_unrecoverable, "in test");
  EXPECT_LT(waiter.get(), std::chrono::seconds(30));
}

// ----- teardown_gate -----

/** @brief A call context for middleware that does not read it. */
class unused_call_context final : public arrow::flight::ServerCallContext {
 public:
  std::string const& peer_identity() const override { return _empty; }
  std::string const& peer() const override { return _empty; }
  void AddHeader(std::string const&, std::string const&) const override {}
  void AddTrailer(std::string const&, std::string const&) const override {}
  arrow::flight::ServerMiddleware* GetMiddleware(std::string const&) const override
  {
    return nullptr;
  }
  bool is_cancelled() const override { return false; }
  arrow::flight::CallHeaders const& incoming_headers() const override { return _headers; }

 private:
  std::string _empty;
  arrow::flight::CallHeaders _headers;
};

TEST_F(FaultBoundaryTest, GateRejectsCallsOnceTeardownBegins)
{
  gqe::node_manager::teardown_state teardown;
  gqe::node_manager::teardown_gate gate(teardown);
  arrow::flight::CallInfo const info{arrow::flight::FlightMethod::DoAction};
  unused_call_context const context;
  std::shared_ptr<arrow::flight::ServerMiddleware> middleware;

  EXPECT_TRUE(gate.StartCall(info, context, &middleware).ok());

  teardown.begin(gqe::node_manager::teardown_reason::shared_memory_unrecoverable, "in test");
  auto const status = gate.StartCall(info, context, &middleware);
  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("in test"), std::string::npos);
}

TEST_F(FaultBoundaryTest, GateReportsMissingTaskManagersAsPlainError)
{
  gqe::node_manager::teardown_state teardown;
  gqe::node_manager::teardown_gate gate(teardown);
  arrow::flight::CallInfo const info{arrow::flight::FlightMethod::DoAction};
  unused_call_context const context;
  std::shared_ptr<arrow::flight::ServerMiddleware> middleware;

  teardown.begin(gqe::node_manager::teardown_reason::task_managers_unavailable, "in test");
  auto const status = gate.StartCall(info, context, &middleware);
  ASSERT_FALSE(status.ok());
  // The node exits and does not come back by itself, so the status is not `Unavailable`, which
  // would invite the client to retry against it. The same holds for a shared-memory teardown.
  EXPECT_EQ(arrow::flight::FlightStatusDetail::UnwrapStatus(status), nullptr);

  gqe::node_manager::teardown_state memory_teardown;
  gqe::node_manager::teardown_gate memory_gate(memory_teardown);
  memory_teardown.begin(gqe::node_manager::teardown_reason::shared_memory_unrecoverable, "in test");
  auto const memory_status = memory_gate.StartCall(info, context, &middleware);
  ASSERT_FALSE(memory_status.ok());
  EXPECT_EQ(arrow::flight::FlightStatusDetail::UnwrapStatus(memory_status), nullptr);
}

TEST_F(FaultBoundaryPoisoningTest, GateBeginsTeardownOnPoisonedSegment)
{
  gqe::node_manager::teardown_state teardown;
  gqe::node_manager::teardown_gate gate(teardown);
  arrow::flight::CallInfo const info{arrow::flight::FlightMethod::DoAction};
  unused_call_context const context;
  std::shared_ptr<arrow::flight::ServerMiddleware> middleware;

  gqe::mark_shared_memory_poisoned("in test");
  EXPECT_FALSE(gate.StartCall(info, context, &middleware).ok());
  EXPECT_TRUE(teardown.has_begun());
}

// ----- rank_fan_in -----

using fan_in_type = gqe::node_manager::rank_fan_in;
using gqe::node_manager::rank_outcome;
using gqe::node_manager::rank_result;

/// How long a rank waits to be cancelled before it gives up. A regression that does not cancel the
/// rank makes the test fail its time bound instead of hanging.
constexpr auto cancellation_wait_limit = std::chrono::seconds(20);

/// How long a fan-in that cancels its ranks promptly may take.
constexpr auto prompt_bound = std::chrono::seconds(5);

/** @brief An answer of @p rank with @p outcome. */
rank_result<gqe::proto::ExecutePlanResponse> answer(rank_outcome outcome,
                                                    int rank,
                                                    std::string message = {})
{
  gqe::proto::ExecutePlanResponse response;
  response.set_rank(rank);
  return {outcome, std::move(message), std::move(response)};
}

/**
 * @brief A rank that waits in a collective for a rank that has failed.
 *
 * It answers with a transport failure once it is cancelled, as a rank whose RPC is cancelled does.
 */
class blocked_rank {
 public:
  /** @brief The rank's task, for @ref rank_fan_in::dispatch. */
  rank_result<gqe::proto::ExecutePlanResponse> operator()(int rank)
  {
    auto const deadline = std::chrono::steady_clock::now() + cancellation_wait_limit;
    while (!_is_cancelled.load() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return answer(rank_outcome::transport_failure,
                  rank,
                  std::format("Task manager rank {} failed: Cancelled", rank));
  }

  void cancel() { _is_cancelled.store(true); }

 private:
  std::atomic<bool> _is_cancelled{false};
};

TEST(RankFanInTest, CollectsResponsesByRankWhateverTheOrderOfCompletion)
{
  fan_in_type fan_in(3, [](std::size_t) {});
  // Rank 0 finishes last and rank 1 first.
  fan_in.dispatch(0, [] {
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    return answer(rank_outcome::success, 0);
  });
  fan_in.dispatch(1, [] { return answer(rank_outcome::success, 1); });
  fan_in.dispatch(2, [] {
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    return answer(rank_outcome::success, 2);
  });

  auto const collected = fan_in.collect();

  EXPECT_EQ(collected.num_dispatched, 3);
  EXPECT_EQ(collected.num_confirmed, 3);
  EXPECT_TRUE(collected.first_error.empty());
  EXPECT_TRUE(collected.rank_fatal_error.empty());
  EXPECT_TRUE(collected.node_fatal_error.empty());
  ASSERT_EQ(collected.successes.size(), 3);
  for (int rank = 0; rank < 3; ++rank) {
    ASSERT_TRUE(collected.successes[rank].has_value());
    EXPECT_EQ(collected.successes[rank]->rank(), rank);
  }
}

TEST(RankFanInTest, ARankFatalErrorOnAHigherRankCancelsALowerRankThatWaitsForIt)
{
  // Rank 0 waits in a collective for rank 1, which reports a sticky CUDA error at once. Reading the
  // answers in rank order would leave the error unread behind rank 0 until the RPC deadline.
  blocked_rank rank0;
  std::vector<std::size_t> cancelled_for;
  fan_in_type fan_in(2, [&](std::size_t kept_rank) {
    cancelled_for.push_back(kept_rank);
    rank0.cancel();
  });
  fan_in.dispatch(0, [&] { return rank0(0); });
  fan_in.dispatch(1, [] {
    return answer(rank_outcome::rank_fatal, 1, "Task manager rank 1 failed: sticky CUDA error");
  });

  auto const start     = std::chrono::steady_clock::now();
  auto const collected = fan_in.collect();
  auto const elapsed   = std::chrono::steady_clock::now() - start;

  EXPECT_LT(elapsed, prompt_bound) << "The fatal error waited for the blocked rank";
  EXPECT_EQ(cancelled_for, std::vector<std::size_t>{1});
  EXPECT_NE(collected.rank_fatal_error.find("sticky CUDA error"), std::string::npos);
  EXPECT_EQ(collected.num_dispatched, 2);
  // The cancelled rank did not confirm that it finished, so the caller must stop its group.
  EXPECT_EQ(collected.num_confirmed, 1);
  EXPECT_FALSE(collected.successes[0].has_value());
  EXPECT_FALSE(collected.successes[1].has_value());
}

TEST(RankFanInTest, ANodeFatalErrorCancelsTheOtherRanksToo)
{
  blocked_rank rank0;
  std::vector<std::size_t> cancelled_for;
  fan_in_type fan_in(2, [&](std::size_t kept_rank) {
    cancelled_for.push_back(kept_rank);
    rank0.cancel();
  });
  fan_in.dispatch(0, [&] { return rank0(0); });
  fan_in.dispatch(
    1, [] { return answer(rank_outcome::node_fatal, 1, "Task manager rank 1 failed: poisoned"); });

  auto const start     = std::chrono::steady_clock::now();
  auto const collected = fan_in.collect();

  EXPECT_LT(std::chrono::steady_clock::now() - start, prompt_bound);
  EXPECT_EQ(cancelled_for, std::vector<std::size_t>{1});
  EXPECT_NE(collected.node_fatal_error.find("poisoned"), std::string::npos);
  EXPECT_TRUE(collected.rank_fatal_error.empty());
}

TEST(RankFanInTest, BothKindsOfFatalErrorAreRecordedAndEachCancelsOnce)
{
  std::vector<std::size_t> cancelled_for;
  fan_in_type fan_in(3, [&](std::size_t kept_rank) { cancelled_for.push_back(kept_rank); });
  fan_in.dispatch(0, [] { return answer(rank_outcome::rank_fatal, 0, "rank-fatal on rank 0"); });
  fan_in.dispatch(1, [] {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    return answer(rank_outcome::node_fatal, 1, "node-fatal on rank 1");
  });
  fan_in.dispatch(2, [] {
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    return answer(rank_outcome::rank_fatal, 2, "another rank-fatal on rank 2");
  });

  auto const collected = fan_in.collect();

  // The first rank-fatal error and the first node-fatal error win, and each kind cancels once.
  EXPECT_EQ(collected.rank_fatal_error, "rank-fatal on rank 0");
  EXPECT_EQ(collected.node_fatal_error, "node-fatal on rank 1");
  EXPECT_EQ(cancelled_for, (std::vector<std::size_t>{0, 1}));
}

TEST(RankFanInTest, AnOrdinaryErrorDoesNotCancelTheOtherRanks)
{
  // Ranks usually fail a query the same way within moments. Cancelling the others would turn every
  // query error into a restart of the task managers.
  std::atomic<int> cancellations{0};
  fan_in_type fan_in(2, [&](std::size_t) { ++cancellations; });
  fan_in.dispatch(0, [] {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    return answer(rank_outcome::success, 0);
  });
  fan_in.dispatch(1,
                  [] { return answer(rank_outcome::error, 1, "Task manager rank 1 failed: bad"); });

  auto const collected = fan_in.collect();

  EXPECT_EQ(cancellations.load(), 0);
  EXPECT_EQ(collected.first_error, "Task manager rank 1 failed: bad");
  EXPECT_EQ(collected.num_confirmed, 2);
  EXPECT_TRUE(collected.successes[0].has_value());
}

TEST(RankFanInTest, FirstErrorIsTheFirstInCompletionOrder)
{
  fan_in_type fan_in(2, [](std::size_t) {});
  fan_in.dispatch(0, [] {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    return answer(rank_outcome::error, 0, "slow error on rank 0");
  });
  fan_in.dispatch(1, [] { return answer(rank_outcome::error, 1, "fast error on rank 1"); });

  EXPECT_EQ(fan_in.collect().first_error, "fast error on rank 1");
}

TEST(RankFanInTest, ATransportFailureIsUnconfirmedAndDoesNotCancel)
{
  std::atomic<int> cancellations{0};
  fan_in_type fan_in(2, [&](std::size_t) { ++cancellations; });
  fan_in.dispatch(0, [] { return answer(rank_outcome::success, 0); });
  fan_in.dispatch(1, [] {
    return answer(rank_outcome::transport_failure, 1, "Task manager rank 1 failed: Socket closed");
  });

  auto const collected = fan_in.collect();

  EXPECT_EQ(cancellations.load(), 0);
  EXPECT_EQ(collected.num_dispatched, 2);
  EXPECT_EQ(collected.num_confirmed, 1);
  EXPECT_NE(collected.first_error.find("Socket closed"), std::string::npos);
}

TEST(RankFanInTest, ATaskThatThrowsPropagatesAndTheOthersAreJoined)
{
  std::atomic<bool> is_slow_rank_done{false};
  {
    fan_in_type fan_in(2, [](std::size_t) {});
    fan_in.dispatch(0, [&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      is_slow_rank_done.store(true);
      return answer(rank_outcome::success, 0);
    });
    fan_in.dispatch(1, []() -> rank_result<gqe::proto::ExecutePlanResponse> {
      throw std::runtime_error("task failed");
    });

    EXPECT_THROW(std::ignore = fan_in.collect(), std::runtime_error);
  }
  // Destroying the fan-in waited for the task that was still running, which uses it.
  EXPECT_TRUE(is_slow_rank_done.load());
}

TEST(RankFanInTest, DispatchingARankBeyondTheNumberOfRanksIsAnError)
{
  fan_in_type fan_in(1, [](std::size_t) {});
  EXPECT_THROW(fan_in.dispatch(1, [] { return answer(rank_outcome::success, 1); }),
               std::out_of_range);
}

TEST(RankFanInTest, CollectingWithoutDispatchedRanksReturnsAtOnce)
{
  fan_in_type fan_in(2, [](std::size_t) {});
  auto const collected = fan_in.collect();
  EXPECT_EQ(collected.num_dispatched, 0);
  EXPECT_EQ(collected.num_confirmed, 0);
}

}  // namespace
