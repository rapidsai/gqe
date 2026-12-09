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

#include <gqe/node_manager/task_manager_group.hpp>

#include <exception>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace gqe::node_manager {

task_manager_group::task_manager_group(std::uint64_t generation,
                                       spawn_result spawned,
                                       std::shared_ptr<utility::event_fd const> failure_event)
  : _generation(generation),
    _channels(std::move(spawned.channels)),
    _instance_ids(std::move(spawned.instance_ids)),
    _failure_event(std::move(failure_event)),
    _processes(std::move(spawned.processes))
{
}

task_manager_group::~task_manager_group() { terminate(); }

void task_manager_group::mark_ready() noexcept
{
  auto expected = state::starting;
  _state.compare_exchange_strong(
    expected, state::ready, std::memory_order_acq_rel, std::memory_order_acquire);
}

void task_manager_group::mark_failed() noexcept
{
  _state.store(state::failed, std::memory_order_release);
  if (_failure_event) { _failure_event->signal(); }
}

std::vector<task_manager_group::rank_health> task_manager_group::check_health(
  std::chrono::milliseconds deadline) const
{
  std::vector<rank_health> health(_channels.size());
  // One thread per rank, so that ranks that do not answer wait out their deadlines together.
  std::vector<std::jthread> askers;
  askers.reserve(_channels.size());
  for (std::size_t rank = 0; rank < _channels.size(); ++rank) {
    askers.emplace_back([&, rank] {
      auto& result = health[rank];
      result.rank  = rank;
      try {
        grpc::ClientContext context;
        context.set_deadline(std::chrono::system_clock::now() + deadline);
        proto::HealthCheckRequest request;
        auto const status = proto::TaskManagerService::NewStub(_channels[rank])
                              ->HealthCheck(&context, request, &result.response);
        if (!status.ok()) {
          result.error = status.error_message().empty() ? "no answer" : status.error_message();
          return;
        }
        // A group built without instance IDs, as in some tests, accepts any answer.
        result.is_expected_instance =
          rank >= _instance_ids.size() || result.response.instance_id() == _instance_ids[rank];
      } catch (std::exception const& e) {
        result.error = e.what();
      }
    });
  }
  askers.clear();  // Joins.
  return health;
}

void task_manager_group::wait_for_event(utility::event_fd const& wake,
                                        std::chrono::milliseconds timeout)
{
  std::vector<utility::unique_fd> pidfds;
  {
    std::scoped_lock guard(_processes_mutex);
    pidfds = _processes.duplicate_pidfds();
  }
  std::vector<int> fds{wake.fd()};
  for (auto const& pidfd : pidfds) {
    fds.push_back(pidfd.get());
  }
  std::ignore = utility::poll_readable(fds, timeout);
}

std::optional<exit_status> task_manager_group::try_wait_any()
{
  std::scoped_lock guard(_processes_mutex);
  return _processes.try_wait_any();
}

void task_manager_group::terminate(std::chrono::seconds timeout)
{
  mark_failed();
  std::scoped_lock guard(_processes_mutex);
  _processes.terminate_all(timeout);
}

}  // namespace gqe::node_manager
