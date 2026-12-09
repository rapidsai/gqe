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

#include <gqe/node_manager/spawn.hpp>

#include <gqe/rpc/rpc_server.hpp>
#include <gqe/utility/logger.hpp>
#include <gqe/utility/uuid.hpp>

#include <grpcpp/grpcpp.h>
#include <proto/node_task_manager.grpc.pb.h>

#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstring>
#include <format>
#include <stdexcept>
#include <string>
#include <thread>

extern char** environ;

namespace gqe::node_manager {

// ============================================================================
// process_group
// ============================================================================

process_group::~process_group()
{
  if (!_children.empty()) { terminate_all(); }
}

void process_group::reserve(std::size_t n) { _children.reserve(n); }

void process_group::add(pid_t pid)
{
  if (pid <= 0) { throw std::invalid_argument(std::format("Invalid child PID: {}", pid)); }
  // The child is added first, so that the group stops it even if its pidfd cannot be opened.
  _children.push_back({pid, {}});
  _children.back().pidfd = utility::pidfd_open(pid);
}

std::size_t process_group::size() const { return _children.size(); }

pid_t process_group::pid(std::size_t rank) const { return _children[rank].pid; }

std::optional<exit_status> process_group::try_wait_any()
{
  for (std::size_t i = 0; i < _children.size(); ++i) {
    auto& child = _children[i];
    if (child.pid <= 0) { continue; }
    int status;
    pid_t result = waitpid(child.pid, &status, WNOHANG);
    if (result > 0) {
      if (WIFEXITED(status)) {
        auto pid  = child.pid;
        child.pid = -1;
        child.pidfd.reset();
        return exit_status{
          .rank = i, .pid = pid, .kind = exit_kind::exited, .code = WEXITSTATUS(status)};
      } else if (WIFSIGNALED(status)) {
        auto pid  = child.pid;
        child.pid = -1;
        child.pidfd.reset();
        return exit_status{
          .rank = i, .pid = pid, .kind = exit_kind::signaled, .code = WTERMSIG(status)};
      }
      // Stopped or continued — not a terminal state, skip.
    }
  }
  return std::nullopt;
}

std::vector<utility::unique_fd> process_group::duplicate_pidfds() const
{
  std::vector<utility::unique_fd> duplicates;
  duplicates.reserve(_children.size());
  for (auto const& child : _children) {
    if (child.pid > 0 && child.pidfd.valid()) { duplicates.push_back(child.pidfd.duplicate()); }
  }
  return duplicates;
}

void process_group::signal_all(int sig)
{
  for (auto const& child : _children) {
    if (child.pid > 0) { kill(child.pid, sig); }
  }
}

void process_group::wait_all()
{
  for (auto const& child : _children) {
    if (child.pid > 0) {
      int status;
      waitpid(child.pid, &status, 0);
    }
  }
  _children.clear();
}

void process_group::terminate_all(std::chrono::seconds timeout)
{
  signal_all(SIGTERM);

  auto deadline = std::chrono::steady_clock::now() + timeout;
  for (auto const& child : _children) {
    auto const pid = child.pid;
    if (pid <= 0) { continue; }
    int status;
    bool exited = false;
    while (std::chrono::steady_clock::now() < deadline) {
      auto const result = waitpid(pid, &status, WNOHANG);
      // A negative result means that the process is not our child any more, because something else
      // reaped it. There is nothing to wait for, and a SIGKILL could hit a process that reused the
      // pid.
      if (result != 0) {
        exited = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (!exited) {
      GQE_LOG_WARN("Child process pid {} did not exit in time, sending SIGKILL", pid);
      kill(pid, SIGKILL);
      waitpid(pid, &status, 0);
    }
  }
  _children.clear();
}

// ============================================================================
// spawn_task_managers
// ============================================================================

namespace {

/// Describe how a task manager that exited during startup terminated.
std::string describe_startup_exit(exit_status const& exited)
{
  if (exited.kind == exit_kind::exited) {
    return std::format("exited with status {}", exited.code);
  }
  return std::format("was killed by signal {} ({})", exited.code, strsignal(exited.code));
}

/// Fail the start attempt if any task manager has exited, including one that has answered already.
void throw_if_exited(process_group& processes)
{
  if (auto const exited = processes.try_wait_any()) {
    throw std::runtime_error(
      std::format("Task manager rank {} (pid {}) {} before the task managers were reachable",
                  exited->rank,
                  exited->pid,
                  describe_startup_exit(*exited)));
  }
}

}  // namespace

spawn_result spawn_task_managers(std::string_view binary,
                                 int base_port,
                                 int num_ranks,
                                 std::string const& log_address)
{
  spawn_result result;
  result.processes.reserve(num_ranks);
  result.channels.reserve(num_ranks);
  result.instance_ids.reserve(num_ranks);
  auto const parent_str = std::to_string(getpid());

  grpc::ChannelArguments args;
  apply_default_channel_args(args);

  // Fork each task manager process.
  for (int rank = 0; rank < num_ranks; ++rank) {
    int grpc_port    = base_port + rank;
    auto port_str    = std::to_string(grpc_port);
    auto rank_str    = std::to_string(rank);
    auto instance_id = utility::uuid::generate().to_string();

    std::string binary_str{binary};
    char* argv[] = {binary_str.data(),
                    const_cast<char*>("--grpc-port"),
                    port_str.data(),
                    const_cast<char*>("--rank"),
                    rank_str.data(),
                    const_cast<char*>("--log-address"),
                    const_cast<char*>(log_address.c_str()),
                    const_cast<char*>("--parent-pid"),
                    const_cast<char*>(parent_str.c_str()),
                    const_cast<char*>("--instance-id"),
                    instance_id.data(),
                    nullptr};

    posix_spawnattr_t attr;
    posix_spawnattr_init(&attr);

    pid_t pid;
    int err = posix_spawn(&pid, binary_str.c_str(), nullptr, &attr, argv, environ);
    posix_spawnattr_destroy(&attr);

    if (err != 0) {
      throw std::runtime_error(
        std::format("posix_spawn failed for rank {}: {}", rank, strerror(err)));
    }

    GQE_LOG_INFO("Launched task manager rank {} (pid {}) on port {}", rank, pid, grpc_port);
    result.processes.add(pid);
    result.instance_ids.push_back(std::move(instance_id));
    result.channels.push_back(
      grpc::CreateCustomChannel(std::format("{}:{}", grpc_localhost_addr, grpc_port),
                                grpc::InsecureChannelCredentials(),
                                args));
  }

  // Wait for each task manager's gRPC server to become reachable.
  for (int rank = 0; rank < num_ranks; ++rank) {
    auto stub    = proto::TaskManagerService::NewStub(result.channels[rank]);
    bool healthy = false;
    for (int attempt = 0; attempt < 300 && !healthy; ++attempt) {
      grpc::ClientContext ctx;
      ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(1));
      proto::HealthCheckRequest req;
      proto::HealthCheckResponse resp;
      auto status = stub->HealthCheck(&ctx, req, &resp);
      if (status.ok()) {
        if (resp.instance_id() != result.instance_ids[rank]) {
          throw std::runtime_error(std::format(
            "The process that answered on port {} of task manager rank {} is not the one that was "
            "spawned (answered with instance id '{}', expected '{}'). A task manager from an "
            "earlier node manager may still hold the port.",
            base_port + rank,
            rank,
            resp.instance_id(),
            result.instance_ids[rank]));
        }
        healthy = true;
        GQE_LOG_INFO("Task manager rank {} is reachable", rank);
      } else {
        // A task manager that has exited never answers, so waiting would only delay the failure of
        // this attempt by the rest of the polls. This notices a death of any rank, including one
        // that has answered already.
        throw_if_exited(result.processes);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }
    }
    if (!healthy) {
      throw std::runtime_error(std::format("Task manager rank {} failed to become healthy", rank));
    }
  }

  // A rank can exit after it answered while a later rank answers on its first poll, so no failed
  // health check made the loop above look.
  throw_if_exited(result.processes);

  return result;
}

}  // namespace gqe::node_manager
