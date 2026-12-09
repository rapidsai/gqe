/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights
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

#include <grpcpp/grpcpp.h>

#include <memory>
#include <string>

namespace gqe {

/**
 * @brief IPv4 loopback address used by internal gRPC servers and clients.
 *
 * Using the address directly avoids hostname resolution to IPv6 loopback.
 */
inline constexpr char grpc_localhost_addr[] = "127.0.0.1";

/// Interval for keepalive pings from the task manager's gRPC log sink.
inline constexpr int grpc_keepalive_time_ms = 10'000;

/**
 * @brief Configure a server builder for internal gRPC traffic.
 *
 * Disables port reuse so a stale listener causes the bind to fail. Allows keepalive pings from the
 * task manager log sink, including when no call is active. Removes send and receive size limits
 * so the server can return serialized query results.
 *
 * @param[in,out] builder Server builder to configure.
 */
void apply_default_server_args(grpc::ServerBuilder& builder);

/**
 * @brief Configure channel arguments for internal gRPC clients that exchange large messages.
 *
 * Removes send and receive size limits so the client can receive serialized query results.
 *
 * @param[in,out] args Channel arguments to configure.
 */
void apply_default_channel_args(grpc::ChannelArguments& args);

/**
 * @brief Owns a running gRPC server bound to an ephemeral IPv4 loopback port.
 *
 * The server uses insecure credentials for communication between local processes.
 * It borrows the registered service. The service must remain alive until the server is destroyed.
 */
struct rpc_server {
  /**
   * @brief Registers the service and starts listening on an OS-assigned port.
   *
   * @param[in] service Service to register with the server.
   * @throws std::runtime_error If the server fails to start or no port is assigned.
   */
  explicit rpc_server(grpc::Service& service);

  /**
   * @brief Get the endpoint for a local client to dial.
   *
   * @return The IPv4 loopback address and assigned port in `ip:port` form.
   */
  std::string get_server_address() const { return server_address; }

 private:
  std::unique_ptr<grpc::Server> server;
  std::string server_address;
};

}  // namespace gqe
