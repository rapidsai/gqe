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
#include <gqe/rpc/rpc_server.hpp>

#include <gqe/utility/logger.hpp>

#include <grpc/impl/channel_arg_names.h>

#include <stdexcept>

namespace gqe {

namespace {

constexpr int unlimited_message_size = -1;

constexpr int grpc_min_recv_ping_interval_ms = grpc_keepalive_time_ms / 2;

}  // namespace

// Apply shared defaults to the log, task manager, and migration servers. Keep the minimum ping
// receive interval shorter than the task manager log sink's send interval to allow for timer skew.
void apply_default_server_args(grpc::ServerBuilder& builder)
{
  // Fail-fast on bind when a stale listener still holds the port.
  builder.AddChannelArgument(GRPC_ARG_ALLOW_REUSEPORT, 0);
  // Accept client keepalive pings during quiet periods, including without active calls.
  builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_PERMIT_WITHOUT_CALLS, 1);
  builder.AddChannelArgument(GRPC_ARG_HTTP2_MIN_RECV_PING_INTERVAL_WITHOUT_DATA_MS,
                             grpc_min_recv_ping_interval_ms);
  builder.SetMaxReceiveMessageSize(unlimited_message_size);
  builder.SetMaxSendMessageSize(unlimited_message_size);
}

// gRPC enforces message size limits at each end of the connection. Relax the client limits as
// well so the node manager can receive the Arrow IPC results returned by `ExecutePlan`.
void apply_default_channel_args(grpc::ChannelArguments& args)
{
  args.SetMaxReceiveMessageSize(unlimited_message_size);
  args.SetMaxSendMessageSize(unlimited_message_size);
}

// Ask the OS to assign a port by binding to port zero. Publish the endpoint only after gRPC
// starts the server and reports the assigned port.
rpc_server::rpc_server(grpc::Service& service)
{
  grpc::ServerBuilder builder;
  apply_default_server_args(builder);
  builder.RegisterService(&service);
  int port = 0;
  builder.AddListeningPort(
    std::string(grpc_localhost_addr) + ":0", grpc::InsecureServerCredentials(), &port);
  server = builder.BuildAndStart();
  if (server == nullptr || port == 0) { throw std::runtime_error("Failed to start RPC server"); }
  GQE_LOG_INFO("RPC server listening on port {}", port);
  server_address = std::string(grpc_localhost_addr) + ":" + std::to_string(port);
}

}  // namespace gqe
