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

#include <gqe/rpc/peer_info.hpp>

namespace gqe {

/**
 * @brief Peer endpoint and borrowed NVSHMEM pool base address used by NVSHMEM result migration.
 *
 * The migration client needs each rank's pool base address to translate result buffer addresses.
 * Keep this backend-specific metadata separate from the endpoint used by other executors.
 * The pool is one `nvshmem_align` allocation within the NVSHMEM symmetric heap.
 * This record does not own the pool or extend its lifetime.
 */
struct nvshmem_peer_info {
  peer_info peer;  ///< NVSHMEM PE rank and task-migration RPC endpoint.

  void* nvshmem_pool_base_ptr;  ///< Borrowed NVSHMEM pool base address.
};

}  // namespace gqe
