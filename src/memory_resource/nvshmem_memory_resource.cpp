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

#include <gqe/memory_resource/nvshmem_memory_resource.hpp>

#include <gqe/utility/logger.hpp>

#include <nvshmem.h>

#include <stdexcept>

namespace gqe {

nvshmem_memory_resource::nvshmem_memory_resource(std::size_t bytes)
  : _allocated{false}, _bytes{bytes}
{
  // _local_base_ptr must be 256 bytes aligned, which is required by RMM. See
  // https://docs.rapids.ai/api/rmm/stable/librmm_docs/memory_resources/#_CPPv4N3rmm2mr22device_memory_resourceE
  GQE_LOG_TRACE("Initializing nvshmem_memory_resource with bytes={}", bytes);
  std::size_t constexpr allocation_alignment = 256;
  _local_base_ptr                            = nvshmem_align(allocation_alignment, _bytes);
  if (!_local_base_ptr) { throw std::runtime_error("nvshmem_memory_resource allocation failed."); }
}

void* nvshmem_memory_resource::allocate(cuda::stream_ref, std::size_t bytes, std::size_t alignment)
{
  std::size_t constexpr allocation_alignment = 256;
  if (alignment == 0 || alignment > allocation_alignment ||
      (allocation_alignment % alignment) != 0) {
    throw std::invalid_argument(
      "nvshmem_memory_resource supports alignments that evenly divide 256 bytes.");
  }
  if (_allocated) {
    GQE_LOG_ERROR(
      "nvshmem_memory_resource is intended to be used as Upstream resource for a pool allocator "
      "with a fixed initial allocation");
    throw std::runtime_error("nvshmem_memory_resource does not support allocation more than once.");
  }
  if (bytes > _bytes) {
    throw std::runtime_error(
      "Requested allocation size is greater than the underlying NVSHMEM allocation.");
  }
  _allocated = true;
  return _local_base_ptr;
}

void nvshmem_memory_resource::deallocate(cuda::stream_ref,
                                         void* ptr,
                                         std::size_t,
                                         std::size_t alignment) noexcept
{
  std::size_t constexpr allocation_alignment = 256;
  if (alignment == 0 || alignment > allocation_alignment ||
      (allocation_alignment % alignment) != 0) {
    GQE_LOG_ERROR(
      "Unsupported alignment {} in nvshmem_memory_resource::deallocate (supported divisors of "
      "256).",
      alignment);
    return;
  }
  if (ptr != _local_base_ptr) {
    GQE_LOG_ERROR(
      "Invalid pointer deallocation. Supplied pointer should be the same as the one returned by "
      "do_allocate.");
    return;
  }
  _allocated = false;
}

void nvshmem_memory_resource::finalize()
{
  nvshmem_barrier_all();  // Ensure all processes have finished RMA operations
  nvshmem_free(_local_base_ptr);
}

}  // namespace gqe
