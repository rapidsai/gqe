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

#include <gqe/utility/fault_injection_kernels.hpp>

#include <gqe/utility/error.hpp>

#include <cuda_runtime_api.h>

namespace gqe::utility::fault_injection {

namespace {

// A write through a null pointer is undefined behavior in C++, and the CUDA programming model does
// not promise a specific error for it. In practice the device has no memory mapped at address 0,
// so the store faults and the context reports cudaErrorIllegalAddress, which is sticky. The
// compiler cannot fold the store away, because the pointer is a kernel argument and is not known
// to be null inside the kernel.
__global__ void write_through_null(int* pointer) { *pointer = 1; }

}  // namespace

void trigger_sticky_cuda_error()
{
  write_through_null<<<1, 1>>>(nullptr);
  // The illegal access is reported asynchronously, so it surfaces here, and stays.
  GQE_CUDA_TRY(cudaDeviceSynchronize());
}

}  // namespace gqe::utility::fault_injection
