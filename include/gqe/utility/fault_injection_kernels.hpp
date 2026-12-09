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

#pragma once

#ifdef GQE_ENABLE_FAULT_INJECTION

namespace gqe::utility::fault_injection {

/**
 * @brief Test-only fault injection that puts the current device's CUDA context into a sticky error
 * state.
 *
 * Launches a kernel that writes through a null pointer, so the device reports
 * `cudaErrorIllegalAddress`. That error is asynchronous and sticky: every later CUDA call on the
 * process fails until the process restarts. It is the error that makes a task manager report a
 * rank-fatal failure, see `gqe::node_manager::respond_to_operation`.
 *
 * Declared and defined only in a build with the CMake option `GQE_ENABLE_FAULT_INJECTION`, which
 * is off by default, so that including this header in another build cannot lead to an undefined
 * reference. Callers sit inside `#ifdef GQE_ENABLE_FAULT_INJECTION`.
 *
 * @throw gqe::cuda_error Always, with the error that the device reported.
 */
void trigger_sticky_cuda_error();

}  // namespace gqe::utility::fault_injection

#endif  // GQE_ENABLE_FAULT_INJECTION
