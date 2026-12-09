/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights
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

#include <gqe/qep/operator/union_all.hpp>

#include <gqe/qep/query_execution_plan.hpp>
#include <gqe/qep/state.hpp>

namespace gqe {
namespace qep {

void union_all_task::accept(qep_visitor& visitor) const { visitor.visit(*this); }

std::unique_ptr<task> union_all_task::clone() const { return std::make_unique<union_all_task>(); }

void union_all_pass_through_task::accept(qep_visitor& visitor) const
{
  // Dispatch as a stateless transform so each input partition gets its own adapter. `next` still
  // runs on this type.
  visitor.visit(static_cast<stateless_transform_task const&>(*this));
}

std::optional<state_container> union_all_pass_through_task::next(
  state_container_view inputs,
  context_reference,
  query_stream const&,
  rmm::device_async_resource_ref) const
{
  return make_mutable_state_copy(inputs);
}

std::unique_ptr<task> union_all_pass_through_task::clone() const
{
  return std::make_unique<union_all_pass_through_task>();
}

}  // namespace qep
}  // namespace gqe
