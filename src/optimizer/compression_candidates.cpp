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

#include <gqe/optimizer/compression_candidates.hpp>

#include <gqe/device_properties.hpp>
#include <gqe/utility/error.hpp>

#include <stdexcept>

namespace gqe::optimizer {

sm_format_set sm_candidates() { return sm_format_set{}.set(); }

de_format_set de_candidates(rmm::cuda_device_id device)
{
  de_format_set candidates;
  for (std::size_t format_idx = 0; format_idx < de_candidate_formats.size(); ++format_idx) {
    candidates[format_idx] =
      gqe::decompression_engine_decodes(device, de_candidate_formats[format_idx]);
  }
  return candidates;
}

stored_representation select_format(compressed_representation de, compressed_representation sm)
{
  auto const takes_part = [](compressed_representation const& side) {
    return side.format != gqe::compression_format::none && side.compressed_bytes > 0;
  };
  bool const has_de = takes_part(de);
  bool const has_sm = takes_part(sm);
  if (!has_de && !has_sm) { return stored_representation::uncompressed; }
  GQE_EXPECTS(!has_de || !has_sm || de.uncompressed_bytes == sm.uncompressed_bytes,
              "Both sides of select_format must describe the same compression unit",
              std::invalid_argument);

  // The DE wins a tie, which leaves the SMs to the query kernels.
  bool const sm_wins = has_sm && (!has_de || sm.compressed_bytes < de.compressed_bytes);
  auto const& winner = sm_wins ? sm : de;
  if (winner.compressed_bytes >= winner.uncompressed_bytes) {
    return stored_representation::uncompressed;
  }
  return sm_wins ? stored_representation::sm : stored_representation::de;
}

}  // namespace gqe::optimizer
