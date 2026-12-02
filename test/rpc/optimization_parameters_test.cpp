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

#include <gqe/rpc/serialization/optimization_parameters.hpp>

#include "../utility.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

namespace gqe::rpc {
namespace {

static_assert(std::is_aggregate_v<gqe::detail::optimization_parameters_data>);
static_assert(!std::is_default_constructible_v<gqe::optimization_parameters>);

// With Boost PFR all fields are serialized uniformly, so we only need one
// sample field per supported type to verify the type dispatch is correct.

TEST(OptimizationParametersSerializationTest, RoundTripBoolField)
{
  auto p                    = gqe::make_optimization_parameters(true);
  p.join_use_hash_map_cache = true;  // default is false
  auto restored =
    deserialize_optimization_parameters(serialize_optimization_parameters(p)).ValueOrDie();
  EXPECT_EQ(restored.join_use_hash_map_cache, p.join_use_hash_map_cache);
}

TEST(OptimizationParametersSerializationTest, RoundTripIntegralField)
{
  auto p           = gqe::make_optimization_parameters(true);
  p.num_partitions = 16;  // default is 8
  auto restored =
    deserialize_optimization_parameters(serialize_optimization_parameters(p)).ValueOrDie();
  EXPECT_EQ(restored.num_partitions, p.num_partitions);
}

TEST(OptimizationParametersSerializationTest, RoundTripUnsetMaxTaskManagerMemory)
{
  auto const p = gqe::make_optimization_parameters(true);
  auto restored =
    deserialize_optimization_parameters(serialize_optimization_parameters(p)).ValueOrDie();

  EXPECT_FALSE(restored.max_task_manager_memory.has_value());
}

TEST(OptimizationParametersSerializationTest, ClearsMaxTaskManagerMemorySessionOption)
{
  auto const defaults        = gqe::make_optimization_parameters(true);
  auto const session_options = optimization_parameters_to_session_options(defaults);
  auto p                     = defaults;
  p.max_task_manager_memory  = 1UL << 30;

  auto const& unset_value = session_options.at("max_task_manager_memory");
  ASSERT_TRUE(std::holds_alternative<std::monostate>(unset_value));
  auto const status = apply_session_option(p, "max_task_manager_memory", unset_value);

  EXPECT_TRUE(status.ok());
  EXPECT_FALSE(p.max_task_manager_memory.has_value());
}

TEST(OptimizationParametersSerializationTest, RoundTripDoubleField)
{
  auto p                        = gqe::make_optimization_parameters(true);
  p.compression_ratio_threshold = 0.5;  // default is 1.0
  auto restored =
    deserialize_optimization_parameters(serialize_optimization_parameters(p)).ValueOrDie();
  EXPECT_DOUBLE_EQ(restored.compression_ratio_threshold, p.compression_ratio_threshold);
}

TEST(OptimizationParametersSerializationTest, RoundTripStringField)
{
  auto p      = gqe::make_optimization_parameters(true);
  p.log_level = "debug";  // default is "info"
  auto restored =
    deserialize_optimization_parameters(serialize_optimization_parameters(p)).ValueOrDie();
  EXPECT_EQ(restored.log_level, p.log_level);
}

TEST(OptimizationParametersSerializationTest, RoundTripEnumField)
{
  auto p      = gqe::make_optimization_parameters(true);
  p.io_engine = gqe::io_engine_type::psync;  // default is io_uring
  auto restored =
    deserialize_optimization_parameters(serialize_optimization_parameters(p)).ValueOrDie();
  EXPECT_EQ(restored.io_engine, p.io_engine);
}

TEST(OptimizationParametersSerializationTest, ExecutionBackendDefaultsToLegacyTaskGraph)
{
  auto const p = gqe::make_optimization_parameters(true);
  EXPECT_EQ(p.execution_backend, gqe::execution_backend_type::legacy_task_graph);
}

TEST(OptimizationParametersSerializationTest, ExecutionBackendEnvironmentOverride)
{
  gqe_test::scoped_environment_variable execution_backend("GQE_EXECUTION_BACKEND",
                                                          "qep_task_graph");

  auto const p = gqe::make_optimization_parameters(false);
  EXPECT_EQ(p.execution_backend, gqe::execution_backend_type::qep_task_graph);
}

TEST(OptimizationParametersSerializationTest, MorselMaxRowsEnvironmentOverride)
{
  gqe_test::scoped_environment_variable max_rows("GQE_MORSEL_MAX_ROWS", "123");

  auto const p = gqe::make_optimization_parameters(false);
  ASSERT_TRUE(p.morsel_max_rows.has_value());
  EXPECT_EQ(*p.morsel_max_rows, 123);
}

TEST(OptimizationParametersSerializationTest, RejectsNonPositiveMorselMaxRowsEnvironmentOverride)
{
  for (auto const* value : {"-1", "0"}) {
    gqe_test::scoped_environment_variable max_rows("GQE_MORSEL_MAX_ROWS", value);

    EXPECT_THROW(std::ignore = gqe::make_optimization_parameters(false), std::invalid_argument);
  }
}

TEST(OptimizationParametersSerializationTest, RejectsNonPositiveMorselMaxRowsSessionOption)
{
  auto p = gqe::make_optimization_parameters(true);

  auto const status = apply_session_option(p, "morsel_max_rows", int64_t{0});

  EXPECT_TRUE(status.IsInvalid());
  EXPECT_FALSE(p.morsel_max_rows.has_value());
}

TEST(OptimizationParametersSerializationTest, RejectsOutOfRangeMorselMaxRowsSessionOption)
{
  auto p                  = gqe::make_optimization_parameters(true);
  auto const out_of_range = static_cast<int64_t>(std::numeric_limits<cudf::size_type>::max()) + 1;

  auto const status = apply_session_option(p, "morsel_max_rows", out_of_range);

  EXPECT_TRUE(status.IsInvalid());
  EXPECT_FALSE(p.morsel_max_rows.has_value());
}

TEST(OptimizationParametersSerializationTest, RoundTripExecutionBackend)
{
  auto p              = gqe::make_optimization_parameters(true);
  p.execution_backend = gqe::execution_backend_type::qep_task_graph;
  auto restored =
    deserialize_optimization_parameters(serialize_optimization_parameters(p)).ValueOrDie();
  EXPECT_EQ(restored.execution_backend, p.execution_backend);
}

TEST(OptimizationParametersSerializationTest, RoundTripOptionalNullopt)
{
  auto p             = gqe::make_optimization_parameters(true);
  p.max_query_memory = std::nullopt;
  auto restored =
    deserialize_optimization_parameters(serialize_optimization_parameters(p)).ValueOrDie();
  EXPECT_FALSE(restored.max_query_memory.has_value());
}

TEST(OptimizationParametersSerializationTest, RoundTripOptionalSet)
{
  auto p             = gqe::make_optimization_parameters(true);
  p.max_query_memory = 4UL * 1024 * 1024 * 1024;
  auto restored =
    deserialize_optimization_parameters(serialize_optimization_parameters(p)).ValueOrDie();
  ASSERT_TRUE(restored.max_query_memory.has_value());
  EXPECT_EQ(*restored.max_query_memory, *p.max_query_memory);
}

/// Parameters with automatic selection on and the B200 profile.
gqe::optimization_parameters make_selection_parameters()
{
  auto p                       = gqe::make_optimization_parameters(true);
  p.auto_compression_selection = true;
  p.auto_compression_profile   = "b200";
  return p;
}

/// Asserts that validating @p p throws @p Exception with @p substring in its message.
template <class Exception>
void expect_rejected(gqe::optimization_parameters const& p, std::string const& substring)
{
  try {
    gqe::validate_optimization_parameters(p);
    FAIL() << "expected the parameters to be rejected";
  } catch (Exception const& error) {
    EXPECT_NE(std::string{error.what()}.find(substring), std::string::npos) << error.what();
  }
}

TEST(AutomaticCompressionSelectionParametersTest, Defaults)
{
  auto const p = gqe::make_optimization_parameters(true);
  EXPECT_FALSE(p.auto_compression_selection);
  EXPECT_TRUE(p.auto_compression_profile.empty());
  EXPECT_EQ(p.auto_compression_memcpy_bw_gibps, -1.0);
  EXPECT_EQ(p.auto_compression_sm_advantage, -1.0);
  EXPECT_NO_THROW(gqe::validate_optimization_parameters(p));
}

TEST(AutomaticCompressionSelectionParametersTest, EnvironmentOverride)
{
  gqe_test::scoped_environment_variable profile("GQE_AUTO_COMPRESSION_PROFILE", "b200");
  gqe_test::scoped_environment_variable bandwidth("GQE_AUTO_COMPRESSION_MEMCPY_BW_GIBPS", "100.5");
  gqe_test::scoped_environment_variable advantage("GQE_AUTO_COMPRESSION_SM_ADVANTAGE", "1.5");

  auto const p = gqe::make_optimization_parameters(false);
  EXPECT_EQ(p.auto_compression_profile, "b200");
  EXPECT_EQ(p.auto_compression_memcpy_bw_gibps, 100.5);
  EXPECT_EQ(p.auto_compression_sm_advantage, 1.5);
}

/// Without selection the other parameters are ignored with a warning, so a session can set the
/// profile before it turns selection on.
TEST(AutomaticCompressionSelectionParametersTest, CostParametersWithoutSelectionAreIgnored)
{
  auto p                             = gqe::make_optimization_parameters(true);
  p.auto_compression_profile         = "b200";
  p.auto_compression_memcpy_bw_gibps = 100.0;
  p.auto_compression_sm_advantage    = 1.0;
  EXPECT_NO_THROW(gqe::validate_optimization_parameters(p));
}

/// Each check reads a single field, so a session can set the fields one at a time in any order.
TEST(AutomaticCompressionSelectionParametersTest, SessionOptionsApplyInAnyOrder)
{
  auto p = gqe::make_optimization_parameters(true);
  EXPECT_TRUE(apply_session_option(p, "auto_compression_sm_advantage", 1.0).ok());
  EXPECT_TRUE(apply_session_option(p, "auto_compression_profile", std::string{"b200"}).ok());
  EXPECT_TRUE(apply_session_option(p, "auto_compression_memcpy_bw_gibps", 100.0).ok());
  EXPECT_EQ(p.auto_compression_profile, "b200");
}

TEST(AutomaticCompressionSelectionParametersTest, UnregisteredProfileIsRejected)
{
  auto p                     = gqe::make_optimization_parameters(true);
  p.auto_compression_profile = "h100";
  expect_rejected<std::invalid_argument>(p, "'h100'");
}

/// -1 selects the profile's value. Every other value must be in range.
TEST(AutomaticCompressionSelectionParametersTest, RejectsOutOfRangeCostParameters)
{
  auto p                             = make_selection_parameters();
  p.auto_compression_memcpy_bw_gibps = -1.0;
  p.auto_compression_sm_advantage    = -1.0;
  EXPECT_NO_THROW(gqe::validate_optimization_parameters(p));

  p                               = gqe::make_optimization_parameters(true);
  p.auto_compression_sm_advantage = -0.5;
  expect_rejected<std::invalid_argument>(p, "auto_compression_sm_advantage");

  for (double const bandwidth : {0.0, -0.5}) {
    p                                  = gqe::make_optimization_parameters(true);
    p.auto_compression_memcpy_bw_gibps = bandwidth;
    expect_rejected<std::invalid_argument>(p, "auto_compression_memcpy_bw_gibps");
  }
}

TEST(AutomaticCompressionSelectionParametersTest, IsNotSupportedWithSnapshots)
{
  for (bool const loading : {true, false}) {
    auto p                         = make_selection_parameters();
    p.deserialize_tables_from_disk = loading;
    p.serialize_tables_to_disk     = !loading;
    expect_rejected<std::invalid_argument>(p, "not supported together");
  }
}

/// SM-only selection is chosen with the SM backend. Selecting only the DE is not implemented,
/// but a plan names the backend of every unit, so it replays in a DE-only load.
TEST(AutomaticCompressionSelectionParametersTest, DeBackendWithoutAPlanIsNotRejectedWhenSet)
{
  // Session options are applied one at a time, in the order of their names, so the backend may be
  // set before the plan path. GQE rejects the combination when it builds a table.
  auto p                  = make_selection_parameters();
  p.decompression_backend = gqe::decompression_backend::de;
  EXPECT_NO_THROW(gqe::validate_optimization_parameters(p));
}

TEST(AutomaticCompressionSelectionParametersTest, RoundTripCostParameters)
{
  auto p                             = gqe::make_optimization_parameters(true);
  p.auto_compression_profile         = "b200";
  p.auto_compression_memcpy_bw_gibps = 55.5;
  auto const restored =
    deserialize_optimization_parameters(serialize_optimization_parameters(p)).ValueOrDie();
  EXPECT_EQ(restored.auto_compression_profile, "b200");
  EXPECT_EQ(restored.auto_compression_memcpy_bw_gibps, 55.5);
  EXPECT_EQ(restored.auto_compression_sm_advantage, -1.0);
}

/// A task manager receives the parameters field by field in no particular order, so a set of
/// parameters with selection on has to survive the round trip whichever field comes first.
TEST(AutomaticCompressionSelectionParametersTest, RoundTripWithSelection)
{
  auto p                             = make_selection_parameters();
  p.auto_compression_profile         = "gb300";
  p.auto_compression_memcpy_bw_gibps = 55.5;
  p.auto_compression_sm_advantage    = 2.0;
  p.decompression_backend            = gqe::decompression_backend::sm;
  auto const restored =
    deserialize_optimization_parameters(serialize_optimization_parameters(p)).ValueOrDie();
  EXPECT_TRUE(restored.auto_compression_selection);
  EXPECT_EQ(restored.auto_compression_profile, "gb300");
  EXPECT_EQ(restored.auto_compression_memcpy_bw_gibps, 55.5);
  EXPECT_EQ(restored.auto_compression_sm_advantage, 2.0);
  EXPECT_EQ(restored.decompression_backend, gqe::decompression_backend::sm);
}

/// Session options set one field at a time reach selection with a profile in either order.
TEST(AutomaticCompressionSelectionParametersTest, SessionReachesSelectionInEitherOrder)
{
  auto profile_first = gqe::make_optimization_parameters(true);
  EXPECT_TRUE(
    apply_session_option(profile_first, "auto_compression_profile", std::string{"b200"}).ok());
  EXPECT_TRUE(apply_session_option(profile_first, "auto_compression_selection", true).ok());

  auto selection_first = gqe::make_optimization_parameters(true);
  EXPECT_TRUE(apply_session_option(selection_first, "auto_compression_selection", true).ok());
  EXPECT_TRUE(
    apply_session_option(selection_first, "auto_compression_profile", std::string{"b200"}).ok());

  EXPECT_TRUE(profile_first.auto_compression_selection);
  EXPECT_TRUE(selection_first.auto_compression_selection);
}

}  // namespace
}  // namespace gqe::rpc
