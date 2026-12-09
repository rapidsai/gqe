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

#include <gqe/qep/exchange.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cudf/types.hpp>

#include <optional>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <vector>

namespace {

namespace qep = gqe::qep;

static_assert(!std::is_invocable_v<decltype(qep::exchange_spec::uniform_gather), int>);
static_assert(!std::is_invocable_v<decltype(qep::exchange_spec::uniform_gather), int, int>);
static_assert(!std::is_invocable_v<decltype(qep::exchange_spec::variable_gather), int>);

}  // namespace

TEST(ExchangeSpecTest, FactoriesStoreOnlyTheFieldsOfTheirKind)
{
  using kind = qep::exchange_kind;
  struct expected_spec {
    qep::exchange_spec spec;
    qep::exchange_kind kind;
    std::optional<qep::rank_index> root;
    std::optional<cudf::size_type> rows_per_rank;
  };
  for (auto const& expected : std::vector<expected_spec>{
         {qep::exchange_spec::uniform_allgather(), kind::uniform_allgather, {}, {}},
         {qep::exchange_spec::uniform_allgather(0), kind::uniform_allgather, {}, 0},
         {qep::exchange_spec::uniform_gather({.root = qep::rank_index{3}}),
          kind::uniform_gather,
          qep::rank_index{3},
          std::nullopt},
         {qep::exchange_spec::uniform_gather({.root = qep::rank_index{3}, .rows_per_rank = 1}),
          kind::uniform_gather,
          qep::rank_index{3},
          1},
         {qep::exchange_spec::variable_allgather(), kind::variable_allgather, {}, {}},
         {qep::exchange_spec::variable_gather(qep::rank_index{2}),
          kind::variable_gather,
          qep::rank_index{2},
          std::nullopt},
       }) {
    SCOPED_TRACE(static_cast<int>(expected.kind));
    EXPECT_EQ(expected.spec.kind(), expected.kind);
    EXPECT_EQ(expected.spec.root(), expected.root);
    EXPECT_EQ(expected.spec.rows_per_rank(), expected.rows_per_rank);
  }
}

TEST(ExchangeSpecTest, ComparesEveryField)
{
  auto const root_with_rows =
    qep::exchange_spec::uniform_gather({.root = qep::rank_index{0}, .rows_per_rank = 1});
  auto const root_without_rows = qep::exchange_spec::uniform_gather({.root = qep::rank_index{0}});
  EXPECT_EQ(root_with_rows,
            qep::exchange_spec::uniform_gather({.root = qep::rank_index{0}, .rows_per_rank = 1}));
  EXPECT_NE(root_with_rows,
            qep::exchange_spec::uniform_gather({.root = qep::rank_index{1}, .rows_per_rank = 1}));
  EXPECT_NE(root_with_rows, root_without_rows);
  EXPECT_NE(qep::exchange_spec::variable_gather(qep::rank_index{0}), root_without_rows);
  EXPECT_NE(qep::exchange_spec::uniform_allgather(), qep::exchange_spec::variable_allgather());
}

TEST(ExchangeSpecTest, RejectsInvalidFieldValues)
{
  EXPECT_THAT(
    [] {
      std::ignore =
        qep::exchange_spec::uniform_gather({.root = qep::rank_index{0}, .rows_per_rank = -1});
    },
    ::testing::ThrowsMessage<std::invalid_argument>(
      ::testing::HasSubstr("rows_per_rank must be non-negative")));
  EXPECT_THAT([] { std::ignore = qep::exchange_spec::uniform_allgather(-1); },
              ::testing::ThrowsMessage<std::invalid_argument>(
                ::testing::HasSubstr("rows_per_rank must be non-negative")));
}
