/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights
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

#include <gqe/utility/tpch.hpp>

#include <gqe/catalog.hpp>

namespace gqe::utility {

namespace tpch {

std::unordered_map<std::string, gqe::utility::table_definition> table_definitions(
  gqe::optimization_parameters const& opt_params) noexcept
{
  auto const use_opt_type_for_single_char_col = opt_params.use_opt_type_for_single_char_col;
  // A single-character column is stored as one byte and reported as a string (CHAR(1)), or is a
  // plain string column if the optimized type is off.
  auto const single_char_column = [&](std::string const& name) {
    return use_opt_type_for_single_char_col
             ? gqe::column_traits{name, char_type, gqe::logical_column_type::single_char}
             : gqe::column_traits{name, string_type};
  };
  // TPC-H's largest decimal column is DECIMAL(15, 2), which fits in DECIMAL64.
  auto const decimal_type = opt_params.decimal_type == gqe::decimal_type::decimal
                              ? cudf::data_type(cudf::type_id::DECIMAL64, numeric::scale_type(-2))
                              : cudf::data_type(cudf::type_id::FLOAT64);

  return {{"part",
           {
             {
               {"p_partkey", identifier_type},
               {"p_name", string_type},
               {"p_mfgr", string_type},
               {"p_brand", string_type},
               {"p_type", string_type},
               {"p_size", integer_type},
               {"p_container", string_type}
               // {"p_retailprice", decimal_type},
               // {"p_comment", string_type}
             },
             {{"p_partkey"}}  // PRIMARY KEY (p_partkey)
           }},
          {"supplier",
           {
             {{"s_suppkey", identifier_type},
              {"s_name", string_type},
              {"s_address", string_type},
              {"s_nationkey", identifier_type},
              {"s_phone", string_type},
              {"s_acctbal", decimal_type},
              {"s_comment", string_type}},
             {{"s_suppkey"}}  // PRIMARY KEY (s_suppkey)
           }},
          {"partsupp",
           {
             {
               {"ps_partkey", identifier_type},
               {"ps_suppkey", identifier_type},
               {"ps_availqty", integer_type},
               {"ps_supplycost", decimal_type},
               // {"ps_comment", string_type}
             },
             {{"ps_partkey", "ps_suppkey"}}  // PRIMARY KEY (ps_partkey, ps_suppkey)
           }},
          {"customer",
           {
             {{"c_custkey", identifier_type},
              {"c_name", string_type},
              {"c_address", string_type},
              {"c_nationkey", identifier_type},
              {"c_phone", string_type},
              {"c_acctbal", decimal_type},
              {"c_mktsegment", string_type},
              {"c_comment", string_type}},
             {{"c_custkey"}}  // PRIMARY KEY (c_custkey)
           }},
          {"orders",
           {
             {{"o_orderkey", identifier_type},
              {"o_custkey", identifier_type},
              single_char_column("o_orderstatus"),
              {"o_totalprice", decimal_type},
              {"o_orderdate", date_type},
              {"o_orderpriority", string_type},
              // {"o_clerk", string_type},
              {"o_shippriority", integer_type},
              {"o_comment", string_type}},
             {{"o_orderkey"}}  // PRIMARY KEY (o_orderkey)
           }},
          {"lineitem",
           {
             {
               {"l_orderkey", identifier_type},
               {"l_partkey", identifier_type},
               {"l_suppkey", identifier_type},
               {"l_linenumber", integer_type},
               {"l_quantity", decimal_type},
               {"l_extendedprice", decimal_type},
               {"l_discount", decimal_type},
               {"l_tax", decimal_type},
               single_char_column("l_returnflag"),
               single_char_column("l_linestatus"),
               {"l_shipdate", date_type},
               {"l_commitdate", date_type},
               {"l_receiptdate", date_type},
               {"l_shipinstruct", string_type},
               {"l_shipmode", string_type},
               // {"l_comment", string_type}
             },
             {{"l_orderkey", "l_linenumber"}}  // PRIMARY KEY (l_orderkey, l_linenumber)
           }},
          {"nation",
           {
             {
               {"n_nationkey", identifier_type},
               {"n_name", string_type},
               {"n_regionkey", identifier_type},
               // {"n_comment", string_type}
             },
             {{"n_nationkey"}}  // PRIMARY KEY (n_nationkey)
           }},
          {"region",
           {
             {
               {"r_regionkey", identifier_type}, {"r_name", string_type},
               // {"r_comment", string_type}
             },
             {{"r_regionkey"}}  // PRIMARY KEY (r_regionkey)
           }}};
}

}  // namespace tpch
}  // namespace gqe::utility
