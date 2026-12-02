#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plan the compression format of every unit or column part for pipelined copies and decoding.

sample_milp.py charges every unit its copy plus its decode time, as if the copies, the DE and the
SMs ran one after another. They run concurrently, so a scan takes as long as the busiest of them.
This planner minimizes

  max(C, D_DE, mu * D_SM)

with C the total copy time and D_DE and D_SM the total decode time on the DE and on the SMs, all
summed over the units of the plan at the profile's bandwidth and decode throughputs. A variable t
with t >= C, t >= D_DE and t >= mu * D_SM stands in for the max, which the minimization holds at
equality, so the problem stays linear.

The SMs also run the query kernels, so the SM term stands for the SMs' busy time D_SM + K, with K
the time of the query kernels:

  f  = D_SM / (D_SM + K)   the share of SM busy time spent decoding, measured on a reference plan
  mu = 1 / f               so that mu * D_SM = D_SM + K on that plan

On other plans, mu * D_SM scales K with D_SM. f is a ratio of totals over a workload; TPC-H at
SF1000 on GB200 spends 18-25 % of SM busy time decoding, hence mu = 4 by default.

Unlike sample_milp.py, there is no SM advantage gate: a replayed plan stores its formats without
the gate. The inputs, `plan-units` and `plan`, and the outputs are those of sample_milp.py, and so
is the plan format; the report adds the predicted copy and decode times. See
docs/storage-aware-compression.md.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import sample_milp as milp
from sample_milp import DE, GIB, NONE, SM


def resource_costs(part, sm, de, bandwidth, sm_only=False, de_only=False):
    """The candidates of a part, as sample_milp.candidate_costs, with their copy and decode time
    apart: the copy of the stored bytes, and the decode of the uncompressed bytes at the throughput
    of the format's curve."""
    u = part["full_uncompressed_bytes"]
    costs = {}
    for key, cost in sorted(milp.candidate_costs(part, sm, de, bandwidth).items()):
        backend, fmt = key
        if (sm_only and backend == DE) or (de_only and backend == SM):
            continue
        decode_s = 0.0
        if cost["backend"]:
            points = (de if backend == DE else sm)[(part["physical_type"], fmt)]
            decode_s = u / GIB / milp.nearest(points, 1 / cost["coefficient"])
        costs[key] = {**cost, "copy_s": cost["coefficient"] * u / GIB / bandwidth,
                      "decode_s": decode_s}
    return costs


def solve(parts, sm, de, bandwidth, budget_gib, sm_factor, mip_rel_gap=0.0, time_limit=None,
          sm_only=False, de_only=False):
    """Pick one candidate per unit or column part that minimizes max(C, D_DE, mu * D_SM) inside the
    storage budget. Returns the choice per part, the number of binary variables and the max."""
    from highspy import Highs, HighsModelStatus

    choices, by_part = [], []
    for index, part in enumerate(parts):
        indexes = []
        for cost in resource_costs(part, sm, de, bandwidth, sm_only, de_only).values():
            indexes.append(len(choices))
            choices.append({**cost, "part": index})
        by_part.append(indexes)

    model = Highs()
    model.setOptionValue("output_flag", False)
    model.setOptionValue("mip_rel_gap", mip_rel_gap)
    if time_limit is not None:
        model.setOptionValue("time_limit", time_limit)
    # Times in microseconds keep the coefficients well scaled.
    variables = model.addBinaries(len(choices), obj=[0.0] * len(choices))
    bound = model.addVariable(lb=0, obj=1.0)
    for key, backend, factor in (("copy_s", None, 1.0), ("decode_s", DE, 1.0),
                                 ("decode_s", SM, sm_factor)):
        model.addConstr(bound >= sum(
            factor * c[key] * 1e6 * variables[i] for i, c in enumerate(choices)
            if c[key] > 0 and (backend is None or c["backend"] == backend)))
    for indexes in by_part:
        model.addConstr(sum(variables[index] for index in indexes) == 1)
    model.addConstr(sum(c["bytes"] / GIB * variables[i] for i, c in enumerate(choices))
                    <= budget_gib)
    model.minimize()
    status = model.getModelStatus()
    if status == HighsModelStatus.kTimeLimit:
        print(f"time limit: MIP gap {model.getInfo().mip_gap:.2e}")
    elif status != HighsModelStatus.kOptimal:
        raise ValueError(f"MILP did not find an optimal plan: {status}")
    values = model.val(variables)
    selected = {c["part"]: c for i, c in enumerate(choices) if values[i] > .5}
    if len(selected) != len(by_part):
        raise RuntimeError("MILP did not select exactly one format per column part")
    return selected, len(choices), model.getObjectiveValue() / 1e6


def plan_and_write(args, parts, sm, de, database, description):
    """Solve over `parts`, column parts or units read from `database`, and write the plan, the
    coefficients and the report into the output directory, as sample_milp.py does."""
    selected, count, bound_s = solve(
        parts, sm, de, args.bandwidth_gibps, args.pool_gib - args.reserve_gib, args.sm_factor,
        args.mip_rel_gap, args.time_limit, args.sm_only, args.de_only)

    def entry(part, choice):
        unit = ({"row_group": part["row_group"], "uncompressed_size": part["uncompressed_bytes"]}
                if "row_group" in part else {})
        return dict(table=part["table"], column=part["column"], part=part["part"], **unit,
                    format=choice["format"],
                    **({"backend": choice["backend"]} if choice["backend"] else {}))

    planned = [(parts[index], choice) for index, choice in sorted(selected.items())]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plan = {"units": [entry(p, c) for p, c in planned]}
    (args.output_dir / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    coefficients = [dict(table=p["table"], column=p["column"], part=p["part"],
                         **({"row_group": p["row_group"]} if "row_group" in p else {}),
                         element_type=p["element_type"], full_element_type=p["full_element_type"],
                         format=fmt, backend=backend,
                         uncompressed_bytes=p["uncompressed_bytes"], compressed_bytes=compressed,
                         full_uncompressed_bytes=p["full_uncompressed_bytes"])
                    for p in parts
                    for (backend, fmt), compressed in sorted(p["candidates"].items())]
    (args.output_dir / "coefficients.json").write_text(json.dumps(coefficients, indent=1) + "\n")

    def total(key, backend=...):
        return sum(c[key] for _, c in planned if backend is ... or c["backend"] == backend)

    report = dict(
        **description, objective="max(C, D_DE, sm_factor * D_SM)", sm_factor=args.sm_factor,
        sm_only=args.sm_only, de_only=args.de_only, bandwidth_GiBps=args.bandwidth_gibps,
        pool_GiB=args.pool_gib, reserve_GiB=args.reserve_gib,
        budget_GiB=args.pool_gib - args.reserve_gib, mip_rel_gap=args.mip_rel_gap,
        binary_variables=count,
        uncompressed_footprint_GiB=sum(p["full_uncompressed_bytes"] for p in parts) / GIB,
        predicted_footprint_GiB=total("bytes") / GIB, predicted_bound_s=bound_s,
        predicted_copy_s=total("copy_s"), predicted_de_decode_s=total("decode_s", DE),
        predicted_sm_decode_s=total("decode_s", SM),
        selected_format_counts=dict(Counter(
            f'{c["backend"]}:{c["format"]}' if c["backend"] else NONE for _, c in planned)),
        inputs=dict(database=milp.file_hash(database),
                    calibration_source=milp.file_hash(args.calibration_source)))
    (args.output_dir / "plan_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def run_plan_units(args):
    sm, de = milp.calibration_tables(args.calibration_source, args.sm_only, args.de_only)
    _, units = milp.read_units(args.load_db, args.data_info_ext_id)
    plan_and_write(args, units, sm, de, args.load_db,
                   dict(method="pipelined MILP per unit", units=len(units)))


def run_plan(args):
    sm, de = milp.calibration_tables(args.calibration_source, args.sm_only, args.de_only)
    sample_rows, parts = milp.read_sample(args.sample_db, args.data_info_ext_id)
    full_rows = milp.row_counts(args.data_dir)
    missing = sorted(set(sample_rows) - set(full_rows))
    if missing:
        raise ValueError(f"no data files for the sampled tables {missing}")
    milp.scale_to_full(parts, sample_rows, full_rows, args.num_row_groups)
    plan_and_write(args, parts, sm, de, args.sample_db, dict(
        method="file sample plus pipelined MILP per column part",
        column_parts=len(parts), sample_rows=sample_rows, full_rows=full_rows,
        num_row_groups=args.num_row_groups, data_dir=str(args.data_dir)))


def add_arguments(parser):
    parser.add_argument("--data-info-ext-id", type=int,
                        help="the load in the database, if it holds several")
    parser.add_argument("--calibration-source", type=Path, required=True,
                        help="src/optimizer/calibration_tables_<gpu>.cpp")
    parser.add_argument("--bandwidth-gibps", type=milp.positive, required=True)
    parser.add_argument("--sm-factor", type=milp.positive, default=4.0,
                        help="mu = 1 / f, with f the share of SM busy time spent decoding, so "
                             "that mu * D_SM stands for the SMs' busy time with the query "
                             "kernels (default %(default)s)")
    backends = parser.add_mutually_exclusive_group()
    backends.add_argument("--sm-only", action="store_true",
                          help="plan a load with decompression_backend=sm, without DE candidates")
    backends.add_argument("--de-only", action="store_true",
                          help="plan a load with decompression_backend=de, without SM candidates")
    parser.add_argument("--pool-gib", type=milp.positive, required=True)
    parser.add_argument("--reserve-gib", type=milp.positive, required=True)
    parser.add_argument("--mip-rel-gap", type=float, default=0.0,
                        help="relative MIP gap at which the solver stops (default %(default)s)")
    parser.add_argument("--time-limit", type=milp.positive,
                        help="seconds after which the solver stops with its best plan")
    parser.add_argument("--output-dir", type=Path, required=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    units = commands.add_parser("plan-units", help="plan every unit from a load of the full data")
    units.add_argument("--load-db", type=Path, required=True,
                       help="gqe-bench sweep database of a load of the full data")
    add_arguments(units)
    units.set_defaults(run=run_plan_units)

    plan = commands.add_parser("plan", help="plan every column part from a sample load")
    plan.add_argument("--sample-db", type=Path, required=True,
                      help="gqe-bench sweep database of a load of the sample")
    plan.add_argument("--data-dir", type=Path, required=True,
                      help="the full data files, <table>/*.parquet, for their row counts")
    plan.add_argument("--num-row-groups", type=int, required=True,
                      help="row groups of every table in the full load, for the width of offsets")
    add_arguments(plan)
    plan.set_defaults(run=run_plan)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
