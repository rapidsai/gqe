#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plan the compression format of every compression unit of a load, or of every column part.

A load with automatic selection compresses every unit with every candidate, and gqe-bench records
the units and their candidates in the sweep database.

`plan-units` reads a load of the full data from that database and solves a one-hot MILP for the
format and backend of every unit under a memory budget, storing a unit uncompressed being one of
the choices. It writes a JSON plan for compression_format_plan_path with one entry per unit, which
names its row group and its uncompressed bytes, so the plan replays only on the same load.

`sample` picks a strided subset of the parquet files of every table, which loads faster than the
full data. `plan` reads a load of that subset, fits for every column part and format the bytes it
stores per uncompressed byte, scales the column parts to the row counts of the full data files, and
solves the same MILP for every column part, with one entry per column part that covers all of its
row groups. See docs/storage-aware-compression.md.
"""

import argparse
import hashlib
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

GIB = 2**30
DE, SM = "de", "sm"
NONE = "none"
# cuDF stores the offsets of a strings column in INT64 once its characters exceed this many bytes.
LARGE_STRINGS_BYTES = 2**31 - 1

# The nvCOMP type the engine compresses a cuDF element type as, following
# gqe::compression::get_optimal_nvcomp_data_type. Any other type is compressed as bytes.
NVCOMP_TYPES = {
    "INT8": "CHAR", "BOOL8": "CHAR", "UINT8": "UCHAR", "INT16": "SHORT", "UINT16": "USHORT",
    "INT32": "INT", "UINT32": "UINT", "INT64": "LONGLONG", "UINT64": "ULONGLONG",
    "DECIMAL32": "INT", "DECIMAL64": "LONGLONG", "DECIMAL128": "LONGLONG",
}


def nvcomp_type(element_type):
    if element_type.startswith(("TIMESTAMP_", "DURATION_")):
        return "INT"
    return NVCOMP_TYPES.get(element_type, "CHAR")


def positive(value):
    """Parse a finite positive number for argparse."""
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return number


def table_files(data_dir):
    """The parquet files of every table, `<data_dir>/<table>/*.parquet`, in name order."""
    tables = {d.name: sorted(d.glob("*.parquet")) for d in sorted(data_dir.iterdir()) if d.is_dir()}
    return {name: files for name, files in tables.items() if files}


def strided(files, count):
    """`count` files spread over the whole range. Tables such as lineitem are clustered by date, so
    neighbouring files hold similar values and the first files alone are not representative."""
    step = max(1, len(files) // count)
    return files[::step][:count]


def sample_files(data_dir, output_dir, fraction, minimum):
    """Link a strided `fraction` of the files of every table, at least `minimum`, into
    `<output_dir>/<table>/`. Returns {table: (sampled, total)}."""
    counts = {}
    for table, files in table_files(data_dir).items():
        chosen = strided(files, min(len(files), max(minimum, math.ceil(fraction * len(files)))))
        (output_dir / table).mkdir(parents=True, exist_ok=True)
        for path in chosen:
            (output_dir / table / path.name).symlink_to(path.resolve())
        counts[table] = (len(chosen), len(files))
    return counts


def row_counts(data_dir):
    """The rows of every table, from the parquet footers."""
    import pyarrow.parquet as pq

    return {table: sum(pq.ParquetFile(path).metadata.num_rows for path in files)
            for table, files in table_files(data_dir).items()}


def read_units(db_path, data_info_ext_id=None):
    """The units of one load in a gqe-bench sweep database.

    gqe-bench records the units of a load once per query, so the units of every table are read
    from its first gqe_table_stats row. Returns {table: rows} and one dict per unit with its
    uncompressed bytes and the compressed bytes of every candidate, a format on the backend whose
    pass compressed it.
    """
    conn = sqlite3.connect(db_path)
    data_info_ext_id = load_id(conn, data_info_ext_id)
    tables = conn.execute(
        "SELECT ts_table_name, MIN(ts_id), ts_rows FROM gqe_table_stats"
        " WHERE ts_data_info_ext_id = ? GROUP BY ts_table_name", (data_info_ext_id,)).fetchall()
    units = {}
    for table, ts_id, _ in tables:
        for unit_id, column, part, row_group, element_type, uncompressed in conn.execute(
                "SELECT us_id, us_column_name, us_column_part, us_row_group, us_element_type,"
                "       us_uncompressed_bytes"
                " FROM gqe_unit_stats WHERE us_gqe_table_stats_id = ?", (ts_id,)):
            units[unit_id] = dict(
                table=table, column=column, part=part, row_group=row_group,
                element_type=element_type, full_element_type=element_type,
                physical_type=nvcomp_type(element_type), uncompressed_bytes=uncompressed,
                full_uncompressed_bytes=uncompressed, width_ratio=1.0, candidates={})
    if not units:
        raise ValueError(f"no units for load {data_info_ext_id}")
    for unit_id, fmt, backend, compressed in conn.execute(
            "SELECT uc_unit_stats_id, uc_format, uc_backend, uc_compressed_bytes"
            " FROM gqe_unit_candidate_stats"):
        unit = units.get(unit_id)
        if unit is None:
            continue
        if backend not in (DE, SM):
            raise ValueError(f"candidate {fmt} of {unit['table']}.{unit['column']} {unit['part']}"
                             f" has backend {backend}; load with automatic selection on")
        unit["candidates"][(backend, fmt)] = compressed
    rows = {table: table_rows for table, _, table_rows in tables}
    return rows, sorted(units.values(),
                        key=lambda u: (u["table"], u["column"], u["part"], u["row_group"]))


def read_sample(db_path, data_info_ext_id=None):
    """The column parts of one load of a sample, each with the uncompressed bytes of its units and
    the compressed bytes of every candidate that all of its units have, summed over the units.
    Returns {table: rows} and one dict per column part."""
    rows, units = read_units(db_path, data_info_ext_id)
    parts, counts = {}, Counter()
    for unit in units:
        key = (unit["table"], unit["column"], unit["part"])
        part = parts.setdefault(key, dict(
            table=unit["table"], column=unit["column"], part=unit["part"],
            element_type=unit["element_type"], physical_type=unit["physical_type"], units=0,
            uncompressed_bytes=0, candidates=Counter()))
        part["units"] += 1
        part["uncompressed_bytes"] += unit["uncompressed_bytes"]
        part["candidates"].update(unit["candidates"])
        counts.update((key, candidate) for candidate in unit["candidates"])
    for key, part in parts.items():
        part["candidates"] = {candidate: compressed
                              for candidate, compressed in part["candidates"].items()
                              if counts[(key, candidate)] == part["units"]}
    return rows, list(parts.values())


def load_id(conn, data_info_ext_id):
    """The load to read, which must be named when the database holds several."""
    loads = [row[0] for row in conn.execute(
        "SELECT DISTINCT ts_data_info_ext_id FROM gqe_table_stats ORDER BY 1")]
    if data_info_ext_id is None:
        if len(loads) != 1:
            raise ValueError(f"the database holds the loads {loads}; pass --data-info-ext-id")
        return loads[0]
    return data_info_ext_id


def scale_to_full(parts, sample_rows, full_rows, num_row_groups):
    """Set the uncompressed bytes and the element type of every column part in the full load.

    A column part scales with the rows of its table. The offsets of a string column instead take the
    width that cuDF gives the full load's row groups, which hold more characters than the sampled
    ones: INT64 once a row group's characters exceed LARGE_STRINGS_BYTES, assuming every row group
    holds an equal share of them. The wider offsets hold the same values, so a format is assumed to
    store as many bytes for them, and the sampled bytes are fitted against the full width.
    """
    for part in parts:
        scale = full_rows[part["table"]] / sample_rows[part["table"]]
        part["full_uncompressed_bytes"] = part["uncompressed_bytes"] * scale
        part["full_element_type"] = part["element_type"]
        part["width_ratio"] = 1.0
    chars = {(p["table"], p["column"]): p["full_uncompressed_bytes"]
             for p in parts if p["part"] == "chars"}
    for part in parts:
        if part["part"] != "offsets":
            continue
        chars_per_row_group = chars.get((part["table"], part["column"]), 0) / num_row_groups
        is_large = chars_per_row_group > LARGE_STRINGS_BYTES
        full_type = "INT64" if is_large else "INT32"
        width, sample_width = (8 if t == "INT64" else 4 for t in (full_type, part["element_type"]))
        part["full_element_type"] = full_type
        part["physical_type"] = nvcomp_type(full_type)
        part["full_uncompressed_bytes"] = (full_rows[part["table"]] + num_row_groups) * width
        part["width_ratio"] = width / sample_width


def calibration_tables(path, sm_only=False, de_only=False):
    """The SM and engine curves of a generated calibration source,
    {(type, format): [(ratio, GiB/s)]}. The engine table of a GPU without an engine is empty, which
    only an SM-only plan accepts. A DE-only plan needs no SM curves."""
    text = path.read_text()
    sm_text, de_text = re.split(r"constexpr\b[^;{=]*\bde_points\b", text, maxsplit=1)
    pattern = re.compile(r"\{NVCOMP_TYPE_(\w+),\s*gqe::compression_format::(\w+),\s*"
                         r"([0-9.]+),\s*([0-9.]+)", re.S)
    sm, de = defaultdict(list), defaultdict(list)
    for destination, source in ((sm, sm_text), (de, de_text)):
        for type_name, fmt, ratio, throughput in pattern.findall(source):
            destination[(type_name, fmt)].append((float(ratio), float(throughput)))
    if not sm and not de_only:
        raise ValueError(f"{path} has no SM curves")
    if not de and de_only:
        raise ValueError(f"{path} has no DE curves; a DE-only plan needs a DE")
    if not de and not sm_only:
        raise ValueError(f"{path} has no engine curves; plan an SM-only load with --sm-only")
    return sm, de


def nearest(points, ratio):
    return min(points, key=lambda point: abs(point[0] - ratio))[1] if points else 0.0


def candidate_costs(part, sm, de, bandwidth):
    """Every candidate of a column part with its predicted bytes and copy-plus-decode seconds.

    A candidate is a format on a backend with a curve for the part's type, or the part stored
    uncompressed, which costs its copy alone. A format's bytes are the full part's uncompressed
    bytes times its sampled compressed-to-uncompressed ratio on that backend.
    """
    u = part["full_uncompressed_bytes"]
    costs = {(NONE, NONE): dict(backend=None, format=NONE, coefficient=1.0, bytes=u,
                                time_s=u / GIB / bandwidth)}
    for (backend, fmt), compressed in part["candidates"].items():
        coefficient = compressed / (part["uncompressed_bytes"] * part["width_ratio"])
        ratio = 1 / coefficient
        points = (de if backend == DE else sm).get((part["physical_type"], fmt))
        if not points or ratio <= 1:
            continue
        throughput = nearest(points, ratio)
        costs[(backend, fmt)] = dict(
            backend=backend, format=fmt, coefficient=coefficient, bytes=coefficient * u,
            time_s=coefficient * u / GIB / bandwidth + u / GIB / throughput)
    return costs


def solve(parts, sm, de, bandwidth, advantage, budget_gib, sm_only=False, de_only=False):
    """Pick one candidate per unit or column part with the least total time inside the storage
    budget.

    An SM candidate must beat the cheapest engine candidate of its part by more than the advantage,
    as automatic selection requires; a part without an engine candidate is not gated. An SM-only
    plan drops every DE candidate, so each part chooses among SM formats and uncompressed. A
    DE-only plan drops every SM candidate, so each part chooses among DE formats and
    uncompressed, and the gate does not apply.
    """
    from highspy import Highs, HighsModelStatus

    choices, by_part = [], []
    for index, part in enumerate(parts):
        costs = candidate_costs(part, sm, de, bandwidth)
        if sm_only:
            costs = {key: cost for key, cost in costs.items() if cost["backend"] != DE}
        if de_only:
            costs = {key: cost for key, cost in costs.items() if cost["backend"] != SM}
        engine = [cost["time_s"] for (backend, _), cost in costs.items() if backend == DE]
        de_time_s = min(engine, default=math.inf)
        indexes = []
        for (backend, _), cost in sorted(costs.items()):
            if backend == SM and engine and de_time_s / cost["time_s"] <= advantage:
                continue
            indexes.append(len(choices))
            choices.append({**cost, "part": index})
        by_part.append(indexes)
    model = Highs()
    model.setOptionValue("output_flag", False)
    model.setOptionValue("mip_rel_gap", 0.0)
    variables = model.addBinaries(len(choices), obj=[c["time_s"] * 1e6 for c in choices])
    for indexes in by_part:
        model.addConstr(sum(variables[index] for index in indexes) == 1)
    model.addConstr(sum(c["bytes"] / GIB * variables[i] for i, c in enumerate(choices))
                    <= budget_gib)
    model.minimize()
    if model.getModelStatus() != HighsModelStatus.kOptimal:
        raise ValueError(f"MILP did not find an optimal plan: {model.getModelStatus()}")
    values = model.val(variables)
    selected = {c["part"]: c for i, c in enumerate(choices) if values[i] > .5}
    if len(selected) != len(by_part):
        raise RuntimeError("MILP did not select exactly one format per column part")
    return selected, len(choices), model.getObjectiveValue() / 1e6


def file_hash(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def run_sample(args):
    counts = sample_files(args.data_dir, args.output_dir, args.fraction, args.min_files)
    for table, (sampled, total) in sorted(counts.items()):
        print(f"{table}: {sampled} of {total} files")


def run_plan(args):
    sm, de = calibration_tables(args.calibration_source, args.sm_only, args.de_only)
    sample_rows, parts = read_sample(args.sample_db, args.data_info_ext_id)
    full_rows = row_counts(args.data_dir)
    missing = sorted(set(sample_rows) - set(full_rows))
    if missing:
        raise ValueError(f"no data files for the sampled tables {missing}")
    scale_to_full(parts, sample_rows, full_rows, args.num_row_groups)
    plan_and_write(args, parts, sm, de, args.sample_db, dict(
        method="file sample plus one-hot MILP per column part",
        column_parts=len(parts), sample_rows=sample_rows, full_rows=full_rows,
        num_row_groups=args.num_row_groups, data_dir=str(args.data_dir)))


def run_plan_units(args):
    sm, de = calibration_tables(args.calibration_source, args.sm_only, args.de_only)
    _, units = read_units(args.load_db, args.data_info_ext_id)
    plan_and_write(args, units, sm, de, args.load_db,
                   dict(method="one-hot MILP per unit", units=len(units)))


def plan_and_write(args, parts, sm, de, database, description):
    """Solve the MILP over `parts`, column parts or units read from `database`, and write the plan,
    the coefficients and the report into the output directory. An entry of a unit names its row
    group and its uncompressed bytes."""
    selected, count, objective = solve(
        parts, sm, de, args.bandwidth_gibps, args.advantage, args.pool_gib - args.reserve_gib,
        sm_only=args.sm_only, de_only=args.de_only)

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
    report = dict(
        **description, sm_only=args.sm_only, de_only=args.de_only,
        advantage_gate=args.advantage, bandwidth_GiBps=args.bandwidth_gibps,
        pool_GiB=args.pool_gib, reserve_GiB=args.reserve_gib,
        budget_GiB=args.pool_gib - args.reserve_gib, binary_variables=count,
        uncompressed_footprint_GiB=sum(p["full_uncompressed_bytes"] for p in parts) / GIB,
        predicted_footprint_GiB=sum(c["bytes"] for _, c in planned) / GIB,
        predicted_cost_model_s=objective,
        selected_format_counts=dict(Counter(
            f'{c["backend"]}:{c["format"]}' if c["backend"] else NONE for _, c in planned)),
        inputs=dict(database=file_hash(database),
                    calibration_source=file_hash(args.calibration_source)))
    (args.output_dir / "plan_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def add_milp_arguments(parser):
    parser.add_argument("--calibration-source", type=Path, required=True,
                        help="src/optimizer/calibration_tables_<gpu>.cpp")
    parser.add_argument("--bandwidth-gibps", type=positive, required=True)
    parser.add_argument("--advantage", type=positive, required=True,
                        help="SM advantage, the profile's sm_advantage to agree with the runtime")
    backends = parser.add_mutually_exclusive_group()
    backends.add_argument("--sm-only", action="store_true",
                          help="plan a load with decompression_backend=sm, without DE "
                               "candidates")
    backends.add_argument("--de-only", action="store_true",
                          help="plan a load with decompression_backend=de, without SM candidates")
    parser.add_argument("--pool-gib", type=positive, required=True)
    parser.add_argument("--reserve-gib", type=positive, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    sample = commands.add_parser("sample", help="link a strided sample of the data files")
    sample.add_argument("--data-dir", type=Path, required=True, help="<table>/*.parquet")
    sample.add_argument("--output-dir", type=Path, required=True)
    sample.add_argument("--fraction", type=positive, default=.1,
                        help="fraction of the files of every table (default %(default)s)")
    sample.add_argument("--min-files", type=int, default=1,
                        help="files of every table at least (default %(default)s)")
    sample.set_defaults(run=run_sample)

    units = commands.add_parser("plan-units", help="plan every unit from a load of the full data")
    units.add_argument("--load-db", type=Path, required=True,
                       help="gqe-bench sweep database of a load of the full data")
    units.add_argument("--data-info-ext-id", type=int,
                       help="the load in --load-db, if it holds several")
    add_milp_arguments(units)
    units.set_defaults(run=run_plan_units)

    plan = commands.add_parser("plan", help="plan every column part from a sample load")
    plan.add_argument("--sample-db", type=Path, required=True,
                      help="gqe-bench sweep database of a load of the sample")
    plan.add_argument("--data-info-ext-id", type=int,
                      help="the load in --sample-db, if it holds several")
    plan.add_argument("--data-dir", type=Path, required=True,
                      help="the full data files, <table>/*.parquet, for their row counts")
    plan.add_argument("--num-row-groups", type=int, required=True,
                      help="row groups of every table in the full load, for the width of offsets")
    add_milp_arguments(plan)
    plan.set_defaults(run=run_plan)

    args = parser.parse_args()
    if args.command == "sample" and args.fraction > 1:
        parser.error("--fraction must be at most 1")
    if args.command != "sample" and args.reserve_gib >= args.pool_gib:
        parser.error("--reserve-gib must be smaller than --pool-gib")
    try:
        args.run(args)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
