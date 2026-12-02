#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plan the compression format of every column part as GOLAP does, decoded on the SMs.

GOLAP (Boeschen et al., "GOLAP: A GPU-in-data-path architecture for high-speed OLAP", PACMMOD 2024,
DOI 10.1145/3698812) stores every column in one compression scheme, decompressed on the SMs as it
streams to the GPU. It picks a column's scheme by compressing a sample of the column with every
available scheme and keeping the best for one of two objectives: the best compression ratio, or the
fastest decompression of the streamed scan. This planner makes the same choice for every column
part, among the SM formats of automatic selection, without a memory budget and without weighing
the column parts against each other:

  ratio  the format that stores the column part in the fewest bytes (GOLAP's ratio objective)
  scan   the format with the least max(copy, decode) of the column part, at --bandwidth-gibps and
         the SM decode throughput of --calibration-source; copies and decoding overlap, as in
         GOLAP's pipelined scan (GOLAP's speed objective)

Storing a column part uncompressed is a candidate too, which the planner keeps when no format stores
fewer bytes (ratio) or scans faster (scan).

It reads a load in a gqe-bench sweep database that compressed every unit with every SM candidate,
as a load with automatic selection does, of the full data or of a sample. A format is a candidate
of a column part only if every unit of the part has it. The plan has one entry per column part,
without a row group, so it replays on any row group layout of the same tables. Replay it with
decompression_backend=sm. See docs/storage-aware-compression.md.

Unlike GOLAP, the planner keeps GQE's compression chunk size, which GOLAP tunes per column, and
has only the SM formats of automatic selection (not Deflate, GDeflate or ZSTD).
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import sample_milp as milp
from sample_milp import GIB, NONE, SM

OBJECTIVES = ("ratio", "scan")


def column_parts(units):
    """The units of every column part, {(table, column, part): units}."""
    parts = {}
    for unit in units:
        parts.setdefault((unit["table"], unit["column"], unit["part"]), []).append(unit)
    return parts


def candidates(part_units, sm=None, bandwidth=None):
    """The candidates of a column part, {format: (stored bytes, copy seconds, decode seconds)}.

    A format is a candidate if every unit has it on the SMs; uncompressed always is. Times are only
    computed when `sm` and `bandwidth` are given, and the decode time only for a format whose type
    has a calibration curve; it is None otherwise.
    """
    uncompressed = sum(u["uncompressed_bytes"] for u in part_units)
    timed = sm is not None and bandwidth is not None
    out = {
        NONE: (
            uncompressed,
            uncompressed / GIB / bandwidth if timed else None,
            0.0 if timed else None,
        )
    }
    formats = set.intersection(*[{f for (b, f) in u["candidates"] if b == SM} for u in part_units])
    physical_type = part_units[0]["physical_type"]
    for fmt in sorted(formats):
        stored = sum(u["candidates"][(SM, fmt)] for u in part_units)
        if not timed:
            out[fmt] = (stored, None, None)
            continue
        points = sm.get((physical_type, fmt))
        decode_s = (
            uncompressed / GIB / milp.nearest(points, uncompressed / stored) if points else None
        )
        out[fmt] = (stored, stored / GIB / bandwidth, decode_s)
    return out


def choose(options, objective):
    """The format of a column part for `objective`; ties go to the format named first. The scan
    objective only considers formats with a decode time."""
    if objective == "ratio":
        return min(sorted(options), key=lambda f: options[f][0])
    timed = [f for f in sorted(options) if options[f][2] is not None]
    return min(timed, key=lambda f: max(options[f][1], options[f][2]))


def plan(units, objective, sm=None, bandwidth=None):
    """One entry per column part, with its format, stored bytes and times."""
    if objective == "scan" and (sm is None or bandwidth is None):
        raise ValueError("the scan objective needs --calibration-source and --bandwidth-gibps")
    planned = []
    for (table, column, part), part_units in sorted(column_parts(units).items()):
        options = candidates(part_units, sm, bandwidth)
        fmt = choose(options, objective)
        stored, copy_s, decode_s = options[fmt]
        planned.append(
            {
                "table": table,
                "column": column,
                "part": part,
                "format": fmt,
                "stored": stored,
                "uncompressed": sum(u["uncompressed_bytes"] for u in part_units),
                "copy_s": copy_s,
                "decode_s": decode_s,
            }
        )
    return planned


def plan_entry(entry):
    """The plan file's entry of a planned column part; an uncompressed part names no backend."""
    out = {key: entry[key] for key in ("table", "column", "part", "format")}
    if entry["format"] != NONE:
        out["backend"] = SM
    return out


def plan_report(planned, units, args, timed):
    """The report of a plan: its formats and predicted bytes, and its times if `timed`."""
    stored = sum(e["stored"] for e in planned)
    uncompressed = sum(e["uncompressed"] for e in planned)
    best = "compression ratio" if args.objective == "ratio" else "max(copy, decode)"
    formats = Counter(f"{SM}:{e['format']}" if e["format"] != NONE else NONE for e in planned)
    report = {
        "method": f"GOLAP: per column part, the SM format with the best {best}",
        "objective": args.objective,
        "column_parts": len(planned),
        "units": len(units),
        "selected_format_counts": dict(formats),
        "uncompressed_footprint_GiB": uncompressed / GIB,
        "predicted_footprint_GiB": stored / GIB,
        "predicted_ratio": uncompressed / stored,
    }
    inputs = {"database": milp.file_hash(args.load_db)}
    if timed:
        decode = [e["decode_s"] for e in planned]
        report["bandwidth_GiBps"] = args.bandwidth_gibps
        report["predicted_copy_s"] = sum(e["copy_s"] for e in planned)
        report["predicted_sm_decode_s"] = None if None in decode else sum(decode)
        inputs["calibration_source"] = milp.file_hash(args.calibration_source)
    report["inputs"] = inputs
    return report


def run(args):
    sm = bandwidth = None
    if args.calibration_source is not None:
        sm, _ = milp.calibration_tables(args.calibration_source, sm_only=True)
        bandwidth = args.bandwidth_gibps
    _, units = milp.read_units(args.load_db, args.data_info_ext_id)
    planned = plan(units, args.objective, sm, bandwidth)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "plan.json").write_text(
        json.dumps({"units": [plan_entry(e) for e in planned]}, indent=1) + "\n"
    )
    report = plan_report(planned, units, args, timed=sm is not None)
    (args.output_dir / "plan_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--load-db",
        type=Path,
        required=True,
        help="gqe-bench sweep database of a load with automatic selection",
    )
    parser.add_argument(
        "--data-info-ext-id", type=int, help="the load in --load-db, if it holds several"
    )
    parser.add_argument(
        "--objective",
        choices=OBJECTIVES,
        default="ratio",
        help="GOLAP's objective (default %(default)s)",
    )
    parser.add_argument(
        "--calibration-source",
        type=Path,
        help="src/optimizer/calibration_tables_<gpu>.cpp; needed by --objective "
        "scan, and reports the predicted times with ratio",
    )
    parser.add_argument(
        "--bandwidth-gibps",
        type=milp.positive,
        help="host-to-device copy bandwidth; needed with --calibration-source",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if (args.calibration_source is None) != (args.bandwidth_gibps is None):
        parser.error("--calibration-source and --bandwidth-gibps go together")
    try:
        run(args)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
