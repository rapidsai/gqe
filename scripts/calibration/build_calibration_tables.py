#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build src/optimizer/calibration_tables_<profile>.cpp, the calibration profile of one GPU.

Reads the `cr_tp.db3` that `gqe-decompression-report` (gqe-bench) writes and derives, in SQL:

  SM table         p50 SM decode throughput by physical type, format and compression ratio
  engine table     p50 decode throughput of the --de-formats on the decompression engine
  bandwidth        total bytes over total time of the large host-to-device copies
  SM advantage     p25 over the measured buffers of T_DE / T_SM

The inputs are the tables `raw_samples` (one row per buffer, format, backend and repetition),
`h2d_transfers` (one row per host-to-device copy) and `run_info` (the GPU, hosts, dates, GQE
revision and zone map partition size of the runs), which name the GPU and fill the header. Pass
several databases when formats were measured in separate runs. The quantiles use SQLite's
`percentile_cont`, which the GQE build container has.

See docs/tuning/automatic-compression-calibration.md for the definitions, for adding a GPU and for
a GPU without a decompression engine (--sm-only).

Usage:
  scripts/calibration/build_calibration_tables.py cr_tp.db3 --profile gb300

The profile name is the only required option; every other one has a default.
"""
from __future__ import annotations

import argparse
import re
import sqlite3
import sys
import textwrap
from pathlib import Path

PHYSICAL_TYPES = ("CHAR", "INT", "LONGLONG")
# The candidates of automatic selection, automatic_sm_formats and automatic_de_formats in
# include/gqe/optimizer/compression_cost_model.hpp, so a profile has a curve for every one measured.
DEFAULT_SM_FORMATS = ("ans", "bitcomp", "bitpacking", "cascaded", "lz4", "snappy")
DEFAULT_DE_FORMATS = ("lz4", "snappy")
DE_BACKEND = "de"
SM_BACKEND = "sm"
# The columns that name one measured buffer. A double and a decimal sweep measure the same column
# as two buffers.
BUFFER_KEY = 'source_table, "column", decimal_type, column_part'
VOID_STATUSES = ("overlapping_ranges",)
GIB = 2**30
COLUMN_LIMIT = 100  # .clang-format column limit, so regenerating is idempotent

LICENSE_HEADER = """\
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
 */"""


def sql_list(values: tuple[str, ...]) -> str:
    """A SQL list of string literals, for an IN clause."""
    return ", ".join(f"'{value}'" for value in values)


def require_percentile_cont(conn: sqlite3.Connection) -> None:
    """Exit when this SQLite has no percentile_cont, which the quantiles below are computed with."""
    try:
        conn.execute("SELECT percentile_cont(1, 0.5)").fetchone()
    except sqlite3.OperationalError:
        sys.exit(
            f"SQLite {sqlite3.sqlite_version} has no percentile_cont. Run the script with the "
            "Python of the GQE build container, whose SQLite has it."
        )


def open_database(databases: list[Path]) -> sqlite3.Connection:
    """An in-memory database holding the union of the tables of every input database."""
    # uri=True so the read-only "file:" names below are parsed as URIs.
    conn = sqlite3.connect(":memory:", uri=True)
    for position, path in enumerate(databases):
        if not path.is_file():
            sys.exit(f"{path} does not exist")
        conn.execute(f"ATTACH DATABASE ? AS input{position}", (f"file:{path}?mode=ro",))
    for table in ("raw_samples", "h2d_transfers"):
        selects = " UNION ALL ".join(
            f"SELECT * FROM input{position}.{table}" for position in range(len(databases))
        )
        try:
            conn.execute(f"CREATE TEMP TABLE {table} AS {selects}")
        except sqlite3.OperationalError as error:
            sys.exit(f"{', '.join(map(str, databases))} is not a cr_tp.db3 ({error})")
    return conn


def read_run_info(conn: sqlite3.Connection, database_count: int) -> dict[str, str] | None:
    """The conditions of the runs merged over the input databases, or None when one of them has no
    run_info table because an older gqe-decompression-report wrote it."""
    rows = []
    for position in range(database_count):
        try:
            rows += conn.execute(
                "SELECT gpu_name, hostnames, first_date, last_date, gqe_revisions, "
                f"zone_map_partition_sizes FROM input{position}.run_info"
            ).fetchall()
        except sqlite3.OperationalError:
            return None
    gpu_names = sorted({row[0] for row in rows})
    if len(gpu_names) != 1:
        sys.exit(f"the databases must measure one GPU, but they name {gpu_names or 'none'}")

    def merged(column: int, key=None) -> str:
        values = {value.strip() for row in rows for value in row[column].split(",")}
        return ", ".join(sorted(values - {""}, key=key))

    return {
        "gpu_name": gpu_names[0],
        "hostnames": merged(1),
        "first_date": min(row[2] for row in rows),
        "last_date": max(row[3] for row in rows),
        "gqe_revisions": merged(4),
        "zone_map_partition_sizes": merged(5, key=int),
    }


def describe(
    calibrated_on: str,
    run_info: dict[str, str] | None,
    measured_samples: int,
    min_bytes: float,
    note: str | None,
) -> str:
    """What was measured, for the header: the GPU, and the conditions of the runs when known."""
    method = (
        f"p50 of one NVTX range per decompressed buffer of at least {min_bytes / 1e6:g} MB, "
        f"{measured_samples} measured samples per point"
    )
    if run_info is None:
        description = f"{calibrated_on} measurements: {method}"
    else:
        dates = run_info["first_date"]
        if run_info["last_date"] != dates:
            dates += f" to {run_info['last_date']}"
        description = (
            f"{calibrated_on} measurements on {run_info['hostnames']}, {dates}, "
            f"gqe {run_info['gqe_revisions'] or 'unknown'}: {method}, "
            f"zone_map_partition_size {run_info['zone_map_partition_sizes']}"
        )
    return f"{description}, {note}" if note else description


def check_runs_are_valid(conn: sqlite3.Connection) -> None:
    """Exit when no sample was measured or a run's per-buffer attribution does not hold."""
    if conn.execute("SELECT COUNT(*) FROM raw_samples").fetchone()[0] == 0:
        sys.exit("the database has no raw samples")
    void = conn.execute(
        f"SELECT DISTINCT decode_status FROM raw_samples WHERE decode_status IN "
        f"({sql_list(VOID_STATUSES)})"
    ).fetchall()
    if void:
        sys.exit(
            f"the run has {sorted(row[0] for row in void)} rows, so the per-buffer attribution is "
            "not valid and the run is void"
        )


def create_decoded_samples_view(conn: sqlite3.Connection, min_bytes: float) -> None:
    """The view `decoded_samples` of the samples that can be calibrated.

    A sample qualifies when it decoded, its buffer has at least `min_bytes` and it compressed.
    """
    # A view cannot take bound parameters, so min_bytes is inlined as a float literal.
    conn.execute(
        f"""
        CREATE TEMP VIEW decoded_samples AS
        SELECT nvcomp_physical_type AS physical_type, format, backend,
               ROUND(measured_ratio, 4) AS ratio, throughput_GiBps AS throughput,
               compressed_bytes, uncompressed_bytes, {BUFFER_KEY}
        FROM raw_samples
        WHERE throughput_GiBps IS NOT NULL
          AND nvcomp_physical_type IN ({sql_list(PHYSICAL_TYPES)})
          AND compressed_bytes < uncompressed_bytes
          AND uncompressed_bytes >= {float(min_bytes)!r}"""
    )


def read_points(conn: sqlite3.Connection, where: str, min_samples: int) -> list[tuple]:
    """The (physical type, format, ratio, p50) buckets of the samples matching `where`."""
    return conn.execute(
        f"""
        SELECT physical_type, format, ratio, percentile_cont(throughput, 0.5)
        FROM decoded_samples
        WHERE {where}
        GROUP BY physical_type, format, ratio
        HAVING COUNT(*) >= ?""",
        (min_samples,),
    ).fetchall()


def sm_where(sm_formats: tuple[str, ...], engine_formats: tuple[str, ...]) -> str:
    """The SM samples of the given formats.

    A format only the SMs decode, such as ANS, is measured on the `auto` or the `sm` backend, and
    both are the SMs. A format in `engine_formats`, such as LZ4, takes its `sm` rows only, because
    `auto` lets nvCOMP choose, which on a GPU with an engine is the engine.
    """
    return (
        f"format IN ({sql_list(sm_formats)}) AND backend != '{DE_BACKEND}'"
        f" AND (format NOT IN ({sql_list(engine_formats)}) OR backend = '{SM_BACKEND}')"
    )


def de_where(de_formats: tuple[str, ...]) -> str:
    """The engine samples of the given formats."""
    return f"format IN ({sql_list(de_formats)}) AND backend = '{DE_BACKEND}'"


def read_bandwidth_gibps(conn: sqlite3.Connection, min_h2d_bytes: float) -> float:
    """Total bytes over total time of the large host-to-device copies, in GiB/s.

    This is the byte-weighted harmonic mean of the copy rates. The cost model charges a buffer
    compressed_bytes / bandwidth, so the sum of the charges over a load only equals the observed
    sum of the copy times if the bandwidth is total bytes over total time.
    """
    row = conn.execute(
        f"""
        SELECT SUM(bytes) / (SUM(duration_ns) / 1e9) / {GIB}
        FROM h2d_transfers WHERE duration_ns > 0 AND bytes >= ?""",
        (min_h2d_bytes,),
    ).fetchone()
    if row[0] is None:
        sys.exit(f"no host-to-device copy of at least {min_h2d_bytes:g} bytes to measure bandwidth")
    return row[0]


def read_sm_advantage(
    conn: sqlite3.Connection,
    bandwidth_gibps: float,
    sm_formats: tuple[str, ...] = DEFAULT_SM_FORMATS,
    de_formats: tuple[str, ...] = DEFAULT_DE_FORMATS,
) -> tuple[float, int]:
    """The p25 of T_DE / T_SM over the buffers that both an engine and an SM format compress, and
    how many buffers it ranks. Neither side counts the uncompressed copy, which selection compares
    with the winner separately and without the advantage."""
    row = conn.execute(
        f"""
        WITH format_time AS (
          SELECT {BUFFER_KEY}, format, backend,
                 MAX(compressed_bytes) / {GIB}.0 / :bandwidth
                   + MAX(uncompressed_bytes) / {GIB}.0 / percentile_cont(throughput, 0.5)
                   AS seconds
          FROM decoded_samples GROUP BY {BUFFER_KEY}, format, backend),
        engine_time AS (
          SELECT {BUFFER_KEY}, MIN(seconds) AS seconds FROM format_time
          WHERE {de_where(de_formats)} GROUP BY {BUFFER_KEY}),
        sm_time AS (
          SELECT {BUFFER_KEY}, MIN(seconds) AS seconds FROM format_time
          WHERE {sm_where(sm_formats, de_formats)} GROUP BY {BUFFER_KEY})
        SELECT COUNT(*), percentile_cont(engine_time.seconds / sm_time.seconds, 0.25)
        FROM engine_time JOIN sm_time USING ({BUFFER_KEY})""",
        {"bandwidth": bandwidth_gibps},
    ).fetchone()
    if row is None or row[1] is None:
        sys.exit("no buffer has both an engine and an SM representation to rank")
    return row[1], row[0]


def sort_key(point: tuple, format_order: tuple[str, ...]) -> tuple[int, int, float]:
    """Order points by physical type, then format in @p format_order, then ratio."""
    return (PHYSICAL_TYPES.index(point[0]), format_order.index(point[1]), point[2])


def braced_initializer(fields: list[str]) -> list[str]:
    """One braced initializer, laid out as clang-format would."""
    single = "  {" + ", ".join(fields) + "},"
    if len(single) <= COLUMN_LIMIT:
        return [single]
    lines = [f"  {{{fields[0]},"]
    lines += [f"   {field}," for field in fields[1:-1]]
    lines.append(f"   {fields[-1]}}},")
    return lines


def render_points(name: str, rows: list[tuple], format_order: tuple[str, ...]) -> list[str]:
    """A constexpr array of throughput points, sorted by `sort_key`."""
    if not rows:
        return [f"constexpr std::array<throughput_point, 0> {name}{{}};", ""]
    lines = [f"constexpr auto {name} = std::to_array<throughput_point>({{"]
    for physical_type, fmt, ratio, p50 in sorted(rows, key=lambda row: sort_key(row, format_order)):
        lines += braced_initializer(
            [
                f"NVCOMP_TYPE_{physical_type}",
                f"gqe::compression_format::{fmt}",
                f"{ratio:.4f}",
                f"{p50:.4f}",
            ]
        )
    return lines + ["});", ""]


def render(
    profile: str,
    calibrated_on: str,
    provenance: str,
    sm_rows: list[tuple],
    de_rows: list[tuple],
    bandwidth_gibps: float,
    sm_advantage: float,
    sm_formats: tuple[str, ...] = DEFAULT_SM_FORMATS,
    de_formats: tuple[str, ...] = DEFAULT_DE_FORMATS,
) -> str:
    """The C++ source of one profile."""
    format_order = (*sm_formats, *de_formats)
    header = textwrap.wrap(
        f"Generated by scripts/calibration/build_calibration_tables.py from {provenance}; do not "
        "edit. Throughputs and the bandwidth are in GiB/s.",
        width=COLUMN_LIMIT,
        initial_indent="// ",
        subsequent_indent="// ",
        break_long_words=False,
        break_on_hyphens=False,
    )
    return "\n".join(
        [
            LICENSE_HEADER,
            "",
            *header,
            "",
            '#include "calibration_tables.hpp"',
            "",
            "#include <array>",
            "",
            "namespace gqe::optimizer::calibration_tables {",
            "",
            "namespace {",
            "",
            *render_points("sm_points", sm_rows, format_order),
            *render_points("de_points", de_rows, format_order),
            "}  // namespace",
            "",
            f"calibration_profile const& {profile}_profile()",
            "{",
            "  static calibration_profile const profile{",
            f'    "{profile}", "{calibrated_on}", de_points, sm_points, {bandwidth_gibps!r}, '
            f"{sm_advantage!r}}};",
            "  return profile;",
            "}",
            "",
            "}  // namespace gqe::optimizer::calibration_tables",
            "",
        ]
    )


def main() -> None:
    """Derive the profile of one GPU from its measurements and write the C++ source."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "databases", type=Path, nargs="+", help="cr_tp.db3 of the calibration sweep"
    )
    parser.add_argument(
        "--profile", required=True, help="lower case profile name a session selects, e.g. gb300"
    )
    parser.add_argument(
        "--calibrated-on",
        help="device name prefix a session warns about when run elsewhere (default: the GPU in "
        "run_info; required for a database without run_info)",
    )
    parser.add_argument(
        "--provenance",
        help="note appended to the header, e.g. the dataset or the nvCOMP version",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "src" / "optimizer",
    )
    parser.add_argument(
        "--min-bytes", type=float, default=1e8, help="drop buffers below this size (default 100 MB)"
    )
    parser.add_argument(
        "--min-samples", type=int, default=5, help="drop buckets with fewer samples (default 5)"
    )
    parser.add_argument(
        "--min-h2d-bytes",
        type=float,
        default=64e6,
        help="ignore smaller copies when measuring bandwidth (default 64 MB)",
    )
    parser.add_argument(
        "--sm-formats",
        default=",".join(DEFAULT_SM_FORMATS),
        help="comma-separated formats of the SM table (default %(default)s)",
    )
    parser.add_argument(
        "--de-formats",
        default=",".join(DEFAULT_DE_FORMATS),
        help="comma-separated formats of the engine table (default %(default)s)",
    )
    parser.add_argument(
        "--sm-only",
        action="store_true",
        help="GPU without a decompression engine: empty engine table, SM advantage stored as 1.0 "
        "and never read (default: when the databases have no engine sample)",
    )
    args = parser.parse_args()
    sm_formats = tuple(args.sm_formats.split(","))
    de_formats = tuple(args.de_formats.split(","))

    conn = open_database(args.databases)
    require_percentile_cont(conn)
    check_runs_are_valid(conn)
    run_info = read_run_info(conn, len(args.databases))
    calibrated_on = args.calibrated_on or (run_info and run_info["gpu_name"])
    if not calibrated_on:
        sys.exit("the database has no run_info naming the GPU; pass --calibrated-on")
    profile = args.profile
    if not re.fullmatch(r"[a-z][a-z0-9_]*", profile):
        sys.exit(f"the profile name {profile!r} must be a lower case C++ identifier")
    (measured_samples,) = conn.execute(
        "SELECT MAX(repetitions) FROM (SELECT COUNT(*) AS repetitions FROM raw_samples "
        f"GROUP BY {BUFFER_KEY}, format, backend)"
    ).fetchone()
    # gqe-decompression-bench measures no engine pair on a GPU without the engine.
    (engine_samples,) = conn.execute(
        f"SELECT COUNT(*) FROM raw_samples WHERE backend = '{DE_BACKEND}'"
    ).fetchone()
    sm_only = args.sm_only or engine_samples == 0
    create_decoded_samples_view(conn, args.min_bytes)
    engine_formats = () if sm_only else de_formats
    sm_rows = read_points(conn, sm_where(sm_formats, engine_formats), args.min_samples)
    de_rows = [] if sm_only else read_points(conn, de_where(de_formats), args.min_samples)
    if not sm_rows or (not de_rows and not sm_only):
        sys.exit(
            f"no bucket reached {args.min_samples} samples "
            f"(sm: {len(sm_rows)}, de: {len(de_rows)})"
        )
    bandwidth_gibps = read_bandwidth_gibps(conn, args.min_h2d_bytes)
    notes = [f"SM formats {', '.join(sm_formats)}"]
    if sm_only:
        sm_advantage, buffer_count = 1.0, 0
        notes.insert(0, "SM decompression only")
    else:
        sm_advantage, buffer_count = read_sm_advantage(
            conn, bandwidth_gibps, sm_formats, de_formats
        )
        notes.append(f"engine formats {', '.join(de_formats)}")
    if args.provenance:
        notes.append(args.provenance)

    path = args.output_dir / f"calibration_tables_{profile}.cpp"
    path.write_text(
        render(
            profile,
            calibrated_on,
            describe(
                calibrated_on,
                run_info,
                measured_samples,
                args.min_bytes,
                ", ".join(notes),
            ),
            sm_rows,
            de_rows,
            bandwidth_gibps,
            sm_advantage,
            sm_formats,
            de_formats,
        )
    )
    print(f"wrote {len(sm_rows)} SM and {len(de_rows)} engine points to {path}")
    print(f"bandwidth {bandwidth_gibps!r} GiB/s, SM advantage {sm_advantage!r}")
    print(f"the advantage ranks {buffer_count} buffers")


if __name__ == "__main__":
    main()
