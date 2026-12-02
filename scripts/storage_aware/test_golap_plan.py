# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for golap_plan.py."""

import json
import sqlite3
from pathlib import Path

import pytest

import golap_plan as planner
import sample_milp as milp

GIB = 2**30

# INT curves: bit-packing decodes fast, LZ4 slowly.
CALIBRATION = """
constexpr auto sm_points = std::to_array<throughput_point>({
  {NVCOMP_TYPE_INT, gqe::compression_format::bitpacking, 2.0, 1000.0},
  {NVCOMP_TYPE_INT, gqe::compression_format::lz4, 4.0, 100.0},
});
constexpr auto de_points = std::to_array<throughput_point>({
});
"""


def make_load_db(path: Path, units: list[tuple], candidates: list[tuple]) -> Path:
    """A sweep database with the gqe-bench columns the planner reads. A unit is (id, column, part,
    row group, element type, uncompressed bytes) of table `t`, and a candidate (unit id, format,
    backend, bytes)."""
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE gqe_table_stats(ts_id INTEGER PRIMARY KEY, ts_data_info_ext_id INTEGER,
                                     ts_table_name TEXT, ts_rows INTEGER);
        CREATE TABLE gqe_unit_stats(us_id INTEGER PRIMARY KEY, us_gqe_table_stats_id INTEGER,
                                    us_column_name TEXT, us_column_part TEXT, us_row_group INTEGER,
                                    us_element_type TEXT, us_uncompressed_bytes INTEGER);
        CREATE TABLE gqe_unit_candidate_stats(uc_unit_stats_id INTEGER, uc_format TEXT,
                                              uc_backend TEXT, uc_compressed_bytes INTEGER);
    """)
    conn.execute("INSERT INTO gqe_table_stats VALUES (1, 1, 't', 100)")
    conn.executemany("INSERT INTO gqe_unit_stats VALUES (?, 1, ?, ?, ?, ?, ?)", units)
    conn.executemany("INSERT INTO gqe_unit_candidate_stats VALUES (?, ?, ?, ?)", candidates)
    conn.commit()
    return path


def calibration(tmp_path: Path):
    path = tmp_path / "calibration.cpp"
    path.write_text(CALIBRATION)
    return path


def two_unit_load(tmp_path: Path, candidates=None) -> Path:
    """Column `a`, two 1 GiB row groups: bit-packing stores each at ratio 2, LZ4 at ratio 4."""
    return make_load_db(
        tmp_path / "load.db3",
        [(1, "a", "value", 0, "INT32", GIB), (2, "a", "value", 1, "INT32", GIB)],
        candidates
        if candidates is not None
        else [
            (1, "bitpacking", "sm", GIB // 2),
            (1, "lz4", "sm", GIB // 4),
            (2, "bitpacking", "sm", GIB // 2),
            (2, "lz4", "sm", GIB // 4),
        ],
    )


def run_args(
    load_db: Path, output: Path, objective="ratio", calibration_source=None, bandwidth_gibps=None
):
    return type(
        "Args",
        (),
        {
            "load_db": load_db,
            "data_info_ext_id": None,
            "objective": objective,
            "calibration_source": calibration_source,
            "bandwidth_gibps": bandwidth_gibps,
            "output_dir": output,
        },
    )()


def test_ratio_keeps_the_smallest_format_of_each_column_part(tmp_path: Path) -> None:
    """One entry per column part, without a row group, on the SMs."""
    planner.run(run_args(two_unit_load(tmp_path), tmp_path / "out"))
    plan = json.loads((tmp_path / "out" / "plan.json").read_text())
    assert plan["units"] == [
        {"table": "t", "column": "a", "part": "value", "format": "lz4", "backend": milp.SM}
    ]
    report = json.loads((tmp_path / "out" / "plan_report.json").read_text())
    assert report["predicted_footprint_GiB"] == pytest.approx(0.5)
    assert report["predicted_ratio"] == pytest.approx(4.0)
    assert "predicted_copy_s" not in report


def test_a_format_that_some_units_lack_is_not_a_candidate(tmp_path: Path) -> None:
    db = two_unit_load(
        tmp_path,
        [
            (1, "bitpacking", "sm", GIB // 2),
            (1, "lz4", "sm", GIB // 4),
            (2, "bitpacking", "sm", GIB // 2),
        ],
    )
    _, units = milp.read_units(db)
    assert [e["format"] for e in planner.plan(units, "ratio")] == ["bitpacking"]


def test_a_column_part_that_no_format_shrinks_stays_uncompressed(tmp_path: Path) -> None:
    """An uncompressed entry names no backend."""
    db = two_unit_load(tmp_path, [(1, "lz4", "sm", GIB + 1), (2, "lz4", "sm", GIB + 1)])
    planner.run(run_args(db, tmp_path / "out"))
    plan = json.loads((tmp_path / "out" / "plan.json").read_text())
    assert plan["units"] == [{"table": "t", "column": "a", "part": "value", "format": milp.NONE}]


def test_engine_candidates_are_ignored(tmp_path: Path) -> None:
    db = two_unit_load(
        tmp_path,
        [
            (1, "lz4", "de", GIB // 8),
            (1, "bitpacking", "sm", GIB // 2),
            (2, "lz4", "de", GIB // 8),
            (2, "bitpacking", "sm", GIB // 2),
        ],
    )
    _, units = milp.read_units(db)
    assert [e["format"] for e in planner.plan(units, "ratio")] == ["bitpacking"]


@pytest.mark.parametrize("bandwidth, expected", [(10.0, "lz4"), (1000.0, "bitpacking")])
def test_scan_trades_ratio_for_decode_speed(
    tmp_path: Path, bandwidth: float, expected: str
) -> None:
    """At 10 GiB/s, LZ4 copies 50 ms and decodes 20 ms, bit-packing copies 100 ms: LZ4 is faster.
    At 1000 GiB/s, LZ4 still decodes 20 ms, bit-packing takes 2 ms: bit-packing is faster."""
    sm, _ = milp.calibration_tables(calibration(tmp_path), sm_only=True)
    _, units = milp.read_units(two_unit_load(tmp_path))
    (entry,) = planner.plan(units, "scan", sm, bandwidth)
    assert entry["format"] == expected


def test_scan_reports_the_predicted_times(tmp_path: Path) -> None:
    planner.run(
        run_args(two_unit_load(tmp_path), tmp_path / "out", "scan", calibration(tmp_path), 10.0)
    )
    report = json.loads((tmp_path / "out" / "plan_report.json").read_text())
    assert report["selected_format_counts"] == {"sm:lz4": 1}
    assert report["predicted_copy_s"] == pytest.approx(0.05)
    assert report["predicted_sm_decode_s"] == pytest.approx(0.02)


def test_scan_skips_formats_without_a_curve(tmp_path: Path) -> None:
    db = two_unit_load(
        tmp_path,
        [
            (1, "ans", "sm", GIB // 16),
            (1, "bitpacking", "sm", GIB // 2),
            (2, "ans", "sm", GIB // 16),
            (2, "bitpacking", "sm", GIB // 2),
        ],
    )
    sm, _ = milp.calibration_tables(calibration(tmp_path), sm_only=True)
    _, units = milp.read_units(db)
    assert [e["format"] for e in planner.plan(units, "scan", sm, 10.0)] == ["bitpacking"]
    assert [e["format"] for e in planner.plan(units, "ratio", sm, 10.0)] == ["ans"]


def test_scan_needs_a_calibration(tmp_path: Path) -> None:
    _, units = milp.read_units(two_unit_load(tmp_path))
    with pytest.raises(ValueError, match="calibration"):
        planner.plan(units, "scan")
