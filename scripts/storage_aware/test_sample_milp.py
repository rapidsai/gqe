# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for sample_milp.py."""

import json
import sqlite3
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import sample_milp as milp

GIB = 2**30

# One INT curve per format: LZ4 decodes fast and Snappy slowly on the engine, and the SMs decode LZ4
# too slowly to pass the advantage gate.
CALIBRATION = """
constexpr auto sm_points = std::to_array<throughput_point>({
  {NVCOMP_TYPE_INT, gqe::compression_format::lz4, 2.0, 100.0},
});
constexpr auto de_points = std::to_array<throughput_point>({
  {NVCOMP_TYPE_INT, gqe::compression_format::lz4, 2.0, 400.0},
  {NVCOMP_TYPE_INT, gqe::compression_format::snappy, 4.0, 20.0},
});
"""


def write_table(directory: Path, files: int, rows_per_file: int) -> None:
    directory.mkdir(parents=True)
    for index in range(files):
        pq.write_table(pa.table({"a": list(range(rows_per_file))}),
                       directory / f"{index:02}.parquet")


def make_sample_db(path: Path, units: list[tuple], candidates: list[tuple]) -> Path:
    """A sweep database with the gqe-bench columns the planner reads. A unit is (id, column, part,
    row group, uncompressed bytes) of table `t`, and a candidate (unit id, format, backend, bytes).
    The units are recorded twice, for two queries, as gqe-bench does."""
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
    for ts_id in (1, 2):
        conn.execute("INSERT INTO gqe_table_stats VALUES (?, 1, 't', 100)", (ts_id,))
        for unit_id, column, part, row_group, uncompressed in units:
            conn.execute("INSERT INTO gqe_unit_stats VALUES (?, ?, ?, ?, ?, 'INT32', ?)",
                         (unit_id + 100 * ts_id, ts_id, column, part, row_group, uncompressed))
        for unit_id, fmt, backend, compressed in candidates:
            conn.execute("INSERT INTO gqe_unit_candidate_stats VALUES (?, ?, ?, ?)",
                         (unit_id + 100 * ts_id, fmt, backend, compressed))
    conn.commit()
    return path


def test_sample_spreads_over_the_files_of_every_table(tmp_path: Path) -> None:
    """Every table keeps a strided fraction of its files, and at least the minimum."""
    write_table(tmp_path / "data" / "big", 20, 1)
    write_table(tmp_path / "data" / "small", 3, 1)
    counts = milp.sample_files(tmp_path / "data", tmp_path / "sample", 0.1, 1)
    assert counts == {"big": (2, 20), "small": (1, 3)}
    assert sorted(p.name for p in (tmp_path / "sample" / "big").iterdir()) == ["00.parquet",
                                                                               "10.parquet"]
    assert milp.row_counts(tmp_path / "sample") == {"big": 2, "small": 1}


def test_a_column_part_sums_its_units_and_their_candidates(tmp_path: Path) -> None:
    """LZ4 of each backend is its own candidate, and a format that some units lack is not a
    candidate of the column part."""
    db = make_sample_db(
        tmp_path / "sample.db3",
        units=[(1, "a", "value", 0, 400), (2, "a", "value", 1, 400)],
        candidates=[(1, "lz4", "de", 200), (1, "lz4", "sm", 210), (2, "lz4", "de", 100),
                    (2, "lz4", "sm", 110), (1, "ans", "sm", 100)])
    rows, parts = milp.read_sample(db)
    assert rows == {"t": 100}
    assert parts == [dict(table="t", column="a", part="value", element_type="INT32",
                          physical_type="INT", units=2, uncompressed_bytes=800,
                          candidates={("de", "lz4"): 300, ("sm", "lz4"): 320})]


def test_a_sample_without_automatic_selection_is_rejected(tmp_path: Path) -> None:
    """A candidate of the ratio-threshold policy has no backend to cost it on."""
    db = make_sample_db(tmp_path / "sample.db3", units=[(1, "a", "value", 0, 400)],
                        candidates=[(1, "lz4", "auto", 200)])
    with pytest.raises(ValueError, match="automatic selection on"):
        milp.read_sample(db)


def test_plan_scales_to_the_full_rows_and_keeps_to_the_budget(tmp_path: Path) -> None:
    """Without a budget the fastest candidate wins; a tight budget takes the smaller one. The full
    column part is four times the sampled one, so LZ4 stores 2 GiB and Snappy 1 GiB. The plan names
    every column part once, without a row group, and stores a part without a candidate
    uncompressed, naming no backend."""
    db = make_sample_db(
        tmp_path / "sample.db3", units=[(1, "a", "value", 0, GIB), (2, "b", "value", 0, 4)],
        candidates=[(1, "lz4", "de", GIB // 2), (1, "lz4", "sm", GIB // 2),
                    (1, "snappy", "de", GIB // 4)])
    write_table(tmp_path / "data" / "t", 4, 100)  # four times the sampled rows
    calibration = tmp_path / "calibration.cpp"
    calibration.write_text(CALIBRATION)

    def plan(pool_gib: float) -> dict:
        output = tmp_path / f"plan_{pool_gib}"
        milp.run_plan(milp_args(db, tmp_path / "data", calibration, pool_gib, output))
        return json.loads((output / "plan.json").read_text())

    assert plan(100.0)["units"] == [
        dict(table="t", column="a", part="value", format="lz4", backend="de"),
        dict(table="t", column="b", part="value", format="none")]
    assert plan(2.0)["units"][0]["format"] == "snappy"
    with pytest.raises(ValueError, match="optimal"):
        plan(1.2)


def test_an_sm_only_plan_drops_every_engine_candidate(tmp_path: Path) -> None:
    """The engine decodes LZ4 a little faster than the SMs, so the advantage gate leaves the SM
    candidate out of a hybrid plan. Without engine candidates the gate does not apply: an SM-only
    plan takes the SM format, and a part with only engine candidates is stored uncompressed."""
    db = make_sample_db(
        tmp_path / "sample.db3",
        units=[(1, "a", "value", 0, GIB), (2, "b", "value", 0, GIB)],
        candidates=[(1, "lz4", "de", GIB // 2), (1, "lz4", "sm", GIB // 2),
                    (2, "lz4", "de", GIB // 4)])
    write_table(tmp_path / "data" / "t", 4, 100)
    calibration = tmp_path / "calibration.cpp"
    calibration.write_text(CALIBRATION.replace("2.0, 100.0", "2.0, 300.0"))

    def plan(sm_only: bool) -> dict:
        output = tmp_path / f"plan_{sm_only}"
        milp.run_plan(milp_args(db, tmp_path / "data", calibration, 100.0, output, sm_only))
        return json.loads((output / "plan.json").read_text())

    assert [(u["format"], u.get("backend")) for u in plan(False)["units"]] == [
        ("lz4", "de"), ("lz4", "de")]
    assert [(u["format"], u.get("backend")) for u in plan(True)["units"]] == [
        ("lz4", "sm"), ("none", None)]


def test_a_de_only_plan_drops_every_sm_candidate(tmp_path: Path) -> None:
    """The SMs decode LZ4 much faster than the DE here, so a hybrid plan takes the SM format.
    Without SM candidates a DE-only plan takes the DE format, and a part with only SM
    candidates is stored uncompressed."""
    db = make_sample_db(
        tmp_path / "sample.db3",
        units=[(1, "a", "value", 0, GIB), (2, "b", "value", 0, GIB)],
        candidates=[(1, "lz4", "de", GIB // 2), (1, "lz4", "sm", GIB // 2),
                    (2, "lz4", "sm", GIB // 4)])
    write_table(tmp_path / "data" / "t", 4, 100)
    calibration = tmp_path / "calibration.cpp"
    calibration.write_text(CALIBRATION.replace("2.0, 100.0", "2.0, 3000.0"))

    def plan(de_only: bool) -> dict:
        output = tmp_path / f"plan_{de_only}"
        milp.run_plan(milp_args(db, tmp_path / "data", calibration, 100.0, output,
                                de_only=de_only))
        return json.loads((output / "plan.json").read_text())

    assert [(u["format"], u.get("backend")) for u in plan(False)["units"]] == [
        ("lz4", "sm"), ("lz4", "sm")]
    assert [(u["format"], u.get("backend")) for u in plan(True)["units"]] == [
        ("lz4", "de"), ("none", None)]


def test_a_de_only_plan_needs_no_sm_curves_but_de_curves(tmp_path: Path) -> None:
    """A DE-only plan takes a calibration source without SM curves and rejects one without DE
    curves."""
    calibration = tmp_path / "calibration.cpp"
    calibration.write_text("constexpr std::array<throughput_point, 0> sm_points{};\n"
                           "constexpr auto de_points = std::to_array<throughput_point>({\n"
                           "  {NVCOMP_TYPE_INT, gqe::compression_format::lz4, 2.0, 400.0},\n"
                           "});\n")
    sm, de = milp.calibration_tables(calibration, de_only=True)
    assert de and not sm
    with pytest.raises(ValueError, match="no SM curves"):
        milp.calibration_tables(calibration)
    no_de = tmp_path / "no_de.cpp"
    no_de.write_text(CALIBRATION.split("constexpr auto de_points")[0]
                     + "constexpr std::array<throughput_point, 0> de_points{};\n")
    with pytest.raises(ValueError, match="DE-only"):
        milp.calibration_tables(no_de, de_only=True)


def test_plan_units_plans_every_unit_with_its_size(tmp_path: Path) -> None:
    """Two row groups of one column part can take different formats: under the budget only one of
    them fits LZ4. Every entry names its row group and uncompressed bytes, and a unit without a
    candidate is stored uncompressed."""
    db = make_sample_db(
        tmp_path / "load.db3",
        units=[(1, "a", "value", 0, GIB), (2, "a", "value", 1, GIB), (3, "b", "value", 0, 4)],
        candidates=[(1, "lz4", "de", GIB // 2), (1, "snappy", "de", GIB // 4),
                    (2, "lz4", "de", GIB // 2), (2, "snappy", "de", GIB // 4)])
    calibration = tmp_path / "calibration.cpp"
    calibration.write_text(CALIBRATION)

    def plan(pool_gib: float) -> list:
        output = tmp_path / f"plan_{pool_gib}"
        args = milp_args(db, None, calibration, pool_gib, output)
        args.load_db = db
        milp.run_plan_units(args)
        return json.loads((output / "plan.json").read_text())["units"]

    def unit(column, row_group, size, fmt):
        return dict(table="t", column=column, part="value", row_group=row_group,
                    uncompressed_size=size, format=fmt, **({"backend": "de"} if fmt != "none"
                                                           else {}))

    assert plan(100.0) == [unit("a", 0, GIB, "lz4"), unit("a", 1, GIB, "lz4"),
                           unit("b", 0, 4, "none")]
    assert [u["format"] for u in plan(1.3)[:2]] in (["lz4", "snappy"], ["snappy", "lz4"])


def test_an_sm_only_plan_needs_no_engine_curves(tmp_path: Path) -> None:
    """The calibration source of a GPU without an engine has an empty engine table, as the RTX PRO
    6000's has. An SM-only plan takes it and a hybrid plan rejects it."""
    calibration = tmp_path / "calibration.cpp"
    calibration.write_text(CALIBRATION.split("constexpr auto de_points")[0]
                           + "constexpr std::array<throughput_point, 0> de_points{};\n")
    sm, de = milp.calibration_tables(calibration, sm_only=True)
    assert sm and not de
    with pytest.raises(ValueError, match="--sm-only"):
        milp.calibration_tables(calibration)


def milp_args(db, data_dir, calibration, pool_gib, output, sm_only=False, de_only=False):
    return type("Args", (), dict(
        sample_db=db, data_info_ext_id=None, data_dir=data_dir, num_row_groups=1,
        calibration_source=calibration,
        bandwidth_gibps=100.0, advantage=1.0, pool_gib=pool_gib, reserve_gib=0.5,
        output_dir=output, sm_only=sm_only, de_only=de_only))()


def test_offsets_take_the_width_of_the_full_row_groups() -> None:
    """The full load's offsets are INT64 once a row group holds more than 2 GiB of characters, and a
    format stores as many bytes for them as for the sampled INT32 offsets."""
    def parts() -> list[dict]:
        return [dict(table="t", column="s", part="chars", element_type="INT8",
                     physical_type="CHAR", units=1, uncompressed_bytes=GIB, candidates={}),
                dict(table="t", column="s", part="offsets", element_type="INT32",
                     physical_type="INT", units=1, uncompressed_bytes=404,
                     candidates={("sm", "bitpacking"): 101})]

    wide = parts()
    milp.scale_to_full(wide, {"t": 100}, {"t": 400}, num_row_groups=1)  # 4 GiB per row group
    assert wide[1]["full_element_type"] == "INT64"
    assert wide[1]["physical_type"] == "LONGLONG"
    assert wide[1]["full_uncompressed_bytes"] == 401 * 8
    assert wide[1]["width_ratio"] == 2.0
    assert wide[0]["full_uncompressed_bytes"] == 4 * GIB

    narrow = parts()
    milp.scale_to_full(narrow, {"t": 100}, {"t": 400}, num_row_groups=4)  # 1 GiB per row group
    assert narrow[1]["full_element_type"] == "INT32"
    assert narrow[1]["full_uncompressed_bytes"] == 404 * 4
    assert narrow[1]["width_ratio"] == 1.0


def test_element_types_map_to_the_engine_nvcomp_types() -> None:
    assert milp.nvcomp_type("INT64") == "LONGLONG"
    assert milp.nvcomp_type("TIMESTAMP_DAYS") == "INT"
    assert milp.nvcomp_type("DECIMAL64") == "LONGLONG"
    assert milp.nvcomp_type("FLOAT64") == "CHAR"
