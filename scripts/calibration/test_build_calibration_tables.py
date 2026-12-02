# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for build_calibration_tables.py on small synthetic cr_tp.db3 databases."""
import re
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_calibration_tables as build  # noqa: E402

GIB = 2**30
BIG = 200_000_000  # above the default 100 MB floor

RAW_COLUMNS = (
    "source_table, \"column\", table_name, decimal_type, column_kind, sql_type, "
    "nvcomp_physical_type, mapping_reason, format, backend, column_part, repeat_num, "
    "measured_ratio, uncompressed_bytes, compressed_bytes, decode_status, decompress_s, "
    "throughput_GiBps"
)


def sample(
    fmt: str,
    backend: str,
    ratio: float,
    throughput: float | None,
    status: str = "decoded",
    column: str = "c",
) -> dict:
    """One decode sample: a repetition of one buffer in one format and backend."""
    return {
        "column": column,
        "fmt": fmt,
        "backend": backend,
        "ratio": ratio,
        "throughput": throughput,
        "status": status,
    }


def make_database(
    path: Path, samples: list[dict], transfers: list[dict], run_info: tuple | None = None
) -> Path:
    """A cr_tp.db3 with the given samples, host-to-device copies and, if given, run_info row.

    Each sample is a dict with the keys of `sample`, each transfer a dict with `bytes` and
    `duration_ns`."""
    conn = sqlite3.connect(path)
    conn.executescript(
        f"""
        CREATE TABLE raw_samples (
          source_table TEXT, "column" TEXT, table_name TEXT, decimal_type TEXT, column_kind TEXT,
          sql_type TEXT, nvcomp_physical_type TEXT, mapping_reason TEXT, format TEXT, backend TEXT,
          column_part TEXT, repeat_num INTEGER, measured_ratio REAL, uncompressed_bytes INTEGER,
          compressed_bytes INTEGER, decode_status TEXT, decompress_s REAL, throughput_GiBps REAL);
        CREATE TABLE h2d_transfers (database TEXT, run_number INTEGER, bytes INTEGER,
                                    duration_ns INTEGER);
        """
    )
    for index, row in enumerate(samples):
        conn.execute(
            f"INSERT INTO raw_samples ({RAW_COLUMNS}) VALUES "
            "('t', :column, 't_c', '', 'fixed_width', 'INT', 'INT', '', :fmt, :backend, 'value', "
            ":repeat_num, :ratio, :uncompressed_bytes, :compressed_bytes, :status, NULL, "
            ":throughput)",
            {
                **row,
                "repeat_num": index,
                "uncompressed_bytes": BIG,
                "compressed_bytes": int(BIG / row["ratio"]),
            },
        )
    conn.executemany(
        "INSERT INTO h2d_transfers VALUES ('db', 1, :bytes, :duration_ns)", transfers
    )
    if run_info is not None:
        conn.execute(
            "CREATE TABLE run_info (gpu_name TEXT, hostnames TEXT, first_date TEXT, "
            "last_date TEXT, gqe_revisions TEXT, zone_map_partition_sizes TEXT)"
        )
        conn.execute("INSERT INTO run_info VALUES (?, ?, ?, ?, ?, ?)", run_info)
    conn.commit()
    conn.close()
    return path


ONE_SECOND = 1_000_000_000


def transfers_database(transfers: list[tuple[int, int]]) -> sqlite3.Connection:
    """An in-memory database with the host-to-device copies `(bytes, duration_ns)`."""
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE h2d_transfers (database, run_number, bytes, duration_ns)")
    conn.executemany("INSERT INTO h2d_transfers VALUES ('db', 1, ?, ?)", transfers)
    return conn


def test_bandwidth_is_total_bytes_over_total_time_of_large_copies() -> None:
    """Bandwidth is the byte-weighted harmonic mean of the rates of copies above the floor."""
    conn = transfers_database(
        [
            (GIB, ONE_SECOND),  # 1 GiB/s
            (4 * GIB, ONE_SECOND),  # 4 GiB/s
            (GIB, ONE_SECOND // 8),  # 8 GiB/s
            (1000, 1),  # below the size floor
        ]
    )
    # 6 GiB in 2.125 s.
    assert build.read_bandwidth_gibps(conn, 64e6) == pytest.approx(6 * GIB / 2.125 / GIB)


def test_a_slow_copy_pulls_the_bandwidth_down_by_the_time_it_takes() -> None:
    """The slow copy has a third of the bytes and most of the time, so the bandwidth follows it."""
    conn = transfers_database(
        [
            (10 * GIB, ONE_SECOND),  # 10 GiB/s
            (10 * GIB, ONE_SECOND),  # 10 GiB/s
            (10 * GIB, 10 * ONE_SECOND),  # 1 GiB/s
        ]
    )
    # 30 GiB in 12 s.
    assert build.read_bandwidth_gibps(conn, 64e6) == pytest.approx(2.5)


def test_no_large_copy_exits_with_a_message() -> None:
    """Without a copy above the floor there is no bandwidth to derive."""
    conn = transfers_database([(1000, 1)])
    with pytest.raises(SystemExit, match="no host-to-device copy"):
        build.read_bandwidth_gibps(conn, 64e6)


def test_engine_table_takes_lz4_on_de_and_sm_table_any_backend(tmp_path: Path) -> None:
    """The engine table takes only the `de` rows of LZ4; the SM table every backend."""
    samples = []
    for _ in range(6):
        samples += [
            sample("ans", "auto", 2.0, 1000.0),
            sample("bitpacking", "sm", 2.0, 300.0),
            sample("lz4", "de", 2.0, 200.0),
            sample("lz4", "sm", 2.0, 5.0),
        ]
    transfers = [{"bytes": GIB, "duration_ns": 10**7}]
    conn = build.open_database([make_database(tmp_path / "cr_tp.db3", samples, transfers)])
    build.check_runs_are_valid(conn)
    build.create_decoded_samples_view(conn, 1e8)
    sm_rows = build.read_points(conn, build.sm_where(build.DEFAULT_SM_FORMATS, ()), 5)
    de_rows = build.read_points(conn, build.de_where(build.DEFAULT_DE_FORMATS), 5)

    by_format = {row[1]: row for row in sm_rows}
    assert by_format["bitpacking"][3] == pytest.approx(300.0)
    assert by_format["ans"][3] == pytest.approx(1000.0)
    assert [row[3] for row in de_rows] == [pytest.approx(200.0)]  # not the SM backend's 5


def test_a_bucket_below_the_sample_floor_is_dropped(tmp_path: Path) -> None:
    """A (physical type, format, ratio) bucket with fewer samples than the floor has no point."""
    samples = [sample("ans", "auto", 2.0, 1000.0)] * 4
    transfers = [{"bytes": GIB, "duration_ns": 10**7}]
    conn = build.open_database([make_database(tmp_path / "cr_tp.db3", samples, transfers)])
    build.create_decoded_samples_view(conn, 1e8)
    assert build.read_points(conn, build.sm_where(build.DEFAULT_SM_FORMATS, ()), 5) == []


def test_overlapping_ranges_void_the_run(tmp_path: Path) -> None:
    """Overlapping ranges break the per-buffer attribution, so the run is refused."""
    samples = [sample("ans", "auto", 2.0, None, status="overlapping_ranges")]
    conn = build.open_database([make_database(tmp_path / "cr_tp.db3", samples, [])])
    with pytest.raises(SystemExit, match="void"):
        build.check_runs_are_valid(conn)


def test_advantage_ranks_engine_time_over_the_fastest_sm_time(tmp_path: Path) -> None:
    """The advantage is the p25 of T_DE / T_SM over the buffers that both sides compress; a buffer
    the engine does not compress is not ranked."""
    bandwidth = 100.0  # GiB/s
    gib = BIG / GIB
    samples = []
    for column, (lz4_ratio, lz4_throughput, ans_ratio, ans_throughput) in {
        "a": (2.0, 100.0, 4.0, 400.0),
        "b": (2.0, 100.0, 2.0, 100.0),
        "c": (1.0, 100.0, 4.0, 400.0),
    }.items():
        for _ in range(3):
            samples += [
                sample("lz4", "de", lz4_ratio, lz4_throughput, column=column),
                sample("ans", "auto", ans_ratio, ans_throughput, column=column),
            ]
    conn = build.open_database([make_database(tmp_path / "cr_tp.db3", samples, [])])
    build.create_decoded_samples_view(conn, 1e8)
    advantage, buffers = build.read_sm_advantage(conn, bandwidth)

    def total(ratio: float, throughput: float) -> float:
        """Copy plus decode time of one buffer, in seconds."""
        return gib / ratio / bandwidth + gib / throughput

    ratios = sorted(
        [total(2.0, 100.0) / total(4.0, 400.0), total(2.0, 100.0) / total(2.0, 100.0)]
    )
    assert buffers == 2
    assert advantage == pytest.approx(ratios[0] + (ratios[1] - ratios[0]) * 0.25)


def test_sm_table_takes_lz4_from_the_sm_backend_only(tmp_path: Path) -> None:
    """An engine format enters the SM table with its `sm` rows only: on a GPU with an engine its
    `auto` rows are engine decodes. A format only the SMs decode keeps its `auto` rows."""
    samples = []
    for _ in range(6):
        samples += [
            sample("ans", "auto", 2.0, 1000.0),
            sample("lz4", "auto", 3.0, 400.0),
            sample("lz4", "sm", 3.0, 150.0),
            sample("lz4", "de", 2.0, 200.0),
        ]
    transfers = [{"bytes": GIB, "duration_ns": 10**7}]
    conn = build.open_database([make_database(tmp_path / "cr_tp.db3", samples, transfers)])
    build.create_decoded_samples_view(conn, 1e8)

    sm_rows = build.read_points(conn, build.sm_where(("ans", "lz4"), ("lz4",)), 5)
    assert {(row[1], row[2]): row[3] for row in sm_rows} == {
        ("ans", 2.0): pytest.approx(1000.0),
        ("lz4", 3.0): pytest.approx(150.0),
    }
    assert [row[1] for row in build.read_points(conn, build.sm_where(("ans",), ()), 5)] == ["ans"]


def test_a_profile_without_an_engine_renders_an_empty_engine_table() -> None:
    """With no engine rows the generated source declares an empty engine table."""
    source = build.render(
        "rtx6000", "NVIDIA RTX", "a test", [("INT", "ans", 2.0, 1.0)], [], 50.0, 1.0
    )
    assert "constexpr std::array<throughput_point, 0> de_points{};" in source
    assert '"rtx6000", "NVIDIA RTX", de_points, sm_points, 50.0, 1.0' in source


def test_render_names_the_profile_before_the_device_it_was_calibrated_on() -> None:
    """The profile carries its name, then the device it was calibrated on."""
    source = build.render(
        "gb300",
        "NVIDIA GB300",
        "a test",
        [("INT", "ans", 2.0, 1.0)],
        [("INT", "lz4", 2.0, 1.0)],
        50.0,
        1.5,
    )
    assert '"gb300", "NVIDIA GB300", de_points, sm_points, 50.0, 1.5' in source
    assert "calibration_profile const& gb300_profile()" in source


def test_engine_table_takes_every_requested_engine_format(tmp_path: Path) -> None:
    """Each engine format gets its own curve, and their SM rows stay in the SM table."""
    samples = []
    for _ in range(6):
        samples += [
            sample("lz4", "de", 2.0, 200.0),
            sample("snappy", "de", 2.0, 300.0),
            sample("snappy", "sm", 2.0, 50.0),
            sample("ans", "auto", 2.0, 1000.0),
        ]
    transfers = [{"bytes": GIB, "duration_ns": 10**7}]
    conn = build.open_database([make_database(tmp_path / "cr_tp.db3", samples, transfers)])
    build.create_decoded_samples_view(conn, 1e8)
    sm_rows = build.read_points(conn, build.sm_where(("ans", "snappy"), ("lz4", "snappy")), 5)
    de_rows = build.read_points(conn, build.de_where(("lz4", "snappy")), 5)

    assert {(row[1], round(row[3])) for row in de_rows} == {("lz4", 200), ("snappy", 300)}
    assert {(row[1], round(row[3])) for row in sm_rows} == {("ans", 1000), ("snappy", 50)}


def test_advantage_charges_the_cheapest_engine_format(tmp_path: Path) -> None:
    """T_DE is the time of the engine format that is cheapest for the buffer, not of LZ4 alone."""
    bandwidth = 100.0  # GiB/s
    gib = BIG / GIB
    samples = []
    for _ in range(3):
        samples += [
            sample("lz4", "de", 2.0, 100.0),
            sample("snappy", "de", 2.0, 400.0),
            sample("ans", "auto", 4.0, 400.0),
        ]
    conn = build.open_database([make_database(tmp_path / "cr_tp.db3", samples, [])])
    build.create_decoded_samples_view(conn, 1e8)
    advantage, buffers = build.read_sm_advantage(conn, bandwidth, ("ans",), ("lz4", "snappy"))

    def total(ratio: float, throughput: float) -> float:
        """Copy plus decode time of one buffer, in seconds."""
        return gib / ratio / bandwidth + gib / throughput

    assert buffers == 1
    assert advantage == pytest.approx(total(2.0, 400.0) / total(4.0, 400.0))


def test_run_info_names_the_gpu_and_the_conditions_of_every_database(tmp_path: Path) -> None:
    """The GPU comes from run_info, and the conditions of several databases are merged."""
    first = make_database(
        tmp_path / "a.db3",
        [],
        [],
        ("NVIDIA GB200", "node-a", "2026-10-07", "2026-10-07", "9f79dce1", "10000000"),
    )
    second = make_database(
        tmp_path / "b.db3",
        [],
        [],
        ("NVIDIA GB200", "node-b", "2026-10-09", "2026-10-09", "9f79dce1", "10000000"),
    )
    conn = build.open_database([first, second])
    run_info = build.read_run_info(conn, 2)
    assert run_info == {
        "gpu_name": "NVIDIA GB200",
        "hostnames": "node-a, node-b",
        "first_date": "2026-10-07",
        "last_date": "2026-10-09",
        "gqe_revisions": "9f79dce1",
        "zone_map_partition_sizes": "10000000",
    }
    assert build.describe("NVIDIA GB200", run_info, 6, 1e8, "nvCOMP 5.3.0.16") == (
        "NVIDIA GB200 measurements on node-a, node-b, 2026-10-07 to 2026-10-09, gqe 9f79dce1: p50 "
        "of one NVTX range per decompressed buffer of at least 100 MB, 6 measured samples per "
        "point, zone_map_partition_size 10000000, nvCOMP 5.3.0.16"
    )


def test_databases_of_different_gpus_or_without_run_info(tmp_path: Path) -> None:
    """Two GPUs cannot form one profile; a database without run_info has no GPU to name."""
    gb200 = make_database(
        tmp_path / "a.db3", [], [], ("NVIDIA GB200", "h", "d", "d", "r", "1")
    )
    b200 = make_database(tmp_path / "b.db3", [], [], ("NVIDIA B200", "h", "d", "d", "r", "1"))
    with pytest.raises(SystemExit, match="one GPU"):
        build.read_run_info(build.open_database([gb200, b200]), 2)

    old = make_database(tmp_path / "old.db3", [], [])
    assert build.read_run_info(build.open_database([old]), 1) is None
    assert build.describe("NVIDIA GB200", None, 6, 1e8, None) == (
        "NVIDIA GB200 measurements: p50 of one NVTX range per decompressed buffer of at least "
        "100 MB, 6 measured samples per point"
    )


def test_databases_without_engine_samples_give_an_sm_only_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A GPU without the engine needs no flag: the header and the empty engine table say so."""
    samples = [sample("ans", "auto", 4.0, 100.0, column=column) for column in ("a", "b")] * 5
    database = make_database(
        tmp_path / "cr_tp.db3",
        samples,
        [{"bytes": GIB, "duration_ns": 10**7}],
        ("NVIDIA RTX PRO 6000", "h", "2026-10-07", "2026-10-07", "r", "10000000"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build",
            str(database),
            "--profile",
            "rtx6000",
            "--output-dir",
            str(tmp_path),
        ],
    )
    build.main()
    source = (tmp_path / "calibration_tables_rtx6000.cpp").read_text()
    assert "constexpr std::array<throughput_point, 0> de_points{};" in source
    header = " ".join(
        line.removeprefix("// ") for line in source.splitlines() if line.startswith("//")
    )
    assert "SM decompression only, SM formats ans, bitcomp, bitpacking, cascaded, lz4, snappy" in (
        header
    )


def test_the_default_formats_are_the_candidates_of_automatic_selection() -> None:
    """Regenerating with the defaults gives a curve to every candidate the runtime ranks."""
    header = (
        Path(__file__).resolve().parents[2] / "include/gqe/optimizer/compression_cost_model.hpp"
    ).read_text()

    def candidates(name: str) -> tuple[str, ...]:
        body = re.search(name + r"\{(.*?)\};", header, re.S).group(1)
        return tuple(re.findall(r"compression_format::(\w+)", body))

    assert build.DEFAULT_SM_FORMATS == candidates("automatic_sm_formats")
    assert build.DEFAULT_DE_FORMATS == candidates("automatic_de_formats")
