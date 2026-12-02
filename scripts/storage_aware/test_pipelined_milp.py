# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for pipelined_milp.py."""

import itertools
import json
from pathlib import Path

import pytest

import pipelined_milp as planner
import sample_milp as milp
from test_sample_milp import CALIBRATION, GIB, make_sample_db, write_table

BANDWIDTH = 100.0


def planner_args(calibration, output, pool_gib=100.0, sm_factor=4.0, **inputs):
    return type("Args", (), dict(
        data_info_ext_id=None, calibration_source=calibration, bandwidth_gibps=BANDWIDTH,
        sm_factor=sm_factor, pool_gib=pool_gib, reserve_gib=0.5, mip_rel_gap=0.0,
        time_limit=None, output_dir=output, sm_only=False, de_only=False, **inputs))()


def calibration_file(tmp_path: Path) -> Path:
    path = tmp_path / "calibration.cpp"
    path.write_text(CALIBRATION)
    return path


def two_unit_load(tmp_path: Path) -> Path:
    """Two 1 GiB units, each with LZ4 on the DE (ratio 2) and LZ4 on the SMs (ratio 4). At
    100 GiB/s, the DE copies 5 ms and decodes 2.5 ms per unit, the SMs copy 2.5 ms and decode
    10 ms (CALIBRATION has one SM LZ4 point, at ratio 2)."""
    return make_sample_db(
        tmp_path / "load.db3",
        units=[(1, "a", "value", 0, GIB), (2, "a", "value", 1, GIB)],
        candidates=[(1, "lz4", "de", GIB // 2), (1, "lz4", "sm", GIB // 4),
                    (2, "lz4", "de", GIB // 2), (2, "lz4", "sm", GIB // 4)])


def resource_times(costs):
    copy_s = sum(c["copy_s"] for c in costs)
    de_s = sum(c["decode_s"] for c in costs if c["backend"] == milp.DE)
    sm_s = sum(c["decode_s"] for c in costs if c["backend"] == milp.SM)
    return copy_s, de_s, sm_s


def test_copy_and_decode_times_add_up_to_the_candidate_time(tmp_path: Path) -> None:
    """The copy and the decode time split sample_milp's copy-plus-decode time."""
    _, units = milp.read_units(two_unit_load(tmp_path))
    sm, de = milp.calibration_tables(calibration_file(tmp_path))
    costs = planner.resource_costs(units[0], sm, de, BANDWIDTH)
    assert set(costs) == {(milp.NONE, milp.NONE), (milp.DE, "lz4"), (milp.SM, "lz4")}
    for cost in costs.values():
        assert cost["copy_s"] + cost["decode_s"] == pytest.approx(cost["time_s"])
    assert costs[(milp.NONE, milp.NONE)]["decode_s"] == 0.0
    assert costs[(milp.SM, "lz4")]["decode_s"] == pytest.approx(1 / 100)


@pytest.mark.parametrize("sm_factor", [0.5, 1.0, 4.0])
def test_solve_minimizes_the_busiest_resource(tmp_path: Path, sm_factor: float) -> None:
    """The plan's max(C, D_DE, mu * D_SM) is the least over every choice per unit."""
    _, units = milp.read_units(two_unit_load(tmp_path))
    sm, de = milp.calibration_tables(calibration_file(tmp_path))
    selected, count, bound_s = planner.solve(units, sm, de, BANDWIDTH, 100.0, sm_factor)

    def busiest(costs):
        copy_s, de_s, sm_s = resource_times(costs)
        return max(copy_s, de_s, sm_factor * sm_s)

    choices = [planner.resource_costs(unit, sm, de, BANDWIDTH).values() for unit in units]
    assert count == sum(len(c) for c in choices)
    assert bound_s == pytest.approx(min(busiest(c) for c in itertools.product(*choices)))
    assert busiest(selected.values()) == pytest.approx(bound_s)


def test_a_larger_sm_factor_moves_decoding_off_the_sms(tmp_path: Path) -> None:
    """With mu = 0.5, one unit decodes on the SMs and copies less (max(7.5, 0.5 * 10) ms); with
    mu = 4, its 10 ms of SM decoding would count 40 ms, so both decode on the DE (copy 10 ms)."""
    db = two_unit_load(tmp_path)
    calibration = calibration_file(tmp_path)

    def backends(sm_factor):
        output = tmp_path / f"plan_{sm_factor}"
        args = planner_args(calibration, output, sm_factor=sm_factor, load_db=db)
        planner.run_plan_units(args)
        return sorted(u["backend"] for u in json.loads((output / "plan.json").read_text())["units"])

    assert backends(0.5) == ["de", "sm"]
    assert backends(4.0) == ["de", "de"]


def test_plan_units_keeps_to_the_budget_and_reports_the_times(tmp_path: Path) -> None:
    """Under a budget of 0.6 GiB, only the SM representations (0.25 GiB each) fit, whatever they
    cost to decode. The report has the predicted times per resource and the bound."""
    db = two_unit_load(tmp_path)
    output = tmp_path / "plan"
    planner.run_plan_units(planner_args(calibration_file(tmp_path), output, pool_gib=1.1,
                                        load_db=db))
    plan = json.loads((output / "plan.json").read_text())["units"]
    report = json.loads((output / "plan_report.json").read_text())
    assert [(u["row_group"], u["uncompressed_size"], u["backend"], u["format"]) for u in plan] == [
        (0, GIB, "sm", "lz4"), (1, GIB, "sm", "lz4")]
    assert report["predicted_footprint_GiB"] == pytest.approx(0.5)
    assert report["predicted_copy_s"] == pytest.approx(0.005)
    assert report["predicted_de_decode_s"] == 0.0
    assert report["predicted_sm_decode_s"] == pytest.approx(0.02)
    assert report["predicted_bound_s"] == pytest.approx(4.0 * 0.02)


def test_plan_scales_a_sample_to_the_full_rows(tmp_path: Path) -> None:
    """`plan` reads a sample load and the row counts of the full data files, as sample_milp.py's
    `plan` does, and writes one entry per column part."""
    db = make_sample_db(tmp_path / "sample.db3", units=[(1, "a", "value", 0, 400)],
                        candidates=[(1, "lz4", "de", 200)])
    data_dir = tmp_path / "data"
    write_table(data_dir / "t", files=4, rows_per_file=250)
    output = tmp_path / "plan"
    planner.run_plan(planner_args(calibration_file(tmp_path), output, sample_db=db,
                                  data_dir=data_dir, num_row_groups=1))
    plan = json.loads((output / "plan.json").read_text())["units"]
    report = json.loads((output / "plan_report.json").read_text())
    assert plan == [dict(table="t", column="a", part="value", format="lz4", backend="de")]
    assert report["full_rows"] == {"t": 1000}
    assert report["column_parts"] == 1
