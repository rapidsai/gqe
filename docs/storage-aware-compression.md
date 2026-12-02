<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Experimental storage-aware compression

Automatic selection (see the README) picks the format of every compression unit by estimated copy plus decode time and does not look at how much memory the stored data takes. This page describes an offline experiment that chooses the format of every unit of a load under a memory budget. A compression unit is one part of one column in one row group: fixed-width values, string characters, string offsets or a null mask. A column part is a part of a column over all of its row groups.

The workflow has three steps, and the engine takes part only as an ordinary load:

1. Load the data with automatic selection, under gqe-bench, which records every unit and every candidate format it was compressed with.
2. Plan offline with `scripts/storage_aware/sample_milp.py`, or with `scripts/storage_aware/pipelined_milp.py` (see [Pipelined copies and decoding](#pipelined-copies-and-decoding)), which write a JSON plan.
3. Load the data again with the plan.

The planner plans in one of two ways. `plan-units` reads a load of the full data and plans every unit from its measured sizes. `plan` reads a load of a sample of the data files, which loads faster, and plans every column part from sizes it extrapolates, so all row groups of a column part take one format.

## Planning every unit

Load the full data with `auto_compression_selection` on, on the GPU the plan is for, in a gqe-bench sweep. The load compresses every unit with every candidate, as any load with automatic selection does, and stores the format automatic selection picks, so it has to fit memory as an ordinary load would. gqe-bench writes the `gqe_unit_stats` and `gqe_unit_candidate_stats` tables of the load into the sweep database. Then plan:

```bash
python3 scripts/storage_aware/sample_milp.py plan-units \
  --load-db load_sweep.db3 \
  --calibration-source src/optimizer/calibration_tables_gb200.cpp \
  --bandwidth-gibps 197.0767 --advantage 1.5374 --pool-gib 400 --reserve-gib 32 \
  --output-dir plan
```

Every unit is a variable of the MILP below, with its measured uncompressed bytes as `U_u` and the measured bytes of every candidate as `C_uf`, so nothing is fitted or scaled. Every entry of the plan names its row group and its `uncompressed_size`, and replaying the plan on a load whose unit has another size stops the load, so the plan replays only on the data and the row groups it was made for.

## Planning every column part from a sample

### Sampling the data files

Compressing every unit with every candidate is most of the time of a load, so the planner fits its estimates from a sample. The sample is a subset of the parquet files of every table, chosen with a stride over the whole range, because tables such as lineitem are clustered by date and neighbouring files hold similar values:

```bash
python3 scripts/storage_aware/sample_milp.py sample \
  --data-dir /data/sf1000 --output-dir /data/sf1000_sample --fraction 0.1
```

The sample directory holds links to the chosen files, `<table>/*.parquet`, so it loads like any dataset. Load it in a gqe-bench sweep with `auto_compression_selection` on, on the GPU the plan is for. gqe-bench writes the `gqe_unit_stats` and `gqe_unit_candidate_stats` tables of the load into the sweep database.

### Fitting the column parts

For every column part (table, column and part) and every format it was compressed with, the planner fits the bytes the format stores per uncompressed byte over the units of the sample:

```text
alpha_pf = sum_sample(C_uf) / sum_sample(U_u)
```

The full column part holds the uncompressed bytes of the sample scaled by the row counts of the full and the sampled tables, `U_p = U_sample * rows_full / rows_sample`; the full row counts come from the parquet footers. String offsets are the exception: cuDF stores the offsets of a row group in INT64 once its characters exceed 2 GiB, which the row groups of a full load often do and those of a sample, one file each, do not. Given the row groups of the full load (`--num-row-groups`), the planner splits the full characters of a column evenly over them, takes INT64 offsets where a row group's share exceeds 2 GiB, sizes the offsets at that width, and assumes a format stores as many bytes for the wider offsets as for the sampled ones, so `alpha_pf` halves when the width doubles. A candidate is a format on a backend with a calibration curve for the part's type, using the sampled bytes of the format on that backend, so LZ4 and Snappy are a candidate for each backend on a GPU calibrated for both. Storing the part uncompressed is always a candidate too, with `alpha = 1` and the copy alone as its time. A column part then takes the place of a unit in the model below, with predicted bytes `C_pf = alpha_pf * U_p`:

```bash
python3 scripts/storage_aware/sample_milp.py plan \
  --sample-db sample_sweep.db3 --data-dir /data/sf1000 --num-row-groups 28 \
  --calibration-source src/optimizer/calibration_tables_gb200.cpp \
  --bandwidth-gibps 197.0767 --advantage 1.5374 --pool-gib 400 --reserve-gib 32 \
  --output-dir plan
```

## The model

For every unit or column part p and candidate f, with binary x_pf, bytes C_pf and predicted copy-plus-decode time T_pf, the model is:

```text
minimize     sum_p sum_f T_pf * x_pf
subject to   sum_f x_pf = 1                    for every p
             sum_p sum_f C_pf * x_pf <= budget
             x_pf in {0, 1}
```

The decode throughput is that of the nearest compression ratio on the curve of the calibration source. An SM candidate is allowed only when it beats the cheapest engine candidate of its part by more than the SM advantage, as automatic selection requires; pass the profile's `sm_advantage` so the plan prefers the SMs no more than automatic selection does. A unit or column part without a format candidate, such as a column with nulls, is planned uncompressed.

Both write into the output directory `plan.json`, `coefficients.json` with the bytes every unit or column part stored in every format and backend, and `plan_report.json` with the inputs, their hashes, the predicted footprint and the selected formats.

## Pipelined copies and decoding

`scripts/storage_aware/pipelined_milp.py` plans with another objective. The model above charges every unit its copy plus its decode time, as if the copies, the DE and the SMs ran one after another. They run concurrently, so a scan takes about as long as the busiest of them. With `T_pf` split into the copy time `K_pf` and the decode time `D_pf`, the planner minimizes the busiest resource:

```text
minimize     t
subject to   t >= sum_p sum_f K_pf * x_pf
             t >= sum_p sum_(f on the DE) D_pf * x_pf
             t >= mu * sum_p sum_(f on the SMs) D_pf * x_pf
             sum_f x_pf = 1                    for every p
             sum_p sum_f C_pf * x_pf <= budget
             x_pf in {0, 1}
```

The variable `t` stands in for the maximum of the three totals, which the minimization holds at equality, so the problem stays linear. The SMs also run the query kernels, so the SM term stands for the SMs' busy time `D_SM + K`, with `K` the time of the query kernels:

```text
f  = D_SM / (D_SM + K)   the share of SM busy time spent decoding, measured on a reference plan
mu = 1 / f               so that mu * D_SM = D_SM + K on that plan
```

On other plans, `mu * D_SM` scales `K` with `D_SM`. `f` is a ratio of totals over a workload; TPC-H at SF1000 on GB200 spends 18-25 % of SM busy time decoding, so `--sm-factor` defaults to 4. There is no SM advantage gate: the factor prices SM decoding, and a replayed plan stores its formats without the gate.

The inputs, the commands `plan-units` and `plan`, `--sm-only`, `--de-only` and the outputs are those of `sample_milp.py`, without `--advantage`:

```bash
python3 scripts/storage_aware/pipelined_milp.py plan-units \
  --load-db load_sweep.db3 \
  --calibration-source src/optimizer/calibration_tables_gb200.cpp \
  --bandwidth-gibps 197.0767 --sm-factor 4 --pool-gib 443 --reserve-gib 13 \
  --output-dir plan
```

`plan_report.json` adds the predicted copy time and the decode time on the DE and on the SMs (`predicted_copy_s`, `predicted_de_decode_s`, `predicted_sm_decode_s`) and the bound `t` (`predicted_bound_s`). Near the optimum many plans differ by little; `--mip-rel-gap` and `--time-limit` stop the solver earlier.

The totals are over all units, not per query, so the planner balances the resources over the whole table, while each query has its own busiest resource. Copies and decoding do not overlap perfectly either: measured busy times exceed the maximum by about 20 %, more when two resources are about equally busy and for short queries. The plan's predicted times therefore underestimate query times.

## Replaying the plan

Load the full data in a new session with `auto_compression_selection` on and `compression_format_plan_path` (`GQE_COMPRESSION_FORMAT_PLAN_PATH`) set to `plan.json`. A plan of `plan-units` has an entry for every unit, with its row group and its uncompressed bytes. A plan of `plan` has an entry for every column part, without a row group, so it gives all row groups of the part its format. A unit planned `none` names no backend and is stored uncompressed. See `include/gqe/optimizer/compression_plan.hpp`. The engine compresses a unit with its planned format alone and stores it even where it decodes slower than a copy of the uncompressed unit, because the plan traded that time for memory. The load stops at a unit the plan does not cover, at a unit of another size than the plan names, and at a format the plan gives the engine that this GPU's engine does not decode.

## SM-only load

To load without the decompression engine, plan with `--sm-only`, with `plan-units` or `plan`, and replay with `decompression_backend=sm`. The planner drops every engine candidate, so each unit or column part chooses among SM formats and uncompressed, and the advantage gate does not apply. The engine stops a replay that plans a unit on the engine in an SM-only load, even when the GPU's engine decodes the format. A hybrid load serves both plans, as its SM pass compresses every unit with every SM candidate. A load with `decompression_backend=sm` works too and has no engine candidates. The calibration source of a GPU without an engine, such as `calibration_tables_rtx6000.cpp`, has no engine curves and plans only an SM-only load.

## DE-only load

To use only the DE, plan with `--de-only`, with `plan-units` or `plan`, and replay with `decompression_backend=de`. Plan from the statistics of a hybrid load: `auto_compression_selection` is not implemented with `decompression_backend=de` without a plan, so a load with `de` cannot choose formats and has no statistics to plan from. GQE checks this when a table is built, not when the session option is set, because the options of one request arrive in the order of their names, so `decompression_backend` precedes `compression_format_plan_path`. The planner drops every SM candidate, so each unit or column part chooses among DE formats and uncompressed, and the advantage gate does not apply, as it only gates an SM candidate against the DE. The calibration source needs DE curves but no SM curves, so the planner rejects the source of a GPU without a DE, such as `calibration_tables_rtx6000.cpp`. GQE stops a replay that plans a unit on the SMs in a DE-only load, as it stops a plan that gives the DE a unit of an SM-only load, and a replay that plans a format its GPU does not decode. `--de-only` and `--sm-only` exclude each other.

## Planning as GOLAP

`scripts/storage_aware/golap_plan.py` plans a load as GOLAP does (Boeschen et al., "GOLAP: A GPU-in-data-path architecture for high-speed OLAP", PACMMOD 2024, DOI 10.1145/3698812). GOLAP stores every column in one compression scheme, decompressed on the SMs as it streams to the GPU, and picks the scheme per column for one of two objectives. The planner makes the same choice for every column part among the SM formats of automatic selection, without a memory budget and without weighing the column parts against each other:

- `--objective ratio` (default): the format that stores the column part in the fewest bytes.
- `--objective scan`: the format with the least `max(copy, decode)` of the column part, at `--bandwidth-gibps` and the SM curves of `--calibration-source`, as copies and decoding overlap in GOLAP's pipelined scan.

Storing a column part uncompressed is a candidate too.

```bash
python3 scripts/storage_aware/golap_plan.py \
  --load-db load_sweep.db3 --objective ratio \
  --calibration-source src/optimizer/calibration_tables_b200.cpp --bandwidth-gibps 51.8881 \
  --output-dir plan
```

The load must have compressed every unit with every SM candidate, as a load with automatic selection does; a format is a candidate of a column part only if every unit of the part has it. The plan has one entry per column part, without a row group, so it replays on any row group layout of the same tables; replay it with `decompression_backend=sm`. `plan_report.json` predicts the stored bytes and, with a calibration source, the copy and SM decode time.

Unlike GOLAP, the planner keeps GQE's compression chunk size, which GOLAP tunes per column, and has only the SM formats of automatic selection, not Deflate, GDeflate or ZSTD.

## Limits

The MILP bounds the estimated bytes of the stored data, not allocator usage or the peak of a load. With `plan`, the estimate assumes that a column part compresses as well in the full data as in the sampled files, that the characters of a string column are spread evenly over the row groups, and that wider offsets compress to the same bytes. The objective counts every stored part once and does not model how often queries read it. `sample_milp.py` does not model SM contention or overlap of copies and decoding; `pipelined_milp.py` models both only as totals over the whole table, with one SM factor. A lower objective does not guarantee faster queries.
