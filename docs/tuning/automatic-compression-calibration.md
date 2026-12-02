# Calibrating automatic compression selection for a GPU

Automatic compression selection scores each representation of a buffer by the time to copy its compressed bytes to the device plus the time to decode them. The decode time comes from throughput measured on the GPU in use. This page describes how to measure it for a new GPU and what each calibrated value means. All throughputs and bandwidths are in GiB/s.

A calibration profile (`calibration_profile` in `include/gqe/optimizer/decode_throughput.hpp`) holds four things: the SM decode table, the hardware decompression engine table (empty on a GPU without the engine), the host-to-device copy bandwidth, and the SM advantage. A profile describes a GPU together with how it is connected to its host, because the bandwidth depends on the connection. The same GPU in another system can need its own profile.

A profile has a name, the `--profile` value of the generator such as `gb300`, and the device name prefix of the GPU it was calibrated on. A session selects its profile by name. Nothing selects a profile from the device name, because the name of a GPU does not tell which system it is in and the same GPU in another system can need another profile, with another name and the same device name. The device name prefix (`calibrated_on`) is only compared with the GPU in use, to tell whether a session uses the profile of another GPU.

## Calibrating a new profile

1. Extract the columns of the dataset and run the decode benchmark of gqe-bench on the target system. Use `--repeat 7` so that each point has six measured samples after the warm-up, and `zone_map_partition_size` 10,000,000 so that the buffers match what the engine stores. See `docs/decompression_benchmark.md` in gqe-bench.

   ```bash
   gqe-decompression-extract --dataset-dir <tpch-sf1000> --output-dir <out>/data
   gqe-decompression-bench --data-dir <out>/data --output-dir <out> --repeat 7
   ```

2. The benchmark writes `<out>/report/cr_tp.db3`, a SQLite database with the table `raw_samples` (one row per buffer, format, backend and repetition), the table `h2d_transfers` (every host-to-device copy CUPTI recorded) and the one-row table `run_info` (the GPU, hosts, dates, GQE revision and zone map partition size of the runs). Pass it to the generator. When formats were measured in separate runs, pass every database.

   ```bash
   scripts/calibration/build_calibration_tables.py <out>/report/cr_tp.db3 --profile gb300
   ```

   `--profile` is the only required option: the name sessions select the profile by, a lower case C++ identifier. Give two systems with the same GPU different names. The profile's `calibrated_on` is the GPU in `run_info`, and the header of the generated file names the GPU, hosts, dates, GQE revision, zone map partition size, buffer floor and samples per point. `--provenance` appends a note such as the dataset or the nvCOMP version. A database written before `run_info` existed needs `--calibrated-on`, which also overrides the GPU name.

   The script writes `src/optimizer/calibration_tables_<profile>.cpp` and prints the bandwidth and the advantage it derived. Run clang-format on the file. The quantiles use SQLite's `percentile_cont`, so run the script with the Python of the GQE build container (`/conda/envs/gqe`), whose SQLite has it. The script exits with a message when its SQLite does not.

3. Declare the accessor in `src/optimizer/calibration_tables.hpp`, add the file to `src/CMakeLists.txt`, and append the profile to `calibration_profiles()` in `src/optimizer/decode_throughput.cpp`.

4. Add the profile to the names that `ProfileIsFoundByName` and `UnknownProfileNameIsAnErrorListingTheProfiles` in `test/optimizer/decode_throughput_test.cpp` expect.

For a GPU without a hardware decompression engine the benchmark measures no engine sample, and the generator then builds an SM-only profile: the engine table stays empty and the SM advantage is stored as 1.0, which SM-only selection does not read. `--sm-only` forces this on databases that do have engine samples.

`--sm-formats` lists the formats of the SM table (default `ans,bitcomp,bitpacking,cascaded,lz4,snappy`, the SM candidates of automatic selection). A format the engine also decodes, such as LZ4 or Snappy, contributes only its rows from the SM backends. `--de-formats` lists the formats of the engine table (default `lz4,snappy`). The header lists both. A candidate of `automatic_de_formats` or `automatic_sm_formats` (`include/gqe/optimizer/compression_cost_model.hpp`) without a curve in the profile is skipped.

## What is computed

The generator drops buffers below 100 MB (`--min-bytes`) and buffers that did not compress, because neither is worth calibrating. A run with `overlapping_ranges` samples is void, because the per-buffer attribution of CUPTI activity does not hold. The calculations are SQL over the two tables.

- **SM table.** Samples are bucketed by physical type, format and compression ratio rounded to four decimals, and a bucket needs at least five samples (`--min-samples`). Each bucket keeps the p50 of its throughput.
- **Engine table.** The p50 of the `de` rows of the `--de-formats`, bucketed the same way.
- **Bandwidth.** The total bytes over the total time of the host-to-device copies of at least 64 MB (`--min-h2d-bytes`). This is the byte-weighted harmonic mean of the copy rates. See below for why.
- **SM advantage.** See below.

At runtime a representation's decode throughput is the point of its (physical type, format) curve whose compression ratio is nearest to its own.

## The SM advantage

A representation that decodes on the SMs competes with the best representation that decodes on the engine. For each measured buffer the generator computes both total times from that buffer's own measurements, with `B` the bandwidth:

```text
T_DE = min over the engine formats of ( compressed_bytes / B + uncompressed_bytes / p50 throughput )
T_SM = min over the SM formats of ( compressed_bytes / B + uncompressed_bytes / p50 throughput )
```

Only buffers that an engine format and an SM format both compress are ranked: the advantage is a margin between the two decoders, and selection compares the winner with the uncompressed copy separately and without it. The ratio `T_DE / T_SM` is above 1 when the SM representation is faster. The profile stores `sm_advantage`, the p25 of that ratio over the measured buffers, as the factor by which the SM representation's estimated time must be lower than the engine's before it displaces it. The p25 is linearly interpolated between ranked values.

The quantile decides how much of the data stays on the engine. Buffers whose measured ratio is at or above the advantage go to the SMs and the rest stay with the engine, so at p25 about three quarters of the buffers decode on the SMs and a quarter on the engine. That keeps the engine working alongside the SMs instead of sending everything to the SMs, where decoding competes with query kernels. The cost model does not charge that competition, so the margin stands in for it. The buffers left on the engine are the quarter where the SMs gain the least, so keeping them there costs the least measured time. A higher quantile such as p50 leaves buffers with larger SM gains on the engine, which has a fixed throughput ceiling, and gives up measured speedups. The value is stored with the profile, and a session can override it.

The bandwidth is part of the advantage, because `T_DE` and `T_SM` depend on it. Always derive them from the same database, which the generator does.

## Why the bandwidth is total bytes over total time

The cost model charges a buffer `compressed_bytes / B` for its copy. In an end-to-end query the copies add up: what is observed is the sum of the transfer times, `sum(bytes_i / rate_i)`. The sum of the model's charges, `sum(bytes_i) / B`, equals it only for `B = sum(bytes_i) / sum(bytes_i / rate_i)`, the total bytes over the total time. That is the byte-weighted harmonic mean of the rates, which is also what a weighted average of throughputs has to be when the quantity that adds up is time.

A slow copy takes a large share of the total time, and the total-bytes-over-total-time bandwidth follows it, because it costs the same time in a query. Copies below `--min-h2d-bytes` are left out because a small copy is dominated by its launch cost and does not describe the link.
