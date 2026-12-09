# Calibrating a GPU for the compression planner

A load that tries every compression format compresses each buffer with every candidate format and records the size of each, and an offline planner chooses the formats of a load from these sizes. The planner prices a candidate by the time to copy its compressed bytes to the device plus the time to decompress them, from the decompression throughput and the copy bandwidth measured on the GPU in use. This page describes how to measure them for a new GPU and what each calibrated value means. All throughputs and bandwidths are in GiB/s.

A calibration profile is a generated source, `src/optimizer/calibration/<profile>.cpp`. It holds the SM decompression table and the decompression engine (DE) table, which is empty on a GPU without a DE, and states the host-to-device copy bandwidth in its header. The planner reads it; GQE neither compiles nor reads it. Every candidate format is tried whether or not a profile has a curve for it, and the planner leaves out a candidate without a curve. A profile describes a GPU together with how it is connected to its host, because the bandwidth depends on the connection. The same GPU in another system can need its own profile.

A profile has a name, the `--profile` value of the generator such as `gb300`, and the device name prefix of the GPU it was calibrated on (`calibrated_on`). The name tells profiles apart, so give two systems with the same GPU different names. The device name prefix tells which GPU the profile was measured on.

The source is written as a C++ file, with the tables as arrays of `throughput_point` and the profile as a `calibration_profile`, and the planner parses it as text. Writing the tables as JSON is also possible.

## Calibrating a new profile

1. Extract the columns of the dataset and run the decompression benchmark of gqe-bench on the target system. Use `--repeat 7` so that each point has six measured samples after the warm-up. Set `zone_map_partition_size` to the value of the configuration the profile is for (our benchmarks use 10,000,000): GQE compresses each zone map partition separately, so the partition size affects the compression ratio and the decompression throughput. See `docs/decompression_benchmark.md` in gqe-bench.

   ```bash
   gqe-decompression-extract --dataset-dir <tpch-sf1000> --output-dir <out>/data
   gqe-decompression-bench --data-dir <out>/data --output-dir <out> --repeat 7
   ```

2. The benchmark writes `<out>/report/cr_tp.db3`, a SQLite database with the table `raw_samples` (one row per buffer, format, backend and repetition), the table `h2d_transfers` (every host-to-device copy CUPTI recorded) and the one-row table `run_info` (the GPU, hosts, dates, GQE revision and zone map partition size of the runs). Pass it to the generator. When formats were measured in separate runs, pass every database.

   ```bash
   scripts/calibration/build_calibration_tables.py <out>/report/cr_tp.db3 --profile gb300
   ```

   `--profile` is the only required option, the name of the profile. The profile's `calibrated_on` is the GPU in `run_info`, and the header of the generated file names the GPU, hosts, dates, GQE revision, zone map partition size, buffer floor and samples per point. Using the `--provenance` flag, you can append a note such as the dataset or the nvCOMP version. A database written before `run_info` existed needs `--calibrated-on`, which also overrides the GPU name.

   The script writes `src/optimizer/calibration/<profile>.cpp` with the bandwidth in its header, and prints the bandwidth. It computes percentiles with SQLite's [`percentile_cont`](https://sqlite.org/percentile.html), which only SQLite builds that include the percentile extension provide, and many system packages do not. The Python of the GQE build container (`/conda/envs/gqe`) has it. With another Python, the script exits with a message if its SQLite lacks the function.

3. Commit the generated source. It is not part of the GQE build, so nothing has to register it.

A GPU without a DE has no LZ4 rows on the `de` backend, so the generator has nothing to put in the DE table for it. Decide that case before generating.

After changing the generator, run its tests with the Python of the GQE build container: `python -m unittest discover -s scripts/calibration -p "test_*.py"`, or `ctest -R calibration_generator_test` in a build directory.

## Calibration methodology

The calculations are SQL over the tables of the database. We write pXX for the XX-th percentile: the value that XX% of the inputs are at or below.

- **SM table.** Samples are bucketed by nvCOMP data type, format and compression ratio rounded to four decimals, and a bucket needs at least five samples (`--min-samples`). Each bucket keeps the p50 of its throughput.
- **DE table.** The p50 of the LZ4 rows of the `de` backend, bucketed the same way.
- **Bandwidth.** The total bytes over the total time of the host-to-device copies of at least 64 MiB (`--min-h2d-bytes`). This is the byte-weighted harmonic mean of the copy rates. See [Why the bandwidth is total bytes over total time](#why-the-bandwidth-is-total-bytes-over-total-time).

The planner takes the decompression throughput of a representation from the point of its (nvCOMP data type, format) curve whose compression ratio is nearest to its own. The lookup does not interpolate, so on a sparse curve the estimate steps at the midpoint between two calibrated ratios. Only CHAR, INT and LONGLONG are calibrated; a column of another nvCOMP type, such as SHORT or an unsigned type, has no curve, so the planner prices none of its candidates and stores it uncompressed.

The generator drops buffers that did not compress, and buffers below 100 MiB (`--min-bytes`). A small buffer's decompression time is dominated by fixed launch overhead: at about 38 MiB a format reaches only a small fraction of its large-buffer throughput. The buckets group buffers by compression ratio, not by size, so small buffers would pull down the throughput of the large buffers in the same bucket. A run with `overlapping_ranges` samples is invalid, because the per-buffer attribution of CUPTI activity does not hold.

## Why the bandwidth is total bytes over total time

The planner charges a buffer `compressed_bytes / B` for its copy. In an end-to-end query the copies add up: what is observed is the sum of the transfer times, `sum(bytes_i / rate_i)`. The sum of the model's charges, `sum(bytes_i) / B`, equals it only for `B = sum(bytes_i) / sum(bytes_i / rate_i)`, the total bytes over the total time. That is the byte-weighted harmonic mean of the rates, which is also what a weighted average of throughputs has to be when the quantity that adds up is time.

A slow copy takes a large share of the total time, and the total-bytes-over-total-time bandwidth follows it, because it costs the same time in a query. Copies below `--min-h2d-bytes` are left out because a small copy is dominated by its launch cost and does not describe the link.
