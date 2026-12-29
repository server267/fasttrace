# FastTrace reference

Contents: [Results](#results) | [Build](#build) | [Inputs](#test-inputs) | [Trace a slab](#trace-a-slab) | [Memory](#memory) | [Reproduce the benchmark](#repeat-the-measurements). The quick start is in the [README](../README.md#quick-start-on-linux).

## Results

The [raw report](../results/measurements.json) contains 54 runs on a 2014 two-socket Xeon server, 48 threads, running Linux and shared with other jobs. Each mode used four threads, three repeats and no warmup. Each box was 192 × 1024 × 1024 voxels. All runs used the same minimum of 48 nodes per piece. The comparisons below use `cpu_s`, the sum of user and system CPU time for the tracer. The JSON field `speedup_vs_old` uses wall time, so it will give different ratios.

### Papyrus per CPU-hour

For each mode, sum the three box medians for written area and separately sum their median CPU times. Divide total area by total CPU time, then compare that rate with the original. This gives credit for the area actually traced, including the reduction at half resolution. Calculations use unrounded values.

| Mode | CPU seconds | Written cm² | Area per CPU-hour vs original |
|---|---:|---:|---:|
| old | 444.22 | 28.20 | 1.0× |
| full | 120.45 | 28.21 | 3.7× |
| half6 | 29.31 | 26.98 | 14.5× |
| half8 | 25.87 | 26.48 | 16.1× |

These are sums of box medians. They cover tracing from a prepared m7 prediction through piece output. They exclude obtaining the data, predicting the surface, stitching slabs, looking for ink and checking the output against a reference sheet. The headline describes tracing throughput on these boxes. It makes no prediction about how many letters can be recovered.

Across individual repeats, summing area and time over the three boxes at the same repeat index gives 12.69-14.19× for stride 6 and 14.82-15.28× for stride 8. Using means instead of medians gives 13.47× and 15.12×. The shared server's original PHerc0343 CPU times ranged from 140.5 to 187.4 seconds. Summed median **elapsed** times were 180.60, 20.44 and 18.43 seconds for original, stride 6 and stride 8. The elapsed speed ratios of 8.8× and 9.8× compare the same boxes without adjusting for area.

Dividing CPU times by traced area gives 15.8 CPU seconds per cm² originally and 1.09 or 0.98 at half resolution. At [71 CPU seconds per cm² for reading](../survey/README.md#whole-slabs-behind-the-pictures), the estimate for reading every cm² is (71 + 15.8) / (71 + 1.0) ≈ 1.2×. This combines separate measurements and omits data transfer, cleaning and other stages.

The crest patch alone reduced whole-trace CPU time by a factor of 2.84 on the sums of medians. With the solver patch the factor was 3.69, or 3.23-4.44 across individual boxes. The original mode uses both slow switches in the patched executable. An unpatched executable was not timed separately.

### Per-box medians

The speed factor divides the original CPU time by that mode's CPU time for the same box. Peak memory is the median of the three maximum resident set sizes in MiB. See [mode switches](#mode-switches) for the exact combinations.

| Scroll | Mode | CPU s | Speed factor | Area cm² | Largest cm² | Peak MiB |
|---|---|---:|---:|---:|---:|---:|
| PHerc0343 | old | 180.87 | 1.00× | 7.761 | 0.220 | 1647 |
| PHerc0343 | solver | 143.32 | 1.26× | 7.758 | 0.220 | 1647 |
| PHerc0343 | crest | 59.17 | 3.06× | 7.734 | 0.222 | 3596 |
| PHerc0343 | full | 40.69 | 4.44× | 7.736 | 0.222 | 3594 |
| PHerc0343 | half6 | 10.05 | 18.00× | 7.324 | 0.226 | 568 |
| PHerc0343 | half8 | 8.73 | 20.73× | 7.198 | 0.181 | 558 |
| PHerc1545 | old | 144.82 | 1.00× | 11.260 | 0.173 | 1667 |
| PHerc1545 | solver | 134.27 | 1.08× | 11.271 | 0.173 | 1667 |
| PHerc1545 | crest | 54.02 | 2.68× | 11.293 | 0.171 | 3627 |
| PHerc1545 | full | 43.08 | 3.36× | 11.294 | 0.171 | 3628 |
| PHerc1545 | half6 | 10.72 | 13.52× | 10.662 | 0.168 | 581 |
| PHerc1545 | half8 | 9.73 | 14.89× | 10.363 | 0.170 | 581 |
| PHerc0175A | old | 118.53 | 1.00× | 9.176 | 0.236 | 1654 |
| PHerc0175A | solver | 108.48 | 1.09× | 9.177 | 0.236 | 1655 |
| PHerc0175A | crest | 43.35 | 2.73× | 9.176 | 0.236 | 3643 |
| PHerc0175A | full | 36.67 | 3.23× | 9.177 | 0.236 | 3646 |
| PHerc0175A | half6 | 8.55 | 13.87× | 8.993 | 0.231 | 574 |
| PHerc0175A | half8 | 7.42 | 15.98× | 8.918 | 0.233 | 573 |

### Accuracy checks

On the small PHerc0343 smoke crop, the GCC server build passed `test.py`. In both directions, all surface samples (surfels) had a neighbour within 0.001 scan voxel in the other full-resolution run. Both solvers agreed on the initial energy and all eight reweighted energies with either crest implementation. The half-resolution comparisons also passed.

In [the timing report](../results/measurements.json), all 18 pairs in `solver_checks` agreed on surfel, patch and term counts, initial energy and all eight draw energies. Each pair held the crest implementation fixed. Tied optima can change votes, piece counts and areas. One PHerc1545 pair wrote 330 and 332 pieces. Changing resolution changes the problem.

<!-- accuracy:start -->
[Six new crops, bounds and raw output](../results/six-boxes.json). Each percentage is the share of surfels with a neighbour within 0.001 scan voxel. The final column includes the energy and half-resolution checks.

| Scroll | First z | Original to full | Full to original | Checks |
|---|---:|---:|---:|---|
| PHerc0343 | 9984 | 99.94% | 99.94% | Passed |
| PHerc0343 | 10080 | 99.96% | 99.96% | Passed |
| PHerc1545 | 10432 | 99.98% | 99.98% | Passed |
| PHerc1545 | 10528 | 99.98% | 99.98% | Passed |
| PHerc0175A | 7424 | 100.00% | 100.00% | Passed |
| PHerc0175A | 7520 | 100.00% | 100.00% | Passed |

The replay used HerculeX commit `d1d5c6cf2c4ebc9788efed03323bdba34d4bea52`.
<!-- accuracy:end -->

#### Repeat the six-box check

On Linux, from the top of this repository, use a separate **clean** HerculeX checkout and place the matching axis JSONs for PHerc0343, PHerc1545 and PHerc0175A in `axes/` under the scroll name. Use the [centre-line collection](../survey/README.md#published-grids) and the scan IDs in [volumes.json](../survey/volumes.json). The check records each axis digest over sorted little-endian float64 z,x,y triples. The PHerc1545 [axis file](https://huggingface.co/datasets/SharpMeow/vesuvius-center-lines/resolve/99ea1e2bba1c3d53e36406e038a1378d9f19d1e3/lines/PHerc1545/PHerc1545_20250821151648_drobkov_umbilicus.json) is MIT. For PHerc0175A use the active [index](https://huggingface.co/datasets/SharpMeow/vesuvius-center-lines/resolve/99ea1e2bba1c3d53e36406e038a1378d9f19d1e3/index.json) entry matching scan `20250521115057` and check that file's terms.

```sh
python3 -m pip install -r requirements.txt
nice -n 12 python3 six_boxes.py --source ../HerculeX-clean --axes axes --output rerun-six.json
```

The script reads the three level-0 m7 timing boxes from the catalogue or a local mirror (`--catalogue`). It splits each into two 96-plane halves. In each half it centres a 224 × 224 crop in each of sixteen 256 × 256 cells, then takes the largest m7 byte sum, breaking ties by lower y and then lower x. This favours dense papyrus. No output from a trace affects selection. The six crops test local implementation agreement and say little about long-range continuity.

The script applies the three patches in temporary storage and builds with GCC. For this check only it caps the flattening pthread pool at one worker because that pool otherwise uses the online CPU count. The tracer uses four OpenMP threads and four draw jobs. It calls the same checks as `test.py`, records each direction separately and keeps the output and per-mode records in one JSON. A check failure is retained. The 1,110-second budget includes compilation and data access. An interrupted report is marked incomplete.

Only the PHerc0343 box had a reference sheet. The table gives the median of each reported metric. Coverage counts output samples close to the reference, so overlapping pieces can count the same area twice.

| Mode | Coverage cm² | Offset in scan voxels | Jump length in mm per cm² |
|---|---:|---:|---:|
| old | 0.2437 | 1.129 | 82.4 |
| solver | 0.2429 | 1.125 | 82.6 |
| crest | 0.2395 | 1.110 | 88.3 |
| full | 0.2397 | 1.108 | 90.5 |
| half6 | 0.2364 | 1.108 | 80.5 |
| half8 | 0.2349 | 1.125 | 91.5 |

The offset is the mean of per-piece median absolute normal offsets, weighted by the number of on-sheet samples. Jump length estimates transitions from an offset below 4 voxels to at least 7 voxels within about 24 scan voxels. The half8 run has more jump length per covered cm² than the original in this box. A close match in total area cannot rule out a wrong turn.

**Check long pieces in both views.** If the flattened strip turns back alongside itself like a hairpin, inspect the corresponding cross-section for a slip onto a neighbouring turn, especially near damage. This also happens with the original tracer.

### Whole slabs in use

Whole slabs were run only on the 48-thread server. On PHerc0343, z [9700,10468), the largest piece fell from 28.6 cm² at full resolution to 17.0 cm² at half resolution, stride 8. Area in pieces of at least 1.2 cm² fell from 331 to 295 cm². Small pieces were omitted from the half-resolution output. No piece in any of the 54 box runs exceeded 0.24 cm², so those benchmarks cannot show the loss of large pieces.

Separate runs traced 768-plane slabs at half resolution with stride 8 and five to eight threads. On PHerc0175A, the output totalled 729 cm² and included a 97 cm² piece. These runs came from different scrolls. Their times below are elapsed seconds reported in use, separate from the CPU comparisons above.

| Scroll | Mode | Elapsed seconds |
|---|---|---:|
| PHerc0257 | Half, stride 8 | 234 |
| PHerc0175A | Half, stride 8 | 346 |
| PHerc0191 | Half, stride 8 | 544 |
| PHerc0175B | Half, stride 8 | 1,095 |
| PHerc0343 | Original, 9 threads | 4,539 |
| PHerc0483A | Original, 9 threads | 4,471 |

The scrolls and thread allocations differ, so no speed factor is calculated from this table. The slowest known half-resolution case was PHerc0268 at about 43 minutes per 768 planes and 2.7 million patches. It was removed from the search queue.

## Build

Start in the directory that contains your clone of this repository (called `fasttrace` below).

```sh
git clone https://github.com/adambetka2/HerculeX.git
cd HerculeX
git checkout --detach d1d5c6cf2c4ebc9788efed03323bdba34d4bea52
git rev-parse HEAD
```

Apply the three patches once, in order, from a clean checkout at `d1d5c6cf2c4ebc9788efed03323bdba34d4bea52`. The commands assume the HerculeX checkout and this repository are siblings. Skip this step if you applied them in the quick start.

```sh
release=../fasttrace
for change in "$release"/patches/000*.patch; do
    git apply --check "$change" && git apply "$change" || exit 1
done
```

Rebuild `unroll-trace` with the existing build. Recompile **both** `unroll/trace.c` and `unroll/winding/level_solver.c`. Each includes a new private header. The object list, C interface and libraries stay the same. Remove any experimental replacement objects from an earlier build. Other programs linking the CPU `hx_level_minimize` also get the new solver when rebuilt.

The following Linux build runs from the repository root and needs GCC, OpenMP, pkg-config, json-c and libtiff development files.

```sh
gcc -std=gnu11 -O3 -march=native -fno-math-errno -fopenmp -pthread \
    -Iunroll -Iunroll/winding/threads_cuda -I. \
    $(pkg-config --cflags json-c libtiff-4) \
    unroll/trace.c unroll/trace_tiles.c unroll/winding/level_solver.c \
    unroll/winding/sheet_flattening.c unroll/winding/scroll_axis.c \
    $(pkg-config --libs json-c libtiff-4) -lm -o unroll-trace
```

The `threads_cuda` directory supplies the host `parallel_blocks.h` here. This command needs no CUDA toolkit. The CPU loops use plain C and the existing block scheduler. Avoid global `-ffast-math` because the emitter uses NaNs and the cell calculation depends on division.

**On a Mac**, use the project's Apple build. In `unroll/trace.c`, both the initial solve and the eight draws use `hx_level_minimize` unless a level device is selected under `HX_LEVEL_DEVICE_ENABLED`. Metal crest selection is independent. Use `--no-cuda-flow` to select CPU winding while retaining a device crest, or `--no-device` for the whole CPU path. With `--timings`, eight `trace: draw ... energy=...` lines confirm CPU winding on a nonempty problem. The measurements here are from Linux.

## Test inputs

Use a **local** level-0 m7 prediction and its matching axis. Raw CT intensities have a different meaning. The tracer test and benchmark use local inputs. The [survey driver](../survey/README.md) can fetch remote chunks. The smoke defaults select a 65 × 193 × 193 box in PHerc0343, scan `20250521140437`, voxel pitch 8.64 µm, curl +1. The following path is relative to the Vesuvius Challenge open-data bucket.

```text
PHerc0343/representations/predictions/surfaces/20250521140437-surface-20260413222639-surface-m7-L0-th0.2.zarr/0
```

Install the [test and benchmark dependencies](../requirements.txt) with `python3 -m pip install -r "$release/requirements.txt"`. Python 3.10+ is required. The [survey environment](../survey/README.md#inputs) additionally needs OpenVINO for inference. The [optional local constraints](../constraints.txt) record the tested versions. The offline suite ran on Python 3.12 with NumPy 2.5.5, SciPy 1.18.1, tifffile 2026.12.12, OpenCV 5.1.0.95, Numba 0.68.1 and numcodecs 0.17.1. The local synthetic tests use the survey's chunk reader. They do not exercise the separate zarr package or OpenVINO. The axis file can be a list of `[z,x,y]` knots, an object containing `knots_z_x_y`, or a center-line file with `control_points` objects. For the last format the script converts the points for the tracer.

```sh
python3 "$release/test.py" /data/prediction.zarr/0 /data/axis.json --binary ./unroll-trace
```

A cropped uint8 `.npy` works too. Give the crop's absolute z,y,x origin or place its six bounds in `surface.npy.json`. For another scan, specify its box (half-open), pitch and curl. This example uses a PHerc0343 crop starting at 9984,3456,4480.

```sh
python3 "$release/test.py" surface.npy axis.json --origin 9984 3456 4480 \
    --box 9985 10050 3489 3682 4547 4740 --voxel 8.64 --curl 1 --half-stride 6
```

The test cuts one box, runs one tracer at a time and prints seconds, surfels, terms, energy, piece counts and areas. It checks all nine energies twice, holding each crest implementation fixed. It reports winding differences after a single common shift and nearest-surfel matches in both directions. A separate NumPy pool plus an ordinary trace checks the half graph, piece TIFFs, missing cells, scale, bounding boxes and area. `control` is this pre-pooled run. The tracer calls share a 240-second deadline. Use local storage and a box containing enough papyrus to produce pieces. Tiny times here are only a smoke test.

## Trace a slab

Set `BOX` to the scan bounds in `z0:z1,y0:y1,x0:x1` form. For example, the PHerc0343 benchmark box uses `BOX=9984:10176,3912:4936,4160:5184`. The mapped array must cover exactly that box in C-order uint8 z,y,x. Zero unwanted voxels before tracing if using a papyrus mask. The pooling step includes these zeros. The axis passed directly to the binary is a knot list or a `knots_z_x_y` object.

```sh
OMP_NUM_THREADS=4 ./unroll-trace --no-device --surface surface.npy \
    --box "$BOX" --axis axis.json --voxel 8.64 --curl 1 \
    --half --stride 6 --draw-jobs 4 --timings --out pieces --save-graph graph
```

Substitute the scan's pitch and curl. `--field DIR` loads `DIR/surface.npy`. The streamed surface callback cannot use `--half`. Add `--skip-emit` for a graph-only job. Use a fresh output directory for each run.

## Mode switches

| Mode | CPU crest | CPU solver | Options or environment |
|---|---|---|---|
| old | original | original | `HX_SLOW_CREST=1 HX_SLOW_SOLVER=1` |
| solver | original | fast | `HX_SLOW_CREST=1` |
| crest | fast | original | `HX_SLOW_SOLVER=1` |
| full | fast | fast | both variables unset, default stride 8 |
| half4 | fast | fast | `--half` or `--half --stride 4` |
| half6 | fast | fast | `--half --stride 6` |
| half8 | fast | fast | `--half --stride 8` |

Both switches test **presence**, so unset them to restore the fast paths. They also work with `--half`. Use `--no-device` when comparing them. The original CPU crest remains the allocation fallback. Accelerator code is unchanged.

### Choosing a stride

For a first survey, try `--half --stride 6`. Half6 returned more area than half8 on each box. Half8 used fewer CPU seconds on each. For fine detail, compare the same crop at full resolution. The output grid step in scan voxels is 8 for full and half4, 12 for half6 and 16 for half8. Half4 still pools the input. It was outside this benchmark. Coarser sampling can hide separation between tightly pressed sheets. A fixed `--min-nodes` also changes the effective area cutoff as the stride changes.

### Units and coordinates

Keep `--box`, `--axis`, `--voxel`, anchors and slab names in original scan units. `--half` averages each 2 × 2 × 2 block with integer rounding `(sum + 4) / 8`, starting at the box's low corner. It drops a final unpaired voxel on each odd-length axis. It doubles the internal µm per voxel and halves the default stride, bridge, stitch and consolidation reaches to 4, 14, 20 and 42. Explicit values are working voxels regardless of argument order. Tile dimensions and 20-voxel padding stay on the processing grid. Cell counts, patch radius in strides, filters and thresholds retain their meanings.

For each even low bound the output coordinate is `2 * working + 0.5`. For an odd low bound it is `2 * working + 1.5`, since the working box starts at the integer floor of half that bound. The axis uses the inverse transform, including the center offset. Align neighboring crops to the same parity for consistent pooling.

Piece x,y,z, bounding boxes and saved graph positions are in scan voxels. Graph spacing is multiplied by two. Winding, normals, cell IDs and missing coordinates retain their meaning. `record.json` and `meta.json` contain the scan voxel pitch and effective scan stride, with piece `scale = [1/stride, 1/stride]`. Widths, heights and areas are already physical. **Do not rescale these files again.** The binary graph contains no pitch field. Pass the original voxel size and the effective stride (12 for half6, 16 for half8) to `unroll-stitch`. Use the same grid for adjoining slabs. Graph anchors are read back in scan units and matched within one scan voxel.

## Memory

On 23 December 2026 the server's process high-water marks (`VmHWM`) for tracing 768-plane slabs were 9.4 GB on PHerc0490B and 9.7 GB on PHerc0800 with five or six threads. Both were still running. These are lower bounds on their final peaks. Allow about 10 GB for tracing and additional memory for reading.

Our search process, including the CT brick store, flattening and Reader V3, reached 13.6 GB with one reader and 24.2 GB with two. These are separate process observations. They do not measure a combined peak or establish the packaged driver's memory use. There are no laptop measurements.

**For full resolution on a tight memory budget, use the measured `solver` mode.** Set `HX_SLOW_CREST=1` and leave `HX_SLOW_SOLVER` unset. The original crest processes tiles in sequence. Across the three boxes this mode used 1,647-1,667 MiB peak by the per-box medians, within 1 MiB of the original in each case. It retains the faster winding solver. The example uses the same scan parameters as the PHerc0343 slab command above.

```sh
HX_SLOW_CREST=1 OMP_NUM_THREADS=4 ./unroll-trace --no-device \
  --surface surface.npy --box "$BOX" --axis axis.json --voxel 8.64 --curl 1 \
  --draw-jobs 4 --timings --out pieces-low-memory
```

The fast crest keeps a separate set of working arrays for each active tile. To keep both fast paths, try `OMP_NUM_THREADS=2` and `--draw-jobs 2` on an OpenMP build. Measure again on your own slab. The published runs used four threads. A future option could cap only the worker count at the `each_block` call in `trace_crest.h`, leaving the other stages free to use all threads. The shipped code caps crest workers at eight.

Start with **one slab**. Measure its peak memory, including the pooled volume, graph and draws. Leave room for the OS and other work. Divide the remaining RAM by that peak and the available CPU count by the workers per job. Round both limits down and use the smaller one. Box peaks do not predict the memory needed for a whole slab. Pin concurrent jobs to disjoint CPU sets where possible. `OMP_NUM_THREADS` and `--draw-jobs` alone do not constrain flattening pthreads. For a 768-plane slab with 192 planes of overlap, advance 576 planes in original scan coordinates.

## Solver certificate

The fast CPU solve starts a cold winding problem from a weighted forest and retains dual flow between cuts. Each draw starts from the exact winding and constructs fresh slopes for its reweighted terms. For residual `r = x[q] - x[p] - k`, a supporting slope is `up` at positive r, `-down` at negative r, and any value in that interval at zero. `wind_proven` reconstructs the slopes and checks the net balance at every node and the integer energy before returning. Balanced slopes make the sum of the supporting lines constant, equal to the returned cost. This proves a global minimum for that graph and those weights. Tied solutions can change votes and merges. Changes to crest rounding or resolution can change the graph itself.

## Repeat the measurements

`measure.py` runs sequential comparisons on local data. The example below uses the box bounds, pitch and curl from the report. Save it as `cases.json`. Replace the paths with matching full-resolution m7 arrays and axis files. Paths are relative to the working directory. Bounds are half-open in z, y, x order.

```json
[
  {"name":"PHerc0343", "surface":"PHerc0343.zarr/0", "axis":"axes/PHerc0343.json",
   "box":[9984, 10176, 3912, 4936, 4160, 5184], "voxel":8.64, "curl":1,
   "reference":"reference.npz"},
  {"name":"PHerc1545", "surface":"PHerc1545.zarr/0", "axis":"axes/PHerc1545.json",
   "box":[10432, 10624, 2208, 3232, 1632, 2656], "voxel":9.362, "curl":-1},
  {"name":"PHerc0175A", "surface":"PHerc0175A.zarr/0", "axis":"axes/PHerc0175A.json",
   "box":[7424, 7616, 2704, 3728, 4064, 5088], "voxel":8.64, "curl":-1}
]
```

A cropped `.npy` is also accepted. Supply `origin` as three integers or a matching `.npy.json` sidecar with six bounds. Omitting `box` takes the entire input. Use `min_nodes` to override the default 48. Omit `reference` when no checked sheet is available. The optional NPZ contains matching 2D x, y and z node arrays in scan coordinates with negative missing values. Scoring uses SciPy, tifffile and OpenCV and runs outside the tracer timer.

```sh
python3 "$release/measure.py" cases.json --binary ./unroll-trace \
  --threads 4 --warmups 0 --repeats 3 \
  --modes old solver crest full half6 half8 --output rerun.json
```

The script pins the tracer to the first N allowed logical CPUs on Linux. Elsewhere thread counts are requests. It alternates mode order and uses separate temporary output folders. Input preparation is outside the timer. Pooling is part of the tracer. One JSON file is updated after each trial with raw values, stage times, the binary digest, medians, ranges and same-thread wall-time ratios. Use a new output filename and keep stderr. Failed trials, unexpected crest fallback or differences in same-crest pairs result in a nonzero exit.

For a separate scaling study on a quiet machine, try `--threads 1 4 8 16 --warmups 1 --repeats 3`. Warmups have negative repeat numbers and are excluded from medians. Check the memory budget first.
