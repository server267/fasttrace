# Survey a slab with Reader V3

This driver starts from existing m7 predictions and writes strips, ink maps and a ranked list of places to inspect. We chose the three comparison slabs because published sheets with known text pass through them. The tracer never saw those sheets. After tracing, we chose strips by 3D overlap alone.

## Inputs

1. Build the [CPU tracer](../README.md#quick-start-on-linux) from [HerculeX](https://github.com/adambetka2/HerculeX.git) at commit `d1d5c6cf2c4ebc9788efed03323bdba34d4bea52`. Keep the full checkout beside this repository as `../HerculeX`. The driver uses its `unroll/plan.py` for the papyrus mask, unless given a matching 1/16-resolution mask as `--mask mask.npy`. Keep any Python dependencies used by that checkout available.
2. Get the [Reader V3 checkpoint](https://huggingface.co/domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth) under the MIT licence. Download **reader-v3.pth** from revision `aee1d64bced4eb35546348f3d276b9e2a0b99c46` into `models/` and verify the SHA-256 below. Use the [villa source](https://github.com/ScrollPrize/villa) beside the release as `../villa` for the network definition. The source layout used here is present at `adbc99aab32a9b3c960b4da54c25d2ccc8247433`, under `vesuvius/src/vesuvius/ink_detection`. The first run uses PyTorch on the CPU, exports through `torch.export` and saves a float32 OpenVINO XML/BIN pair beside the checkpoint. To reuse an existing conversion, pass `--model models/reader-v3-832x448.xml` with its matching BIN. That path skips PyTorch and villa.
3. Download the active [vesuvius-center-lines](https://huggingface.co/datasets/SharpMeow/vesuvius-center-lines/tree/99ea1e2bba1c3d53e36406e038a1378d9f19d1e3) JSON for the scroll **and scan** in [volumes.json](volumes.json). For PHerc0343 use scan `20250521140437`. Save it as `axis.json`. The driver accepts `control_points` with z, x and y fields, `knots_z_x_y` or a list of [z,x,y] knots in full-resolution voxels. Use the identical file when comparing two runs. See [the three axis downloads](#published-grids).
4. The catalogue pairs each scroll with its CT and m7 URLs and curl direction. A run downloads the mask input if needed, m7 chunks covering the slab and CT chunks touched by the selected strips. No CT volumes, predictions, axes or model weights are included in this repository.

Reader V3 checkpoint SHA-256

```text
ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a
```

From the top of the repository, use a Python environment with NumPy, SciPy, OpenCV, tifffile, Numba, numcodecs, requests and OpenVINO. Install a CPU PyTorch build supporting `torch.export` if converting a checkpoint. Build the C sampler to match the measured path. Without the library the driver uses Numba.

```sh
python3 -m pip install -r survey/requirements.txt
python3 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install einops timm huggingface-hub
gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC survey/flat.c -lm -o survey/libflat.so
python3 -m survey.test_offline -v
```

The tests use small local Zarr arrays, generated grids and a stand-in for network scores. They need no network, weights, tracer or GPU. Run them before and after building the library to exercise both samplers.

## Run one slab

From the top of the repository, after setup, this reads the largest strips covering at least 40 cm², or all eligible strips if there is less. Use a disk with ample free space for the temporary half slab and the uncompressed CT chunks.

```sh
python3 -m survey PHerc0343 9700 --axis axis.json --villa ../villa \
  --threads 5 --reader-threads 10 --area 40 --scratch scratch --out run0343
```

The interval is [9700,10468) in full-resolution voxels. An exact CT or m7 URL from the catalogue can replace the scroll name. For local mirrors, copy the catalogue, change `ct` to the level-0 directory and `m7` to its parent Zarr group, then pass `--catalogue local.json`. Both arrays must be cubic-chunked, C-order uint8 Zarr v2. CT chunks must be 128³. Use `--mask` or mirror CT level 4 or the listed `mask_ct` as well.

* `--stride 8 --minimum 0.8 --faces inward` are the defaults. The minimum is in cm². `--faces both` adds a control and `--faces other` switches sides for unambiguous strips. `--keep` retains packed CT.
* `--threads` controls tracing. `--reader-threads` controls each CPU reader and sampler. Lower `--io-workers` and `--ct-workers` to reduce concurrent requests. For several starts on one scroll, put the plane numbers after the scroll name. The driver queues completed traces for reading with `--jobs 1 --readers 2` by default. Allow for multiple slabs and models in memory.
* Rerunning the same command reuses completed stages. Use a fresh directory after changing inputs, software or models. `--alternate file.json` accepts a mapping from scroll to `name`, `ct` and a 3 × 4 `matrix` from alternate xyz to published xyz. Alternate readings go to a sibling folder suffixed with the supplied name.

Start with **v3.tsv**. Each row gives the longest line score, number of marks, ink share, face, estimated written side, area, pixel bounds and strip ID. Look up that ID in **v3/strip-NNNN.npz**. Arrays `f` and/or `r` are uint8 ink maps. `c` is the mean of the three middle CT layers reduced to the same size. `x,y,z` are the coarser node grids. The JSON string `info` contains the node pitch `k` and voxel size `um`. One stored map pixel spans four scan voxels. Windows are 26 mm across at 8 mm intervals. They rank by aligned marks and then total marks. Scores only suggest where to look.

**pieces/** contains the tracer output and trace log. **strips/** holds upright TIFF grids, metadata and `strips.jsonl`, which maps each strip back to a piece. The driver reads whole strips in descending order of valid node count. It writes **done** when complete.

## Match the reference driver

The packaged driver passed our PHerc0343 comparison at z = 9700 with a 60 cm² reading target and GCC from the conda toolchain. All 183 of 183 strips had identical node positions (maximum difference 0.0 voxel). The lowest correlation across 10 ink maps was 0.99999991.

The [recorded result](../results/parity.json) covers one slab, the same tracer and model, and the same input grids. The two full run folders are not distributed.

To compare existing runs without rerunning anything, use

```sh
python3 -m survey.verify REFERENCE NEW > check.json
```

The checker requires identical strip IDs and counts, valid-node masks, grid shapes and a maximum 3D displacement of 0.01 voxel. It also checks map IDs, face keys, node positions and image shapes. Each corresponding raw ink map must have Pearson r ≥ 0.99 over the entire image. Empty inputs and undefined correlations fail. The exit code is zero on success. Use `--maps v3near` when comparing the separate sheet-selection runs.

## Compare with a public sheet

We chose the slabs for known text. FastTrace used only m7 and the scan inputs during tracing. The published sheet enters at strip selection, where geometry alone determines overlap. [Provenance and limitations](../docs/comparison.md#how-the-published-sheets-were-made) explain the shared m7 input and the two articles that omit exact segment IDs.

### Published grids

Use the scan-specific mesh from each of these prefixes in `s3://vesuvius-challenge-open-data/`. The intermediate `mesh/intermediate/tifxyz_flattened/` is also listed in the store. Choose the final grid for the stated scan, especially for PHerc0306B, which has more than one reconstruction.

* **PHerc0343**: [mesh metadata](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343/segments/20261007213123-concat_w047-w048_R5B2_z9500-11000/mesh/20261007213123-on-20250521140437-8.64um.tifxyz/meta.json), [axis](https://huggingface.co/datasets/SharpMeow/vesuvius-center-lines/resolve/99ea1e2bba1c3d53e36406e038a1378d9f19d1e3/lines/PHerc0343/PHerc0343_20250521140437_finder-v2_umbilicus.json)  
  `PHerc0343/segments/20261007213123-concat_w047-w048_R5B2_z9500-11000/`  
  `mesh/20261007213123-on-20250521140437-8.64um.tifxyz/`
* **PHerc0306B**: [mesh metadata](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0306B/segments/20261028110559-w074own_touchup_V5Rc/mesh/20261028110559-on-20250521133212-8.64um.tifxyz/meta.json), [axis](https://huggingface.co/datasets/SharpMeow/vesuvius-center-lines/resolve/99ea1e2bba1c3d53e36406e038a1378d9f19d1e3/lines/PHerc0306B/PHerc0306B_20250521133212_finder-v2_umbilicus.json)  
  `PHerc0306B/segments/20261028110559-w074own_touchup_V5Rc/`  
  `mesh/20261028110559-on-20250521133212-8.64um.tifxyz/`
* **PHerc0211**: [mesh metadata](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz/meta.json), [axis](https://huggingface.co/datasets/SharpMeow/vesuvius-center-lines/resolve/99ea1e2bba1c3d53e36406e038a1378d9f19d1e3/lines/PHerc0211/PHerc0211_20250821151803_bucket_umbilicus.json)  
  `PHerc0211/segments/20261028201525-crop1711-lines123-v9/`  
  `mesh/20261028201525-on-20250821151803-9.362um.tifxyz/`

The three linked centre lines are from [vesuvius-center-lines](https://huggingface.co/datasets/SharpMeow/vesuvius-center-lines/tree/99ea1e2bba1c3d53e36406e038a1378d9f19d1e3) at revision `99ea1e2bba1c3d53e36406e038a1378d9f19d1e3`. These three files are CC BY-NC 4.0. Other files in the collection can have different terms. The original driver used the active index. Its cached axes were not archived with the comparison, so exact historical file identity is unverified.

### Repeat the three readings

After [setup](#inputs), run this Bash block from the top of the repository. It fetches four files per published mesh and the axis from the pinned dataset. It starts new surveys and renders both published faces with the same reader. Allow room for CT chunks and the model. Use fresh output folders. Save an existing model conversion under `models/` to reuse it.

```bash
set -e
bucket=https://vesuvius-challenge-open-data.s3.amazonaws.com
lines=https://huggingface.co/datasets/SharpMeow/vesuvius-center-lines/resolve/99ea1e2bba1c3d53e36406e038a1378d9f19d1e3/lines
mkdir -p axes controls runs comparisons
repeat_sheet() {
    local scroll=$1 z0=$2 curl_sign=$3 segment=$4 scan=$5 source=$6
    local grid="grids/$segment" axis="axes/$scroll.json"
    local mesh="$scroll/segments/$segment/mesh/${segment%%-*}-on-$scan.tifxyz"
    local known="controls/CTL_${scroll}_$segment.npz" run="runs/${scroll}_${z0}_c$curl_sign"
    mkdir -p "$grid"
    curl -fsSL "$lines/$scroll/${scroll}_${scan%%-*}_${source}_umbilicus.json" -o "$axis"
    for file in x.tif y.tif z.tif meta.json; do
        curl -fsSL "$bucket/$mesh/$file" -o "$grid/$file"
    done
    python3 -m survey "$scroll" "$z0" --axis "$axis" --villa ../villa --out "$run" --area 60
    python3 -m survey.sheet public "$scroll" "$grid" "$known" --axis "$axis" --villa ../villa
    python3 -m survey.sheet near "$scroll" "$known" "$run" --axis "$axis" --villa ../villa
    python3 -m survey.sheet compare "$known" "$run/v3near" "comparisons/$scroll.jpg" --context
}
repeat_sheet PHerc0343 9700 1 20261007213123-concat_w047-w048_R5B2_z9500-11000 20250521140437-8.64um finder-v2
repeat_sheet PHerc0306B 9216 -1 20261028110559-w074own_touchup_V5Rc 20250521133212-8.64um finder-v2
repeat_sheet PHerc0211 8320 -1 20261028201525-crop1711-lines123-v9 20250821151803-9.362um bucket
```

A supplied public NPZ can replace the `public` render. It needs node arrays `x,y,z`, a centre image `c` and both Reader V3 maps `f,r`. The source grid must already be in the same coordinate frame, with node step given by `meta.json` scale (default 20 voxels if absent). No registration or refinement takes place. The historical NPZs are not shipped. A fresh render may differ if the grid, axis, sampling or software changes.

With those NPZs and strip maps already present, `python3 -m survey.examples --controls controls --runs runs --out comparisons` repeats just the three comparisons offline. Add `--context` for the full strip and same-region XY views. That option reads a 512 × 512 CT slice per scroll from the catalogue, or from a mirror via `--catalogue`. It centres the cut on a matched point nearest the median matched coordinates. The two overlays intersect the published and strip grids with that same z plane. The single strip is the one contributing most matched pixels. Inspect the fibres on the full-size image.

### Reading the reports

The `near` step considers all cleaned strips, independent of the ordinary area budget and ink ranking. It upsamples the public grid by four and ranks strips by area within three voxels. It reads at most four with more than 0.15 cm² each into an empty `v3near/`, choosing the inward order by majority. Do not mix these maps with the area-ranked `v3/` maps.

The final step writes a JSON file beside the image. `in_slab` counts valid published pixels with interpolated scan z in [z0, z0 + 768). If the parent run has a `box.json`, the check also clips x and y to those half-open bounds and uses the recorded z end. Its matched share divides the matched subset by that full denominator, including uncovered papyrus. These are nominal areas in the flattened chart. Each pixel spans four scan voxels per side.

For continuity with the original experiment, `pixels`, `area_cm2`, the **median of matched distances (limit 3 voxels)**, correlations and ink shares use all valid published pixels with a strip neighbour inside the distance limit. This includes any matches just beyond the z boundaries. Pixel validity requires interpolated node validity above 0.999 and a nonzero centre image. No rectangular crop enters the coverage denominator.

Both surfaces and both scores use the same nearest strip pixel. The CT panels share a 1st-99th percentile window on matched pixels. Both ink rows are black where no strip overlapped. Correlation uses `clip((score / 255 - 0.34) / 0.36, 0, 1)` and ink share counts raw scores above 135. The display uses the higher correlation of the two published faces. The report includes both, plus the file, order and number of matches for each strip. A constant map has undefined correlation.

The [separate geometry report](../results/coverage.json) compares **all** cleaned strips and **only the selected strips** against those published pixels. It uses the full box and the 4× interpolated strip TIFF grids, without requiring a nonzero strip CT image. The comparison JSON instead uses the stored map dimensions and requires a nonzero CT sample on both sides. Small differences are possible. The geometry report also gives a six-voxel sensitivity check. It uses no ink scores.

```sh
python3 -m survey.coverage --controls controls --runs runs > coverage-rerun.json
```

## Conventions retained for comparison

* The mask zeroes voxels **before** the 2 × 2 × 2 sum. Add four and divide by eight with integer truncation, even at the mask edge. Start on an even z plane. The original floors odd bounds and can leave a gap at a chunk boundary.
* The driver supplies an already pooled volume, halved box and axis, doubled voxel pitch and `--bridge 14 --stitch 20 --consolidate 42`. Adding the tracer's `--half` would pool twice. After tracing, positive TIFF coordinates become `2 × value + 0.5`. The piece scale is updated. Other raw piece metadata can remain in half-resolution units. Use the cleaned strip metadata for full-resolution bounds.
* A strip needs a vertical cosine above 0.6 in magnitude and a z slope above 0.35 node pitches. After a binary opening, each qualifying component is closed within its crop. Reversed components rotate 180° so z increases down the chart while preserving the face.
* CT selection checks the eight corners 12 voxels from each node. The mask check includes an extra cell below y and x but none below z. Prefetch counts whole strips to 102% of the target without the reading loop's minimum filter. Missing chunks and HTTP 403 or 404 responses count as zero. A permissions failure can therefore look like air. Inspect the reported chunk counts.
* Each 128³ chunk is packed into contiguous 16³ blocks. C samples 17 layers at offsets -8 through +8. It returns zero for negative coordinates. The Numba fallback can interpolate a partial value just below zero. For comparisons use the same sampler on both sides.
* The written side is assumed to face the centre. When the grid normals point inward, order `f` runs from outer to inner. Order `r` reverses only depth. For inward fractions from 0.2 through 0.8 the regular survey reads both orders. The comparison prefers `f` if handed a map containing both. Use the single-face `near` maps to reproduce the experiment.
* The reader locates papyrus on a 16-pixel lattice in layer 8. It places 832 × 448 tiles with a nominal 40-pixel overlap, clips and normalizes each padded tile, blends with 32-pixel edge ramps, then crops to multiples of four and area-averages to quarter size.
* The comparison reads the scroll from the run's `settings.json` and looks up its voxel pitch in [the catalogue](volumes.json). For standalone maps, pass the matching identifiers, for example `--scroll PHerc0211 --z0 8320`. If the run used a custom catalogue, pass the same `--catalogue` file. Area in cm² is `pixels × (4 × pitch_in_µm × 0.0001)²`. For PHerc0211, scan `20250821151803` has a pitch of 9.362 µm, giving 3.15 cm² in common.

## Whole slabs behind the pictures

These observations come from the original driver on a 2014 two-socket Xeon server, 48 threads, shared with other jobs. Each slab had 768 planes. Tracing used five threads. Times below are wall seconds.

| Slab and first plane | Fetch pooled m7 | Trace | Pieces and area | Largest piece | Clean strips and area | Retained |
|---|---:|---:|---:|---:|---:|---:|
| PHerc0343 9700 | 58 s | 614 s | 221 / 373 cm² | 17.0 cm² | 183 / 334 cm² | 90% |
| PHerc0306B 9216 | 51 s | 413 s | 271 / 541 cm² | 23.0 cm² | 241 / 514 cm² | 95% |
| PHerc0211 8320 | 52 s | 205 s | 186 / 312 cm² | 15.8 cm² | 154 / 286 cm² | 92% |

Separately, 17-layer Reader V3 inference through OpenVINO took 71 CPU seconds per cm². Fetching CT for 60 cm² of strips involved 6-11 GB of chunks in 90-150 seconds. The [tracing benchmark](../docs/reference.md#results) measures a different stage. Reading every traced cm² would give an estimated combined gain of about 1.2× before fetching. The average cleaned strip in these three slabs was about 2 cm². The 15.8-23.0 cm² maxima refer to uncut pieces.

Whole slabs ran only on the server. The half-resolution tracer reached about 10 GB and the separate search driver reached 13.6 GB with one reader or 24.2 GB with two. The packaged driver's peak is unknown. PHerc0268 took about 43 minutes per 768-plane slab. [Memory and timing limits](../docs/reference.md#memory)
