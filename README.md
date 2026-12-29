# fasttrace

Trace and read scroll surfaces on a CPU: from the m7 surface prediction to ink maps, with no GPU and no hand tracing.

Two results:

- On three slabs with known text, the CPU-only trace reads like the published segments: the ink maps correlate at 0.81 to 0.87, and by eye the letters are the same on two of the three.
- At half resolution the tracer gets through 13-16x more papyrus per CPU-hour than the original. At full resolution it needs 3.2 to 4.4 times less CPU.

[<img src="pictures/readings/PHerc0343.jpg" width="680" alt="PHerc0343: published segment and fasttrace strips">](pictures/readings/PHerc0343.jpg)

*PHerc0343, top to bottom: the published papyrus, our own flattened CT, Reader V3 on the published segment, Reader V3 on our strips. Black means no strip overlapped there.*

## What it is

- three patches for [HerculeX](https://github.com/adambetka2/HerculeX) that make its tracer much cheaper to run on a CPU (faster crest extraction, a faster winding solver, optional half-resolution tracing)
- [`survey/`](survey/README.md), a driver that takes a 768-plane slab, traces it, cleans up the strips, downloads only the CT under the strips it is going to read, flattens them, runs Reader V3 over them and ranks what comes out

The point is to make it cheap to look at a lot of papyrus in scrolls nobody has read yet. HerculeX, the m7 predictions and Reader V3 do the heavy lifting and are not ours. No CT volumes or model weights are in this repo; [get them separately](survey/README.md#inputs).

## Comparison with published segments

We tried it on three slabs where a published segment with known text passes through. The tracer never saw those segments, and the strips to compare were picked by 3D overlap only, never by ink.

| scroll | slab z | overlap | ink map correlation | against the other face |
|---|---|---:|---:|---:|
| PHerc0343 | 9700-10468 | 1.86 cm² | 0.850 | 0.258 |
| PHerc0306B | 9216-9984 | 3.06 cm² | 0.874 | -0.044 |
| PHerc0211 | 8320-9088 | 3.14 cm² | 0.814 | -0.016 |

By eye the letters are the same on PHerc0343 and PHerc0306B ([picture](pictures/readings/PHerc0306B.jpg)). PHerc0211 is fragmentary: many strokes match, some clearly don't ([picture](pictures/readings/PHerc0211.jpg)).

Two caveats. The published segments were themselves made from the same m7 prediction and both readings use the same ink model, so this shows that a CPU-only trace gets you the same surface and the same reading, not that either of them is right. And we only recovered part of each published sheet inside the slab (44%, 71% and 77%). The full comparison is in [docs/comparison.md](docs/comparison.md).

## Speed

Each cell is CPU seconds / cm² traced. Medians of three runs, four threads, one 192 x 1024 x 1024 box per scroll, on a 2014 two-socket Xeon shared with other jobs.

| scroll | original | patched | half res, stride 6 | half res, stride 8 |
|---|---:|---:|---:|---:|
| PHerc0343 | 180.9 / 7.76 | 40.7 / 7.74 | 10.0 / 7.32 | 8.7 / 7.20 |
| PHerc1545 | 144.8 / 11.26 | 43.1 / 11.29 | 10.7 / 10.66 | 9.7 / 10.36 |
| PHerc0175A | 118.5 / 9.18 | 36.7 / 9.18 | 8.5 / 8.99 | 7.4 / 8.92 |

That works out to about 13-16x more papyrus per CPU-hour at half resolution. The patched full-resolution tracer needs 3.2 to 4.4 times less CPU than the original for the same boxes.

Tracing is not the whole bill, though. Reading costs about 71 CPU seconds per cm², so if you read everything you trace, the total only gets about 1.2x cheaper. The gain is real when you trace widely and read selectively.

Raw numbers are in [results/measurements.json](results/measurements.json), and how to repeat them is in [docs/reference.md](docs/reference.md#repeat-the-measurements). `measure.py` is the timing benchmark, `six_boxes.py` checks that the patched tracer gives the same output on six more boxes, and `test.py` is a smoke test.

## Quick start on Linux

You need GCC with OpenMP, pkg-config, and the json-c and libtiff development packages. Clone this repo and HerculeX side by side, then from the directory that holds both:

```sh
git clone https://github.com/adambetka2/HerculeX.git
cd HerculeX
git checkout --detach d1d5c6cf2c4ebc9788efed03323bdba34d4bea52
release=../fasttrace
python3 -m pip install -r "$release/requirements.txt"
for p in "$release"/patches/000*.patch; do git apply "$p" || exit 1; done
gcc -O3 -std=gnu11 -march=native -fno-math-errno -fopenmp -pthread \
  -Iunroll -Iunroll/winding/threads_cuda -I. $(pkg-config --cflags json-c libtiff-4) \
  unroll/trace.c unroll/trace_tiles.c unroll/winding/level_solver.c \
  unroll/winding/sheet_flattening.c unroll/winding/scroll_axis.c \
  $(pkg-config --libs json-c libtiff-4) -lm -o unroll-trace
python3 "$release/test.py" /data/PHerc0343.zarr/0 /data/axis.json
```

`test.py` compares the patched tracer with the original on a small box. It needs a [local PHerc0343 prediction and axis](docs/reference.md#test-inputs). To trace a whole slab, start with [`--half --stride 6`](docs/reference.md#trace-a-slab). To go all the way to ink maps, see [survey/README.md](survey/README.md#run-one-slab).

## Limits

- Whole slabs have only been run on that one 48-thread server. Tracing a slab took about 10 GB of memory. Our search runs, which also read, reached 13.6 GB with one reader and 24.2 GB with two; the peak of the driver in `survey/` was not measured. We have no laptop numbers. Set `HX_SLOW_CREST=1` at full resolution if memory is tight; more in the [memory notes](docs/reference.md#memory).
- Half resolution gives shorter pieces. On PHerc0343 the largest piece went from 28.6 to 17.0 cm² and the area in pieces of at least 1.2 cm² from 331 to 295 cm².
- After cleaning, strips are about 2 cm² on average, and cleaning removes 5-10% of the traced area. Tightly pressed sheets can still merge, and at damaged spots the tracer can slip to the neighbouring turn. Look out for hairpins where a chart doubles back.
- Some scrolls are slow. PHerc0268 took about 43 minutes per slab.
- It doesn't find ink that the reader can't see. By 23 December 2026 we had traced 64 slabs of 14 unread scrolls and read selected strips from each, and found no legible text.

## Licence and data

The [MIT licence](LICENSE) covers our code and the patches. Keep the [HerculeX MIT notice](LICENSE-HerculeX) with the patches. The pictures are derived from [Vesuvius Challenge open data](https://scrollprize.org/data) and are CC BY-NC 4.0; source paths and the dataset citation are in [LICENSE](LICENSE).
