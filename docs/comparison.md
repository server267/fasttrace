# Comparison with published sheets

Starting from existing m7 predictions and CT scans, FastTrace traced and flattened papyrus on a CPU. On the overlapping regions of three published sheets, Reader V3 ink scores correlated at 0.814 to 0.874. We recognised the same letter shapes on PHerc0343 and PHerc0306B. PHerc0211 is fragmentary, with many matching strokes and some clear differences. We knew the texts and judged these shapes by eye. The correlations measure pixel agreement. No one scored a transcription.

To repeat it, see [compare with a public sheet](../survey/README.md#compare-with-a-public-sheet).

We chose these slabs because published sheets with known text pass through them. The tracer never saw those sheets. After tracing, we selected strips by 3D overlap alone. Both approaches start from the same m7 surface prediction, and both readings use the same ink model. This comparison cannot independently validate m7 or confirm a transcription.

We matched each valid published pixel to its nearest strip pixel in 3D within three scan voxels. The median distance describes matched pixels only. We show the better-correlated published face and report the other face as a check.

| Scroll | Slab z | Matched area | Median distance of matched pixels (limit 3) | Ink map r | Ink share, strips / sheet | Other face r |
|---|---|---:|---:|---:|---:|---:|
| PHerc0343 | 9700-10468 | 1.86 cm² (1 strip) | 1.90 voxels | 0.850 | 0.155 / 0.160 | 0.258 |
| PHerc0306B | 9216-9984 | 3.06 cm² (1 strip) | 1.72 voxels | 0.874 | 0.123 / 0.105 | -0.044 |
| PHerc0211 | 8320-9088 | 3.14 cm² (3 strips) | 1.98 voxels | 0.814 | 0.123 / 0.116 | -0.016 |

How much of each published sheet did we recover? The [geometry check](../results/coverage.json) uses valid published pixels inside the slab box. It counts neighbours within three voxels, with or without restricting the search to the strips we read.

| Scroll | Published sheet in slab | Matched by any cleaned strip | Matched by strips compared above |
|---|---:|---:|---:|
| PHerc0343 | 4.27 cm² | 1.86 cm² (43.5%) | 1.86 cm² (43.5%) |
| PHerc0306B | 4.34 cm² | 3.27 cm² (75.4%) | 3.06 cm² (70.5%) |
| PHerc0211 | 4.09 cm² | 3.15 cm² (77.1%) | 3.14 cm² (76.8%) |

For PHerc0343 and PHerc0306B, a single strip supplied the reading in each case. PHerc0211 used three strips. The first table and the last column of the second describe the strips we read. The middle column counts every cleaned strip of the slab, read or not. On these three slabs no matched pixel lay outside the slab box, so both tables give the same areas for the strips we read. [Coverage method](../survey/README.md#reading-the-reports)

## Published sheets and FastTrace strips

Read the four rows from top to bottom. The first two show the published papyrus and FastTrace's own flattened CT in the same frame. The last two show Reader V3 on the published sheet and on FastTrace strips. Both ink rows are black where no strip overlapped. Black there gives no evidence about ink. At original size, 100 pixels span 3.456 mm on PHerc0343 and PHerc0306B (8.64 µm voxels) and 3.745 mm on PHerc0211 (9.362 µm voxels).

[<img src="../pictures/readings/PHerc0343.jpg" width="680" alt="PHerc0343 published and FastTrace papyrus followed by their two Reader V3 maps">](../pictures/readings/PHerc0343.jpg)

*PHerc0343. At original size 100 pixels span 3.456 mm. See also the [comparison JSON](../pictures/readings/PHerc0343.json), the [whole strip](../pictures/readings/PHerc0343-strip.jpg) and the [same region in XY at z = 10093](../pictures/readings/PHerc0343-xy.jpg).*

[<img src="../pictures/readings/PHerc0306B.jpg" width="680" alt="PHerc0306B published and FastTrace papyrus followed by their two Reader V3 maps">](../pictures/readings/PHerc0306B.jpg)

*PHerc0306B. At original size 100 pixels span 3.456 mm. See also the [comparison JSON](../pictures/readings/PHerc0306B.json), the [whole strip](../pictures/readings/PHerc0306B-strip.jpg) and the [same region in XY at z = 9410](../pictures/readings/PHerc0306B-xy.jpg).*

[<img src="../pictures/readings/PHerc0211.jpg" width="680" alt="PHerc0211 published and FastTrace papyrus followed by their two Reader V3 maps">](../pictures/readings/PHerc0211.jpg)

*PHerc0211. At original size 100 pixels span 3.745 mm. See also the [comparison JSON](../pictures/readings/PHerc0211.json), the [whole strip](../pictures/readings/PHerc0211-strip.jpg) and the [same region in XY at z = 8674](../pictures/readings/PHerc0211-xy.jpg).*

## How the published sheets were made

* PHerc0343: the segment notes describe an automatic villa spiral fit on z 9500-11000, snapping the windings to m7, flattening with lasagna on a GPU and joining w047 and w048.
* PHerc0306B: as described in the prize article for this scroll, VC3D GrowPatch followed m7 from a seed on a spiral-fit winding. One end was corrected by snapping it to m7.
* PHerc0211: as described in the prize article for this scroll, the maker stitched neighbouring windings from a full-height spiral fit, refined the surface manually in a VC3D fork and extended it along text rows with model-guided growth.

The last two articles do not give segment IDs, so their descriptions apply to the scrolls and cannot establish every step for the [specific grids used here](../survey/README.md#published-grids).

On PHerc0343 the [packaged driver](../survey/README.md#match-the-reference-driver) reproduced all 183 strips from our reference run with identical node positions. Across 10 ink maps the minimum correlation was 0.99999991. [Parity report](../results/parity.json)
