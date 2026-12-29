"""Small deterministic tests. No network, tracer, CT scan, checkpoint or GPU needed."""
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import tifffile

from . import bricks, geometry, rank, reader, scan, sheet, trace, verify, volume
from .geometry import Grid


def plane(rows=12, cols=14, step=4, depth=60):
    row, col = np.indices((rows, cols), dtype=np.float32)
    return Grid(np.full_like(col, depth), 12 + col * step, 12 + row * step, step)


def write_grid(path, grid):
    path.mkdir(parents=True)
    for name, array in zip("xyz", grid.xyz):
        tifffile.imwrite(path / f"{name}.tif", array)
    (path / "meta.json").write_text(json.dumps({"scale": [1 / grid.step] * 2}))


def local_volume(folder, chunk):
    folder.mkdir(parents=True)
    (folder / ".zarray").write_text(json.dumps(dict(dtype="|u1", dimension_separator=".",
        shape=chunk.shape, chunks=chunk.shape, order="C", compressor=None)))
    chunk.tofile(folder / "0.0.0")
    return volume.Volume(folder, 1)


def gradient():
    return np.broadcast_to(np.arange(128, dtype=np.uint8), (128, 128, 128)).copy()


class Offline(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.scan = volume.resolve_scan("PHerc0343")

    def test_pool_and_box(self):
        # Four masked-off samples count as zeros. A half integer rounds upward.
        mask = np.array([[[True, False]]])
        indices = [np.zeros(2, int), np.zeros(2, int), np.arange(2)]
        pooled = trace.pool(np.full((2, 2, 2), 5, np.uint8), mask, indices)
        self.assertEqual(pooled.item(), 3)
        data = np.full((32, 32, 32), 255, np.uint8)
        source = local_volume(self.root / "m7", data)
        path = self.root / "half.npy"
        bounds = trace.half_slab(source, np.broadcast_to(mask, (2, 2, 2)), 2, 770, path, 1)
        self.assertEqual(bounds, [1, 16, 0, 16, 0, 16])
        result = np.load(path)
        self.assertTrue((result[:, :, :8] == 255).all())
        self.assertTrue((result[:, :, 8:] == 0).all())
        crop = source.crop((-2, 0, 0), (1, 1, 1), 1)
        self.assertEqual(crop.ravel().tolist(), [0, 0, 255])

    def test_trace_convention(self):
        self.assertEqual(self.scan, volume.resolve_scan(self.scan["ct"]))
        args = trace.command("tracer", self.scan, "vol", "axis", [4850, 5234, 0, 30, 0, 40],
                             "pieces", 8, .8, 1)
        self.assertNotIn("--half", args)
        flags = dict(zip(args[1:args.index("--timings"):2], args[2:args.index("--timings"):2]))
        self.assertEqual([flags["--" + k] for k in ("voxel", "stride", "bridge", "stitch",
                                                     "consolidate")], ["17.28", "8", "14", "20", "42"])
        self.assertEqual(args[-1], str(int(.9 * .8 / (16 * 8.64e-4)**2)))
        folder = self.root / "piece"
        grid = plane()
        grid.x[0, 0] = -1
        write_grid(folder, grid)
        trace.restore(folder, 8)
        trace.restore(folder, 8)
        loaded = Grid.load(folder)
        self.assertEqual(loaded.x[0, 0], -1)
        self.assertEqual(loaded.x[1, 1], 120.5)
        self.assertEqual(loaded.step, 16)

    def test_turn_and_face(self):
        grid = plane(48, 18)
        grid.z[24:] = grid.z[:24][::-1]
        parts = list(geometry.split(grid, 20))
        self.assertEqual([turned for _, _, turned in parts], [False, True])
        for strip, _, _ in parts:
            self.assertTrue(np.all(np.diff(strip.z[:, 4]) > 0))
        self.assertLess(parts[1][0].y[5, 6], parts[1][0].y[5, 5])
        grid = plane()
        knots = np.array([[0, 0., 40], [100, 0., 40]])
        self.assertGreater(geometry.inward(grid, knots)[0], .8)
        self.assertEqual([scan.faces(f, "inward") for f in (.1, .2, .5, .8, .9)],
                         ["r", "fr", "fr", "fr", "f"])
        self.assertEqual(scan.faces(.9, "other"), "r")
        self.assertEqual(scan.faces(.1, "both"), "fr")
        moved = grid.transform([[1, 0, 0, 3], [0, 1, 0, 4], [0, 0, 1, 5]])
        np.testing.assert_array_equal(moved.x, grid.x - 3)

    def test_bricks_and_layers(self):
        source = self.root / "ct"
        local_volume(source, gradient())
        grid = plane(depth=64)
        grid.x[4, 4] = -1
        store = self.root / "bricks"
        bricks.fetch(str(source), store, bricks.touched(grid), 1)
        layers = bricks.Store.open(store).layers(grid, 1)
        self.assertEqual(layers.shape, (17, 48, 56))
        self.assertTrue((layers[:, 16, 16] == 0).all())
        np.testing.assert_array_equal(layers[:, 28, 28], np.arange(72, 55, -1))
        # Sample across a page boundary and a 128-voxel chunk boundary.
        data = np.stack([bricks.pack(gradient()), bricks.pack(gradient() + 128)])
        index = np.array([[[0, 1]]], np.int32)
        tiled = bricks.Store(data, index, np.zeros(3, np.float32))
        result = tiled.layers(plane(depth=127.25), 1)
        np.testing.assert_array_equal(result[:, 20, 20], np.arange(135, 118, -1))

    def test_dense_crop(self):
        from .dense import render
        source = local_volume(self.root / "ct", gradient())
        layers, valid = render(source, plane(depth=64), scale=2., half=2)
        self.assertEqual(valid.shape, (24, 28))
        np.testing.assert_array_equal(layers[:, 10, 10], [66, 65, 64, 63, 62])

    def test_tiles_and_scores(self):
        centre = np.zeros((2200, 900), np.uint8)
        centre[32, 0] = centre[2000, 0] = 1
        self.assertEqual(reader.placements(centre), [(0, 0), (1368, 0)])
        self.assertEqual(reader.starts(900, 448), [0, 408, 452])
        self.assertEqual(reader.placements(np.ones((850, 448), np.uint8)), [(0, 0), (18, 0)])
        raw = np.arange(256, dtype=np.uint8)
        self.assertAlmostEqual(float(reader.lookup(raw)[127]), 0.)
        scores = np.zeros((600, 800), np.uint8)
        for offset in range(60, 560, 80):
            scores[100:152, offset:offset+12] = 220
        windows = list(rank.windows(scores, np.ones_like(scores), 8.64))
        self.assertEqual(windows[0][:2], (7, 7))
        image = np.arange(81, dtype=np.float32).reshape(9, 9)
        np.testing.assert_array_equal(reader.quarter(image), [[15., 19.], [51., 55.]])

    def test_blending(self):
        class Queue:
            def __init__(self, model, streams):
                pass

            def set_callback(self, function):
                self.done = function

            def start_async(self, inputs, position):
                self.input = inputs[0]
                value = self.input[:, :, 0]
                self.done(SimpleNamespace(get_output_tensor=lambda _: SimpleNamespace(data=value)),
                          position)

            def wait_all(self):
                pass

        model = reader.Reader.__new__(reader.Reader)
        model.queue, model.model, model.streams = Queue, None, 1
        model.weights = np.outer(reader.ramp(832), reader.ramp(448))
        layers = np.broadcast_to(np.arange(17, dtype=np.uint8)[:, None, None], (17, 64, 500))
        forward, reverse = model(layers), model(layers, reverse=True)
        self.assertEqual(forward.shape, (64, 500))
        self.assertTrue((reverse > forward).all())

    def test_comparison_uses_catalogue_pitch(self):
        grid = plane()
        scores = np.arange(grid.x.size, dtype=np.uint8).reshape(grid.x.shape) + 60
        arrays = dict(x=grid.x, y=grid.y, z=grid.z, c=np.ones_like(scores),
                      f=scores, r=255-scores)
        maps = self.root / "v3near"
        maps.mkdir()
        public = self.root / "public.npz"
        np.savez(public, **arrays)
        np.savez(maps / "strip-0000.npz", **arrays)
        args = ["survey.sheet", "compare", str(public), str(maps),
                str(self.root / "proof.jpg"), "--threads", "1"]

        def run(*extra):
            out = io.StringIO()
            with patch.object(sys, "argv", [*args, *extra]), patch.object(sys, "stdout", out):
                sheet.main()
            report = json.loads(out.getvalue())
            self.assertEqual(report, json.loads((self.root / "proof.json").read_text()))
            return report

        reference = run("--scroll", "PHerc0343", "--z0", "20")
        (self.root / "settings.json").write_text(json.dumps({"scroll": "PHerc0211", "z0": 20}))
        corrected = run()
        self.assertAlmostEqual(reference.pop("area_cm2"), scores.size * (4 * 8.64e-4)**2, places=12)
        self.assertAlmostEqual(corrected.pop("area_cm2"), scores.size * (4 * 9.362e-4)**2, places=12)
        for result, pitch in ((reference, 8.64), (corrected, 9.362)):
            self.assertEqual(result["voxel_um"], pitch)
            self.assertEqual(result["strip_files"][0]["file"], "strip-0000.npz")
            coverage = result["in_slab"]
            expected = int((grid.z >= 20).sum())
            self.assertLess(expected, result["pixels"])
            self.assertEqual(coverage["public_pixels"], expected)
            self.assertEqual(coverage["matched_pixels"], expected)
            self.assertEqual(coverage["matched_share"], 1.)
            self.assertAlmostEqual(coverage["public_area_cm2"], expected * (4e-4 * pitch)**2)
        for field in ("pixels", "median_voxels", "strip_ink_share", "f", "r"):
            self.assertEqual(reference[field], corrected[field])

    def test_geometry_comparison_and_failure_detection(self):
        grid = plane()
        strip = self.root / "strips" / "strip-0000"
        write_grid(strip, grid)
        maps = self.root / "v3"
        maps.mkdir()
        scores = np.arange(grid.x.size, dtype=np.uint8).reshape(grid.x.shape) + 60
        arrays = dict(x=grid.x, y=grid.y, z=grid.z, c=np.ones_like(scores),
                      f=scores, r=255-scores)
        path = maps / "strip-0000.npz"
        np.savez(path, **arrays)
        local_volume(self.root / "ct", gradient())
        scan_spec = dict(self.scan, ct=str(self.root / "ct"))
        image = self.root / "proof.png"
        report = sheet.compare(arrays, [path], image, 1, um=self.scan["um"],
                               slab=(12, 32), scan=scan_spec, context=True)
        self.assertTrue((self.root / "proof-xy.jpg").is_file())
        self.assertTrue((self.root / "proof-strip.jpg").is_file())
        self.assertEqual(report["in_slab"]["public_pixels"], 5 * grid.x.shape[1])
        self.assertEqual(report["in_slab"]["matched_share"], 1.)
        self.assertEqual(report["strip_files"][0]["matched_pixels"], scores.size)
        self.assertEqual(report["limit_voxels"], 3)
        pixels = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(pixels.shape, (4 * (36 + scores.shape[0]), scores.shape[1]))
        self.assertEqual(report["pixels"], scores.size)
        self.assertAlmostEqual(report["f"]["correlation"], 1.)
        self.assertEqual(report["displayed"], "f")
        self.assertTrue(verify.check(self.root, self.root)["passed"])
        # Mask out one column of strip data. Coverage must use the public
        # denominator, and both score rows must be black where the strip is absent.
        ct = np.full_like(scores, 160)
        ct[:, 5] = 0
        np.savez(path, **dict(arrays, c=ct))
        partial = sheet.compare(arrays, [path], image, 1, um=8.64, slab=(12, 32))
        self.assertAlmostEqual(partial["in_slab"]["matched_share"], 13 / 14)
        panels = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE).reshape(4, -1, 14)[:, 36:]
        self.assertTrue((panels[1:, :, 5] == 0).all())
        self.assertGreater(panels[1, 2, 2], panels[0, 2, 2])
        other = self.root / "different"
        write_grid(other / "strips" / strip.name, grid)
        (other / "v3").mkdir()
        np.savez(other / "v3" / path.name, **dict(arrays, x=grid.x + .02, f=255-scores))
        failed = verify.check(self.root, other)
        self.assertFalse(failed["passed"])
        self.assertGreater(failed["max_node_error"], .01)
        self.assertLess(failed["min_correlation"], .99)

    def test_cli_and_resume(self):
        # Only the external binary and the CPU network are replaced. Exercise
        # on-disk input, cropping, flags, coordinate restoration and output.
        from . import __main__ as driver
        root = self.root
        local_volume(root / "ct", gradient())
        local_volume(root / "m7" / "0", np.full((32, 32, 32), 90, np.uint8))
        scan_spec = dict(self.scan, ct=str(root / "ct"), m7=str(root / "m7"))
        (root / "catalogue").write_text(json.dumps({"PHerc0343": scan_spec}))
        (root / "axis").write_text('{"knots_z_x_y": [[0,0,20], [128,0,20]]}')
        np.save(root / "mask.npy", np.ones((8, 8, 8), bool))
        for suffix in ["xml", "bin"]:
            (root / f"model.{suffix}").touch()
        out = root / "run"
        args = ["survey", "PHerc0343", "0", "--out", str(out), "--catalogue",
                str(root / "catalogue"), "--axis", str(root / "axis"), "--mask",
                str(root / "mask.npy"), "--model", str(root / "model.xml"),
                "--stride", "2", "--threads", "1", "--io-workers", "1",
                "--ct-workers", "1", "--reader-threads", "1", "--minimum", ".0001",
                "--area", ".001", "--faces", "both"]

        def tracer(command, **kwargs):
            def flag(key):
                return command[command.index("--" + key) + 1]
            self.assertEqual(kwargs["env"]["OMP_NUM_THREADS"], "1")
            self.assertEqual(flag("box"), "0:16,0:16,0:16")
            self.assertEqual(json.loads(Path(flag("axis")).read_text())["knots_z_x_y"][1],
                             [64, 0, 10])
            self.assertTrue((np.load(flag("surface")) == 90).all())
            grid = plane(9, 8, 2, depth=14)
            grid.y -= 9
            grid.z -= 10
            write_grid(Path(flag("out")) / "piece-0000", grid)

        def fake(layers, reverse=False):
            return layers[-1 if reverse else 0].astype(np.float32) / 255

        with patch.object(sys, "argv", args), patch.object(trace.subprocess, "run", tracer), \
                patch.object(reader, "Reader", return_value=fake):
            driver.main()
            with patch.object(trace, "trace_slab", side_effect=AssertionError("retrace")):
                driver.main()
        self.assertEqual((out / "done").read_text(), "ok")
        self.assertTrue((out / "v3.tsv").exists())
        self.assertTrue((out / "v3" / "strip-0000.npz").exists())
        grid = Grid.load(out / "pieces" / "piece-0000")
        self.assertEqual(grid.x[0, 0], 28.5)
        self.assertEqual(grid.step, 4)

    def test_strip_to_npz(self):
        # Exercise the actual on-disk stages with a deterministic score stand-in.
        write_grid(self.root / "pieces" / "piece-0000", plane())
        geometry.clean(self.root / "pieces", self.root / "strips", self.scan, .0001, 1)
        self.assertEqual(len(geometry.sheets(self.root)), 1)
        local_volume(self.root / "ct", gradient())
        scan_spec = dict(self.scan, ct=str(self.root / "ct"))
        (self.root / "box.json").write_text("[0,128,0,128,0,128]")
        options = SimpleNamespace(minimum=.0001, area=.001, keep=False, scratch=self.root,
                                  ct_workers=1, reader_threads=1, faces="both")
        knots = np.array([[0, 0., 40], [100, 0., 40]])

        def fake(layers, reverse=False):
            return layers[-1 if reverse else 0].astype(np.float32) / 255

        scan.read_slab(options, scan_spec, knots, np.ones((8, 8, 8)), self.root, fake)
        with np.load(self.root / "v3" / "strip-0000.npz") as result:
            self.assertEqual(result["f"].shape, result["x"].shape)
            self.assertGreater(result["f"][5, 5], result["r"][5, 5])
            self.assertEqual(result["c"][5, 5], 60)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    unittest.main()
