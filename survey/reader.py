"""Reader V3 export and CPU inference on windows over the actual papyrus."""
import importlib.machinery
from pathlib import Path
import sys
import tempfile
import threading
import types

import cv2
import numpy as np


HEIGHT, WIDTH = 832, 448


def load_network(checkpoint, villa):
    """Use villa's model definitions directly, avoiding unrelated package initializers."""
    import torch

    if villa:
        source = Path(villa) / "vesuvius" / "src" / "vesuvius"
        for name in ("vesuvius", "vesuvius.ink_detection", "vesuvius.models",
                     "vesuvius.models.build"):
            package = types.ModuleType(name)
            package.__path__ = [str(source.joinpath(*name.split(".")[1:]))]
            package.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
            sys.modules[name] = package
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.models.model import make_model

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = dict(saved["config"])
    # These are training-only settings required by villa's configuration parser.
    config["loss"] = {"bce_label_smoothing": .5, "dice_label_smoothing": 0.0}
    model = make_model(InkConfig.from_mapping(config))
    weights = next(saved[key] for key in ("ema_model", "state_dict", "model_state_dict", "model")
                   if isinstance(saved.get(key), dict))
    model.load_state_dict({k.removeprefix("module."): v for k, v in weights.items()})
    return model.eval()


def convert(checkpoint, villa, destination):
    """Export a static [batch,channel,layer,row,column] input. No JIT trace is needed."""
    import torch
    import openvino as ov

    class Ink(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = load_network(checkpoint, villa)

        def forward(self, image):
            result = self.model(image)
            if isinstance(result, dict):
                result = result["ink"]
            if isinstance(result, (list, tuple)):
                result = result[0]
            return result.sigmoid()

    example = torch.randn(1, 1, 17, HEIGHT, WIDTH)
    exported = torch.export.export(Ink().eval(), (example,))
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        xml = Path(tmp) / destination.name
        ov.save_model(ov.convert_model(exported), str(xml), compress_to_fp16=False)
        xml.with_suffix(".bin").replace(destination.with_suffix(".bin"))
        xml.replace(destination)


def prepare_model(model, villa):
    """Accept an existing XML/BIN pair or convert a local checkpoint once."""
    model = Path(model)
    if model.suffix == ".xml":
        xml = model
    else:
        xml = model.with_name(f"{model.stem}-{HEIGHT}x{WIDTH}.xml")
        if not (xml.exists() and xml.with_suffix(".bin").exists()):
            convert(model, villa, xml)
    if not (xml.is_file() and xml.with_suffix(".bin").is_file()):
        raise FileNotFoundError(f"Missing OpenVINO XML/BIN pair for {xml}")
    return xml


def lookup(tile):
    """Build the exact histogram-based clipped median/MAD table, padding included."""
    hist = np.bincount(tile.ravel(), minlength=256).astype(np.int64)
    cumulative = hist.cumsum()
    count = cumulative[-1]
    lo = int(np.searchsorted(cumulative, .01 * (count - 1), "right"))
    hi = int(np.searchsorted(cumulative, .99 * (count - 1), "right"))
    clipped = hist.copy()
    clipped[lo] += clipped[:lo].sum()
    clipped[:lo] = 0
    clipped[hi] += clipped[hi+1:].sum()
    clipped[hi+1:] = 0
    midpoint = .5 * (count - 1)
    median = int(np.searchsorted(clipped.cumsum(), midpoint, "right"))
    values = np.arange(256)
    deviations = np.bincount(np.abs(values - median), clipped, 256).cumsum()
    scale = 1.4826 * int(np.searchsorted(deviations, midpoint, "right"))
    if scale < 1e-6:
        mean = (hist * values).sum() / count
        scale = max(float(np.sqrt((hist * (values - mean) ** 2).sum() / count)), 1e-3)
    return ((np.clip(values, lo, hi) - median) / scale).astype(np.float32)


def starts(length, tile):
    if length <= tile:
        return [0]
    return sorted({*range(0, length - tile + 1, tile - 40), length - tile})


def placements(centre):
    """Find occupied row bands from a 16-pixel lattice, column strip by column strip."""
    height, width = centre.shape
    occupied = centre[::16, ::16] > 0
    todo = {}
    for x in starts(width, WIDTH):
        rows = np.flatnonzero(occupied[:, x // 16:(x + WIDTH) // 16 + 1].any(1))
        if not len(rows):
            continue
        for band in np.split(rows, np.flatnonzero(np.diff(rows) > 5) + 1):
            top, bottom = int(band[0]) * 16, min(height, int(band[-1]) * 16 + 16)
            if bottom - top <= HEIGHT:
                offsets = [(top + bottom - HEIGHT) // 2]
            else:
                offsets = [top + v for v in starts(bottom - top, HEIGHT)]
            for y in offsets:
                todo[min(max(0, y), max(0, height - HEIGHT)), x] = None
    return list(todo)


def inputs(layers, reverse):
    """Reverse depth only. Never mirror the chart."""
    if reverse:
        layers = layers[::-1]
    for y, x in placements(layers[8]):
        tile = layers[:, y:y+HEIGHT, x:x+WIDTH]
        if tile.shape[1:] != (HEIGHT, WIDTH):
            tile = np.pad(tile, ((0, 0), (0, HEIGHT - tile.shape[1]), (0, WIDTH - tile.shape[2])))
        yield (y, x), lookup(tile)[tile][None, None]


def quarter(image):
    """Discard incomplete rows and columns before the 4x area reduction."""
    height, width = (n // 4 for n in image.shape)
    return cv2.resize(image[:4*height, :4*width], (width, height), interpolation=cv2.INTER_AREA)


def ramp(size):
    index = np.arange(size)
    return np.minimum(index + 1, size - index).clip(max=32).astype(np.float32)


class Reader:
    """One OpenVINO CPU model per reader worker with overlapping weighted tiles."""
    def __init__(self, xml, threads):
        import openvino as ov

        core = ov.Core()
        model = core.read_model(str(xml), str(xml.with_suffix(".bin")))
        self.streams = max(1, threads // 2)
        self.model = core.compile_model(model, "CPU", {
            "INFERENCE_NUM_THREADS": threads,
            "NUM_STREAMS": self.streams,
            "PERFORMANCE_HINT": "THROUGHPUT",
            "INFERENCE_PRECISION_HINT": "f32",
            "ENABLE_CPU_PINNING": False,
        })
        self.queue = ov.AsyncInferQueue
        self.weights = np.outer(ramp(HEIGHT), ramp(WIDTH))

    def __call__(self, layers, reverse=False):
        height, width = layers.shape[1:]
        sums = np.zeros((max(height, HEIGHT), max(width, WIDTH)), np.float32)
        mass = np.zeros_like(sums)
        queue = self.queue(self.model, self.streams)
        lock = threading.Lock()

        def blend(request, position):
            y, x = position
            scores = request.get_output_tensor(0).data[0, 0]
            with lock:
                sums[y:y+HEIGHT, x:x+WIDTH] += scores * self.weights
                mass[y:y+HEIGHT, x:x+WIDTH] += self.weights

        queue.set_callback(blend)
        for position, tensor in inputs(layers, reverse):
            queue.start_async({0: tensor}, position)
        queue.wait_all()
        return (sums / np.maximum(mass, 1e-6))[:height, :width]
