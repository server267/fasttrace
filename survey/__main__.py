"""Run one 768-plane slab or queue several starts for the same scroll."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading

from . import geometry, reader, scan, trace
from .volume import read_axis, resolve_scan


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scroll", help="scroll name or matching CT/m7 URL")
    parser.add_argument("z0", type=int, nargs="+", help="first full-resolution plane(s)")
    parser.add_argument("--out", type=Path, required=True, help="run folder (parent for multiple slabs)")
    parser.add_argument("--catalogue", type=Path, help="custom volumes.json")
    parser.add_argument("--axis", type=Path, required=True, help="matching centre line JSON")
    parser.add_argument("--mask", type=Path, help="precomputed 1/16 papyrus mask, NumPy format")
    parser.add_argument("--herculex", type=Path, default=Path("../HerculeX"))
    parser.add_argument("--tracer", type=Path, default=Path("../HerculeX/unroll-trace"))
    parser.add_argument("--threads", type=positive, default=5, help="OpenMP tracer threads")
    parser.add_argument("--reader-threads", type=positive, default=10)
    parser.add_argument("--io-workers", type=positive, default=16, help="m7 requests")
    parser.add_argument("--ct-workers", type=positive, default=64, help="CT requests")
    parser.add_argument("--readers", type=positive, default=2, help="concurrent slabs to read")
    parser.add_argument("--jobs", type=positive, default=1, help="concurrent slabs to trace")
    parser.add_argument("--stride", type=positive, default=8)
    parser.add_argument("--minimum", type=float, default=.8, help="minimum strip area in cm²")
    parser.add_argument("--area", type=float, default=40., help="cm² to read per slab")
    parser.add_argument("--curl", type=int, choices=(-1, 1))
    parser.add_argument("--faces", choices=("inward", "both", "other"), default="inward")
    parser.add_argument("--alternate", type=Path, help="JSON with a CT URL and inverse grid mapping")
    parser.add_argument("--keep", action="store_true", help="keep packed CT under the run folder")
    parser.add_argument("--scratch", type=Path, help="temporary storage for the pooled slab and CT")
    parser.add_argument("--model", type=Path, default=Path("models/reader-v3.pth"))
    parser.add_argument("--villa", type=Path, help="villa checkout for checkpoint conversion")
    options = parser.parse_args()
    if min(options.z0) < 0 or len(set(options.z0)) != len(options.z0):
        parser.error("Use distinct nonnegative starts")
    if not (options.area > 0 and options.minimum > 0):
        parser.error("Areas must be positive")
    return options


def prepare(options, metadata, knots, mask, start, out):
    """Reuse completed stages only for the same experiment."""
    out.mkdir(parents=True, exist_ok=True)
    spec = dict(scroll=metadata["scroll"], scan=metadata["scan"], z0=start,
                curl=options.curl or metadata["curl"], stride=options.stride,
                minimum=options.minimum, area=options.area, faces=options.faces,
                threads=options.threads, reader_threads=options.reader_threads,
                knots=knots.tolist())
    settings = out / "settings.json"
    if settings.exists() and json.loads(settings.read_text()) != spec:
        raise ValueError(f"Run settings changed. Choose a new output directory for {out.name}")
    if not settings.exists() and any(out.iterdir()):
        raise ValueError("Choose an empty output folder for a new run")
    settings.write_text(json.dumps(spec, indent=2))
    if not (out / "traced").is_file():
        # Never resume a half-restored TIFF. Publish only a complete piece tree.
        with tempfile.TemporaryDirectory(dir=out) as stage:
            folder = Path(stage)
            try:
                with tempfile.TemporaryDirectory(dir=options.scratch) as tmp:
                    trace.trace_slab(options, metadata, knots, mask, start, folder, Path(tmp))
            except Exception:
                log = folder / "pieces" / "trace.log"
                if log.exists():
                    log.replace(out / "failed-trace.log")
                raise
            for name in ("box.json", "pieces", "traced"):
                (folder / name).replace(out / name)
    if not (out / "strips" / "strips.jsonl").is_file():
        with tempfile.TemporaryDirectory(dir=out) as stage:
            target = Path(stage) / "strips"
            geometry.clean(out / "pieces", target, metadata, options.minimum,
                           min(6, options.io_workers))
            target.replace(out / "strips")
    return out


def main():
    options = arguments()
    metadata = resolve_scan(options.scroll, options.catalogue)
    knots = read_axis(options.axis)
    alternate = None
    if options.alternate:
        alternate = json.loads(options.alternate.read_text()).get(metadata["scroll"])
    if options.scratch:
        options.scratch.mkdir(parents=True, exist_ok=True)
    xml = reader.prepare_model(options.model, options.villa)
    mask = trace.scroll_mask(metadata, options.herculex, 24, options.mask)
    local = threading.local()

    def produce(start):
        out = options.out
        if len(options.z0) > 1:
            curl = options.curl or metadata["curl"]
            out = out / f"{metadata['scroll']}_{start}_c{curl}"
        return prepare(options, metadata, knots, mask, start, out)

    def consume(out):
        if not hasattr(local, "network"):
            local.network = reader.Reader(xml, options.reader_threads)
        scan.read_slab(options, metadata, knots, mask, out, local.network, alternate)

    if len(options.z0) == 1:
        consume(produce(options.z0[0]))
        return

    # Let the tracer run ahead without allowing an unbounded queue of slabs.
    with ThreadPoolExecutor(options.jobs) as tracers, ThreadPoolExecutor(options.readers) as readers:
        pending = deque()
        for start in options.z0:
            while len(pending) >= options.readers + 5:
                pending.popleft().result()
            traced = tracers.submit(produce, start)
            pending.append(readers.submit(lambda task: consume(task.result()), traced))
        for task in pending:
            task.result()


if __name__ == "__main__":
    main()
