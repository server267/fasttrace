#!/usr/bin/env python3
"""Run six pre-specified surfel and solver checks on Linux and keep all results."""
import argparse
from contextlib import closing, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import tempfile
import time

# Limit native pools before importing libraries that initialise them at import.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLOSC_NTHREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["OMP_THREAD_LIMIT"] = "4"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"

import numpy as np
from numcodecs import blosc

from measure import axis_knots
from survey.volume import Volume, resolve_scan
from test import run_checks


ROOT = Path(__file__).resolve().parent
RULE = ("Split each timing box in z order into two halves of depth 96. In each half, "
        "centre a 224 by 224 crop in each of sixteen 256 by 256 xy cells. Take the "
        "largest sum of level-0 m7 bytes, breaking ties by lower y, then lower x.")
THREADS = 4
BUDGET = 1110


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def patch_sources(source, work):
    """Only copy sources needed by the CPU build. Never edit an installed tracer."""
    tree = work / "unroll"
    for directory in ("", "winding", "winding/threads_cuda"):
        target = tree / directory
        target.mkdir(parents=True)
        for header in (source / "unroll" / directory).glob("*.h"):
            shutil.copyfile(header, target / header.name)
    sources = ("trace.c", "trace_tiles.c", "winding/level_solver.c",
               "winding/sheet_flattening.c", "winding/scroll_axis.c")
    for name in sources:
        shutil.copyfile(source / "unroll" / name, tree / name)
    for patch in sorted((ROOT / "patches").glob("000*.patch")):
        subprocess.run(["git", "apply", "--whitespace=error-all", str(patch)],
                       cwd=work, check=True)
    # Upstream sizes the flattening pthread pool from sysconf, even when
    # sched_setaffinity and OMP_NUM_THREADS limit the other stages. A large
    # chart may also use a second thread for its two coordinate solves.
    path = tree / "trace.c"
    code = path.read_text()
    original = "int32_t flat_threads = online_cpus < 1 ? 1 : (int32_t)online_cpus;"
    if code.count(original) != 1:
        raise ValueError("Expected the d1d5c6c CPU flattening worker selection")
    path.write_text(code.replace(original, "int32_t flat_threads = 1;"))
    return ["unroll/" + name for name in sources]


def build(source, work):
    sources = patch_sources(source, work)
    compiler = os.environ.get("CC", "gcc")
    flags = subprocess.check_output(["pkg-config", "--cflags", "--libs", "json-c", "libtiff-4"],
                                    text=True)
    binary = work / "unroll-trace"
    subprocess.run([compiler, "-std=gnu11", "-O3", "-march=native", "-fno-math-errno",
                    "-fopenmp", "-pthread", "-Iunroll", "-Iunroll/winding/threads_cuda",
                    "-I.", *sources, *shlex.split(flags), "-lm", "-o", str(binary)],
                   cwd=work, check=True)
    return binary


def select(array, bounds, half):
    """Select once before tracing. No CT, sheet or trace result enters the decision."""
    if array.shape != (192, 1024, 1024):
        raise ValueError("Expected a timing box of 192 by 1024 by 1024")
    z0, _, y0, _, x0, _ = bounds
    z = 96 * half
    candidates = []
    for y in range(16, 1024, 256):
        for x in range(16, 1024, 256):
            crop = array[z:z+96, y:y+224, x:x+224]
            candidates.append((int(crop.sum(dtype=np.uint64)), y, x))
    size, y, x = max(candidates, key=lambda item: item[0])
    box = [z0+z, z0+z+96, y0+y, y0+y+224, x0+x, x0+x+224]
    return box, size, np.ascontiguousarray(array[z:z+96, y:y+224, x:x+224])


def record_case(binary, source, axis, case, crop, row, deadline):
    np.save(source, crop)
    args = argparse.Namespace(surface=source, origin=row["box"][::2], axis=axis,
                              box=row["box"], voxel=case["voxel"], curl=case["curl"],
                              binary=binary, half_stride=6)
    capture = io.StringIO()
    try:
        with redirect_stdout(capture):
            run_checks(args, row, threads=THREADS, deadline=deadline)
        row["passed"] = True
    except (ValueError, RuntimeError, AssertionError, subprocess.TimeoutExpired) as exc:
        # Retain numerical failures without serialising paths from tracebacks.
        row.update(passed=False, failure=type(exc).__name__)
        print(case["name"], row["box"], exc, flush=True)
    finally:
        row["stdout"] = capture.getvalue()
        print(row["stdout"], end="", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="clean HerculeX d1d5c6c")
    parser.add_argument("--axes", required=True, type=Path, help="directory of SCROLL.json files")
    parser.add_argument("--catalogue", type=Path, help="optional local Zarr mirrors")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    deadline = start + BUDGET
    # Include downloads and compilation in the budget. The individual
    # subprocess waits in run_checks also enforce the remaining time.
    def stop(signum, frame):
        raise SystemExit("Time budget expired. Completed cases are in the report.")

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(BUDGET)
    if os.getpriority(os.PRIO_PROCESS, 0) < 12:
        os.setpriority(os.PRIO_PROCESS, 0, 12)
    blosc.set_nthreads(1)
    report = dict(rule=RULE, base="d1d5c6c", threads=THREADS, flatten_workers=1,
                  half_stride=6, min_nodes=48, complete=False, cases=[])

    def save():
        report["elapsed_s"] = time.monotonic() - start
        temp = args.output.with_suffix(".json.part")
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temp.replace(args.output)

    if (args.source / ".git").exists():
        commit = subprocess.check_output(
            ["git", "-C", str(args.source), "rev-parse", "--verify", "HEAD"], text=True).strip()
        if not commit.startswith(report["base"]):
            parser.error("The source checkout must be at d1d5c6c")
        report["base"] = commit
    benchmark = json.loads((ROOT / "results" / "measurements.json").read_text())
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        binary = build(args.source.resolve(), work)
        report["binary_sha256"] = sha(binary)
        report["patch_sha256"] = [sha(p) for p in sorted((ROOT / "patches").glob("000*.patch"))]
        save()
        for case in benchmark["cases"]:
            name, bounds = case["name"], case["box"]
            axis = args.axes / (name + ".json")
            knots = axis_knots(axis)
            scan = resolve_scan(name, args.catalogue)
            if scan["um"] != case["voxel"]:
                raise ValueError("Unexpected catalogue pitch")
            print(f"Reading {name} level-0 m7", flush=True)
            with closing(Volume(scan["m7"] + "/0", 1)) as volume:
                data = volume.crop(bounds[::2], bounds[1::2], 1)
            for half in range(2):
                box, score, crop = select(data, bounds, half)
                row = dict(scroll=name, scan=scan["scan"], parent=bounds, box=box,
                           voxel_um=case["voxel"], curl=case["curl"], m7_sum=score,
                           m7_sha256=hashlib.sha256(crop).hexdigest(),
                           axis_sha256=hashlib.sha256(knots.astype("<f8").tobytes()).hexdigest())
                report["cases"].append(row)
                save()
                print(name, box, flush=True)
                record_case(binary, work / "box.npy", axis, case, crop, row, deadline)
                save()
            del data
    report["complete"] = len(report["cases"]) == 6
    report["passed"] = report["complete"] and all(row["passed"] for row in report["cases"])
    save()
    signal.alarm(0)
    if not report["passed"]:
        raise SystemExit("One or more checks failed. Keep the complete JSON.")


if __name__ == "__main__":
    main()
