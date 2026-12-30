"""Rebuild the reported statistics on the original observations and fitted models."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import csv
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
for thread_setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[thread_setting] = "1"

import numpy as np
from repro import check
from repro.map.check_map import recompute


def run(script, *args):
    print(f"\n>>> {script}", flush=True)
    subprocess.run([sys.executable, "-B", str(ROOT / script), *map(str, args)], check=True)


def compare_rows(rows):
    with (ROOT / "repro/results.csv").open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        if tuple(next(reader)) != check.FIELDS:
            raise ValueError("Reference header mismatch")
        reference = list(reader)
    if len(rows) != 20 or len(reference) != 20:
        raise ValueError("Expected twenty records")
    peak = 0.0
    for number, (actual, expected) in enumerate(zip(rows, reference), 1):
        for key, (x, y) in enumerate(zip(actual, expected, strict=True)):
            if str(x) == y:
                continue
            if key not in (7, 8, 11, 13, 14) or not y or not str(x):
                raise ValueError(f"Row {number} label or unit differs")
            tolerance = 2e-6 if actual[2] == '5-s Brier' else 1e-6 if actual[0] == 'C' else 1.1e-8
            np.testing.assert_allclose(float(x), float(y), atol=tolerance, rtol=0,
                                       err_msg=f"Row {number}: {check.FIELDS[key]}")
            peak = max(peak, abs(float(x) - float(y)))
    print(f"Checked all 20 estimates and available intervals. Maximum CSV difference {peak:.3g}.")


def rebuild(root, archive, output):
    forecasts = root / "forecasts.npz"
    calibrated = root / "calibrated.npz"
    def inputs(name):
        return ["--inputs", root / name] if (root / name).is_dir() else []

    run("repro/forecast/check.py", "--archive", archive, "--save", forecasts, *inputs("observations"))
    run("repro/calibration/check.py", "--archive", archive, "--save", calibrated, *inputs("spatial"))
    with np.load(ROOT / "repro/paired/sinr.npz", allow_pickle=False) as trace:
        observations = {key + "_weak": np.sum(trace[key] < 5, axis=-1) for key in ("a", "b")}
    with np.load(forecasts, allow_pickle=False) as f:
        observations["a_brier"] = f["a_brier"]
        scores = f["b_selected"]
    with np.load(calibrated, allow_pickle=False) as f:
        observations["map_error"] = recompute(updated=f["mu"])
    # These rows use new predictions and measurements. The stored summaries only
    # serve as a reference after the paired estimates have been calculated.
    rows = check.results(observations, scores)
    compare_rows(rows)
    with output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(check.FIELDS)
        writer.writerows(rows)
    print(f"New results written to {output}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, help="Existing directory produced by restore.py")
    p.add_argument("--output", type=Path, default=Path("recomputed.csv"), help="New CSV file")
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--tables-only", action="store_true",
                   help="Run inference and statistics without regenerating synthetic fields")
    args = p.parse_args()
    if args.output.exists() or args.output.is_symlink():
        p.error("Choose a new output file")
    run("verify.py")
    with TemporaryDirectory(prefix="lawn-replay-") as t:
        scratch = Path(t)
        archive = args.archive or scratch / "archive"
        if args.archive is None:
            run("restore.py", "--output", archive, *(["--models-only"] if args.tables_only else []))
        if not args.tables_only:
            run("source/check_artifacts.py", archive)
            run("simulator/generate.py", "--split", "confirm", "--index", 0,
                "--include-c", "--dynamic", "--output", scratch / "example")
            run("simulator/check_example.py", scratch / "example")
            run("repro/features/check.py", "--archive", archive, "--workers", args.workers)
            for stage in ("fields", "observations", "spatial"):
                save = [] if stage == "fields" else ["--save", scratch / stage]
                run(f"repro/{stage}/check.py", "--workers", args.workers, *save)
        rebuild(scratch, archive, args.output)
    print("PASS: results from fixed observations, spatial estimates and saved weights.")
    print("This run does not retrain models or generate new branch decisions.")


if __name__ == "__main__":
    main()
