"""Recalculate paired summaries from the Editorial R5 evidence, entirely offline."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

try:
    import numpy as np
except ImportError:
    sys.exit("NumPy is required. See README.md and requirements.txt.")

ROOT = Path(__file__).resolve().parent
SPLITS = (("Confirmation", slice(0, 64)), ("Replication", slice(64, 192)))
FILES = {"records.npz", "examples.npz", "sample.bin", "audit_totals.csv",
         "record_hashes.json", "check.py", "README.md", "requirements.txt",
         "PROVENANCE.md", "results.csv"}
FIELDS = ("test", "split", "metric", "scenarios", "records", "reference",
          "comparison", "reference_value", "comparison_value", "value_unit",
          "contrast", "estimate", "estimate_unit", "ci95_low", "ci95_high",
          "bootstrap_seed")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify_files():
    manifest = (ROOT / "SHA256SUMS").read_text(encoding="utf-8")
    entries = dict(line.split("  ", 1)[::-1] for line in manifest.splitlines())
    require(set(entries) == FILES, "Incomplete or unexpected manifest")
    for name, expected in entries.items():
        require(digest((ROOT / name).read_bytes()) == expected, f"Digest mismatch for {name}")


def read_arrays(name):
    with np.load(ROOT / name, allow_pickle=False) as archive:
        data = dict(archive)
    for field, values in data.items():
        require(values.dtype.kind in "buif" and np.isfinite(values).all(),
                f"Non-numeric or non-finite data in {field}")
    return data


def check_records(data):
    shapes = {
        "a_weak": (192, 5, 3), "a_brier": (192, 5, 3),
        "b_weak": (192, 5, 2), "b_selected": (192, 5, 2),
        "b_p5": (192, 5, 2, 5, 2), "b_actual": (192, 5, 2, 5),
        "b_actions": (192, 5, 2, 5), "map_error": (192, 5, 5, 2, 2),
    }
    for key, shape in shapes.items():
        require(data[key].shape == shape, f"Unexpected dimensions for {key}")
    for key in ("a_weak", "b_weak"):
        require(data[key].dtype.kind in "ui" and np.all((0 <= data[key]) & (data[key] <= 42)),
                f"Invalid counts in {key}")
    for key in ("a_brier", "b_p5", "b_selected", "b_actions", "b_actual"):
        require(np.all((data[key] >= 0) & (data[key] <= 1)), f"Invalid values in {key}")
    require(np.all(data["map_error"] >= 0), "Negative map error")

    # Join each archived forecast to its archived outcome by the recorded index.
    # Preserve R5's float32 squared errors and per-trip mean before aggregation.
    recorded = data["b_actions"]
    require(recorded.dtype.kind in "iu" and data["b_actual"].dtype.kind == "b",
            "Expected integer indices and binary outcomes")
    p = np.take_along_axis(data["b_p5"], recorded[..., None], axis=-1)[..., 0]
    scores = np.mean((p - data["b_actual"]) ** 2, axis=-1).astype(float)
    np.testing.assert_array_equal(scores, data["b_selected"])
    changed = recorded[:, :, 0] != recorded[:, :, 1]
    counts = tuple(int(changed[s].any(axis=-1).sum()) for _, s in SPLITS)
    require(counts == (283, 585) and changed.sum() == 1975, "Pairing check failed")
    return scores


def check_sample():
    examples = read_arrays("examples.npz")
    hashes = json.loads((ROOT / "record_hashes.json").read_text(encoding="utf-8"))
    raw = (ROOT / "sample.bin").read_bytes()
    require(len(raw) == 780 and digest(raw) == hashes["b_packet"], "Sample mismatch")
    rows = np.frombuffer(raw, dtype=[("cell", "<u2"), ("powers", "<f4", (6,))])
    np.testing.assert_array_equal(rows["cell"], examples["b_first"][:30])
    np.testing.assert_array_equal(rows["powers"], examples["b_z"])
    require(len(np.unique(rows["cell"])) == 30, "Duplicate sample cell")
    cells = np.setdiff1d(examples["map_C"], examples["map_B"])
    np.testing.assert_array_equal(cells, np.sort(examples["map_only"]))
    require(len(np.unique(examples["map_C"])) == 78 and len(cells) == 35,
            "Unexpected spatial evaluation mask")

    with (ROOT / "audit_totals.csv").open(newline="", encoding="utf-8") as source:
        receipts = list(csv.DictReader(source))
    for kind, expected in (("packet", 20160), ("apb_bank", 2880)):
        subset = [r for r in receipts if r["kind"] == kind]
        require(sum(int(r["rows"]) for r in subset) == expected and
                all(r["pass"] == r["rows"] and int(r["fail"]) == 0 for r in subset),
                f"Receipt mismatch for {kind}")


def paired(left, right, seed):
    # One independent unit per scenario, with five equally weighted repetitions.
    delta = left.mean(axis=1) - right.mean(axis=1)
    n = len(delta)
    ix = np.random.default_rng(seed).integers(0, n, (10_000, n))
    lo, hi = np.quantile(delta[ix].mean(axis=1), (0.025, 0.975))
    return delta.mean(), lo, hi


def results(data, scores):
    rows = []
    for k, (split, s) in enumerate(SPLITS):
        a = data["a_weak"][s].astype(float)
        b = data["b_weak"][s].astype(float)
        n = len(a)

        def add(test, metric, ref, comp, x, y, unit, direction, delta, scale,
                lo=None, hi=None, seed=None, settings=1):
            rows.append((test, split, metric, n, n * 5 * settings, ref, comp,
                         f"{x:.8f}", f"{y:.8f}", unit, direction, f"{delta:.8f}", scale,
                         "" if lo is None else f"{lo:.8f}",
                         "" if hi is None else f"{hi:.8f}", seed or ""))

        def exposure(test, ref, comp, x, y, seed, increase=False):
            left, right = (y, x) if increase else (x, y)
            d, lo, hi = paired(left * 100 / 42, right * 100 / 42, seed)
            direction = "comparison-reference" if increase else "reference-comparison"
            add(test, "weak-link exposure", ref, comp, x.mean()/42, y.mean()/42,
                "fraction", direction, d, "pp", lo, hi, seed)

        def brier(test, ref, comp, values, seed):
            x, y = values[..., 0], values[..., 1]
            d, lo, hi = paired(y, x, seed)
            add(test, "5-s Brier", ref, comp, x.mean(), y.mean(), "score",
                "comparison-reference", d, "score", lo, hi, seed)
            if test == "B":
                expected = (("0.09407", "0.09972", "+0.00565", "-0.00287", "+0.01410"),
                            ("0.09875", "0.09780", "-0.00095", "-0.00727", "+0.00560"))
                rounded = (f"{x.mean():.5f}", f"{y.mean():.5f}", f"{d:+.5f}",
                           f"{lo:+.5f}", f"{hi:+.5f}")
                require(rounded == expected[k], f"Unexpected Brier result for {split}: {rounded}")

        exposure("A", "default", "predictor", a[..., 0], a[..., 1], (20261248, 20261250)[k])
        exposure("A", "fixed GP", "predictor", a[..., 2], a[..., 1],
                 (20261241, 20261243)[k], increase=True)
        x, y = (42 - a[..., :2]).sum(axis=(0, 1))
        add("A", "slots at or above 5 dB", "default", "predictor", x, y, "slots",
            "100*(comparison/reference-1)", 100 * (y / x - 1), "%")
        brier("A", "default", "predictor", data["a_brier"][s], 20261258)

        exposure("B", "no handoff", "handoff", b[..., 0], b[..., 1], 20)
        x, y = b.sum(axis=(0, 1))
        require(x - y == (152, 303)[k], f"Unexpected weak-slot total for {split}")
        add("B", "weak slots", "no handoff", "handoff", x, y, "slots",
            "reference-comparison", x - y, "slots")
        brier("B", "no handoff", "handoff", scores[s], 22)

        maps = data["map_error"][s]
        for j, metric in enumerate(("MAE", "RMSE")):
            x, y = maps.mean(axis=(0, 1, 2))[:, j]
            add("C", metric, "prior", "calibrated", x, y, "dB",
                "reference-comparison", x - y, "dB", settings=5)
        x, y = maps[:, :, 4, :, 0].mean(axis=(0, 1))
        add("C", "MAE under residual redraw", "prior", "calibrated", x, y, "dB",
            "reference-comparison", x - y, "dB")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", action="store_true", help="Write verified rows to standard output")
    args = parser.parse_args()
    verify_files()
    data = read_arrays("records.npz")
    scores = check_records(data)
    check_sample()
    rows = results(data, scores)
    if args.csv:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)
        return
    print("Verified R5 files, stored Brier scores, one 780-byte sample, one map mask and receipt totals.")
    for split, _ in SPLITS:
        print(f"\n{split}")
        for row in rows:
            test, name, metric, _, _, ref, comp, x, y, _, direction, d, unit, lo, hi, _ = row
            if name == split:
                ci = f"   95% CI [{float(lo):+.5f}, {float(hi):+.5f}]" if lo else ""
                print(f"  {test}  {metric}, {ref} {float(x):.5f} to {comp} {float(y):.5f}"
                      f"   {direction} {float(d):+.5f} {unit}{ci}")
    slots = data["b_weak"].sum(axis=(0, 1), dtype=np.int64)
    n = int(np.prod(data["b_weak"].shape[:2]))
    print(f"\nTrip 2 across {n} pairs: {slots[0]-slots[1]} fewer weak slots"
          f" out of {n*42:,} scored slots per condition.")
    print("Both paired Trip 2 Brier intervals include zero. All checks passed.")


if __name__ == "__main__":
    main()
