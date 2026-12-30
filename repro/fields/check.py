"""Regenerate the held-out radio fields and compare them with archived values."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MAP = HERE.parent / "map"
PAIRED = HERE.parent / "paired" / "sinr.npz"
CONDITIONS = ("stable", "local", "site", "mix", "lost")
ATOL = 1e-10


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path, *keys):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in keys}


def mask(ids):
    require(np.all((ids >= 0) & (ids < 1024)), "Invalid grid index")
    out = np.zeros(1024, dtype=bool)
    out[ids] = True
    require(out.sum() == 78, "Unexpected candidate count")
    return out


def read_trace(sinr, recorded):
    """Look up the 42 scored slots using supplied indices only."""
    require(sinr.shape == (2, 43), "Unexpected SINR dimensions")
    require(recorded.shape == (5,) and np.isin(recorded, (0, 1)).all(),
            "Invalid recorded indices")
    row = np.r_[0, 0, np.repeat(recorded, 8)]
    return sinr[row, np.arange(1, 43)]


def check_one(folder, tag, fields, paired, records, local, index):
    max_deviation = 0.0

    def compare(values, reference, name):
        nonlocal max_deviation
        np.testing.assert_allclose(values, reference, atol=ATOL, rtol=0,
                                   equal_nan=False, err_msg=f"{tag}: {name}")
        max_deviation = max(max_deviation, float(np.max(np.abs(values - reference))))

    radio = folder / "radio" / tag
    prior = load(radio / "prior.npz", "A")["A"]
    for rep in range(5):
        filename = f"B{rep}.npz"
        b_mask = mask(load(radio / "stable" / filename, "ids")["ids"])
        np.testing.assert_array_equal(b_mask, fields["B_mask"][local, rep])
        cells = fields["cell_id"][local, rep]
        for k, phase in enumerate(CONDITIONS):
            c_mask = mask(load(radio / phase / f"C{rep}_branch.npz", "ids")["ids"])
            np.testing.assert_array_equal(c_mask, fields["C_mask"][local, rep])
            held_out = np.flatnonzero(c_mask & ~b_mask)
            require(held_out.size == 35, f"{tag}: unexpected held-out count")
            np.testing.assert_array_equal(held_out, cells)
            truth = load(folder / "truth" / tag / phase / f"T{rep}.npz", "T")["T"]
            compare(truth[held_out], fields["T"][local, rep, k], "reference power")
        compare(prior[cells], fields["A"][local, rep], "coarse power")

        a = load(folder / "test_a" / tag / filename, "sinr", "default")
        traces = paired["a"][index, rep]
        indices = paired["a_recorded"][index, rep]
        np.testing.assert_array_equal(indices[0], a["default"])
        for trace, fixed in zip(traces, indices):
            compare(read_trace(a["sinr"], fixed), trace, "Test A recorded SINR")
        np.testing.assert_array_equal((traces < 5).sum(axis=-1),
                                      records["a_weak"][index, rep])

        b = load(folder / "test_b_second" / tag / filename, "sinr")["sinr"]
        for condition, recorded in enumerate(records["b_actions"][index, rep]):
            trace = read_trace(b, recorded)
            compare(trace, paired["b"][index, rep, condition], "Test B second visit")
            event = trace < 5
            np.testing.assert_array_equal(event[5::8], records["b_actual"][index, rep, condition])
            require(event.sum() == records["b_weak"][index, rep, condition],
                    f"{tag}: Test B weak count differs")
    return max_deviation


def check_group(task):
    start, size = task
    spec = importlib.util.spec_from_file_location("radio_fields", ROOT / "simulator" / "generate.py")
    simulator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(simulator)
    name = f"cells_{start:03d}_{start + 31:03d}.npz"
    hashes = {n: h for h, n in (s.split() for s in (MAP / "SHA256SUMS").read_text().splitlines())}
    require(hashlib.sha256((MAP / name).read_bytes()).hexdigest() == hashes[name],
            f"Checksum mismatch in {name}")
    fields = load(MAP / name, "A", "T", "B_mask", "C_mask", "cell_id")
    paired = load(PAIRED, "a", "b")
    indices = PAIRED.with_name("a_recorded.npz")
    require(hashlib.sha256(indices.read_bytes()).hexdigest() ==
            "b308ef260e891c84aba3ebf0e97283b189f4cc1fea9b3f0b96d4172a657ea543",
            "Archived Test A indices differ")
    paired.update(load(indices, "a_recorded"))
    require(paired["a_recorded"].shape == (192, 5, 3, 5), "Test A index shape differs")
    records = load(ROOT / "repro" / "records.npz", "a_weak", "b_actions", "b_actual", "b_weak")
    largest = 0.0
    for local in range(size):
        index = start + local
        tag = f"relay29v1_confirm{index:03d}" if index < 64 else f"relay29v1_replicate{index - 64:03d}"
        with TemporaryDirectory(prefix="radio-check-") as tmp:
            folder = Path(tmp)
            simulator.generate(tag, folder, include_c=True, dynamic=True)
            delta = check_one(folder, tag, fields, paired, records, local, index)
        largest = max(largest, delta)
    print(f"Checked scenarios {start} to {start + size - 1}.", flush=True)
    return largest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true", help="Only the first scenario of each split")
    parser.add_argument("--workers", type=int, default=1, help="Independent worker processes (1 to 3)")
    args = parser.parse_args()
    if not 1 <= args.workers <= 3:
        parser.error("--workers must be between 1 and 3")
    tasks = [(0, 1), (64, 1)] if args.sample else [(i, 32) for i in range(0, 192, 32)]
    if args.workers == 1:
        maximum = max(map(check_group, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            maximum = max(pool.map(check_group, tasks))
    n = sum(size for _, size in tasks)
    print(f"PASS: {n} scenarios, {5*n} repetitions, {25*n} held-out masks.")
    print(f"Test C: {5*n*35*6:,} prior and {25*n*35*6:,} reference powers.")
    print(f"Test A: {15*n:,} first-visit traces and {15*n*42:,} scored slots.")
    print(f"Test B: {10*n:,} second-visit traces and {50*n:,} five-second events.")
    print(f"Largest absolute deviation in directly paired values: {maximum:.3g} dB.")
    print("No predictors, branch decisions or map updates were regenerated.")


if __name__ == "__main__":
    main()
