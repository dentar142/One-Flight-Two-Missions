"""Recompute all fixed 5 s model inputs from the archived simulation settings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TABLES = HERE / "experts"
REFERENCE = HERE.parent / "forecast"
sys.path.insert(0, str(HERE.parent / "features"))
from transforms import D, EPOCHS, NS, XY, current, prior


def checked(path, sha):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("Digest mismatch for " + path.name)
    return data


def manifest(path, sha):
    lines = checked(path, sha).decode("ascii").splitlines()
    return {name: digest for digest, name in (line.split() for line in lines)}


def load(file, *keys):
    with np.load(file, allow_pickle=False) as z:
        arrays = [z[k] for k in keys]
    if not all(x.dtype.kind in "fiu" and np.isfinite(x).all() for x in arrays):
        raise ValueError("Expected finite numerical inputs")
    return arrays


def read_record(ids, obs, indices):
    if indices.shape != (5,) or not np.isin(indices, (0, 1)).all():
        raise ValueError("Unexpected recorded indices")
    rows = np.r_[np.zeros(3, dtype=int), np.repeat(indices, 8)]
    return ids[rows, np.arange(43)], obs[rows, np.arange(43)]


def retained(s, ids, obs, recorded, mm, cv, support):
    locations, measurements = read_record(ids, obs, recorded)
    packet = np.empty(30, dtype=[("cell", "<u2"), ("power", "<f4", (6,))])
    packet["cell"] = locations[:30]
    packet["power"] = measurements[:30, :6]
    cells = np.unique(ids)
    if len(cells) != 78 or len(np.unique(packet["cell"])) != 30:
        raise ValueError("Unexpected set of cell IDs")
    support.update(packet.tobytes())
    support.update(cells.astype("<u2").tobytes())
    inputs = NS(I=packet["cell"].astype(int), z=packet["power"].astype(float),
                ms=np.zeros(30), step=np.arange(30))
    past = prior(s, inputs)
    past.raw = inputs
    means = np.full((1024, 6, 6), np.nan, dtype=np.float32)
    means[cells] = mm
    past.bank = means, cv
    return past


def rebuild(folder, tag, a_recorded, b_recorded, first, means, cv, digest):
    coarse, = load(folder / "radio" / tag / "prior.npz", "A")
    s = NS(D=D, xy=XY, prior=coarse.T)
    support = hashlib.sha256()
    a = np.empty((5, 3, 5, 269), dtype=np.float32)
    b = np.empty((5, 2, 5, 2, 269), dtype=np.float32)
    for rep in range(5):
        filename = f"B{rep}.npz"
        ids0, signal = load(folder / "test_b_first" / tag / filename, "ids", "obs")
        stored = retained(s, ids0, signal, first[rep], means[rep], cv[rep], support)
        for source, records in (("test_a", a_recorded), ("test_b_second", b_recorded)):
            ids, obs = load(folder / source / tag / filename, "ids", "obs")
            np.testing.assert_array_equal(ids, ids0)
            for condition, recorded in enumerate(records[rep]):
                cells, readings = read_record(ids, obs, recorded)
                history = stored if source == "test_b_second" and condition == 1 else None
                for step, slot in enumerate(EPOCHS):
                    stop = slot + 1
                    # Inputs include only the observations through the recorded time.
                    # The queries use cell identifiers, with no future measurements.
                    x = current(s, cells[:stop], readings[:stop],
                                ids[:, stop:stop + 8], history, 120)
                    paired = x.reshape(2, 8, 269)[:, 3]
                    if source == "test_a":
                        a[rep, condition, step] = paired[recorded[step]]
                    else:
                        b[rep, condition, step] = paired
    if support.hexdigest() != digest:
        raise ValueError("Unexpected first-trip data or expert cell order for " + tag)
    return a, b


def check_group(task):
    start, count, save = task
    spec = importlib.util.spec_from_file_location("radio_fields", ROOT / "simulator" / "generate.py")
    simulator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(simulator)
    packs = manifest(TABLES / "SHA256SUMS",
                     "7cf3b94aa66cd7ad4cb2491e948017d59bcb4cbda0c81b4459de8fd4d7c7425c")
    supports = manifest(TABLES / "SUPPORT.sha256",
                        "b9f27725a945b3f90595d09c61dd90b1577008d7099e3423e5ac59350e48d0a5")
    inputs = manifest(REFERENCE / "SHA256SUMS",
                      "7ade9d1f825cd74b27b05ffd649026e7361b09f7f70c76f0f927df44a6ba608b")
    a_file = checked(HERE.parent / "paired" / "a_recorded.npz",
                     "b308ef260e891c84aba3ebf0e97283b189f4cc1fea9b3f0b96d4172a657ea543")
    b_file = checked(HERE.parent / "records.npz",
                     "baa602aae5ead5e57b79b6f69f65ad0678b691403749afdf2b891639d507c589")
    a_recorded, = load(io.BytesIO(a_file), "a_recorded")
    b_recorded, = load(io.BytesIO(b_file), "b_actions")
    suffix = f"{start:03d}_{start+31:03d}.npz"
    name = "values_" + suffix
    means, cv, first = load(io.BytesIO(checked(TABLES / name, packs[name])), "means", "cv", "first")
    regenerated = []
    for local in range(count):
        index = start + local
        split, number = ("confirm", index) if index < 64 else ("replicate", index - 64)
        tag = f"relay29v1_{split}{number:03d}"
        with TemporaryDirectory(prefix="radio-inputs-") as tmp:
            folder = Path(tmp)
            simulator.generate(tag, folder, include_c=False, dynamic=True)
            arrays = rebuild(folder, tag, a_recorded[index], b_recorded[index],
                             first[local], means[local], cv[local], supports[f"scenario{index:03d}"])
            regenerated.append(arrays)
    a, b = map(np.stack, zip(*regenerated))
    name = "inputs_" + suffix
    references = load(io.BytesIO(checked(REFERENCE / name, inputs[name])), "a", "b")
    maximum = 0.0
    for x, ref in zip((a, b), references):
        if x.shape != ref[:count].shape or x.dtype != ref.dtype:
            raise ValueError("Invalid input layout")
        np.testing.assert_allclose(x, ref[:count], atol=2e-6, rtol=1e-6, equal_nan=False)
        maximum = max(maximum, float(np.max(np.abs(x - ref[:count]))))
    if save is not None:
        with (save / f"inputs_{start:03d}_{start+count-1:03d}.npz").open("xb") as f:
            np.savez_compressed(f, a=a, b=b)
    print(f"Checked fixed features for scenarios {start:03d} to {start+count-1:03d}.", flush=True)
    return maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true", help="First field of each test set")
    parser.add_argument("--workers", type=int, default=1, help="Worker processes (1 to 3)")
    parser.add_argument("--save", type=Path, help="Optional new directory for regenerated inputs")
    args = parser.parse_args()
    if not 1 <= args.workers <= 3:
        parser.error("--workers must be between 1 and 3")
    if args.save:
        args.save.mkdir(parents=True, exist_ok=False)
    tasks = ([(0, 1, args.save), (64, 1, args.save)] if args.sample
             else [(i, 32, args.save) for i in range(0, 192, 32)])
    if args.workers == 1:
        maximum = max(map(check_group, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            maximum = max(pool.map(check_group, tasks))
    n = sum(size for _, size, _ in tasks)
    print(f"PASS: {n * 75:,} Test A and {n * 100:,} Test B inputs, 269 features per row.")
    print("Maximum absolute difference:", maximum)


if __name__ == "__main__":
    main()
