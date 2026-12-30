"""Rebuild all training arrays for the archived fields using fixed expert estimates."""
import argparse
import hashlib
import io
import importlib.util
import os
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
from contextlib import nullcontext

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"
from pathlib import Path

import numpy as np

from transforms import D, EPOCHS, HORIZ, NMW, NS, SUB, XY, current, export, prior

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXTURES = HERE / "experts"

PROFILES = ("near", "branch", "separate")
CONDITIONS = ("stable", "site", "local", "mix", "lost")


def verified(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Digest mismatch for " + path.name)
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def load(path, *keys):
    with np.load(path, allow_pickle=False) as f:
        arrays = [f[k] for k in keys]
    if not all(a.dtype.kind in "fiu" and np.isfinite(a).all() for a in arrays):
        raise ValueError("Expected finite radio measurements")
    return arrays


def seed(*args):
    s = "|".join(map(str, args)).encode()
    return int.from_bytes(hashlib.sha256(s).digest()[:8], "big")


def rng(tag, *keys):
    return np.random.default_rng(seed(seed("scoped-service-choice-v1", tag), *keys))


def measured(ids, obs, recorded):
    if recorded.shape != (5,) or not np.isin(recorded, [0, 1]).all():
        raise ValueError("Invalid recorded indices")
    order = np.r_[np.zeros(3, int), np.repeat(recorded, 8)]
    return ids[order, np.arange(43)], obs[order, np.arange(43)]


def retained(s, ids, readings):
    cells = ids[SUB].astype(int)
    powers = readings[SUB, :6].astype("<f4").astype(float)
    obs = NS(I=cells, z=powers, ms=np.zeros(30), step=np.arange(30))
    record = prior(s, obs)
    record.raw = obs
    return record


def static_event(powers):
    linear = 10.0 ** (powers / 10.0)
    best = linear.max(axis=-1)
    return 10.0 * np.log10(best / (0.3 * (linear.sum(-1) - best) + NMW)) < 5


def rebuild(scene, index_number, means, scores, check):
    tag = f"relay29v1_train{index_number:03d}"
    radio, truth = scene / "radio" / tag, scene / "truth" / tag
    support = hashlib.sha256()
    offset = 0
    coarse, = load(radio / "prior.npz", "A")
    reference, = load(truth / "Bground.npz", "T")
    s = NS(prior=coarse.T, D=D, xy=XY)
    features, labels, maps, targets, index = [], [], [], [], []
    for rep in range(5):
        ids, obs, recorded = load(radio / "stable" / f"B{rep}.npz", "ids", "obs", "default")
        history = retained(s, *measured(ids, obs, recorded))
        allowed = np.setdiff1d(np.arange(1024), history.raw.I)
        subset = rng(tag, rep, "training-grid").choice(allowed, 192, replace=False)
        locations = [subset]
        for name in PROFILES:
            candidates, = load(radio / "stable" / f"C{rep}_{name}.npz", "ids")
            locations.append(candidates.ravel())
        # Each repetition stores values only at cells needed by its fixed training rows.
        cells = np.unique(np.concatenate(locations))
        support.update(history.raw.I.astype("<u2").tobytes())
        support.update(history.raw.z.astype("<f4").tobytes())
        support.update(cells.astype("<u2").tobytes())
        expert = np.full((1024, 6, 6), np.nan, dtype=np.float32)
        expert[cells] = means[offset:offset + len(cells)]
        offset += len(cells)
        history.bank = expert, scores[rep]
        maps.append(export(s, history, subset))
        targets.append(reference[subset])

        def record(profile, condition, past, delay):
            name = f"B{rep}" if profile == 0 else f"C{rep}_{PROFILES[profile - 1]}"
            phase = CONDITIONS[condition]
            ids, obs, fixed = load(radio / phase / (name + ".npz"), "ids", "obs", "default")
            cells, measured_power = measured(ids, obs, fixed)
            observed_sinr, = load(truth / phase / (name + ".npz"), "sinr")
            power, = load(truth / phase / f"T{rep}.npz", "T")
            for step, k in enumerate(EPOCHS):
                stop = k + 1
                query = ids[:, stop:stop + 8].reshape(-1)
                features.append(current(s, cells[:stop], measured_power[:stop], query, past, delay))
                # Reference values are used only for training labels.
                weak = observed_sinr[:, stop:stop + 8].reshape(-1) < 5
                labels.append(np.c_[weak, static_event(power[query]), power[query], HORIZ])
                index.append((rep, step, profile, condition, int(past is not None), delay))

        record(0, 0, None, 0)
        for i, name in enumerate(PROFILES):
            random = rng(tag, rep, name, "variant")
            condition = 1 + int(random.integers(4))
            delay = int(random.choice([30, 120, 480]))
            record(1 + i, 0, history, delay)
            record(1 + i, condition, history, delay)
        record(1 + rep % 3, 0, None, 0)
    if support.hexdigest() != check or offset != len(means):
        raise ValueError("Unsupported measurement or expert cell order for " + tag)
    return dict(x=np.stack(features), y=np.stack(labels).astype("<f4"),
                m=np.concatenate(maps), truth=np.concatenate(targets).astype("<f4"),
                record=np.asarray(index, dtype="<i8"))


def manifest(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Unexpected manifest " + path.name)
    return {name: sha for sha, name in (s.split() for s in raw.decode("ascii").splitlines())}


def check_group(task):
    start, count, args = task
    spec = importlib.util.spec_from_file_location("radio_fields", ROOT / "simulator" / "generate.py")
    simulator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(simulator)
    files = manifest(FIXTURES / "SHA256SUMS",
                     "ceb0f01779b3b0917a0627ab242e06ee3bc29e8b7826bf700c88264b03563496")
    supports = manifest(FIXTURES / "SUPPORT.sha256",
                        "54c4c3580ca62e4c379d5579ebd3dd76f62d068f718f753d4c09509b30b8ed23")
    refs = manifest(ROOT / "artifacts" / "ROWS.sha256",
                    "1daa860aa10f4c76901a0d9b1b39ea35c4d56eb96ca94810599de56cd126cd7c")
    file = f"experts_{start:03d}_{start+3:03d}.npz"
    bank = verified(FIXTURES / file, files[file])
    largest = 0.0
    exact = 0
    for i in range(start, start+count):
        tag = f"relay29v1_train{i:03d}"
        with (TemporaryDirectory(prefix="radio-train-") if args.scene is None
              else nullcontext(args.scene)) as folder:
            if args.scene is None:
                simulator.generate(tag, Path(folder), include_c=True, dynamic=False)
            arrays = rebuild(Path(folder), i, bank[f"mean_{i:03d}"], bank[f"cv_{i:03d}"],
                             supports[f"train{i:03d}"])
        key = f"data/features/{tag}.npz"
        ref = verified(args.archive / key, refs[key])
        for name, values in arrays.items():
            if values.dtype != ref[name].dtype or values.shape != ref[name].shape:
                raise ValueError(f"Data type or shape mismatch for {tag} {name}")
            if values.dtype.kind == "f":
                np.testing.assert_allclose(values, ref[name], atol=2e-6, rtol=1e-6, equal_nan=False)
            else:
                np.testing.assert_array_equal(values, ref[name])
            diff = np.max(np.abs(values - ref[name]))
            largest = max(largest, float(diff))
            if args.sample:
                print(name, values.shape, "maximum absolute difference", diff)
        buffer = io.BytesIO()
        np.savez(buffer, **arrays)
        payload = buffer.getvalue()
        exact += hashlib.sha256(payload).hexdigest() == refs[key]
        if args.save:
            output = args.save if args.sample else args.save / f"{tag}.npz"
            with output.open("xb") as f:
                f.write(payload)
    print(f"Checked training fields {start:03d} to {start+count-1:03d}.", flush=True)
    return largest, exact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Fully restored archive")
    parser.add_argument("--sample", action="store_true", help="Run only field 000")
    parser.add_argument("--workers", type=int, default=1, help="Worker processes (1 to 3)")
    parser.add_argument("--scene", type=Path, help="Read existing simulator output with spatial records")
    parser.add_argument("--save", type=Path, help="Optional new directory or single sample NPZ file")
    args = parser.parse_args()
    if not 1 <= args.workers <= 3:
        parser.error("--workers must be between 1 and 3")
    if args.scene is not None and not (args.scene / "radio" / "relay29v1_train001").exists():
        args.sample = True
    if args.save and not args.sample:
        args.save.mkdir(parents=True, exist_ok=False)
    tasks = [(0, 1, args)] if args.sample else [(i, 4, args) for i in range(0, 160, 4)]
    if args.workers == 1 or args.sample:
        results = list(map(check_group, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(check_group, tasks))
    n = sum(size for _, size, _ in tasks)
    print(f"PASS: {n} training fields, {3200*n:,} queries and {960*n:,} spatial labels.")
    print("Maximum absolute difference:", max(r[0] for r in results))
    print(f"Byte-identical NPZ files: {sum(r[1] for r in results)}/{n}")


if __name__ == "__main__":
    main()
