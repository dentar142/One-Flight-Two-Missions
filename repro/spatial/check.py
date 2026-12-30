"""Rebuild Test C calibration inputs from simulated observations and fixed expert values."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REFERENCE = HERE.parent / "calibration"
SUPPORT_HASH = "c86139c6c6bd1208ab407933dc482063c2563b267cf922fe5ca13b5ad712ce0b"
REFERENCE_HASH = "f117286088ef67199554962a5a3d99d8a29efe4503f86497adf8944541620821"
REBUILT = np.r_[0:149, 227:269]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def checked(path, digest):
    contents = path.read_bytes()
    require(hashlib.sha256(contents).hexdigest() == digest, f"Checksum mismatch for {path.name}")
    return contents


def observations(sample, ids, obs, times, expected):
    # Match each saved cell and time against the simulated measurements. At a
    # shared cell, both array entries must contain the same six readings.
    require(len(np.unique(sample)) == 30, "Expected 30 distinct sampled cells")
    hit = ids[:, times] == sample
    require(hit.any(axis=0).all(), "A saved cell is absent from the radio records")
    data = obs[:, times, :6].astype("<f4")
    powers = np.where(hit[0, :, None], data[0], data[1])
    np.testing.assert_array_equal(data[hit], np.broadcast_to(powers, data.shape)[hit])
    rows = np.empty(30, dtype=[("cell", "<u2"), ("powers", "<f4", 6)])
    rows["cell"], rows["powers"] = sample, powers
    require(hashlib.sha256(rows.tobytes()).digest() == expected.tobytes(),
            "Regenerated power readings or sample order differ")
    return powers.astype(np.float64)


def fixed_experts(cells, columns, expected):
    # Only these 78 columns of the reference input are supplied to the transform.
    means = columns[:, :36].reshape(35, 6, 6)
    validation = columns[0, 36:].reshape(6, 7)
    require(np.all(columns[:, 36:] == validation.ravel()), "Validation errors vary by cell")
    raw = cells.astype("<u2").tobytes() + means.astype("<f4").tobytes() + validation.astype("<f4").tobytes()
    require(hashlib.sha256(raw).digest() == expected.tobytes(), "Fixed expert input mismatch")
    mm = np.zeros((1024, 6, 6), dtype=np.float32)
    mm[cells] = means
    return mm, validation


def rebuild(sim, tr, folder, index, support, inputs):
    tag = f"relay29v1_confirm{index:03d}" if index < 64 else f"relay29v1_replicate{index - 64:03d}"
    sim.generate(tag, folder, include_c=False, dynamic=False)
    radio = folder / "radio" / tag
    with np.load(radio / "prior.npz", allow_pickle=False) as f:
        scene = tr.NS(D=tr.D, xy=tr.XY, prior=f["A"].T)
    rows = []
    for rep in range(5):
        with np.load(radio / "stable" / f"B{rep}.npz", allow_pickle=False) as f:
            ids, obs = f["ids"], f["obs"]
        first, segments, _ = sim.stencil(tag, rep, "branch")
        cells = np.setdiff1d(np.r_[first, segments.ravel()], ids)
        require(cells.size == 35, f"{tag}: unexpected number of held-out cells")
        sample = support["cells"][index, rep].astype(int)
        readings = observations(sample, ids, obs, tr.SUB, support["measurement_sha256"][index, rep])
        observation = tr.NS(I=sample, z=readings, ms=np.zeros(30), step=np.arange(30))
        history = tr.prior(scene, observation)
        history.raw = observation
        history.bank = fixed_experts(cells, inputs[rep], support["expert_sha256"][index, rep])
        rows.append(tr.export(scene, history, cells))
    return np.stack(rows)


def check_group(task):
    start, count, save = task
    sim = module("radio_fields", ROOT / "simulator" / "generate.py")
    tr = module("radio_transforms", HERE.parent / "features" / "transforms.py")
    manifest = checked(REFERENCE / "SHA256SUMS", REFERENCE_HASH).decode("ascii").splitlines()
    checks = {n: h for h, n in (s.split() for s in manifest)}
    filename = f"calibration_{start:03d}_{start + 31:03d}.npz"
    with np.load(io.BytesIO(checked(REFERENCE / filename, checks[filename])), allow_pickle=False) as f:
        reference = f["x"][:count]
    require(reference.shape == (count, 5, 35, 269) and reference.dtype == np.float32 and
            np.isfinite(reference).all(), "Unexpected reference features")
    with np.load(io.BytesIO(checked(HERE / "support.npz", SUPPORT_HASH)), allow_pickle=False) as f:
        support = {name: f[name] for name in f.files}
    result = np.empty_like(reference)
    for k in range(count):
        with TemporaryDirectory(prefix="spatial-check-") as tmp:
            result[k] = rebuild(sim, tr, Path(tmp), start + k, support, reference[k, ..., 149:227])
    # Check copied columns separately. Exclude them from the reconstruction statistics.
    np.testing.assert_array_equal(result[..., 149:227], reference[..., 149:227])
    observed, target = result[..., REBUILT], reference[..., REBUILT]
    np.testing.assert_allclose(observed, target, atol=2e-6, rtol=1e-6, equal_nan=False)
    entry = None
    if save is not None:
        target_path = save / f"calibration_{start:03d}_{start + count - 1:03d}.npz"
        with target_path.open("xb") as stream:
            np.savez_compressed(stream, x=result)
        entry = hashlib.sha256(target_path.read_bytes()).hexdigest() + "  " + target_path.name
    print(f"Checked scenarios {start} to {start + count - 1}.", flush=True)
    return float(np.max(np.abs(observed - target))), int(np.count_nonzero(observed != target)), entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1, choices=(1, 2, 3))
    parser.add_argument("--sample", action="store_true", help="First scenario of each test set")
    parser.add_argument("--save", type=Path, help="Write the rebuilt features to a new directory")
    args = parser.parse_args()
    if args.save is not None:
        args.save.mkdir(parents=True, exist_ok=False)
    tasks = ([(0, 1, args.save), (64, 1, args.save)] if args.sample else
             [(start, 32, args.save) for start in range(0, 192, 32)])
    if args.workers == 1:
        results = list(map(check_group, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(check_group, tasks))
    if args.save is not None:
        lines = [r[2] for r in results]
        (args.save / "SHA256SUMS").write_bytes(("\n".join(lines) + "\n").encode("ascii"))
    records = sum(t[1] for t in tasks) * 5
    print(f"PASS: checked {records:,} measurement records, {records * 30 * 6:,} received powers.")
    print(f"Rebuilt 191 columns for {records * 35:,} cells ({records * 35 * 191:,} values).")
    print(f"Maximum absolute difference: {max(r[0] for r in results):.8g}. "
          f"Values differing in float32: {sum(r[1] for r in results):,}.")
    print("The 78 columns of expert inputs were held fixed and excluded from these counts.")


if __name__ == "__main__":
    main()
