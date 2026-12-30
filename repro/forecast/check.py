"""Recompute 5 s probability errors on fixed observations with the archived predictors."""
import argparse
import hashlib
import io
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "training"))
from predictor import RadioWM

SEEDS = (17, 29, 43, 71, 97)
TOLERANCE = 2e-6


def checked(path, expected):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"Digest mismatch for {path.name}")
    return io.BytesIO(payload)


def manifest(path, digest):
    lines = checked(path, digest).read().decode("ascii").splitlines()
    return {name: sha for sha, name in (line.split("  ", 1) for line in lines)}


def input_rows(inputs=None):
    checks = manifest(HERE / "SHA256SUMS", "7ade9d1f825cd74b27b05ffd649026e7361b09f7f70c76f0f927df44a6ba608b")
    rows = {"a": [], "b": []}
    for start in range(0, 192, 32):
        name = f"inputs_{start:03d}_{start + 31:03d}.npz"
        with np.load(checked(HERE / name, checks[name]), allow_pickle=False) as archive:
            for key, shape in (("a", (32, 5, 3, 5, 269)), ("b", (32, 5, 2, 5, 2, 269))):
                x = archive[key]
                if x.dtype != np.float32 or x.shape != shape or not np.isfinite(x).all():
                    raise ValueError("Unexpected input in " + name)
                if inputs is not None:
                    with np.load(inputs / name, allow_pickle=False) as rebuilt:
                        fresh = rebuilt[key]
                    if fresh.shape != x.shape or fresh.dtype != x.dtype:
                        raise ValueError("Rebuilt shape or dtype differs")
                    np.testing.assert_allclose(fresh, x, atol=2e-6, rtol=1e-6, equal_nan=False)
                    x = fresh
                rows[key].append(x)
    return tuple(np.concatenate(rows[k]) for k in ("a", "b"))


def load_ensemble(archive, kind):
    weights = manifest(ROOT / "artifacts" / "FIT.sha256",
                       "cee85a0dee8ff263cf63713b1145f12759caead1c9cd80a4dc96f007d2574d27")
    models = []
    for seed in SEEDS:
        filename = f"models/relay/{kind}_{seed}.pt"
        data = checked(archive / filename, weights[filename])
        model = RadioWM(kind)
        model.load_state_dict(torch.load(data, map_location="cpu", weights_only=True))
        models.append(model.eval())
    return models


@torch.inference_mode()
def predict(data, models, precision):
    x = torch.from_numpy(np.ascontiguousarray(data.reshape(-1, 269)))
    predictions = []
    for model in models:
        probs = torch.cat([model(chunk)[0] for chunk in x.split(512)])
        predictions.append(probs.numpy().reshape(data.shape[:-1]))
    p = np.stack(predictions, axis=-1).mean(axis=-1, dtype=precision)
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Invalid probability")
    return p


def compare(name, computed, saved):
    np.testing.assert_allclose(computed, saved, atol=TOLERANCE, rtol=0)
    print(f"{name}: {computed.size:,} values, maximum absolute difference "
          f"{np.max(np.abs(computed - saved)):.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True,
                        help="Directory created by restore.py, including models/relay")
    parser.add_argument("--save", type=Path, help="Write new NPZ with per-event probabilities")
    parser.add_argument("--inputs", type=Path, help="Check and use regenerated observation inputs")
    args = parser.parse_args()
    torch.set_num_threads(1)
    a, b = input_rows(args.inputs)
    joint = load_ensemble(args.archive, "joint")
    gp = load_ensemble(args.archive, "gp")
    # Test A used a double-precision ensemble average. Test B averaged in float32.
    pa = np.concatenate([predict(a[:, :, :2], joint, np.float64),
                         predict(a[:, :, 2:], gp, np.float64)], axis=2)
    pb = predict(b, joint, np.float32)
    sinr = checked(HERE.parent / "paired" / "sinr.npz",
                   "2cce4d8a846aed740110281bc160ebe7e9d72b11231266ccafcec8a9a81b850b")
    records = checked(ROOT / "repro" / "records.npz",
                      "baa602aae5ead5e57b79b6f69f65ad0678b691403749afdf2b891639d507c589")
    with np.load(sinr, allow_pickle=False) as trace, np.load(records, allow_pickle=False) as ref:
        # Two initial slots, then the fourth slot of each successive block of eight.
        ya = trace["a"][..., 5::8] < 5
        yb = trace["b"][..., 5::8] < 5
        np.testing.assert_array_equal(yb, ref["b_actual"])
        index = ref["b_actions"]
        if index.shape != yb.shape or not np.isin(index, [0, 1]).all():
            raise ValueError("Invalid recorded indices")
        matched = np.take_along_axis(pb, index[..., None], axis=-1)[..., 0]
        sa = np.square(pa - ya).mean(axis=-1)
        sb = np.square(matched - yb).mean(axis=-1).astype(np.float64)
        compare("Test A Brier scores", sa, ref["a_brier"])
        compare("Test B probabilities", pb, ref["b_p5"])
        compare("Test B Brier scores", sb, ref["b_selected"])
    if args.save is not None:
        with args.save.open("xb") as out:
            np.savez_compressed(out, a_p5=pa, b_p5=pb, a_brier=sa, b_selected=sb)
    print("PASS: frozen predictors on fixed archived observations.")


if __name__ == "__main__":
    main()
