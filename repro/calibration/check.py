"""Recompute Test C power estimates from recorded features and five frozen models."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
MAP = HERE.parent / "map"
INPUT_HASH = "f117286088ef67199554962a5a3d99d8a29efe4503f86497adf8944541620821"
MAP_HASH = "91664f65aeb36c78165af799f7fc9e4c2d6af75e74452a22495e858f5fbe7ee5"
TOLERANCE = 2e-5


def load_helpers():
    path = HERE.parent / "forecast" / "check.py"
    spec = importlib.util.spec_from_file_location("forecast_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.inference_mode()
def calibrate(x, models):
    """Use float32 model outputs and a float64 mean, as in the original export."""
    rows = torch.from_numpy(np.ascontiguousarray(x.reshape(-1, 269)))
    estimates = []
    for block in rows.split(1024):
        means = torch.stack([model.calibrate(block)[0] for model in models])
        estimates.append(means.double().mean(0).float())
    return torch.cat(estimates).numpy().reshape(x.shape[:-1] + (6,))


def report(archive, rebuilt=None):
    """Check all observed Test C features and return the computed power array in dBm."""
    torch.set_num_threads(1)
    helpers = load_helpers()
    models = helpers.load_ensemble(Path(archive), "joint")
    inputs = helpers.manifest(HERE / "SHA256SUMS", INPUT_HASH)
    maps = helpers.manifest(MAP / "SHA256SUMS", MAP_HASH)
    result = np.empty((192, 5, 35, 6), dtype=np.float32)
    largest = 0.0
    differing = 0
    for start in range(0, 192, 32):
        suffix = f"{start:03d}_{start + 31:03d}.npz"
        filename = "calibration_" + suffix
        with np.load(helpers.checked(HERE / filename, inputs[filename]), allow_pickle=False) as z:
            x = z["x"]
        if x.dtype != np.float32 or x.shape != (32, 5, 35, 269) or not np.isfinite(x).all():
            raise ValueError(f"Invalid feature array in {filename}")
        if rebuilt is not None:
            with np.load(rebuilt / filename, allow_pickle=False) as z:
                fresh = z["x"]
            if x.shape != fresh.shape or fresh.dtype != x.dtype:
                raise ValueError("Rebuilt shape or dtype differs")
            np.testing.assert_allclose(fresh, x, atol=2e-6, rtol=1e-6, equal_nan=False)
            x = fresh
        values = calibrate(x, models)
        grid = "cells_" + suffix
        with np.load(helpers.checked(MAP / grid, maps[grid]), allow_pickle=False) as ref:
            np.testing.assert_array_equal(x[..., 6:12], ref["A"].astype(np.float32))
            saved = ref["mu"]
        np.testing.assert_allclose(values, saved, rtol=0, atol=TOLERANCE, equal_nan=False)
        largest = max(largest, float(np.max(np.abs(values - saved))))
        differing += np.count_nonzero(values != saved)
        result[start:start + 32] = values
    print(f"PASS: recomputed {result.size:,} Test C powers at 35 held-out cells per repetition.")
    print(f"Maximum absolute difference: {largest:.8g} dB. "
          f"Values differing in float32: {differing:,}.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Directory created by restore.py")
    parser.add_argument("--save", type=Path, help="New NPZ file for the recomputed power estimates")
    parser.add_argument("--inputs", type=Path, help="Check and use regenerated spatial inputs")
    args = parser.parse_args()
    mu = report(args.archive, args.inputs)
    if args.save is not None:
        with args.save.open("xb") as stream:
            np.savez_compressed(stream, mu=mu)


if __name__ == "__main__":
    main()
