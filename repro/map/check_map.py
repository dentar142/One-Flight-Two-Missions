"""Recompute the Test C power errors from held-out cells. Requires only NumPy."""
import hashlib
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RECORDS = HERE.parents[1] / "repro" / "records.npz"
SHAPES = {
    "A": ((32, 5, 35, 6), "<f8"),
    "mu": ((32, 5, 35, 6), "<f4"),
    "T": ((32, 5, 5, 35, 6), "<f8"),
    "B_mask": ((32, 5, 1024), "?"),
    "C_mask": ((32, 5, 1024), "?"),
    "cell_id": ((32, 5, 35), "<u2"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_chunk(file, digest):
    require(hashlib.sha256(file.read_bytes()).hexdigest() == digest,
            f"Checksum mismatch in {file.name}")
    with np.load(file, allow_pickle=False) as z:
        require(set(z.files) == set(SHAPES), f"Unexpected arrays in {file.name}")
        data = {key: z[key] for key in SHAPES}
    for key, (shape, dtype) in SHAPES.items():
        value = data[key]
        require(value.shape == shape and value.dtype == np.dtype(dtype),
                f"Wrong shape or type for {file.name} / {key}")
        require(np.isfinite(value).all(), f"Nonfinite value in {file.name} / {key}")
    b, c = data["B_mask"], data["C_mask"]
    held_out = c & ~b
    for mask, count in ((b, 78), (c, 78), (b & c, 43), (held_out, 35)):
        require(np.all(mask.sum(axis=-1) == count), f"Wrong grid counts in {file.name}")
    # np.nonzero visits the final axis in increasing order for each record.
    ids = np.nonzero(held_out)[-1].reshape(32, 5, 35)
    require(np.array_equal(ids, data["cell_id"]), f"Wrong cell order in {file.name}")
    return data


def recompute(updated=None):
    lines = (HERE / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    digests = {name: digest for digest, name in (line.split() for line in lines)}
    result = np.empty((192, 5, 5, 2, 2), dtype=np.float64)
    for start in range(0, 192, 32):
        name = f"cells_{start:03d}_{start + 31:03d}.npz"
        data = read_chunk(HERE / name, digests[name])
        if updated is not None:
            if updated.shape != (192, 5, 35, 6) or not np.isfinite(updated).all():
                raise ValueError("Unexpected recalculated map")
            data["mu"] = updated[start:start + 32]
        for k, key in enumerate(("A", "mu")):
            # The same estimate is compared with each of the five field conditions.
            estimate = data[key].astype(np.float64)[:, :, None, :, :]
            error = estimate - data["T"]
            out = result[start:start + 32, :, :, k]
            out[..., 0] = np.mean(np.abs(error), axis=(-2, -1))
            out[..., 1] = np.sqrt(np.mean(error ** 2, axis=(-2, -1)))
    return result


def main():
    result = recompute()
    with np.load(RECORDS, allow_pickle=False) as records:
        expected = records["map_error"]
    require(expected.shape == result.shape, "Unexpected map_error dimensions")
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12, equal_nan=False)
    for name, subset in (("Confirmation", result[:64]), ("Replication", result[64:])):
        prior, updated = subset.mean(axis=(0, 1, 2))
        print(f"{name}: MAE {prior[0]:.3f} to {updated[0]:.3f} dB, "
              f"RMSE {prior[1]:.3f} to {updated[1]:.3f} dB")
    print("PASS: 960 pairs of spatial masks and 19,200 Test C error values checked.")
    print(f"Largest absolute difference: {np.max(np.abs(result - expected)):.3g} dB")


if __name__ == "__main__":
    main()
