"""Verify exposure and matched Test B scores from reconstructed SINR traces."""
import hashlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SHA256 = "2cce4d8a846aed740110281bc160ebe7e9d72b11231266ccafcec8a9a81b850b"


def main():
    path = HERE / "sinr.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("SINR archive digest mismatch")
    records = HERE.parents[1] / "repro" / "records.npz"
    with np.load(path, allow_pickle=False) as data, np.load(records, allow_pickle=False) as ref:
        for test, arms in (("a", 3), ("b", 2)):
            sinr = data[test]
            if sinr.shape != (192, 5, arms, 42) or not np.isfinite(sinr).all():
                raise ValueError("Invalid trace array for " + test)
            count = (sinr < 5).sum(axis=-1)
            np.testing.assert_array_equal(count, ref[test + "_weak"])
            print(f"Test {test.upper()} matched {count.size} weak-slot counts.")
        # Discard the two initial slots and take slot four of each eight-slot block.
        events = data["b"][..., 5::8] < 5
        np.testing.assert_array_equal(events, ref["b_actual"])
        indices = ref["b_actions"]
        probabilities = ref["b_p5"]
        if indices.shape != events.shape or not np.isin(indices, [0, 1]).all():
            raise ValueError("Invalid recorded branch indices")
        if probabilities.shape != events.shape + (2,) or not (
            (probabilities >= 0) & (probabilities <= 1)
        ).all():
            raise ValueError("Invalid forecast array")
        matched = np.take_along_axis(probabilities, indices[..., None], axis=-1)[..., 0]
        score = ((matched - events) ** 2).mean(axis=-1)
        np.testing.assert_array_equal(score, ref["b_selected"])
        print(f"Test B matched {events.size} events and {score.size} five-second Brier scores.")
        print("To infer Test A and B probabilities from the frozen models, run repro/forecast/check.py.")


if __name__ == "__main__":
    main()
