"""Compare a generated confirmation example with the original simulation archive."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

def fingerprint(path):
    with np.load(path, allow_pickle=False) as data:
        arrays = {}
        for key in sorted(data.files):
            arr = np.ascontiguousarray(data[key])
            arrays[key] = [arr.dtype.str, list(arr.shape), hashlib.sha256(arr.tobytes()).hexdigest()]
    encoded = json.dumps(arrays, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", type=Path)
    root = parser.parse_args().example
    refs = json.loads(Path(__file__).with_name("confirmation_000.json").read_text())
    for rel, checksum in refs["base"].items():
        if fingerprint(root / rel) != checksum:
            raise ValueError(f"Numerical arrays differ in {rel}")
    for rel, checksum in refs["perturbation"].items():
        with np.load(root / rel, allow_pickle=False) as arr:
            if str(arr["field_sha256"].item()) != checksum:
                raise ValueError(f"Perturbation digest differs in {rel}")
    print("Example matches base records and stored perturbation digests.")

if __name__ == "__main__":
    main()
