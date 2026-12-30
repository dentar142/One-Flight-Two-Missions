"""Check archived feature and model files by digest. Never import or load model code."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FEATURE_LIST_SHA = "1daa860aa10f4c76901a0d9b1b39ea35c4d56eb96ca94810599de56cd126cd7c"
JOINT_29_SHA = "394201ddb83a0caaa794f6755403dbe86eecc326f3eb0dac831c9335bba59602"
SEEDS = (17, 29, 43, 71, 97)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def features():
    listing = HERE / "training_features.sha256"
    if digest(listing) != FEATURE_LIST_SHA:
        raise ValueError("Training feature manifest differs from its archived digest")
    rows = [line.split("  ", 1) for line in listing.read_text(encoding="ascii").splitlines()]
    if [name for _, name in rows] != [f"data/features/relay29v1_train{i:03}.npz" for i in range(160)]:
        raise ValueError("Unexpected training feature inventory")
    return rows


def regular(root, name):
    target = (root / name).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise FileNotFoundError(name)
    return target


def checkpoint(root, arm, seed):
    stub = f"models/relay/{arm}_{seed}"
    path = regular(root, stub + ".pt")
    sidecar = regular(root, stub + ".json")
    if sidecar.stat().st_size > 1024 * 1024 or path.stat().st_size == 0:
        return False
    record = json.loads(sidecar.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("arm") != arm or record.get("seed") != seed:
        return False
    actual = digest(path)
    if arm == "joint" and seed == 29 and actual != JOINT_29_SHA:
        return False
    return record.get("sha256") == actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Root containing data/features and models/relay")
    root = parser.parse_args().archive.resolve()
    if not root.is_dir():
        parser.error("Missing archive directory")
    counts = []
    for group, entries in [
        ("Training arrays", [(name, expected) for expected, name in features()]),
        ("Model and metadata pairs", [(f"{arm}_{seed}", (arm, seed))
                                      for arm in ("joint", "gp") for seed in SEEDS]),
    ]:
        missing, invalid = [], []
        for name, expected in entries:
            try:
                if isinstance(expected, tuple):
                    ok = checkpoint(root, *expected)
                else:
                    ok = digest(regular(root, name)) == expected
            except FileNotFoundError:
                missing.append(name)
                continue
            except (OSError, ValueError, RuntimeError):
                ok = False
            if not ok:
                invalid.append(name)
        count = len(missing) + len(invalid)
        counts.append(count)
        print(f"{group}: {len(entries) - count}/{len(entries)} matched")
        for issue, items in [("missing", missing), ("invalid", invalid)]:
            if items:
                print(f"  {len(items)} {issue}, first entries: " + ", ".join(items[:4]))
    if any(counts):
        print("Incomplete or inconsistent archive.")
        return 1
    print("The checked artifacts match their digests. The simulator and training run remain untested.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
