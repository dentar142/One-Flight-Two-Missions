"""Restore stored numerical inputs and checkpoints without deserializing a model."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
import shutil
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
FEATURES_SHA = "1daa860aa10f4c76901a0d9b1b39ea35c4d56eb96ca94810599de56cd126cd7c"
FIT_SHA = "cee85a0dee8ff263cf63713b1145f12759caead1c9cd80a4dc96f007d2574d27"
TRAINING_SHA = "ed464afe0f03257e5f86e598d252eb742852636e5eb66c50cc26dc60cc1fa584"
MODELS_SHA = "80b082bd75d8dcf0a2c6b1f062be692684e3ff4cb38147676687d577648ece59"

def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()

def require(ok, message):
    if not ok:
        raise ValueError(message)

def listing(name, expected, pattern, count):
    src = ART / name
    require(digest(src) == expected, "Incorrect digest for " + name)
    table = {}
    for line in src.read_text(encoding="ascii").splitlines():
        sha, member = line.split("  ", 1)
        require(re.fullmatch(pattern, member) and member not in table, "Unexpected entry in " + name)
        table[member] = sha
    require(len(table)==count, "Unexpected file count for " + name)
    return table

def extract(path, hashes, out):
    pending = hashes.copy()
    with tarfile.open(path, "r|xz") as package:
        for entry in package:
            name = entry.name
            require(name in pending and entry.isfile() and 0 < entry.size < 8*1024**2,
                    "Invalid archive entry")
            target = out/name
            target.parent.mkdir(parents=True, exist_ok=True)
            with package.extractfile(entry) as fp, target.open("xb") as saved:
                shutil.copyfileobj(fp, saved)
            require(digest(target) == pending.pop(name), "Checksum failure for " + name)
    require(not pending, "Missing archive entries")

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path, help="A new directory")
    cli.add_argument("--models-only", action="store_true", help="Skip the training arrays")
    args = cli.parse_args()
    root = args.output.absolute()
    if root.exists() or root.is_symlink():
        cli.error("Choose a fresh output directory")
    root.parent.mkdir(parents=True, exist_ok=True)
    features = listing("ROWS.sha256", FEATURES_SHA, r"data/features/relay29v1_train[0-9]{3}\.npz",160)
    models = listing("FIT.sha256", FIT_SHA, r"models/relay/[A-Za-z0-9]+_[0-9]{2}\.(pt|json)",120)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        temp = Path(tmp)
        out = temp/"archive"
        (out/"locks").mkdir(parents=True)
        for name in ["ROWS.sha256", "FIT.sha256"]:
            shutil.copyfile(ART/name, out/"locks"/name)
        weights = ART / "models.tar.xz"
        require(digest(weights)==MODELS_SHA, "Invalid checkpoint archive")
        extract(weights, models, out)
        for name in models:
            if name.endswith(".json"):
                meta = json.loads((out/name).read_text(encoding="utf-8"))
                require(meta["sha256"]==models[name[:-5]+".pt"] and meta["rows_sha"]==FEATURES_SHA,
                        "Metadata mismatch for " + name)
        if not args.models_only:
            archive = temp/"features.tar.xz"
            names = [f"artifacts/training/part-{k:03d}" for k in range(68)]
            lines = (ART/"training.sha256").read_text(encoding="ascii").splitlines()
            require(len(lines)==len(names), "Missing training parts")
            with archive.open("xb") as dst:
                for expected_name, line in zip(names, lines):
                    sha, part = line.split("  ", 1)
                    require(part==expected_name and digest(HERE/part)==sha, "Check " + expected_name)
                    with (HERE/part).open("rb") as src:
                        shutil.copyfileobj(src,dst)
            require(digest(archive)==TRAINING_SHA, "Training archive checksum mismatch")
            extract(archive, features, out)
        out.rename(root)
    print("Verified and restored 60 checkpoint pairs" +
          ("" if args.models_only else " and 160 training files") + ".")

if __name__=="__main__":
    main()
