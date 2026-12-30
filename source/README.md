# Archived model and data definitions

These three files preserve the original source text used in the radio simulation project. Their SHA-256 digests match the archived source receipt. They document how the reported predictor uses signal measurements. The release lacks the dependencies and data required to run these modules.

| File | Contents | Required project modules absent here |
| --- | --- | --- |
| [lab/net29.py](lab/net29.py) | Model definition, uncertainty estimate, loss functions and checkpoint loading convention | radio29, network, net26 |
| [lab/fields29.py](lab/fields29.py) | Simulation split sizes and measurement sampling for the parent study | library28, receiver28, legacy27 |
| [lab/service29.py](lab/service29.py) | Interface between stored observations, map estimates and predictions in the parent study | Dependencies imported by net29 |

The source retains historical names. RadioWM is a conditional predictor. The parent study includes experimental configurations beyond the paper. In particular, the parent sampling routine spaces readings over the full record. Test B in the report uses the first 30 positions. Recreating that test requires its separate two-trip implementation. The [model notes](../docs/MODEL_NOTES.md) describe both sampling conventions.

## What can be checked now

Run the repository's verify.py for numerical verification and source integrity. It does not import the historical modules. The [training feature manifest](training_features.sha256) records SHA-256 digests for 160 training files. The training ledger reports 512,000 queries and 153,600 spatial labels, with 18 epochs across 12 configurations and five seeds per configuration. These counts describe the archived run. Only the manifest is included for the training arrays.

## Optional check for a separate archive

Run this command from the repository root only if you have the original archive with its data/features and models/relay directories.

    python3 source/check_artifacts.py PATH_TO_ARCHIVE

The checker uses the Python standard library. It hashes the 160 arrays and checks the predictor and fixed GP checkpoint pairs for seeds 17, 29, 43, 71 and 97. It reads only bytes and JSON metadata. No model is deserialized. Missing or inconsistent files yield a nonzero exit code.

The independent source receipt anchors the joint model for seed 29. Other model digests come from their accompanying JSON files, so those checks establish internal consistency only. Full reproduction also needs the remaining simulator and model modules, environment, training entry point, evaluation inputs and test-specific drivers. The [inventory](../docs/RELEASE_INVENTORY.md) lists these gaps.
