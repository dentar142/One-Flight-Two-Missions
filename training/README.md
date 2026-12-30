# Fit the conditional risk predictor from archived features

This entry point starts with 160 synthetic training fields. It fits the probability predictor and its spatial calibration variants using the archived batches. Feature generation, simulation, route selection and evaluation of the held-out results are outside this entry point.

## Inputs and environment

Use Python 3.11 or later, NumPy and a CUDA-enabled PyTorch build compatible with the host GPU. The original fit requires exactly one visible GPU with more than 4,000 MiB free. The dependency bounds in `requirements.txt` describe the portable interface. The historical environment was not fully pinned.

Extract the training archive so the chosen input root contains these paths.

```text
archive/
  locks/ROWS.sha256
  data/features/relay29v1_train000.npz
  ...
  data/features/relay29v1_train159.npz
```

From this directory, with a suitable PyTorch build installed, run the following commands.

```sh
python3 -m pip install -r requirements.txt
python3 train.py --archive archive --output runs/fit-01
```

Supply a fresh output directory. Each configuration produces a PyTorch state dictionary and a JSON training record. A complete run writes 60 pairs and a `SHA256SUMS` file. If a run stops early, retain its partial outputs and choose a different directory for the next run. No archived checkpoint is read or overwritten.

## Training protocol

The loader verifies the original manifest digest and every file in numerical order. Each file contributes 200 groups of 16 queries and 960 auxiliary map examples. The predictor sees 512,000 query positions across the training split. Each of the 12 archived variants runs for 18 epochs with seeds 17, 29, 43, 71 and 97. The original batch size of 500 groups gives 64 updates per epoch. AdamW uses the archived cosine schedule. Each fit saves its final state.

## Portability and verification

The entry point replaces the historical workspace imports and job coordinator with explicit inputs and exclusive output creation. It retains the original probability head, calibration, losses, seed initialization and optimizer steps. It sets a deterministic cuBLAS workspace default if the environment leaves it unset. The output JSON distinguishes the original fit-plan digest from checksums of the new run.

[Source provenance](SOURCES.md) lists the original file digests. Verification covered the source definitions, syntax and archived file hashes. The portable trainer has not been run. Numerical agreement with the archived checkpoints remains unverified and can depend on the GPU and software versions.
