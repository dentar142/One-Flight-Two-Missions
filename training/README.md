# Fit the conditional risk predictor

From the **repository root**, use Python 3.11 or later and a PyTorch build for the selected device. The original run used one CUDA GPU. The CPU option follows the same architecture, loss, batch size, epochs and optimizer schedule. Random permutations and sample draws use the selected device, so new CPU weights need not match the original CUDA run.

~~~sh
python3 -B restore.py --output archive
python3 -B training/train.py --archive archive --output runs/report --device cpu --report-only
~~~

The second command runs both report configurations (`joint`, `gp`) for seeds 17, 29, 43, 71 and 97. Add `--seed 17` to run one pair. Each invocation requires a new output directory. The loader checks all 160 training files against their SHA-256 digests before fitting. The archive contains 512,000 queries and 153,600 spatial labels.

For the historical 12 configurations and all five seeds, omit `--report-only`. The original default is `--device cuda` and requires exactly one visible GPU with more than 4,000 MiB free. The trainer writes a state dictionary, JSON training history and a checksum manifest. Every fit uses 18 epochs of AdamW with cosine decay and 64 updates per epoch.

[Source provenance](SOURCES.md) lists the original file digests. Training tests the fit procedure independently of [reproduce.py](../reproduce.py), which reloads the original checkpoints. Training loss is not a measure of error on the held-out sets. The training arrays incorporate estimates from previously fitted spatial experts. See [the input check](../repro/features/README.md).
