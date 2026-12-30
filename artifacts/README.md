# Archived features and models

The files in training/ form one lossless tar.xz stream split into 68 ordered parts for transport. Their combined SHA-256 is ed464afe0f03257e5f86e598d252eb742852636e5eb66c50cc26dc60cc1fa584. Use the restore utility at repository root. It reads the parts in numerical order and checks the combined stream and every archive member. Run it from the repository root.

~~~sh
python3 restore.py --output archive
~~~

The original ROWS.sha256 manifest covers 160 numeric NPZ files. Each holds x (200, 16, 269), y (200, 16, 9), m (960, 269), truth (960, 6) and record (200, 6). The first four arrays use float32. Record indices use int64. Together these files contain 740,033,600 bytes before transport compression.

The original FIT.sha256 manifest covers 60 PyTorch state dictionaries and their 60 JSON records. The 12 model configurations each have seeds 17, 29, 43, 71 and 97. The reported predictor uses joint. The fixed reference uses gp. Earlier unrelated models and original server logs are excluded. The restoration utility reads the weights as bytes and does not deserialize them. Both manifest digests are fixed in restore.py and match the historical experiment ledger.

The [training input check](../repro/features/README.md) regenerates the original synthetic observations and rebuilds the five training arrays for each of 160 fields using supplied estimates from six fitted spatial models. The release includes the fitted estimates at the original sample locations. It does not refit the six models in a new area.
