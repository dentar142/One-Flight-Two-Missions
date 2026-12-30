# Recompute the updated power map at the Test C cells

The five frozen models estimate received power at each of the 35 held-out cells for six simulated stations. This check runs the calibration layer of [the original predictor](../../training/predictor.py) on a CPU. It compares all 201,600 power estimates with the [archived map](../map/README.md).

## Run the check

Use the same Python, NumPy and PyTorch environment as the [forecast check](../forecast/README.md). If the model archive has already been restored, skip the first command. Run from the repository root.

~~~sh
python3 -B restore.py --output archive
python3 -B repro/calibration/check.py --archive archive --save calibrated.npz
~~~

The optional output must be a new file. The key `mu` holds a float32 array in dBm with axes of scenario, repetition, held-out cell and station (192 × 5 × 35 × 6). The Python function `report(archive)` returns the same array. Omit `--save` to check the estimates without writing a file.

## Inputs and calculation

Each compressed file holds one float32 array, `x`, with shape 32 × 5 × 35 × 269. File names give the inclusive range of scenario indices. The first 64 scenarios belong to confirmation and the next 128 to replication. The cells follow the ascending order in `cell_id` in the corresponding [grid file](../map/README.md). The 269 columns retain the layout expected by the model.

The archived inputs were reconstructed from the coarse map, 30 measurements sampled across the first trip, and the fitted spatial estimators and their validation errors. During preparation we matched the measurement records to the archived model inputs and checked that none of the held-out cells was sampled. This is the spatial test. The separate second-visit comparison uses the first 30 positions.

The [checkpoint loader](../forecast/check.py) checks the file digests and reads the five joint models with seeds 17, 29, 43, 71 and 97. For each feature row, the script calls `calibrate` and takes the six station means from each model. It averages the five outputs in float64 and stores the result in float32, following [the original map export](../../source/lab/service29.py). The comparison uses an absolute tolerance of 0.00002 dB and zero relative tolerance to allow for rounding across CPU builds.

The script starts with the recorded features and fitted weights. It checks the learned combination of spatial estimates. Rebuilding the six spatial estimators from the raw measurements and retraining the models are separate steps. The [cell-level check](../map/check_map.py) computes the reported errors from the stored estimates and reference powers for all five field conditions.

Use `--inputs DIR` to check and use the output of `repro/spatial/check.py --save DIR` as the model input. The main reproduction script passes these files to the frozen models.
