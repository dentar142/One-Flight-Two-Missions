# Rebuild the inputs for the Test C power map

The [radio simulator](../../simulator/generate.py) regenerates the synthetic received powers. The script uses the recorded sampling cells and [numerical transforms](../features/transforms.py) to recompute 191 of the 269 calibration inputs per cell. The other 78 inputs describe six previously fitted spatial estimators and their validation errors. These values remain fixed.

Run the check from the repository root with Python 3.11 or later, NumPy and SciPy. The first command inspects the first scenario in each test set. The second checks all 192 scenarios.

~~~sh
python3 -B repro/spatial/check.py --sample
python3 -B repro/spatial/check.py --workers 3 --save rebuilt
~~~

The default uses one process. The optional `--workers` argument accepts 1, 2 or 3. Each process uses one temporary scene directory at a time. The check needs no GPU or network. Omit `--save` to run without retaining the outputs. If supplied, the output directory must be new. A full run saves six files and a checksum list in the same format as the [calibration inputs](../calibration/README.md).

## Evidence and checks

- The `cells` array in [support.npz](support.npz) stores 30 sampled cell indices per repetition on the synthetic grid. Its axes cover 192 scenarios and five repetitions per scenario. The samples span the full record of 43 positions. This test uses different sampling times from the first 30 positions retained for the second visit in Test B.
- For each sample, the check recovers all six station powers at its recorded time and cell. It compares the SHA-256 digest of the reconstructed 780 bytes against `measurement_sha256`. Each row consists of one little-endian unsigned 16-bit index and six little-endian float32 powers. The complete run checks 960 records comprising 172,800 power values.
- The script derives the 35 held-out cells from the two simulated grid masks. It reads columns 149 through 226 (zero-based) of the existing calibration features as fixed inputs. These columns contain six estimates per station and seven validation errors per station. The latter are shared across the 35 cells. The `expert_sha256` digest covers the sorted held-out cell IDs, the 35 × 6 × 6 estimates and the 6 × 7 validation errors in that order. The digests were computed from the original fitted values during packaging.
- From the coarse radio field and sampled powers, the script rebuilds the remaining 191 columns, including the spatial corrections, variances, support statistics and fixed padding. It compares 6,417,600 entries across 33,600 cell records, with absolute tolerance 0.000002 and relative tolerance 0.000001. The 78 supplied columns are checked for preservation and excluded from this total.

The script does not use held-out reference powers or updated map outputs to construct these features. It does not refit the spatial estimators. The separate [checkpoint check](../calibration/check.py) applies the five frozen models to the recorded feature arrays.
