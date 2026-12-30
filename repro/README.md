# LAWN | Offline results check

This package recalculates reported statistics from the archived simulation outputs in Editorial R5. It reads recorded predictions, outcomes and map errors. It runs locally with Python 3.10+ and NumPy 1.24+.

## Run

Extract all files into the same folder. If NumPy is missing, first install the dependency with `python3 -m pip install -r requirements.txt` in a suitable Python environment. From the extracted folder run

```sh
python3 check.py
python3 check.py --csv > recomputed.csv
```

The first command prints the estimates and checks the file digests, array dimensions, paired records, a sample payload and a spatial mask. The second produces the same estimates as a table. Compare it with `results.csv`. A failed check returns a nonzero exit code. Verification needs no network connection, GPU or model checkpoint.

## What the numbers mean

**A. Online comparison.** Each archived trip contains 42 scored slots. A slot counts as weak when its signal-to-interference-plus-noise ratio is below 5 dB. The predictor reduced exposure relative to the default by 0.99 percentage points (pp) on confirmation and 1.32 pp on replication. Both intervals for the predictor versus the fixed Gaussian process include zero. The 5-second Brier score increased by 0.01036 and 0.01665. Higher scores indicate greater probability error.

**B. Reuse on the same corridor.** Each pair shares the first trip. Interference phases change between trips. On the second trip the two conditions use the same interference realization. The stored outcomes give 152 and 303 fewer weak slots with the handoff, a total of 455 across 960 pairs and 40,320 scored slots per condition.

| Split | No handoff | Handoff | Change in 5-s Brier | Paired 95% interval |
|---|---:|---:|---:|---:|
| Confirmation | 0.09407 | 0.09972 | +0.00565 | [−0.00287, +0.01410] |
| Replication | 0.09875 | 0.09780 | −0.00095 | [−0.00727, +0.00560] |

Each score uses the forecast and outcome for that condition's recorded path. Both intervals include zero. The data leave the direction of the effect on probability error uncertain.

**C. Spatial reconstruction.** A separate assessment measures received-power error on 35 cells per trial outside the first route set. Across five propagation settings, calibration reduced mean absolute error by 0.524 and 0.520 dB. Under a redrawn residual field the mean absolute error increased on both splits.

## Scope

The package supports statistical verification and selected data checks. It omits training data, weights, the simulator and the full experiment archive. It cannot regenerate predictions or establish over-the-air performance. The NPZ file covers two handoff conditions. The separate default comparison uses the additional counts in [trip2_exposure.csv](../docs/trip2_exposure.csv). The top-level verification script checks all three conditions.

[Provenance and methods](PROVENANCE.md) identifies the source snapshot, data fields, interval calculation and coverage of each check.
