# Test C — Power errors at unmeasured cells

Run `python3 -B check_map.py` in this directory with Python 3.10 or later and NumPy 1.24 or later. The script checks the local data against SHA256SUMS, reconstructs the evaluation mask for each record and recomputes the errors in Table V. It reads the reference values from [records.npz](../../repro/records.npz) only after computing all 19,200 errors. It runs offline on a CPU.

## Measurements and masks

Each of the six files contains 32 simulated scenarios. File names give the inclusive range of scenario indices. Indices 0–63 belong to the confirmation set and 64–191 to the replication set. Each scenario has five repetitions. All identifiers are indices on a synthetic 32 × 32 grid. The masks contain no sequence information.

| Array | Shape in one file | Meaning |
| --- | --- | --- |
| B_mask, C_mask | 32 × 5 × 1,024 each | Membership of each grid cell in the two candidate sets |
| cell_id | 32 × 5 × 35 | Sorted indices of the cells in C and outside B |
| A | 32 × 5 × 35 × 6 | Coarse power estimates in dBm, stored as float64 |
| mu | 32 × 5 × 35 × 6 | Updated power estimates in dBm, stored as float32 |
| T | 32 × 5 × 5 × 35 × 6 | Reference powers in dBm, stored as float64 |

The third axis of T indexes the five conditions in [the release inventory](../../docs/RELEASE_INVENTORY.md). In order, these retain the residual field, change it locally, shift one station, mix residual fields or redraw the field. For a given repetition all five conditions share the same masks. The power arrays use the order in cell_id and the same six station indices throughout.

## Recalculation

For each repetition, B and C each cover 78 cells and share 43. The script checks that the remaining 35 cells in C agree with cell_id. It subtracts T from each estimate in double precision and computes mean absolute error (MAE) and root mean square error (RMSE) over 35 × 6 power values. Each estimate therefore yields one MAE and one RMSE per scenario, repetition and field condition. Table V averages these individual errors within each test set.

The script compares the result with the map_error array in the order scenario, repetition, condition, estimate (coarse or updated), and metric (MAE or RMSE). The absolute tolerance is 10⁻¹² dB. To recompute the paired confidence intervals from the archived summaries, run the repository's verify.py.

These files contain the estimated and reference powers only at the cells evaluated in Test C. They support a direct check of the error calculations. Model fitting, map estimation and the separate second-trip experiment are outside this check.
