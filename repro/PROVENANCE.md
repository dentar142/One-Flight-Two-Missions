# Evidence and methods

## Snapshot

The source is the Editorial R5 supporting archive `LAWN-Replay-Check.zip`. Its SHA-256 digest is

```text
14ad9587a3b4514c2e865b6d3037e713b868d2d69962b1078807e2d9b3a5073c
```

The five data files below retain their original bytes. Their digests matched the R5 manifest before extraction. The current `SHA256SUMS` also covers the revised checker, documentation, dependency list and reference results. The new checker uses the R5 paired statistics and omits the original route-scoring demonstrations. All branch indices are archived observations. The name *predictor* describes the conditional weak-link probability predictor. Historical configuration identifiers remain unchanged in the source receipts.

| File | Contents and checks |
|---|---|
| `records.npz` | Per-trip counts and scores, recorded forecasts and outcomes, per-run map errors. The checker verifies shapes, ranges and recomputed Trip 2 scores. |
| `examples.npz` | Numeric excerpts from two examples and a separate map mask. Checks use the first 30 recorded positions and powers in confirmation scenario 013, repetition 1, and the map cell sets. |
| `sample.bin` | One 780-byte measurement record. Each of 30 rows contains a little-endian unsigned 16-bit cell index followed by six little-endian 32-bit floating-point powers in dBm. The check compares every index and power to the example. |
| `record_hashes.json` | Original record digests. The checker uses the packet digest and leaves the two historical example digests intact. |
| `audit_totals.csv` | Historical receipts covering 20,160 packet rows and 2,880 map records. The checker sums receipt rows and checks pass counts. The archive includes only one packet for byte-level inspection. |

The 780 bytes describe the measurement payload. Derived map storage and network overhead are outside that count. The receipt totals cover multiple configurations and have a different denominator from the 960 paired trips.

## Statistical units

Both held-out splits use five repetitions per scenario. In `records.npz` the first 64 scenarios belong to confirmation and the next 128 to replication. The first two axes index scenario and repetition. A Brier score is the mean squared difference between the forecast probability and the observed binary weak-slot indicator.

| Key | Remaining axes or values |
|---|---|
| `a_weak`, `a_brier` | Default, predictor, fixed Gaussian process. Test A provides per-trip counts and stored 5-second scores. |
| `b_weak`, `b_selected` | No handoff, handoff. Weak-slot counts and archived per-trip Brier means. |
| `b_p5` | Two conditions, five forks, two candidate forecasts at 5 seconds. |
| `b_actions`, `b_actual` | Two conditions, five forks. Archived candidate index and binary outcome four slots later (4 × 1.25 s). |
| `map_error` | Five settings in archive order (`stable`, `local`, `site`, `mix`, `lost`), prior and calibrated map, then MAE and RMSE. The last setting redraws the residual field. |

Test B pairs each stored forecast with its condition's recorded index and outcome. R5 uses single precision for the squared errors and five-fork means, then double precision for aggregation. The checker compares all 1,920 recomputed trip scores to `b_selected`. The conditions differ at 1,975 of 4,800 paired forks across 868 of the 960 pairs. The comparison therefore measures performance on the paths observed in each condition.

For the separate spatial assessment, the example mask excludes 43 overlapping cells from 78 candidate cells. The checker averages stored per-run errors over the five settings, repetitions and scenarios. The reference table also shows the redrawn-field subset. The [additional spatial data](map/README.md) provide individual cell values for this check.

## Intervals and CSV conventions

For each paired contrast, the checker averages the five repetitions within each scenario and resamples whole scenarios with replacement. Each 95% interval uses the 2.5th and 97.5th percentiles of 10,000 bootstrap means. Seeds reproduce the R5 routine and appear in `results.csv`. Empty interval cells indicate descriptive summaries. The sample count in `records` is per condition and includes the five settings for aggregate map errors.

The CSV gives absolute exposure as a fraction and its difference in percentage points. Exposure reductions use reference minus comparison. The fixed-GP comparison and both Brier differences use comparison minus reference. Counts at or above 5 dB use relative change in percent. Map error reductions use prior minus calibrated, in dB. Each contrast uses the unrounded values. The displayed estimates and interval endpoints carry eight decimal places.
