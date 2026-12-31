# RadioSafe VLN evidence and reproducibility

RadioSafe VLN evaluates the radio link along predefined candidate branches. The archived experiments measure weak-link exposure, errors in probability forecasts and errors in predicted power. A separate navigation system would supply the candidates in an inspection. The simulation supplies them here.

The [figure guide](../figure_source/README.md) shows how to regenerate Figures 1 and 2. The report and figures express Brier scores in thousandths. The [reference CSV](../repro/results.csv) retains the unscaled values. Test B calls the two map conditions **coarse map** and **updated map** in the report and **no handoff** and **handoff** in the archive.

The accompanying records support checks of the statistics, example forecasts and a serialized measurement record. The [artifact archive](../artifacts/README.md) contains the training arrays and fitted models. The [model notes](MODEL_NOTES.md) describe the prediction interface and the two sampling protocols.

## Files available for review

The [verification guide](../repro/README.md) explains how to use the offline checker. The [source and methods note](../repro/PROVENANCE.md) identifies the archived data snapshot, precision conventions and interval calculations. The default-policy comparison is supplied separately in the exposure table.

| File | What a reviewer can check |
| --- | --- |
| [Archived source](../source/) | Three source modules, 160 training file digests and an integrity check for the [restored archive](../artifacts/README.md) |
| `repro/check.py`, `repro/requirements.txt` | Calculation of the statistics in the [reference results](../repro/results.csv) from the saved evidence |
| `repro/SHA256SUMS` | Integrity of the files in the verification package |
| `repro/records.npz` | Weak-slot counts, selected-path probability errors and spatial map errors across both evaluation splits |
| `repro/examples.npz` | One online example, one paired handoff example and an example of the spatial evaluation mask |
| `repro/sample.bin` | One complete first-trip measurement record with 30 rows. Each row contains an unsigned 16-bit cell ID followed by six 32-bit floating-point powers in dBm, all little-endian. |
| `repro/record_hashes.json` | Reference digests for the example path, reference signal and binary measurement record |
| `repro/audit_totals.csv` | Archived receipt counts for 20,160 packet records and 2,880 map files. Only one binary packet is supplied for direct inspection. |
| `docs/trip2_exposure.csv` | Trip 2 exposure for the handoff comparison and the separate comparison with the default policy |

## Reading the arrays

The first two axes of `records.npz` are scenario and repetition. The first 64 scenarios belong to confirmation and the following 128 to replication. Each has five repetitions. The online comparison uses the order default, predictor, fixed Gaussian process. The paired second-trip comparison uses no handoff, then handoff.

| Array | Shape | Meaning |
| --- | --- | --- |
| `a_weak`, `a_brier` | 192 × 5 × 3 | Online weak-slot counts and saved trip-level 5-s Brier scores |
| `b_weak`, `b_selected` | 192 × 5 × 2 | Trip 2 weak-slot counts and corrected trip-level 5-s Brier scores |
| `b_p5` | 192 × 5 × 2 × 5 × 2 | Trip 2 probabilities by scenario, repetition, handoff condition, fork and candidate |
| `b_actions`, `b_actual` | 192 × 5 × 2 × 5 | Selected candidate and observed weak-slot indicator at the 5-s horizon |
| `map_error` | 192 × 5 × 5 × 2 × 2 | Per-run errors by propagation condition, map (prior, calibrated) and metric (MAE, RMSE) |

The five spatial conditions, in order, retain the original residual field, change it locally, shift one station globally, mix residual fields or redraw the residual field while retaining the coarse prior. The branching layout has 78 candidate cells for destination C. Excluding the 43 shared with the A-to-B candidate set leaves 35 cells per trial. The reported RMSE averages per-run RMSE values over scenarios, repetitions and conditions.

## Reading the results

- **Pairing.** Average the five repetitions within each scenario. For each split, give scenarios equal weight and draw 10,000 paired bootstrap samples of scenarios. The 2.5th and 97.5th percentiles bound the reported 95% interval. The 40,320 scored slots per condition across 960 paired second trips are the descriptive denominator. The independent sampling unit is the scenario.
- **Trip 2 exposure.** With Trip 1 held fixed, the handoff yields 455 fewer weak slots than the no-handoff condition. Exposure falls by 2.45 and 2.21 percentage points in a separate comparison against a policy that retains its own map and uses default branches on both trips. This comparison changes both the policy and the measurement history.
- **Forecast error.** An earlier Trip 2 calculation interchanged the repetition and fork axes, both of length five. For each condition, keep the same scenario, repetition and fork when selecting the probability for the recorded action. Average the five squared errors against the corresponding outcomes. Handoff minus no handoff is +0.00565 on confirmation and −0.00095 on replication. Both 95% intervals include zero. The archived first-trip table supplies scores per trip. The [forecast check](../repro/forecast/README.md) independently reconstructs the underlying probabilities using frozen weights.

## What the reproduction uses

The [main script](../reproduce.py) regenerates synthetic radio observations with the [simulator](../simulator/README.md). For the exposure rows, it counts weak slots in [recorded SINR traces](../repro/paired/README.md). For the Brier scores and power errors it runs the archived weights on reconstructed inputs. The script keeps the recorded branch choices and fitted spatial estimates fixed.

| Step | What is recomputed | What remains fixed |
| --- | --- | --- |
| [Training inputs](../repro/features/README.md) | Five arrays per field, 512,000 queries, 153,600 spatial labels | Expert means and validation errors on the original cells |
| [Held-out fields](../repro/fields/README.md) | 192 radio scenes and the reference measurements on both visits | Simulation seeds and recorded indices |
| [Forecast inputs](../repro/observations/README.md) | 33,600 model input rows | Recorded indices on both trips and retained spatial estimates |
| [Brier scores](../repro/forecast/README.md) | 2,880 first-trip and 1,920 second-trip mean squared errors | Five trained predictors per configuration |
| [Map inputs](../repro/spatial/README.md) | 191 of 269 columns for 33,600 cells | 78 columns of expert estimates and validation errors |
| [Map output](../repro/calibration/README.md) | 201,600 updated powers | Five trained models |
| [Power errors](../repro/map/README.md) | 19,200 mean absolute and root-mean-square errors | Original grid masks, prior and verified reference powers |

The statistical tests use the saved branch indices. No new routing decisions are inferred in these checks. The [trainer](../training/README.md) fits the predictor separately. The three measured outcomes do not establish performance on a live radio link.

## Additional default comparison

The [trip-level CSV](trip2_exposure.csv) contains 960 rows. IDs start at zero within each split. Each row gives three counts out of 42. The columns correspond to the coarse prior, the inherited update and the separate two-trip default baseline that also retains a map. We extracted the exposure column from the archived paired-trip CSV files and multiplied the proportions by 42 to recover the integer counts. All 1,920 counts shared with the NPZ agree entry by entry. We excluded obsolete forecast scores in the earlier CSV files. Forecast checks use the corrected per-fork archive exclusively.

Original source CSV digests

- Confirmation, SHA-256 `c34d5ffa0f09252093ddbc7ef57de11b1ad09f378ea200041af8531e725a3e51`
- Replication, SHA-256 `6a86dd4ba3f23b5930357018680de722cb6f5dbd65be4780494c227b7d98e4f6`

## Interpreting the two record formats

The included example uses one cell identifier and six powers per row. A separate historical map audit used all identifiers first, followed by a matrix of powers. Both layouts use 780 bytes. They differ in byte order within the record and in sampling scope. The receipt totals in the historical audit do not count full records distributed with this package.
