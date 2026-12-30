# Recompute the five-second forecasts

This check applies ten frozen models to numerical inputs from the recorded observations. It keeps the recorded indices fixed throughout. Run these commands from the repository root with Python 3.11 or later, NumPy and PyTorch 2.6 or later. Skip the first command if an archive has already been restored. A CPU is sufficient.

~~~sh
python3 restore.py --models-only --output archive
python3 repro/forecast/check.py --archive archive
~~~

The optional argument `--save forecasts.npz` writes a new file with arrays `a_p5`, `b_p5`, `a_brier` and `b_selected`. With `--inputs DIR`, the program compares regenerated inputs from `repro/observations/check.py --save DIR` with the archived inputs and uses the regenerated arrays for inference. The program checks the SHA-256 digests of the input shards and archived weights before reading them. It uses the definition in [training/predictor.py](../../training/predictor.py).

## Input provenance

The six shards each cover 32 consecutive scenarios. Scenarios 0–63 are the confirmation set. Scenarios 64–191 are the replication set. Each row contains the same 269 float32 inputs used by the trained predictor. The inputs include the coarse radio map, measurements available by the recorded time, and spatial estimates where applicable. No observations after that time enter the features. The forecast horizon is four slots of 1.25 s each.

The arrays were extracted from the original numerical records by replaying the saved indices. Each applied interference trace was checked against its original digest. For Test A the digest of each measurement prefix was also checked. For Test B the first 30 measurements on the previous trip were matched to the retained six-station estimates using the recorded packet digest. The archive supplies these derived inputs directly.

| Array per shard | Dimensions | Order |
| --- | --- | --- |
| `a` | 32 × 5 × 3 × 5 × 269 | Scenario, repetition, condition, observation time, feature. Conditions are default, predictor and fixed Gaussian process. Each row corresponds to the recorded branch. |
| `b` | 32 × 5 × 2 × 5 × 2 × 269 | Scenario, repetition, condition, observation time, candidate, feature. Conditions are coarse map and updated map. Both five-second queries are included. |

## Comparisons

The joint predictor scores both the default and predictor observations in Test A and both conditions in Test B. Test A uses a separate predictor for the fixed Gaussian process. The original implementation averaged the five models in float64 for Test A and float32 for Test B. The check preserves this distinction.

For Test A the script infers 14,400 probabilities, compares each with the event drawn from the [recorded SINR traces](../paired/README.md), and checks 2,880 Brier scores. Only the mean of the five squared errors for each record was retained in the original Test A output. For Test B it also compares all 19,200 probabilities individually and checks 1,920 Brier scores. Absolute tolerance is 0.000002 for floating-point differences across numerical libraries.

These checks start from fixed model inputs and checkpoint files. They exclude fitting the spatial experts and generating new records.
