# One Flight, Two Missions

**A Radio Map Service for Assessing Link Risk Across Flights**

This repository accompanies the IEEE AESS low-altitude wireless networks competition report. Each inspection records received power at 30 locations. A later visit can reuse those readings when interference changes. The study uses simulated radio measurements.

![Exposure, power error and forecast error in two evaluation sets](figures/results_three_panel.png)

## Reproduce Tables III–V

Start in a fresh checkout of this repository. The CPU workflow requires Python 3.11 or later, NumPy, SciPy and PyTorch. Allow at least 2 GB of working space in addition to the checkout and dependencies. The verified CPU environment used Python 3.14.4, NumPy 2.5.5, SciPy 1.18.1 and PyTorch 2.16.0+cpu. The first command installs the dependencies in your active environment. Use a virtual environment if you need one.

~~~sh
python3 -m pip install -r requirements.txt
python3 -B reproduce.py --workers 3 --output recomputed.csv
~~~

The program verifies the archive, regenerates the radio fields for 160 training and 192 evaluation scenarios and rebuilds the numerical features. It runs the archived models on the reconstructed observations. It then computes the paired estimates and bootstrap intervals and compares all 20 rows with [the reference table](repro/results.csv). A successful run ends with `PASS`. Choose a new output name for each run. Omitting `--workers 3` uses one worker. All computations run offline once the checkout and dependencies are available.

The comparison keeps the recorded indices and fitted spatial estimates fixed. The model weights are those used in the report. The scripts do not refit the spatial experts or make new branch decisions. [Evidence and inputs](docs/RELEASE_INVENTORY.md) lists the assumptions and numerical checks.

### Faster checks

- With NumPy alone, run `python3 -B verify.py` to check the saved observations, individual weak slots, map errors, summary rows and intervals.
- Run `python3 -B reproduce.py --tables-only --output predictions.csv` to run the original models on saved features and recompute the tables without rebuilding the fields.
- Run `python3 -B figure_source/build.py` to regenerate the plots from the reference data. See the [figure instructions](figure_source/README.md) for browser and font requirements.

### Restore the training data or fit new weights

~~~sh
python3 -B restore.py --output archive
python3 -B source/check_artifacts.py archive
python3 -B training/train.py --archive archive --output runs/refit --device cpu --report-only
~~~

The last command is optional and much slower than inference. It fits the two report configurations with five seeds each. Fresh CPU fits can differ from the original CUDA weights. The table checks use the archived models, so new runs never overwrite the reference. See [training](training/README.md), [artifact formats](artifacts/README.md) and [radio field generation](simulator/README.md).

## Results

| Result | Confirmation | Replication | What changes |
| --- | ---: | ---: | --- |
| Test A, reduction in weak-link exposure | 0.99 pp | 1.32 pp | Risk-based selection compared with the default |
| Test A, change in 5-s Brier score | +0.01036 | +0.01665 | Forecasts evaluated on each condition's selected path |
| Test B, reduction in weak-link exposure | 1.13 pp | 1.13 pp | Reuse on the same corridor, holding the first trip fixed |
| Test B, change in 5-s Brier score | +0.00565 | −0.00095 | Both paired intervals include zero |
| Separate second-trip exposure reduction | 2.45 pp | 2.21 pp | Both conditions retain a map, one follows default branches on both trips |
| Test C, reduction in mean absolute power error | 0.524 dB | 0.520 dB | 35 held-out cells per trial |

Exposure reductions are percentage points (pp). A positive Brier change means higher probability error. Test B accounts for 455 fewer weak slots across 40,320 scored slots per condition. The two-trip default comparison uses another reference. Its estimate is calculated directly from archived counts.

## Measurement record and applications

![Radio map calibration and conditional prediction](figures/architecture_nature_style.png)

A measurement record holds 30 grid indices and six power readings per location. The 780 bytes exclude the derived map and transport overhead. Test B retains the first 30 locations of the first visit. Test C samples 30 positions across the full record. Its 35 test cells lie outside the original routes.

- [Model inputs, loss functions and sampling](docs/MODEL_NOTES.md)
- [Inspection tasks, government guidance and communication standards](docs/APPLICATIONS.md)
- [Data provenance and statistical conventions](repro/PROVENANCE.md)
- [Archived source excerpts](source/README.md)
