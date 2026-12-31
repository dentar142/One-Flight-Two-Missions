# RadioSafe VLN

**Link Risk Assessment for Low-Altitude Vision-and-Language Navigation**

[中文说明](README.zh-CN.md) · [Replay data](repro/results.csv) · [Model](docs/MODEL_NOTES.md) · [Reproducibility](docs/RELEASE_INVENTORY.md)

A bridge inspector needs live images of a bearing behind a pier. Two approaches offer the same view, but the pier can obstruct the radio link and interference can move between visits. **On which approach will the link be weak for less time?**

A vision-and-language navigation (VLN) system supplies the candidate branches. RadioSafe VLN ranks them by expected weak-link duration. It combines recent radio readings with a map to estimate link quality at the expected arrival time at each location. The readings also let a crew update the map for a subsequent visit without a separate survey.

![Two branches reach the same inspection point. The forecast falls midway along Q, giving it fewer expected weak slots. Saved readings update the map for a later visit.](figures/architecture_nature_style.png)

In the example above, the probabilities along P sum to **7.43 expected weak slots** and those along Q to **5.16**. The score describes a forecast. The evaluation counts the slots in which the simulated signal quality falls below the threshold.

**Scope.** The offline replay uses one simulated corridor with two predefined branches per fork. The predictor takes no camera images or language instructions. Navigation success, flight hazards, and live image delivery remain untested.

## Results from the paired replay

Weak-link exposure is the share of 42 scored time slots with a signal-to-interference-plus-noise ratio (SINR) below 5 dB. Each slot lasts 1.25 s. The confirmation and replication sets contain 64 and 128 scenarios with five repeats each.

| Comparison | Confirmation | Replication |
| --- | ---: | ---: |
| A · First flight, default → RadioSafe VLN | 90.25% → 89.26% | 89.86% → 88.54% |
| Exposure reduction in percentage points (pp), 95% interval | 0.99 [0.43, 1.56] | 1.32 [0.94, 1.70] |
| B · Second flight, coarse map → updated map | 88.62% → 87.49% | 88.74% → 87.61% |
| Exposure reduction in pp, 95% interval | 1.13 [0.77, 1.51] | 1.13 [0.83, 1.43] |

**First flight.** The number of slots at or above 5 dB rose from 1,310 to 1,443 (+10.15%) and from 2,726 to 3,081 (+13.02%). Against a fixed Gaussian process (GP) baseline, the exposure differences were −0.10 and +0.06 pp. Both 95% intervals include zero.

**Repeat visit.** Both flights go from A to B. The interference phases change between visits. Test B fixes the first flight and replays the second under identical interference with and without the readings from the first 30 locations on the first flight. Reuse saved 455 weak slots across 960 pairs, from 35,762 to 35,307 out of 40,320 slots per condition.

A [separate comparison](docs/trip2_exposure.csv) lets each policy reuse its own map and compares risk-based choices on both flights with the default on both flights. The **second-flight** reductions of 2.45 and 2.21 pp include differences in the first flight’s measurements.

![Weak-link exposure on both visits, power error outside the original routes and first-flight probability error.](figures/results_three_panel.png)

**Forecast error.** The 5-s Brier score measures mean squared probability error on each condition’s selected path. Higher scores mean larger errors. The table below uses thousandths, as in the report. The [reference CSV](repro/results.csv) uses the original scale.

| Change in 5-s Brier score (×10⁻³), 95% interval | Confirmation | Replication |
| --- | ---: | ---: |
| A · RadioSafe VLN minus default | +10.36 [2.93, 17.70] | +16.65 [11.02, 22.30] |
| B · Updated map minus coarse map | +5.65 [−2.87, 14.10] | −0.95 [−7.27, 5.60] |

The first-flight ranking reduced exposure even though probability error rose. In Test B, both intervals span zero. The selected paths differed in 868 of the 960 pairs, so the forecasts cover different locations.

**Map accuracy.** Test C samples 30 positions at nearly equal intervals along the entire first flight. It measures power errors in 35 cells unique to routes to C. Across five field conditions, mean absolute error fell by 0.52 dB in each set and root-mean-square error by 0.50 and 0.51 dB. When the entire residual field changed, reusing the old correction increased mean absolute error. The test provides no route outcome for destination C.

Differences use unrounded estimates. The figure shows signed changes from the reference. The exposure table reports positive reductions.

## Reproduce Tables III–V

This release includes the [radio simulator](simulator/README.md), [training arrays and model weights](artifacts/README.md), and [replay records](repro/PROVENANCE.md). For the exact revision used in the report, follow the commit link under **Data and code**. Run the commands below from the root of a fresh checkout. Use Python 3.11 or later and allow at least 2 GB of free space beyond the checkout and dependencies. The previously verified CPU environment used Python 3.14.4, NumPy 2.5.5, SciPy 1.18.1 and PyTorch 2.16.0+cpu.

~~~sh
python3 -m pip install -r requirements.txt
python3 -B reproduce.py --workers 3 --output recomputed.csv
~~~

Once dependencies are installed, the computation runs offline. The script verifies the archive, regenerates simulated observations for 160 training fields and 192 evaluation scenarios, rebuilds model inputs and runs the saved weights. It compares all 20 estimates and available intervals with the reference CSV. A successful run prints `PASS`. Use a new output filename on each run. Omitting `--workers 3` selects one worker.

The script counts weak slots from the recorded signal traces. It recomputes the 5-s forecasts and map errors using the original branch choices and estimates from six previously fitted spatial models. The [reproduction guide](docs/RELEASE_INVENTORY.md) lists the inputs that stay fixed at each step.

### Faster checks

- `python3 -B verify.py` checks the archive, weak slots, Brier scores, spatial errors and summary statistics using NumPy alone.
- `python3 -B reproduce.py --tables-only --output predictions.csv` runs the original weights on saved features and recomputes the tables.
- `python3 -B figure_source/build.py` rebuilds the report figures in `runs/figures/`. See the [figure instructions](figure_source/README.md) for rendering dependencies.

### Restore the training archive and optionally fit new models

~~~sh
python3 -B restore.py --output archive
python3 -B source/check_artifacts.py archive
python3 -B training/train.py --archive archive --output runs/refit --device cpu --report-only
~~~

The optional last command trains the two report configurations with five seeds each. New CPU fits can differ from the original CUDA fits. The table checks use the archived weights. See [training](training/README.md), [archive formats](artifacts/README.md), [radio simulation](simulator/README.md) and [source excerpts](source/README.md).

## Inspection use and further checks

In the proposed workflow, a crew can file the power readings with its images and rebuild the map on the next visit. Planned over-the-air trials on new routes would compare image delivery rates and inspection times with and without the previous map. They would also record latency and communication overhead.

The proposed X-Safe extension treats the radio link as one risk domain. Assessing wind, other weather conditions, or obstacles is future work.

- [Bridge inspections, power line patrols and supporting sources](docs/APPLICATIONS.md)
- [Prediction model, measurement record and sampling protocols](docs/MODEL_NOTES.md)
- [Statistical conventions and archive provenance](repro/PROVENANCE.md)

IEEE AESS Innovation Competition on Low-Altitude Wireless Networks · 2026 · Track A
