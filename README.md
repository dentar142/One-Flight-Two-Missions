# Radio-Safe VLN: A Communication-Aware Path Planner with Regional Radio Maps for Low-Altitude UAVs

[中文说明](README.zh-CN.md) · [Model](docs/MODEL_NOTES.md) · [Replay results](repro/results.csv) · [Reproduction guide](docs/RELEASE_INVENTORY.md) · [Archive cited in the report](https://github.com/dentar142/One-Flight-Two-Missions/tree/ebc1f38646d2c9b133de062f2e2f13ab5a49a7e6)

During a low-altitude inspection, an engineer watching live video may need a closer view of a defect before the UAV leaves the site. Several paths can offer that view, yet radio coverage can vary considerably between them.

**Radio-Safe VLN** helps a vision-and-language navigation (VLN) system choose a path with less expected time in weak coverage. It also uses the flight's radio measurements to reconstruct a regional map that later missions can query, even when both the launch site and the destination change.

## How the planner uses the map

The upstream navigation system supplies candidate paths and expected arrival times. The planner combines a coarse map with received power measurements and recent link quality. At each fork, five models estimate the outage probability at each upcoming location. Summing the ensemble probabilities gives the expected number of outage slots for each branch.

A crew can share a **780-byte record** with the next mission if both use the same grid, base station identifiers, and coarse map. The record contains a site index and six power readings at each of 30 sites. The next mission can reconstruct coverage beyond the earlier path without a dedicated survey flight.

![Archived example showing two candidate branches and the measurements carried forward to the next flight.](figures/architecture_nature_style.png)

The [worked example](docs/MODEL_NOTES.md) shows forecasts for a single fork. The results below use simulated signal traces. **Outage** is the fraction of 42 scored slots with a signal-to-interference-plus-noise ratio (SINR) below 5 dB. Each slot lasts 1.25 s. The radio replay takes predefined paths as input. The report's aerial views come from a separate CARLA Town10 simulation. Video delivery and over-the-air performance remain to be tested.

## Can a different route use the same map?

The report's **supplementary analysis** compared 2,798 pairs of simulated flights within the same region. Both endpoints changed. The spatial propagation field stayed stable while interference sources moved. Each of the 192 environments received equal weight.

- **Map accuracy.** On cells outside all earlier candidate paths, mean absolute received power error fell from 3.4464 to 2.4841 dB relative to the coarse map, a **27.92% reduction** (95% CI 26.98%–28.86%).
- **Subsequent flight.** Compared with planning without earlier readings, mean outage fell in **157 of 192 environments**, was unchanged in 9, and rose in 26. Across the full selected paths, outage fell by 1.16 percentage points in Set 1 and 1.02 in Set 2.

These results use separate supplementary records (`endpoints/tables/region_summary.csv` and `endpoints/tables/results.csv`). The public archive below covers 20 original results. It does not include the additional flight pairings or route layouts.

## What the public archive reproduces

[Reference results](repro/results.csv) cover the first flight, a repeat visit to the same corridor, and a separate map test. Set 1 (confirmation) has 64 environments and Set 2 (replication) has 128, with five repetitions per environment. Reductions use unrounded values. Intervals are 95% confidence intervals.

| Outage comparison | Set 1 | Set 2 |
| --- | ---: | ---: |
| A · First flight, preset path → Radio-Safe VLN | 90.25% → 89.26% | 89.86% → 88.54% |
| Reduction in percentage points (pp) | 0.99 [0.43, 1.56] | 1.32 [0.94, 1.70] |
| B · Repeated corridor, no history → earlier readings | 88.62% → 87.49% | 88.74% → 87.61% |
| Reduction in pp | 1.13 [0.77, 1.51] | 1.13 [0.83, 1.43] |

**First flight.** The number of slots with SINR at or above 5 dB rose from 1,310 to 1,443 (+10.15%) and from 2,726 to 3,081 (+13.02%). Relative to a fixed Gaussian process baseline, the outage differences were −0.10 and +0.06 pp. Both intervals include zero.

**Repeated corridor.** Test B holds the first flight fixed. On the second flight, the planner sees the same interference trace with and without the earlier measurements. Reuse saved 455 outage slots across 960 pairs. A [separate comparison](docs/trip2_exposure.csv) measures the combined effect of using the planner on both flights against repeating the preset path. Second-flight outage fell by 2.45 and 2.21 pp in that comparison.

**Map accuracy.** Test C checks 35 cells outside the original candidate paths. It uses readings from 30 sites spaced along the first flight. Across five propagation conditions, mean absolute error fell by 0.52 dB in each set and root mean square error by 0.50 and 0.51 dB. When the residual field changed independently, the old correction increased mean absolute error.

**Forecast error.** The Brier score measures the mean squared error of the 5-second outage forecasts. The archive scores each method on its selected path. The report also evaluates forecasts on fixed paths in a separate analysis.

| Change in selected-path Brier score (×10⁻³), 95% CI | Set 1 | Set 2 |
| --- | ---: | ---: |
| A · Radio-Safe VLN minus preset path | +10.36 [2.93, 17.70] | +16.65 [11.02, 22.30] |
| B · Reuse minus no history | +5.65 [−2.87, 14.10] | −0.95 [−7.27, 5.60] |

First-flight outage fell while forecast error rose. In Test B, both intervals include zero and the selected paths differed in 868 of the 960 pairs.

## Reproduce the 20 archived results

The [pinned archive](https://github.com/dentar142/One-Flight-Two-Missions/tree/ebc1f38646d2c9b133de062f2e2f13ab5a49a7e6) contains the [radio simulator](simulator/README.md), [training arrays and model weights](artifacts/README.md), and [replay records](repro/PROVENANCE.md). The [archived figures](figures/results_three_panel.png) and the table numbers printed by the scripts follow an earlier manuscript. Use the test labels A, B, and C to identify the comparisons.

Run these commands from the repository root with Python 3.11 or later. Allow at least 2 GB of free space beyond the checkout and dependencies. The previously verified CPU environment used Python 3.14.4, NumPy 2.5.5, SciPy 1.18.1, and PyTorch 2.16.0+cpu.

~~~sh
python3 -m pip install -r requirements.txt
python3 -B reproduce.py --workers 3 --output recomputed.csv
~~~

Once dependencies are installed, the computation runs offline. The script verifies the archive, regenerates simulated observations for 160 training fields and 192 evaluation scenarios, rebuilds model inputs and runs the saved weights. It compares all 20 estimates and available intervals with the reference CSV. A successful run prints `PASS`. Use a new output filename on each run. Omitting `--workers 3` selects one worker.

The script counts weak slots from the recorded signal traces. It recomputes the 5-s forecasts and map errors using the original branch choices and estimates from six previously fitted spatial models. The [reproduction guide](docs/RELEASE_INVENTORY.md) lists the inputs that stay fixed at each step.

### Faster checks

- `python3 -B verify.py` checks the archive, weak slots, Brier scores, spatial errors, and summary statistics using NumPy alone.
- `python3 -B reproduce.py --tables-only --output predictions.csv` runs the original weights on saved features and recomputes the archive statistics.
- `python3 -B figure_source/build.py` rebuilds the two archived figures in `runs/figures/`. See the [figure instructions](figure_source/README.md) for rendering dependencies.

### Restore the training archive and optionally fit new models

~~~sh
python3 -B restore.py --output archive
python3 -B source/check_artifacts.py archive
python3 -B training/train.py --archive archive --output runs/refit --device cpu --report-only
~~~

The optional last command trains the two archived configurations with five seeds each. New CPU fits can differ from the original CUDA fits. The statistical checks use the archived weights. See [training](training/README.md), [archive formats](artifacts/README.md), [radio simulation](simulator/README.md), and [source excerpts](source/README.md).

## Applications and next steps

[Bridge inspection and power line patrols](docs/APPLICATIONS.md) can share a regional radio map across crews. Planned over-the-air trials will compare predicted weak intervals with video interruptions on new routes. Future work will consider wind, turbulence, visibility, and terrain alongside radio coverage.

IEEE AESS Innovation Competition on Low-Altitude Wireless Networks · 2026 · Track A
