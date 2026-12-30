# One Flight, Two Missions

**A Radio Map Service for Assessing Link Risk Across Flights**

The LAWN Replay Check package accompanies an IEEE AESS LAWN Track A report. It lets readers recompute the reported statistics from saved simulation outputs and rebuild the figures. The statistics and archive checks run offline on a CPU. Training data, fitted models and a radio simulator are included below.

![Exposure, spatial error and forecast error in the two held-out sets](figures/results_three_panel.png)

## Verify the results

Download the repository ZIP, extract it, and open the top-level folder. Use Python 3.10 or later with NumPy 1.24 or later. If needed, install NumPy in your own environment using the supplied requirements.

```sh
python3 -m pip install -r repro/requirements.txt
python3 verify.py
```

A successful run prints `PASS`. The program verifies saved data, checks 20 statistical summaries including confidence intervals, and compares all 960 paired second trips to the separate default baseline. It also recomputes all 1,920 second-trip Brier scores from the forecast and outcome for the same repetition and fork. To export the estimates, run `python3 repro/check.py --csv > recomputed.csv`.

| Result | Confirmation | Replication | What changes |
| --- | ---: | ---: | --- |
| Test A, reduction in weak-link exposure | 0.99 pp | 1.32 pp | Risk-based selection compared with the default |
| Test A, change in 5-s Brier score | +0.01036 | +0.01665 | Forecasts evaluated on each condition's selected path |
| Test B, reduction in weak-link exposure | 1.13 pp | 1.13 pp | Reuse on the same corridor, holding the first trip fixed |
| Test B, change in 5-s Brier score | +0.00565 | −0.00095 | Both paired intervals include zero |
| Separate second-trip exposure reduction | 2.45 pp | 2.21 pp | Both conditions retain a map, one follows default branches on both trips |
| Test C, reduction in mean absolute power error | 0.524 dB | 0.520 dB | 35 held-out cells per trial |

Exposure reductions are percentage points (pp). A positive Brier change means higher probability error. Test B accounts for 455 fewer weak slots across 40,320 scored slots per condition. The two-trip default comparison uses another reference. Its estimate is calculated directly from archived counts.

## Reuse and reconstruction

![Radio map calibration and conditional prediction](figures/architecture_nature_style.png)

The 780-byte sample holds 30 cell IDs and six received powers per location. The derived map and network overhead are separate. Test B uses the first 30 positions of the first trip. Test C uses 30 evenly spaced positions and assesses power at cells outside the first candidate set. No dedicated survey was simulated.

- [Reported values and paired intervals](repro/results.csv)
- [Model source snapshots, training file digests and archive check](source/README.md)
- [Inputs, prediction head, loss and evaluation protocol](docs/MODEL_NOTES.md)
- [Evidence inventory and remaining requirements for a full rerun](docs/RELEASE_INVENTORY.md)
- [Data provenance and statistical conventions](repro/PROVENANCE.md)
- [Figure sources and build instructions](figure_source/README.md)

## Restore the released data and weights

Download the complete repository. From the repository root, use Python 3.11 or newer for the restoration command.

~~~sh
python3 restore.py --output archive
python3 source/check_artifacts.py archive
~~~

The first command validates the archive parts and checks all 160 feature files, 60 PyTorch state dictionaries and 60 training records against their original SHA-256 manifests. It uses a new directory and needs about 1 GB of free disk space beyond the checkout. Use the --models-only flag on the first command to restore only the model pairs. The second command expects all training arrays and focuses on the two report configurations, joint and gp.

- [Training from the released features](training/README.md) requires a single visible CUDA GPU. There are 512,000 query examples and 153,600 spatial labels.
- [Synthetic radio field generation](simulator/README.md) uses NumPy and SciPy. The release includes an archived numerical reference for one confirmation scenario.
- [Training archive format and provenance](artifacts/README.md) describes the original file names and digests.

## Reproducibility boundary

The restored data and checkpoints were verified byte for byte. The archived statistics were independently recomputed. The training and field generation entry points were adapted for portable paths and reviewed statically. They have not been independently rerun. The historical pipeline that converts all simulated observations into expert features and replays the fitted policies across all evaluation scenarios is still separate. The results describe offline radio simulations.

