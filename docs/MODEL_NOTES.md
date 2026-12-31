# How RadioSafe VLN compares the radio links on candidate branches

Both branches in [Figure 1](../figures/architecture_nature_style.png) reach the same inspection point. RadioSafe VLN estimates the probability of a weak link at each expected arrival time, then adds the probabilities to compare branches. The replay supplies candidate positions and arrival times. Camera images, navigation instructions and future signal measurements are outside the predictor’s inputs.

## Reading the example in Figure 1

The curves come from [confirmation scenario 13](../repro/examples.npz), repetition 1, first fork on the second flight with the updated map. The two rows of `b_p[1,0]` correspond to P and Q. Risk falls midway along Q. Its probabilities sum to 5.16 expected weak slots, compared with 7.43 for P. These sums are predicted counts. Test A and Test B report the fraction of slots in which the reference signal actually fell below the threshold.

## What the predictor receives

Each observation contains a location, six received powers and a signal-to-interference-plus-noise ratio (SINR). The predictor uses the history through the current decision time, the map and the candidate locations and times. Two moving sources affect observed SINR and the reference signal. The model receives their effects through measurements.

The map estimates received power for each base station. The spatial calibrator uses the differences between observed powers and the coarse map at sampled locations to correct estimates nearby. A shared network combines seven spatial estimates using validation errors and current readings. Another weighting step accounts for persistent, shifted or newly drawn fields. The uncertainty estimate includes the variance within each case and disagreement between cases. A sampling mask marks the cells with readings.

## Model settings

The [predictor implementation](../training/predictor.py) retains the historical class name `RadioWM`. It estimates conditional link probabilities at the locations specified in each query. A separate sum of these probabilities gives each branch its score.

| Component | Layer widths | Purpose |
| --- | --- | --- |
| Shared weighting network | 30 → 40 → 20 → 10 | Adjust the spatial weights and the influence of earlier measurements for each station |
| Projection | 15 → 32 → 16 → 24 | Add map and record information to the 24 context features |
| Static risk | 12 → 24 → 12 → 1 | Estimate the probability s of weak reception in static conditions |
| Conditional risk | 36 → 64 → 32 → 1 | Estimate probability f of weak reception given adequate static reception |

The spatial features include power gaps and the margin relative to the SINR threshold. Hidden layers use SiLU. The probability of a weak link is **s + (1 − s)f**. The conditional term contributes only when the static link is adequate. The fixed Gaussian process (GP) baseline uses a separate fitted predictor with a fixed spatial estimator. Exposure comparisons for the default path and the risk-based path share the same forecast model.

## What the replay scores

After an unscored start, each record contains two shared slots and five blocks of eight slots. Each slot lasts 1.25 s. At the end of slots 2, 10, 18, 26 and 34, the original experiment averaged the five predictors’ probabilities for each of the next eight slots on each candidate. This gives a 10-s forecast horizon. A weak slot has SINR below 5 dB.

Summing the eight probabilities estimates the number of weak slots on a branch. This expectation requires no independence assumption. The replay takes the lower sum and uses the recorded default on an exact tie. Only the selected branch extends the observation history. Weak-link exposure is the number of weak slots divided by all 42 scored slots.

The 5-s Brier score is the mean of the five squared differences between the fourth-slot forecast at each fork and the observed binary outcome. Each condition contributes its own selected path. In the online test the same predictor also scores the fixed default path. The comparison therefore changes which observations and outcomes enter the score. A higher Brier score indicates greater squared probability error. In Test B the selected paths differ in 868 of 960 pairs, so the scores also reflect differences in the locations being evaluated. The [reference CSV](../repro/results.csv) stores raw scores. The report and figures express the same values in thousandths.

The [reproduction script](../reproduce.py) keeps the recorded branch choices fixed. It recomputes the fourth-slot probabilities and the Brier scores for the recorded paths. It counts weak slots from the [recorded SINR traces](../repro/paired/README.md).

## Two sampling protocols

| Evaluation | Measurements retained | Quantity evaluated |
| --- | --- | --- |
| Test B, repeat A to B | First 30 positions on the first flight, starting with the unscored origin | Exposure and 5-s Brier score after the interference phases change |
| Test C, separate spatial test | 30 nearly evenly spaced indices across the complete 43-position record, including both endpoints | Received-power error on 35 cells outside the first candidate set |

In the first protocol, a measurement row contains a 2-byte grid index and six 4-byte powers. The 780-byte record excludes the reconstructed grid, model weights and network overhead. The second protocol samples a different set of locations. Of the 78 cells on the candidate routes to C, 43 also occur on the routes to B. Test C measures power error on the remaining 35 cells. It provides no route-selection result for destination C.

## Training evidence

The weighted squared probability loss gives double weight to the fourth slot. The auxiliary loss coefficient is 0.15 and the coefficient for squared error in the difference between branch means is 0.12. The joint objective adds a spatial term with coefficients 0.012 for absolute error, 0.005 for centered absolute error across stations and 0.002 for a variance-dependent penalty. The five joint models have 8,824 parameters each. Their training records report 18 epochs and 160 training fields. Training used AdamW with an initial learning rate of 0.002 and weight decay of 0.0002. The five seeds were 17, 29, 43, 71 and 97.

The separate radio simulator provides radio field, measurement and time-varying interference functions. The propagation model uses 2.6 GHz, 95 m of vertical separation for the serving and competing stations and 120 m for the external sources. Dynamic tests superimpose time-varying attenuation on the base SINR. No privileged interference state is passed directly to the prediction head.
