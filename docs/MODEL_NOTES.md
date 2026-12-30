# Radio-map reuse and conditional weak-link prediction

The system estimates the probability of weak reception at specified future locations. A separate scorer compares two candidate branches already present in the simulation. The replay supplies their geometry. The predictor generates neither trajectories nor samples of future radio fields.

## What the predictor receives

Each observation along the executed path contains six received powers and a signal-to-interference-plus-noise ratio (SINR). The replay supplies the observed locations and readings up to the decision time, the candidate locations, the spatial prior and any available measurement history. In the online test, two simulated interference sources affect observed SINR and the separate reference signal used for evaluation. The archived call passes the observation history to the predictor. It does not document an independent feed of source positions, powers or phases.

The spatial calibrator uses differences between measured and prior received powers to update the map for each station. The archived joint model combines spatial estimates with current observations. A learned weighting function shared across stations uses evidence such as spatial validation errors and the availability of past measurements. The uncertainty proxy accounts for disagreement among estimates as well as their individual variances.

For each station the shared gate uses layers of width 30, 40, 20 and 10. A projection with widths 15, 32, 16 and 24 adds information about the update and its history to the 24 context features. The model transforms six estimated powers and six variances into 12 spatial features. The static head uses widths 12, 24, 12 and 1. The conditional head combines the spatial and context features using widths 36, 64, 32 and 1. Both use SiLU hidden activations. If their probabilities are s and f, the combined forecast is s + (1 − s) f. The five fitted predictors are averaged in Tests A and B.

## What the replay scores

After an unscored start, each record contains two shared slots and five blocks of eight slots. Each slot lasts 1.25 s. At the end of slots 2, 10, 18, 26 and 34, the online test averages five fitted models' probabilities for each of the next eight slots on each candidate. A weak slot has SINR below 5 dB.

Summing the eight probabilities estimates the number of weak slots on a branch. This expectation requires no independence assumption. The replay takes the lower sum and uses the recorded default on an exact tie. Only the selected branch extends the observation history. Weak-link exposure counts weak slots over all 42 scored slots.

The 5-s Brier score compares the fourth-slot forecast at each decision with the corresponding binary outcome. Each condition contributes its own selected path. In the online test the same predictor also scores the fixed default path. The comparison therefore changes which observations and outcomes enter the score. A higher Brier score indicates greater squared probability error. It does not identify the contribution of calibration alone.

## Two sampling protocols

| Evaluation | Measurements retained | Quantity evaluated |
| --- | --- | --- |
| Trip 2 on the same corridor | First 30 positions on the executed first trip | Exposure and 5-s Brier score after the interference phases change |
| Separate spatial test | 30 evenly spaced indices across the complete 43-position record, including both endpoints | Received-power error on 35 cells outside the first candidate set |

In the first protocol, a measurement row contains a 2-byte cell ID and six 4-byte powers. The 780-byte record excludes the reconstructed grid, model weights and network overhead. The second protocol uses a different sample of positions. Its map error describes spatial reconstruction, with no route-selection outcome for destination C.

## Training evidence

The weighted squared probability loss gives double weight to the fourth slot. The auxiliary loss coefficient is 0.15 and the mean branch contrast coefficient is 0.12. The joint objective adds a spatial term with coefficients 0.012 for absolute error, 0.005 for centered absolute error across stations and 0.002 for a variance-dependent penalty. The five joint models have 8,824 parameters each. Their training records report 18 epochs and 160 training fields. The [trainer](../training/README.md) documents the optimizer and fitting protocol.

The [simulator](../simulator/README.md) provides radio field, measurement and time-varying interference functions. The propagation model uses 2.6 GHz, 95 m of vertical separation for the serving and competing stations and 120 m for the external sources. Dynamic tests superimpose time-varying attenuation on the base SINR. No privileged interference state is passed directly to the prediction head.

