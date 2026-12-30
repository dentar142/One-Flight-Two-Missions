# Radio-map reuse and conditional weak-link prediction

The system estimates the probability of weak reception at specified future locations. A separate scorer compares two candidate branches already present in the simulation. The replay supplies their geometry. The predictor generates neither trajectories nor samples of future radio fields.

## What the predictor receives

Each observation along the executed path contains six received powers and a signal-to-interference-plus-noise ratio (SINR). The replay supplies the observed locations and readings up to the decision time, the candidate locations, the spatial prior and any available measurement history. In the online test, two simulated interference sources affect observed SINR and the separate reference signal used for evaluation. The archived call passes the observation history to the predictor. It does not document an independent feed of source positions, powers or phases.

The spatial calibrator uses differences between measured and prior received powers to update the map for each station. The archived joint model combines spatial estimates with current observations. A learned weighting function shared across stations uses evidence such as spatial validation errors and the availability of past measurements. The uncertainty proxy accounts for disagreement among estimates as well as their individual variances.

The prediction head receives six power estimates, six uncertainty proxies and a 24-dimensional context vector. A projection with widths 15, 32 and 24 adds information about the update and its history to that vector. These dimensions describe the interface to the head. Candidate and horizon indices identify the location and time being queried. The archive does not specify a separate input channel for each index.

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

The source extract defines a weighted squared probability loss with double weight at the fourth slot, an auxiliary term with coefficient 0.15 and a term with coefficient 0.12 for error in the difference between the two branches' mean weak-slot rates. A separate spatial loss includes absolute power error, error after centering across stations and a variance-dependent penalty. The available functions do not establish the full training schedule or the final combination of losses for every reported model.

These details come from the archived model definition (`net29.py`), replay interface (`service29.py`), sampling definition (`fields29.py`) and online evaluation (`dynamic_route_brier_run.py`). The [release inventory](RELEASE_INVENTORY.md) distinguishes checks on saved outputs from the materials still needed to regenerate them. All performance estimates come from offline simulation with fixed candidates. The evaluation includes no over-the-air measurements.
