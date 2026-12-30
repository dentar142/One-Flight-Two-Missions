# Check the radio fields for both evaluation sets

This optional CPU check regenerates the 64 confirmation scenarios and 128 replication scenarios using the [radio simulator](../../simulator/generate.py). Each scenario has five repetitions. The check compares the simulator output with the [held-out grid data](../map/README.md), [paired SINR traces](../paired/README.md) and [archived outcomes](../../repro/records.npz). SINR is the signal-to-interference-plus-noise ratio.

Use Python 3.11 or later with NumPy and SciPy. Run these commands from the repository root.

~~~sh
# First scenario of each set
python3 -B repro/fields/check.py --sample

# All 192 scenarios
python3 -B repro/fields/check.py
~~~

The default uses one process. To process up to three groups at once, add `--workers 3`. Each process writes the simulator output for one scenario at a time to a new temporary directory, which it removes after the comparison. The script uses only local files. It needs no GPU, trained model or external service.

## What the comparisons establish

- **Test C.** Reconstruct the two candidate masks from the simulated grid indices for all five field conditions. Check their memberships and the 35 cells in C outside B. Compare the prior and reference powers at those cells for all six stations. These are 201,600 prior values and 1,008,000 reference values. The [map error check](../map/check_map.py) separately uses the stored updated estimates to recalculate the errors.
- **Test A.** Use the recorded indices for the default, predictor and fixed Gaussian process to check all 120,960 scored positions. The default indices must also match the simulator.
- **Test B.** For each of 1,920 second visits, look up the simulated SINR values using the indices already in `b_actions`. Compare all 80,640 scored positions with the paired traces. Check the weak-slot counts and the 9,600 five-second outcomes against the archived arrays. The [paired trace check](../paired/check.py) separately recomputes scores from archived probabilities.

Cell indices, masks, events and counts must match exactly. Power and SINR comparisons use an absolute tolerance of 10⁻¹⁰ dB and zero relative tolerance. The maximum reported numerical difference covers directly paired values. The paired traces were reconstructed from historical base fields and the simulator's interference functions, so the comparison tests repeatability of those calculations.

This check evaluates simulated radio inputs at the archived sample locations. It does not fit the spatial estimators, train a predictor, select branches, or regenerate the forecast probabilities.
