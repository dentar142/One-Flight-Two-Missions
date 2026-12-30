# Rebuild the five-second model inputs for Tests A and B

This check starts from the synthetic radio fields, fixed indices in the experiment records and fitted spatial estimates. It reconstructs the 269 features for each five-second query before reading the reference inputs. It uses the CPU with NumPy and SciPy. Run at the repository root.

~~~sh
python3 repro/observations/check.py --sample
python3 repro/observations/check.py --workers 3
~~~

The first command checks one confirmation and one replication field. The full run checks 192 scenarios, each with five repetitions. Add `--save rebuilt_inputs` to write the reconstructed arrays in a new directory. The program uses up to three workers and removes temporary simulator output after each scenario.

## Inputs and scope

The [radio simulator](../../simulator/generate.py) supplies power measurements and interference traces for the original scenarios. The model inputs use the measurement history through each recorded time and the cell IDs of the queries. The calculation uses [the training transforms](../features/transforms.py).

For Test A, the recorded indices in [a_recorded.npz](../paired/a_recorded.npz) identify the measured history and the five-second query in each of the three conditions. For Test B, the first 30 readings of the preceding visit supply the map update. The recorded indices for the second visit come from `b_actions` in [records.npz](../records.npz). The program keeps all these indices fixed and evaluates the two five-second queries per observation time in Test B.

Each file in [experts](experts/) covers 32 scenarios in the order used by the [forecast check](../forecast/README.md). It supplies the recorded indices for the first visit in Test B, the six spatial experts' means at the 78 cells of that scenario and repetition, and seven validation errors per station. The seventh error belongs to the Gaussian process reference. The support digest for each scenario covers the five 780-byte records in order, each followed by the sorted cell IDs for its repetition. The checks use the fitted numerical estimates and do not fit the spatial experts.

The full run compares 14,400 Test A rows and 19,200 Test B rows with the [forecast inputs](../forecast/README.md). It prints the largest absolute difference. Each element must match within 0.000002 absolute and 0.000001 relative tolerance. The separate forecast check applies the stored weights and recomputes probability errors.
