# Rebuild all 160 training batches

This check regenerates the synthetic radio measurements for each training field and reconstructs five arrays per field. It uses six fitted spatial experts whose estimates are supplied as numerical inputs. The reference training file is opened only after the arrays for that field have been computed.

Run at the repository root with Python 3.11 or later, NumPy and SciPy. Skip the first command if the full archive has already been restored.

~~~sh
python3 restore.py --output archive
python3 repro/features/check.py --archive archive --sample
python3 repro/features/check.py --archive archive --workers 3
~~~

The sample checks field 000. The full command checks all 160 fields, including 512,000 queries and 153,600 spatial labels. Up to three processes can work independently. Each process discards the temporary measurement files after each field. For an optional copy of the regenerated arrays, add `--save rebuilt` to the full command with a new output directory. The full save requires about 740 MB of additional storage.

To examine a single field separately, use the simulator from this repository and supply its output directory.

~~~sh
python3 simulator/generate.py --split train --index 0 --include-c --output scene000
python3 repro/features/check.py --archive archive --sample --scene scene000 --save train000.npz
~~~

## What is reconstructed

The simulator supplies a coarse map, received power, observed signal quality and reference values at fixed locations. Each of five repetitions per field retains 30 evenly spaced readings for training. A digest covers the ordered cell IDs, the 30 × 6 float32 readings and the cell indices of the corresponding expert estimates. The two-trip evaluation uses a different sampling rule.

[transforms.py](transforms.py) computes spatial conditional means, variances, recent signal statistics and evidence for reusing historical estimates. Each input uses measurements available up to the recorded time. Reference powers and event labels enter the target arrays separately.

| Output | Shape per field | Content |
| --- | --- | --- |
| `x` | 200 × 16 × 269 | Features for 3,200 queries |
| `y` | 200 × 16 × 9 | Two event labels, six reference powers and the forecast horizon |
| `m` | 960 × 269 | Inputs for spatial reconstruction |
| `truth` | 960 × 6 | Reference powers at the 960 sampled sites |
| `record` | 200 × 6 | Repetition, observation time, profile, field condition, history indicator and elapsed time |

The program verifies the reference digest for each file, checks the shape and data type of each array and requires exact agreement for integer indices. Floating-point arrays allow absolute error of 0.000002 plus relative error of 0.000001 for library differences. The output reports the largest observed error and the number of rebuilt files matching the original SHA-256 digests.

## What is fixed

The [expert tables](experts/) contain 40 compressed files of four fields each. They hold only float32 means at the cells used by the training records and validation errors for the six experts and the Gaussian process reference. The 285,286 retained cell entries span 800 repetitions. Their indices are obtained from the regenerated fields. The supplied tables exclude unused locations, original reports and measurement logs.

The check uses these values to reconstruct the numerical inputs to the predictor. It does not refit the six spatial experts. Separate commands cover [training the predictor](../../training/README.md) and [checking the five-second forecasts](../forecast/README.md).
