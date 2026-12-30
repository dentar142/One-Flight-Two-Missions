# Offline radio field generator

The portable module generates synthetic received powers, SINR, noisy observations and reference arrays for the fixed measurement grid. It uses 24 archived function definitions. See [provenance](ORIGINS.md) and [original source excerpts](SOURCES.md) for the source versions.

Use Python 3.11 or later with NumPy and SciPy. From the repository root, request the first confirmation field with the following command. Use a new output directory each time.

~~~sh
python3 simulator/generate.py --split confirm --index 0 --include-c --dynamic --output example
python3 simulator/check_example.py example
~~~

The base records are under radio/ and truth/. The optional spatial arrays cover the five residual field conditions. The dynamic arrays for the first trip and the two repeat-visit phases have separate directories. Historical phase labels A and C in the two-trip code identify interference realizations on the same corridor. They do not refer to different destinations.

The comparison script checks the contents of the 187 base and spatial files in this example and the 15 archived SHA-256 values for the added interference fields. Numerical libraries and their versions can affect exact equality. A digest mismatch requires investigation. The reference values were extracted from the historical archive. The first confirmation example matched the archived arrays and interference digests. The [field check](../repro/fields/README.md) covers both evaluation sets.

The generator is for offline wireless measurements. It has no equipment interface. It does not build the original expert feature pipeline, train models, run a selection policy or reproduce all paper metrics. The portable trainer starts from the original feature arrays supplied separately.

The generator is a serial command-line tool. The standalone spatial option creates measurement arrays without running the original job coordinator or checking its BOUT receipt. It does not recreate the original measurement selection experiment.
