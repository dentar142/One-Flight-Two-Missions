# RadioSafe VLN figures

Install NumPy and PyMuPDF in a Python 3.10+ environment and use a local Chromium, Chrome or Edge browser. If the browser is outside your search path, set `CHROME` to the executable. From the repository root, run

~~~sh
python3 -m pip install numpy pymupdf
python3 -B figure_source/build.py
~~~

The script writes five vector PDFs and their PNG previews to `runs/figures/`. Use `--output DIRECTORY` to choose another location. Keep the published [figures](../figures/) intact for archive verification. Browser and font rendering can vary across platforms, and PDF creation times will differ. The bundled Roboto Serif fonts include the [OFL license](fonts/RobotoSerif-OFL.txt).

| File stem | Contents |
| --- | --- |
| `architecture_nature_style` | RadioSafe VLN example in Figure 1 |
| `results_three_panel` | All three panels of Figure 2 for the repository home page |
| `exposure`, `map_error`, `brier` | The same results as separate panels for the report |

## Figure 1

The candidate diagram and observation history are schematic. The curves are the stored forecasts for confirmation scenario 13, repetition 1, second flight, first fork with reuse. The two rows in `b_p[1,0]` represent P and Q. The bar lengths show the sum of the probabilities divided by the shared branch length. The underlying sums are 7.43 and 5.16 expected weak slots. The lower strip uses the first 30 grid locations and the corresponding example power maps from `repro/examples.npz`. The correction is updated power minus prior power.

## Figure 2

The three panels use the unrounded estimates in `repro/results.csv`. Exposure uses percent and its change uses percentage points. Power error uses dB. The Brier score is displayed in thousandths, so 81.67 denotes 0.08167. Each bottom row gives the change from reference to comparison. Tables III and IV give positive reductions. The labels are rounded independently, including differences derived before rounding.
