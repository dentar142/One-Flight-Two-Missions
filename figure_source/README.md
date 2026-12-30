# Rebuild the two vector figures

Run the following from the repository root with Python 3.10+, NumPy, PyMuPDF and a local installation of Chrome or Chromium. Set the CHROME environment variable if the browser is outside the usual search path.

```sh
python3 -m pip install numpy pymupdf
python3 -B figure_source/build.py
```

The command writes PDF and PNG files to `figures/`. The manuscript uses architecture_nature_style.pdf and three independent panels named exposure.pdf, map_error.pdf and brier.pdf. The combined results image is an overview. Use a separate extracted copy for this optional rebuild, since PDF metadata can change. The PDF print metadata can vary between browsers. The bundled Roboto Serif fonts are covered by the license in `fonts/`.

The first figure uses the archived confirmation example 013, repetition 1. Its prior, calibrated map, sampled cells and eight-slot probability rows are extracted from `repro/examples.npz`. The scores shown in its score panel are checked against the archive by `verify.py`. The feature strips, waveforms, uncertainty glyph and shaded probability curve illustrate the interfaces. The second figure reads its plotted values from `repro/results.csv`. The last row shows signed changes from each reference, so decreases in exposure and map error carry minus signs.
