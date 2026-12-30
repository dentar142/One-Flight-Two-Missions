# Synthetic radio fields and measurement records

This source archive documents how the study represented received power, interference and sampled measurements. It contains six original Python files. Each file matches its recorded SHA-256 digest byte for byte. The [checksum list](SHA256SUMS) uses paths relative to this directory.

## Source guide

| File | Relevant contents | Original manifest entry |
| --- | --- | --- |
| [frame26.py](src/frame26.py) | The `power` function generates a six-station prior and spatially correlated residuals. | `SOURCE.sha256` line 1256 |
| [catalog.py](src/catalog.py) | The `radio` and `noise` functions define signal quality and measurement noise. | `SOURCE.sha256` line 1240 |
| [district26.py](src/district26.py) | The `roadnet` and `newext` functions supply a synthetic background for ambient interference. | `SOURCE.sha256` line 1248 |
| [paired26.py](src/paired26.py) | Spatial error measures, Gaussian process conditioning and the import linking the field generator to the radio functions. | `SOURCE.sha256` line 1269 |
| [library28.py](src/library28.py) | The 32 × 32 grid, five residual-field conditions, observation indices, simulated readings and corresponding reference values. | `CHOICE.sha256` line 2 |
| [fields29.py](src/fields29.py) | Scenario splits, sampling of stored measurements and checks on the serialized record. | `GEN1.sha256` line 1 |

The original manifests also list files outside this subset. The checksum list preserves only the entries for the files above, with their directory names replaced by `src/`.

## Interpretation

`library28.py` calls the power generator on a grid with 10 m spacing. Each simulated observation contains six received powers and one SINR reading. The reference SINR is stored separately. The archived modules also contain earlier studies and auxiliary functions. Their presence does not establish that every function contributed to the reported results.

Use the split definitions in `fields29.py` for the reported experiment. They replace the earlier defaults in `library28.py`. The spatial assessment samples 30 indices spread over the complete 43-position record. The separate two-trip comparison takes the first 30 positions. The six historical files omit the two-trip sampling routine and time-varying attenuation. The portable generate.py includes the dynamic field functions from the two separate evaluation drivers.

## Reproduction limits

This is a source subset for inspection. Recreating the original environment requires the upstream modules `sources`, `forward27`, `receiver28` and `legacy27`, together with their own dependencies. An optional stress condition also imports `change26`. The original workflow checks earlier manifests and expects its own directory layout, input archives and measurement records. Those external inputs and environment settings are omitted here.

Only file integrity and source content were checked for this archive. No simulation or training run was performed as part of the check.
