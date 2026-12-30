# Check 42-slot exposure and five-second outcomes

From the repository root, run `python3 -B repro/paired/check.py` with NumPy 1.24 or later. The check reads `sinr.npz` and `../../repro/records.npz` relative to this directory. It requires no model, GPU or network.

## Origin of the traces

The arrays contain reconstructed simulated reference SINR in dB. The original dynamic per-slot traces were absent from the archived tables. During packaging, the existing radio simulator's Test A and Test B (second visit, phase C) interference functions were applied to archived stable reference fields at their recorded sample indices. All 960 interference fields per test matched historical SHA-256 digests. Test A also matched the historical full reference and sample-index digests. Test B matched the stored branch indices, weak-slot counts and five-second events. The extraction used only recorded indices. It made no decisions and fitted no models.

The numerical subset excludes coordinates and unselected traces. The array `a_recorded` in `a_recorded.npz` contains the five original binary indices for each Test A record, in the same condition order as `a`. These indices allow the [field check](../fields/README.md) to identify the same readings in the regenerated fields. The public check starts with the reconstructed arrays. The private source tables and full-field digest checks are outside its scope.

## Array layout and checks

Both float64 arrays use axes of scenario (64 confirmation followed by 128 replication), repetition (5), condition and scored slot (42). Test A array `a` orders conditions as default, predictor and fixed GP. Test B array `b` orders conditions as no handoff and handoff.

The initial unscored sample has already been removed. SINR below 5 dB counts as weak. The check compares 2,880 Test A and 1,920 Test B counts with the archive. After two initial slots, each of the five eight-slot blocks contributes its fourth slot to the five-second outcome. These are zero-based indices 5, 13, 21, 29 and 37.

For Test B the script compares all 9,600 events and recomputes 1,920 Brier scores from matched archived probabilities using the original float32 mean of five squared errors. Test A archived only the average squared error for each record. The separate [forecast check](../forecast/README.md) applies the restored weights to the recorded inputs and compares all 2,880 Test A scores as well as the Test B probabilities.
