# Experiments

The scripts that shaped the final recipes. They read the competition data and, for the leaderboard analyses, the
submitted prediction files in `artifacts/submissions/` (not distributed), so they document the method rather than run
out of the box. Run them from the repository root with `PYTHONPATH=. python experiments/<script>.py`.

| Script | What it does |
|---|---|
| `change_size_comparator.py` | The comparator: change size `d = sqrt(2(1 - r))` between two submissions and the possible leaderboard move `d x [-0.13 ; +0.19]` |
| `comparator_pairs.py` | Calibrates the comparator's efficiency on 13 pairs of our own valence submissions |
| `rechallenge_abandoned.py` | Re-applies 14 abandoned ideas on top of the final recipe and measures their change size |
| `an_probe_solve.py` | Solves the three Assemblée probes (base, +0.10, -0.10) for the target mean and the CCC curvature |
| `source_probe_solve.py` | One +0.10 probe per parliament -> optimal mean shift per parliament |
| `arousal_component_probes.py` | Builds and solves the arousal probes (sitting heat, speech length, valence extremity) |
| `arousal_length_probe.py` | Probe on the spread of predictions by speech length (arousal) |
| `arousal_gamble.py` | Builds the last arousal submission (s38): sitting heat + very short speeches |
| `nrc_lexicon_check.py` | Reproduces the organisers' `nrc_V_mean` from the NRC VAD v2.1 lexicon (r ≈ 0.98) and builds the French table |
