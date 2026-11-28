"""Arousal: candidate NEW directions (outside the uploaded span). For each within-chamber z feature f:
corr with current best ranking S (delex + 0.3 hot) and the standalone implied rho r_f needed so that the
optimally weighted S + w f reaches CCC +0.03 (rho_S ~0.47 at (0.50, 0.075)). Run: .venv/bin/python eda/arousal_new_dirs.py"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
Bd = pd.read_parquet(ROOT / "artifacts/cache/arousal_basis.parquet")
S = (Bd["delex"] + .3 * Bd["hot"]).to_numpy(); S = (S - S.mean()) / S.std()
F = {"mean_words_per_sentence": -1, "native_second_person_density": 1, "native_negative_frame_density": 1,
     "native_certainty_density": 1, "numeric_token_fraction": -1, "mean_word_length": -1, "repeated_punctuation_density": 1,
     "native_exclamation_sentence_fraction": 1, "nrc_V_mean": -1, "ctx_positive_high_arousal_fraction": 1,
     "native_contrast_density": 1, "native_first_plural_density": 1, "ctx_emotional_run_max": 1, "type_token_ratio": -1}
X = pd.read_parquet(ROOT / "data/parquet/x_test_final.parquet", columns=["source", *F])
rhoS = .47
print(f"{'feature (sign)':42s} corr(S)  r_f needed for +.03 | for +.015")
for c, sg in F.items():
    x = X[c].astype(float); x = x.fillna(x.median())
    z = sg * x.groupby(X["source"]).transform(lambda v: (v - v.mean()) / (v.std() + 1e-12)).clip(-4, 4).to_numpy()
    k = np.corrcoef(z, S)[0, 1]
    need = lambda t: k * rhoS + np.sqrt((t**2 - rhoS**2) * (1 - k**2))
    print(f"{c+' ('+('+' if sg>0 else '-')+')':42s} {k:+.2f}    {need(rhoS+.03):.2f}             {need(rhoS+.015):.2f}")
