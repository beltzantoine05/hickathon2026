"""Adversarial: arousal comparator efficiencies on our pairs + how much of candidate raw features lies outside s30. No target."""
import numpy as np, pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parents[1]; S = R/"artifacts/submissions"
X = pd.read_parquet(R/"artifacts/cache/x_test_final_prep6n.parquet")
def load(f): return pd.read_csv(S/f"{f}.csv").set_index("id").reindex(X["id"]).iloc[:,-1].to_numpy(float)
P = {k: load(f) for k,f in [("s13","s13_arousal_sd075"),("s16","s16_arousal_distil"),("s27","s27_arousal_calibrated"),("s30","s30_arousal_distil3"),("s31","s31_arousal_meaning"),("s32","s32_arousal_distil3_gen2"),("s33","s33_arousal_probe_sitting"),("s34","s34_arousal_probe_vext")]}
src = X["source"].astype(str).to_numpy()
def zc(x):  # within-chamber z
    o = np.empty_like(x)
    for c in np.unique(src): m = src==c; o[m] = (x[m]-np.nanmean(x[m]))/np.nanstd(x[m])
    return np.nan_to_num(o)
def d(a,b): return np.sqrt(2*(1-np.corrcoef(zc(a),zc(b))[0,1]))
for a,b,g in [("s13","s16",.03),("s27","s30",.02),("s30","s31",0),("s30","s33",-.02),("s30","s34",None),("s30","s32",None)]:
    dd=d(P[a],P[b]); print(f"{a}->{b} d={dd:.3f} dLB={g} eff={'?' if g is None else round(g/dd,2)}")
z30 = zc(P["s30"])
cols = ["log_n_words","nrc_A_q90","nrc_A_max","nrc_A_fraction_above_060","nrc_A_std","ctx_high_arousal_fraction","ctx_arousal_abs_neutral_q90",
        "ctx_lexical_emotional_magnitude_mean","ctx_before_exclamation_arousal_mean","exclamation_density","question_density","en_confrontation_density",
        "en_emphasis_density","native_negative_frame_density","nrc_V_mean","type_token_ratio","mean_word_length","year"]
for c in cols:
    x = zc(X[c].to_numpy(float)); r = np.corrcoef(x,z30)[0,1]
    print(f"{c:38s} corr_w(s30) {r:+.2f}  need rho_new for +0.05 on LB if added optimally: {np.sqrt(max(.58**2-.53**2,0))*1:.2f}*sqrt(1-r2)->resid share {1-r*r:.2f}")
