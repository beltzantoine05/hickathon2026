"""Round 5 arousal (label-free): theatricality markers (A) and valence-derived arousal (B) vs s09."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hk import config as C
from hk.data import _prepared
from hk.arousal_delex import score as s09
from hk.valence_nrc import score2

df = _prepared(C.TEST_FILE)
df = df.groupby("source", group_keys=False).sample(15000, random_state=0).reset_index(drop=True)
txtcol = [c for c in df.columns if "text" in c and df[c].dtype == object][:3]
print("text cols", txtcol)
src = df["source"].astype(str)
df["s09"] = s09(df)
df["val"] = score2(df)
sp = lambda a, b: pd.Series(a).corr(pd.Series(b), method="spearman")

# stage directions in clean_text (if available)
tc = "clean_text" if "clean_text" in df.columns else (txtcol[0] if txtcol else None)
if tc:
    t = df[tc].fillna("").astype(str)
    df["stage"] = t.str.count(r"\((?:[^)]*(?:xclam|pplaud|rotest|aughter|pplause|nterrup|ires|umeurs|ear)[^)]*)\)|\[(?:Laughter|Interruption)[^\]]*\]|[Hh]ear,? hear")
raw = ["interruption_cue_present", "native_interruption_cue", "uppercase_word_fraction", "ellipsis_density", "repeated_punctuation_density"] + (["stage"] if tc else [])
print("\nshare non-zero per source")
print(pd.DataFrame({c: (df[c] > 0).groupby(src).mean() for c in raw}).round(3).to_string())
print("\ninterruption_cue_present rate, source x year (breaks)")
print(df.pivot_table(index="year", columns="source", values="interruption_cue_present", aggfunc="mean").round(3).loc[2007:2019].to_string())

def zin(x, by):  # within-group z-score
    x = pd.Series(np.asarray(x, float)); g = x.groupby(by.values)
    return ((x - g.transform("mean")) / g.transform("std").replace(0, 1)).fillna(0).to_numpy()
per = src + "_" + np.where(df["year"] >= 2013, "post", "pre")
cands = {}
for c in ["interruption_cue_present", "uppercase_word_fraction", "ellipsis_density", "repeated_punctuation_density"] + (["stage"] if tc else []):
    cands[c + "|src"] = zin(df[c], src)
    cands[c + "|src-period"] = zin(df[c], per)
# theatricality composite: mean of z (src-period) of interruption, uppercase, repeated punct
cands["theatr"] = zin(np.mean([cands[c + "|src-period"] for c in ["interruption_cue_present", "uppercase_word_fraction", "repeated_punctuation_density"]], 0), per)
cands["-val"] = zin(-df["val"], src)
cands["|val-mean|"] = zin(np.abs(df["val"] - df.groupby("source")["val"].transform("mean")), src)
cands["-val+|val|"] = zin(cands["-val"] + cands["|val-mean|"], src)
zs = zin(df["s09"], src)
base = df["s09"] / df["s09"].std()
print("\ncand | sp(s09) sp(nrcA) sp(s09+.5z) | spread of src means (post-std) | max |yearly mean| drift")
for k, v in cands.items():
    z = (v - v.mean()) / (v.std() + 1e-12)
    mix = base + 0.5 * z
    yr = pd.Series(v).groupby([src.values, df["year"].values]).mean().unstack(0).loc[2007:2019]
    print(f"{k:34s} {sp(v, df.s09):+.2f} {sp(v, df.nrc_A_mean):+.2f} {sp(mix, df.s09):.3f} | {pd.Series(v).groupby(src.values).mean().abs().max():.2f} | {yr.abs().max().max():.2f}")
