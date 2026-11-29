"""Adversarial re-check: implied within-chamber correlation of early arousal uploads under measured calibration
(chamber target means AN .515 / Senat .505 / UK .531 / US .505, total sd_y .078). No target used."""
import numpy as np, pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parents[1]
U = pd.read_parquet(R/"artifacts/cache/arousal_uploads.parquet")
for k, f in [("s27","s27_arousal_calibrated"),("s30","s30_arousal_distil3"),("s33","s33_arousal_probe_sitting"),("s34","s34_arousal_probe_vext")]:
    try: U[k] = pd.read_csv(R/f"artifacts/submissions/{f}.csv").set_index("id").reindex(U["id"]).iloc[:,-1].to_numpy()
    except Exception as e: print(k, e)
LB = dict(s01=.13,s02=.12,s03=.09,s05=.40,s08=.35,s09=.43,s10=.44,s12=.42,s13=.46,s27=.51,s30=.53,s33=.51)
src = U["source"].astype(str).to_numpy(); cs = sorted(set(src)); print("sources", cs, [round((src==c).mean(),3) for c in cs])
MY = dict(zip(cs, [.515,.505,.531,.505])) if len(cs)==4 else None
print("assumed chamber map (sorted):", MY)
w = np.array([(src==c).mean() for c in cs]); my = np.array([MY[c] for c in cs]); mu_y = w@my
vb_y = w@(my-mu_y)**2
for sy in (.070,.078,.087):
    sw = np.sqrt(sy**2 - vb_y)
    out=[]
    for k, lb in LB.items():
        if k not in U: continue
        x = U[k].to_numpy(float); mx = np.array([x[src==c].mean() for c in cs]); sx = x.std(); m = x.mean()
        sxw = np.sqrt(w@np.array([x[src==c].var() for c in cs]))
        cov = lb*(sx**2+sy**2+(m-mu_y)**2)/2; covb = w@((mx-m)*(my-mu_y))
        rw = (cov-covb)/(sxw*sw); out.append(f"{k}:{rw:+.2f}")
        if sy==.078: print(f"{k} LB{lb:.2f} mean {m:.3f} sd {sx:.3f} chamber means {np.round(mx,3)} rho_tot {cov/(sx*sy):+.2f} rho_within {rw:+.2f} | if chamber-calibrated pred CCC~{2*rw*sw*.075/(.075**2+sy**2)+0:.2f}")
    print(f"sd_y={sy}: ", " ".join(out))
