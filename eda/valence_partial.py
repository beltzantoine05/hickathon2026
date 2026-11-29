import numpy as np, pandas as pd
from hk import config as C
from hk.data import _load
from hk.valence_nrc import score6
df=_load(C.TEST_FILE,None)
df['s6']=score6(df)
num=df.select_dtypes('number').columns.difference(['s6'])
print(len(df.columns), [c for c in df.columns if c.startswith(('native','en_'))][:6])
res={}
for src,g in df.groupby('source'):
    g=g.sample(min(len(g),40000),random_state=0)
    r={}
    for c in num:
        x=g[c].astype(float)
        if x.std()>0: r[c]=x.corr(g['s6'],method='spearman')
    res[src]=pd.Series(r)
R=pd.DataFrame(res); R['m']=R.abs().mean(1)
print(R.sort_values('m',ascending=False).head(30).round(2).to_string())
R.to_csv('eda/valence_corr_s6.csv')
