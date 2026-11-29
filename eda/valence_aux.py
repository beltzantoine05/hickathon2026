import numpy as np, pandas as pd
from hk import config as C
from hk.data import _load
from hk.valence_nrc import score6
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict, GroupKFold
df=_load(C.TEST_FILE,None); df['s6']=score6(df)
fam=lambda p:[c for c in df.columns if c.startswith(p)]
lex=('nrc_','own_','vader','ctx_')
sets={'glove':fam('glove_mean'),'native':fam('native_'),'en':fam('en_'),
 'F_style':[c for c in df.columns if c.split('_')[0] in('log','mean','std','median','max','type','hapax','uppercase','numeric','question','exclamation','ellipsis','period','comma','semicolon','colon','dash','quotation','parenthesis','repeated','interruption','negation')],
 'nrc_nonV':[c for c in fam('nrc_') if 'V_' not in c and 'hit' not in c]}
sets['G+H+F']=sets['glove']+sets['native']+sets['en']+sets['F_style']
n=np.expm1(df['nrc_hit_count_log'].values)
bins=pd.cut(n,[-1,4,10,30,1e9],labels=['<5','5-10','10-30','>30'])
grp=df['source'].astype(str)
for k,cols in sets.items():
    X=df[cols].astype(float); X=X.fillna(X.median()); X=(X-X.mean())/(X.std()+1e-9)
    idx=np.random.RandomState(0).choice(len(df),80000,replace=False)
    p=cross_val_predict(RidgeCV(alphas=[1,10,100]),X.iloc[idx],df['s6'].iloc[idx],cv=5)
    y=df['s6'].iloc[idx]
    out={s:round(np.corrcoef(p[(grp.iloc[idx]==s).values],y[(grp.iloc[idx]==s).values])[0,1],2) for s in grp.unique()}
    out2={str(b):round(np.corrcoef(p[(bins[idx]==b)],y[(bins[idx]==b)])[0,1],2) for b in bins.categories}
    print(k,len(cols),out,out2)
