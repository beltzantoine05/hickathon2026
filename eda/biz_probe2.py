import pandas as pd, numpy as np, re
P='/home/antoine/dev/Hickathon2026/data/parquet/'
cols=['id','date','source','log_n_words','nrc_A_mean','ctx_negative_high_arousal_fraction','en_confrontation_density','exclamation_present']
d=pd.read_parquet(P+'x_train_final.parquet',columns=cols)
d['year']=pd.to_numeric(d.date.astype(str).str[:4],errors='coerce')
d=d[d.log_n_words>=np.log(30)]
y=d.pivot_table(index='year',columns='source',values='ctx_negative_high_arousal_fraction',aggfunc='mean')
print('--- NegHighA yearly (>=30 mots), FR');print((y[['assemblee','senat']].loc[2004:2026]*1000).round(1).T.to_string())
print('n per year AN', d[d.source=='assemblee'].groupby('year').size().loc[2004:2026].to_dict())
# themes on sample
txt=pd.read_parquet(P+'x_train_final_text.parquet')
d=d.merge(txt,on='id')
x=pd.read_excel('/home/antoine/dev/Hickathon2026/dictionnaries/dictionnaire_thematiques_parlement.xlsx',sheet_name=None,header=2)
th={}
for k,v in x.items():
    v=v.dropna(subset=[v.columns[1]])
    th[k[3:]]={'fr':[str(t).lower() for t in v.iloc[:,1]],'en':[str(t).lower() for t in v.iloc[:,2]]}
res=[]
for src,lang in [('assemblee','fr'),('senat','fr'),('us_congress','en'),('uk_commons','en')]:
    s=d[d.source==src].sample(min(60000,(d.source==src).sum()),random_state=0)
    low=s.clean_text.str.lower()
    for name,t in th.items():
        pat=r'\b(?:'+'|'.join(re.escape(w) for w in t[lang] if len(w)>2)+r')'
        m=low.str.contains(pat,regex=True)
        ss=s[m]
        early=ss[ss.year<=2012].ctx_negative_high_arousal_fraction.mean(); late=ss[ss.year>=2018].ctx_negative_high_arousal_fraction.mean()
        res.append((src,name,m.mean(),early*1000,late*1000))
r=pd.DataFrame(res,columns=['src','theme','share','early','late']);r['delta%']=(r.late/r.early-1)*100
print(r.pivot_table(index='theme',columns='src',values='delta%').round(0).to_string())
print(r.pivot_table(index='theme',columns='src',values='late').round(1).to_string())
print('share',r.pivot_table(index='theme',columns='src',values='share').round(2).mean(axis=1).round(2).to_dict())
