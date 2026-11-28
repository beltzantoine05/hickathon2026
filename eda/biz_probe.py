import pandas as pd, numpy as np
P='/home/antoine/dev/Hickathon2026/data/parquet/'
cols=['date','source','log_n_words','nrc_A_mean','nrc_V_mean','nrc_word_coverage','exclamation_present','interruption_cue_present',
 'native_applause_cue','native_laughter_cue','native_interruption_cue','native_bracketed_stage_density','en_confrontation_density',
 'ctx_high_arousal_fraction','ctx_negative_high_arousal_fraction','type_token_ratio','mean_word_length','en_hedging_density','en_additive_density','native_word_bigram_repetition']
tr=pd.read_parquet(P+'x_train_final.parquet',columns=cols)
te=pd.read_parquet(P+'x_test_final.parquet',columns=cols)
d=pd.concat([tr,te],ignore_index=True)
d['year']=pd.to_datetime(d.date,errors='coerce').dt.year
print('date sample',d.date.iloc[0],'year nan',d.year.isna().mean().round(3))
d=d[d.log_n_words>=np.log(10)]  # >=10 mots
d['cue']=((d.native_interruption_cue>0)|(d.native_applause_cue>0)|(d.native_laughter_cue>0)|(d.native_bracketed_stage_density>0)).astype(int)
g=d.groupby('source')
print('--- par source (>=10 mots)');print(g.agg(n=('cue','size'),cue=('cue','mean'),appl=('native_applause_cue',lambda s:(s>0).mean()),laugh=('native_laughter_cue',lambda s:(s>0).mean()),interr=('native_interruption_cue',lambda s:(s>0).mean()),excl=('exclamation_present','mean'),confr=('en_confrontation_density','mean'),A=('nrc_A_mean','mean'),hiA=('ctx_high_arousal_fraction','mean')).round(4).to_string())
# piste 4: arousal decile within source vs cue rate
d['Adec']=g.nrc_A_mean.transform(lambda s:pd.qcut(s.rank(method='first'),10,labels=False))
t=d.groupby(['source','Adec']).cue.mean().unstack().round(3)
print('--- taux de marqueurs de séance par décile d arousal lexical (0=calme,9=chargé)');print(t[[0,4,9]].to_string())
t=d.groupby(['source','Adec']).exclamation_present.mean().unstack().round(3);print('excl');print(t[[0,4,9]].to_string())
# trends
d['per']=pd.cut(d.year,[1987,2001,2007,2012,2017,2022,2026],labels=['88-01','02-07','08-12','13-17','18-22','23-26'])
print('--- arousal lexical moyen par période');print(d.pivot_table(index='source',columns='per',values='nrc_A_mean',aggfunc='mean',observed=True).round(4).to_string())
print('--- part haut-arousal négatif');print(d.pivot_table(index='source',columns='per',values='ctx_negative_high_arousal_fraction',aggfunc='mean',observed=True).round(4).to_string())
print('--- cue rate');print(d.pivot_table(index='source',columns='per',values='cue',aggfunc='mean',observed=True).round(3).to_string())
# piste 5: style markers pre/post 2023
d['post']=np.where(d.year>=2023,'23+',np.where(d.year>=2019,'19-22',None))
print('--- IA gen proxies');print(d.dropna(subset=['post']).pivot_table(index='source',columns='post',values=['en_hedging_density','en_additive_density','type_token_ratio','mean_word_length'],aggfunc='mean').round(4).to_string())
print('year counts last', d.groupby('source').year.max().to_dict())
it=pd.read_parquet(P+'x_Italia.parquet',columns=[c for c in cols if c!='source'])
it['year']=pd.to_datetime(it.date,errors='coerce').dt.year
it=it[it.log_n_words>=np.log(10)]
print('--- Italie n',len(it),'years',it.year.min(),it.year.max(),'A',it.nrc_A_mean.mean().round(4),'V',it.nrc_V_mean.mean().round(4),'excl',it.exclamation_present.mean().round(3),'cov',it.nrc_word_coverage.mean().round(3),'appl>0',(it.native_applause_cue>0).mean().round(4),'interr>0',(it.native_interruption_cue>0).mean().round(4))
print('cov by source',d.groupby('source').nrc_word_coverage.mean().round(3).to_dict())
