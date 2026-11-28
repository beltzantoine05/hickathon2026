import sys; sys.path.insert(0,'/home/antoine/dev/Hickathon2026')
import numpy as np, pandas as pd
from hk import lexglove
from hk.preprocess import GLOVE
df,_=pd.read_pickle('/tmp/claude-1000/-home-antoine-dev-Hickathon2026/f473bed3-ebc0-4f9c-b6d5-696ca8615d48/scratchpad/d.pkl')
df['en_thanks_density']=pd.read_parquet('/home/antoine/dev/Hickathon2026/data/parquet/x_test_final.parquet',columns=['en_thanks_density']).en_thanks_density.to_numpy()
f=lambda c: df[c].to_numpy('float64')
n=np.expm1(f('nrc_hit_count_log')); src=df.source.astype(str).to_numpy()
def z(x): x=np.where(np.isfinite(x),x,np.nanmean(x)); return (x-x.mean())/x.std()
big=n>=100; inv=1/np.maximum(n,1)
K={}; P={}
for ax in 'VAD':
    m=f(f'nrc_{ax}_mean'); s=f(f'nrc_{ax}_std')
    sw2=np.nanmedian(s[n>=20]**2)
    t2=np.var(m[big])-sw2*inv[big].mean()
    K[ax]=sw2/t2
    musrc=pd.Series(m).groupby(src).transform('mean').to_numpy()
    P[ax]=(n*m+K[ax]*musrc)/(n+K[ax])
    # covariate prior: GloVe model from lexglove
    g=lexglove.load()[ax]['model'].predict(df[GLOVE]) if ax in 'VA' else None
    if g is not None:
        b,a=np.polyfit(g[n>=5],m[n>=5],1); pr=a+b*g
        tr2=np.var((m-pr)[big])-sw2*inv[big].mean()
        K[ax+'g']=sw2/tr2
        P[ax+'g']=(n*m+K[ax+'g']*pr)/(n+K[ax+'g'])
    print(ax,'sw2=%.4f tau=%.4f k=%.1f'%(sw2,np.sqrt(t2),K[ax]), ('kg=%.1f'%K.get(ax+'g',np.nan)))
R={'V':{},'A':{}}
for ax in 'VA':
    R[ax]['raw']=f(f'nrc_{ax}_mean'); R[ax]['lexglove']=lexglove.score(df,ax)
# Valence
share=f('ctx_negation_scope_hit_fraction'); vneg=np.nan_to_num(f('ctx_negation_scope_valence_mean'),nan=0.5)
vcorr=f('nrc_V_mean')-2*share*(vneg-0.5)
musV=pd.Series(vcorr).groupby(src).transform('mean').to_numpy()
R['V']['ebk']=P['V']
R['V']['ebk_glove']=P['Vg']
R['V']['negint_ebk']=(n*vcorr+K['V']*musV)/(n+K['V'])
dev=P['V']-musV
R['V']['negint_ebk']=R['V']['negint_ebk']*0+ (n*vcorr+K['V']*musV)/(n+K['V']) + 0.5*np.nan_to_num(f('ctx_intensifier_scope_hit_fraction'))*(((n*vcorr+K['V']*musV)/(n+K['V']))-musV)
qs=f('en_question_sentence_fraction'); neg=f('en_negation_density'); th=np.nan_to_num(f('en_thanks_density')) 
R['V']['sent_model']=z(R['V']['negint_ebk'])-0.3*z(qs)-0.2*z(neg)+0.2*z(th)
# Arousal
R['A']['ebk']=P['A']; R['A']['ebk_glove']=P['Ag']
R['A']['A_D']=z(P['A'])+0.5*z(P['D'])
R['A']['A_D_absV']=z(P['A'])+0.5*z(P['D'])+0.5*z(np.abs(P['V']-pd.Series(P['V']).groupby(src).transform('mean').to_numpy()))
R['A']['sent_model']=z(R['A']['A_D_absV'])+0.3*z(f('exclamation_density'))+0.2*z(f('en_pronoun_we_density'))+0.2*z(f('question_density'))
for ax in 'VA':
    t=pd.DataFrame(R[ax]); c=t.rank().corr()
    print(ax); print(c[['raw','lexglove']].round(3).to_string())
    print('  inter:', c.loc['ebk','ebk_glove'].round(3), c.loc['ebk','sent_model'].round(3))
def ccc(x,y):
    mx,my=x.mean(),y.mean(); return 2*np.cov(x,y,bias=True)[0,1]/(x.var()+y.var()+(mx-my)**2)
for ax in 'VA':
    m=np.where(np.isfinite(f(f'nrc_{ax}_mean')),f(f'nrc_{ax}_mean'),0.5); mu=m.mean()
    for kk in [K[ax]]:
        for nm,prior in [('glob',mu),('src',pd.Series(m).groupby(src).transform('mean').to_numpy())]:
            T=(n*m+kk*prior)/(n+kk)
            print(ax,nm,'k=%.0f'%kk,'CCC(raw,T)=%.3f'%ccc(m,T),'sd_T=%.4f'%T.std(), 'rho=%.3f'%np.corrcoef(m,T)[0,1])
    T=P[ax+'g']; print(ax,'glove prior CCC(raw,T)=%.3f sd=%.4f'%(ccc(m,T),T.std()))
