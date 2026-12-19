import numpy as np, pandas as pd, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams["font.size"]=13
plt.rcParams['font.size']=13
df = pd.read_csv('ml-32m/ratings.csv', dtype={'userId':np.int32,'movieId':np.int32,'rating':np.float32,'timestamp':np.int32})
st = {}
st['n_ratings']=len(df); st['n_users']=int(df.userId.nunique()); st['n_movies']=int(df.movieId.nunique())
st['missing']=int(df.isna().sum().sum())
key = df.userId.values.astype(np.int64)*10**7 + df.movieId.values
k = np.sort(key); st['dups']=int((k[1:]==k[:-1]).sum()); del k, key
st['tmin']=str(pd.to_datetime(df.timestamp.min(),unit='s').date()); st['tmax']=str(pd.to_datetime(df.timestamp.max(),unit='s').date())
st['rating_median']=float(df.rating.median()); st['share_ge4']=float((df.rating>=4).mean()*100); st['rating_mean']=float(df.rating.mean())
npu = df.groupby('userId').size()
st['npu_median']=float(npu.median()); st['npu_p90']=float(npu.quantile(.9)); st['npu_mean']=float(npu.mean()); st['npu_max']=int(npu.max())
T = int(df.timestamp.quantile(.8)); st['T']=str(pd.to_datetime(T,unit='s').date())
# рисунок 1
fig,ax=plt.subplots(1,2,figsize=(11,4.2))
vc=df.rating.value_counts().sort_index(); ax[0].bar(vc.index.astype(float),vc.values/1e6,width=.4,color='#3b6ea5'); ax[0].set(xlabel='Оценка',ylabel='Число оценок, млн',title='а) Распределение оценок')
ax[1].hist(npu.values,bins=np.logspace(0,np.log10(npu.max()),50),color='#3b6ea5'); ax[1].set(xscale='log',yscale='log',xlabel='Число оценок пользователя',ylabel='Число пользователей',title='б) Активность пользователей')
for a in ax: a.grid(alpha=.3)
plt.tight_layout(); plt.savefig('fig1.png',dpi=200); plt.close()
tr = df[df.timestamp<=T]; te = df[df.timestamp>T]
st['train_all']=len(tr); st['test_all']=len(te)
cnt = tr.movieId.value_counts(); cat = np.sort(cnt[cnt>=100].index.values); st['catalog']=len(cat)
imap = pd.Series(np.arange(len(cat),dtype=np.int32), index=cat)
tr = tr[tr.movieId.isin(cat)]; te = te[te.movieId.isin(cat)]
st['train_cat']=len(tr); st['test_cat']=len(te)
ntr = tr.groupby('userId').size(); nrel = te[te.rating>=4].groupby('userId').size()
elig = np.intersect1d(ntr[ntr>=50].index, nrel[nrel>=5].index); st['eligible']=len(elig)
st['npu_tr_median_cat']=float(ntr.median())
tr = tr.sort_values(['userId','timestamp','movieId']); 
np.savez('prep.npz', tu=tr.userId.values, ti=imap[tr.movieId.values].values, tr_=tr.rating.values, tt=tr.timestamp.values,
         eu=te.userId.values, ei=imap[te.movieId.values].values, er=te.rating.values, elig=elig, nI=len(cat))
st['share_ge4_train_cat']=float((tr.rating>=4).mean()*100); st['share_ge4_test_cat']=float((te.rating>=4).mean()*100)
json.dump(st,open('stats.json','w'),ensure_ascii=False,indent=1); print(json.dumps(st,ensure_ascii=False,indent=1))
