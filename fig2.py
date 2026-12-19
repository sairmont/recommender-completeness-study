import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.size']=12
d=pd.read_csv('results.csv'); LV=[.2,.4,.6,.8,1.0]; rng=np.random.default_rng(5)
col={'Popularity':'#777777','Item-Based CF':'#d1731c','SVD':'#2a6fb0'}
fig,ax=plt.subplots(2,2,figsize=(9,6.4)); ax=ax.ravel()
for a in col:
    g=d[d.algo==a]
    for k,(met,t) in enumerate([('ndcg','а) NDCG@10'),('recall','б) Recall@10'),('precision','в) Precision@10')]):
        m=[];lo=[];hi=[]
        for p in LV:
            x=g[g.level==p][met].values; bs=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(500)]
            m.append(x.mean()); l,h=np.percentile(bs,[2.5,97.5]); lo.append(l); hi.append(h)
        ax[k].errorbar(LV,m,yerr=[np.array(m)-lo,np.array(hi)-m],marker='o',capsize=3,label=a,color=col[a]); ax[k].set_title(t)
    gg=g.groupby('level')[['sse','n']].sum(); ax[3].plot(LV,np.sqrt(gg.sse/gg.n),marker='o',label=a,color=col[a])
ax[3].set_title('г) RMSE')
for a_ in ax: a_.grid(alpha=.3); a_.set_xlabel('Полнота истории p')
ax[0].legend(fontsize=10); plt.tight_layout(); plt.savefig('fig2.png',dpi=200)
