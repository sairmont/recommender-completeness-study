import sys, os, time, numpy as np, pandas as pd, scipy.sparse as sp
from scipy.sparse.linalg import svds
NB, NEV, RANK, KNN, K = 100000, 1000, 50, 50, 10
LEVELS = [.2, .4, .6, .8, 1.0]
reps = [int(x) for x in sys.argv[1:]]
SEEN = os.environ.get('SEEN', 'full')   # full: исключать всю обучающую историю; visible: только видимую (усечённую)
z = np.load('prep.npz'); tu, ti, tr_ = z['tu'], z['ti'].astype(np.int64), z['tr_']; eu, ei, er = z['eu'], z['ei'].astype(np.int64), z['er']
elig, nI = z['elig'], int(z['nI'])
uu, st_, cn = np.unique(tu, return_index=True, return_counts=True)
rk = np.arange(len(tu)) - np.repeat(st_, cn); nn = np.repeat(cn, cn)
B = np.sort(np.random.default_rng(2026).choice(np.setdiff1d(uu, elig), NB, replace=False))  # фон: только неподходящие для оценки пользователи
PERM = np.random.default_rng(7).permutation(elig)  # оценочные выборки повторов не пересекаются
mb = np.isin(tu, B)
Rb = sp.csr_matrix((tr_[mb], (np.searchsorted(B, tu[mb]), ti[mb])), shape=(NB, nI), dtype=np.float32)
BS = 1000
if os.path.exists('GB.npy'): GB = np.load('GB.npy')
else:
    t0 = time.time(); GB = np.zeros((nI, nI), np.float32); RbT = Rb.T.tocsr()
    for s in range(0, nI, BS): GB[s:s+BS] = (RbT[s:s+BS] @ Rb).toarray()
    np.save('GB.npy', GB); print('GB', time.time() - t0, flush=True)
def topk_idx(S, k):
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    o = np.argsort(-np.take_along_axis(S, idx, 1), axis=1)
    return np.take_along_axis(idx, o, 1)
cnt_fix = np.asarray((Rb > 0).sum(0)).ravel().astype(np.float32); sum_fix = np.asarray(Rb.sum(0)).ravel()
imean_fix = np.where(cnt_fix > 0, sum_fix / np.maximum(cnt_fix, 1), Rb.data.mean()).astype(np.float32)
disc = 1 / np.log2(np.arange(2, K + 2)); idcg = np.cumsum(disc)
for rep in reps:
    t0 = time.time(); out = []
    rng = np.random.default_rng(1000 + rep)
    ev = np.sort(PERM[rep * NEV:(rep + 1) * NEV]); ne = len(ev)
    me = np.isin(tu, ev); pe = np.searchsorted(ev, tu[me])
    seen = sp.csr_matrix((np.ones(me.sum(), bool), (pe, ti[me])), shape=(ne, nI)).toarray()
    mt = np.isin(eu, ev); tru = np.searchsorted(ev, eu[mt]); tri, trv = ei[mt], er[mt]
    rel = np.zeros((ne, nI), np.float32); g = trv >= 4; rel[tru[g], tri[g]] = 1; nrel = rel.sum(1)
    for p in LEVELS:
        sel = me & (rk < np.ceil(p * nn))
        Ev = sp.csr_matrix((tr_[sel], (np.searchsorted(ev, tu[sel]), ti[sel])), shape=(ne, nI), dtype=np.float32)
        R = sp.vstack([Rb, Ev]).tocsr(); gm = R.data.mean()
        cnt_i = np.asarray((R > 0).sum(0)).ravel().astype(np.float32); sum_i = np.asarray(R.sum(0)).ravel()
        imean = np.where(cnt_i > 0, sum_i / np.maximum(cnt_i, 1), gm).astype(np.float32)
        res = {}
        res['Popularity'] = (np.tile(cnt_fix, (ne, 1)), np.tile(imean_fix, (ne, 1)))   # фиксированная матрица: не зависит от p
        # Item-Based: сходство = (G_B + G_ev)/нормы (точно, т.к. косинус по всем пользователям)
        EvT = Ev.T.tocsr(); diag = np.diag(GB).copy() + np.asarray(Ev.multiply(Ev).sum(0)).ravel()
        nrm = np.sqrt(np.maximum(diag, 1e-9)); rows, cols, vals = [], [], []
        for s in range(0, nI, BS):
            S = GB[s:s+BS] + (EvT[s:s+BS] @ Ev).toarray()
            S /= nrm[s:s+BS, None] * nrm[None, :]; S[np.arange(S.shape[0]), np.arange(s, s + S.shape[0])] = 0
            idx = topk_idx(S, KNN); rows.append(np.repeat(np.arange(s, s + S.shape[0]), KNN)); cols.append(idx.ravel()); vals.append(np.take_along_axis(S, idx, 1).ravel())
        W = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nI, nI), dtype=np.float32)
        num = (Ev @ W).toarray(); den = ((Ev > 0).astype(np.float32) @ abs(W)).toarray()
        res['Item-Based CF'] = (num, np.where(den > 1e-9, num / np.maximum(den, 1e-9), imean[None, :]))
        del den
        nu_ = np.diff(R.indptr); mu = np.where(nu_ > 0, np.asarray(R.sum(1)).ravel() / np.maximum(nu_, 1), gm).astype(np.float32)
        Rc = R.copy(); Rc.data = Rc.data - np.repeat(mu, nu_)
        U, s_, Vt = svds(Rc, k=RANK, random_state=rep)
        Sc = (U[NB:] * s_) @ Vt
        res['SVD'] = (Sc, np.clip(mu[NB:, None] + Sc, .5, 5))
        for name, (score, rhat) in res.items():
            S = np.array(score, np.float32); S[(seen if SEEN == 'full' else (Ev > 0).toarray())] = -np.inf; top = topk_idx(S, K)
            hit = np.take_along_axis(rel, top, 1)
            ndcg = (hit * disc).sum(1) / idcg[np.minimum(nrel, K).astype(int) - 1]
            err = (rhat[tru, tri] - trv) ** 2
            out.append(pd.DataFrame(dict(rep=rep, level=p, algo=name, user=ev, precision=hit.sum(1) / K, recall=hit.sum(1) / nrel,
                                         ndcg=ndcg, sse=np.bincount(tru, err, ne), n=np.bincount(tru, minlength=ne))))
        print(f'rep {rep} p={p} {time.time()-t0:.0f}s', flush=True)
    pd.concat(out).to_csv(f'res_{SEEN}_rep{rep}.csv', index=False)
