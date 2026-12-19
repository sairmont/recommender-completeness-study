#!/usr/bin/env python3
"""Анализ results.csv (основной расчёт) и results_visible.csv (контроль: маска только по видимой истории).
Все выводы строятся с учётом структуры данных: один пользователь — один кластер, пять уровней полноты — повторные измерения."""
import sys, json, numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import curve_fit
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams['font.size'] = 12
rng = np.random.default_rng(0); ALG = ['Popularity', 'Item-Based CF', 'SVD']; LV = np.array([.2, .4, .6, .8, 1.0]); B = 2000
d = pd.read_csv('results.csv'); v = pd.read_csv('results_visible.csv')
def wide(df, a, m='ndcg'): return df[df.algo == a].pivot(index='user', columns='level', values=m).values       # пользователи × 5 уровней
def boot_ci(x, f=np.mean):
    n = len(x); r = [f(x[rng.integers(0, n, n)]) for _ in range(B)]; return np.percentile(r, [2.5, 97.5])
# --- Таблица 2
rows = []
for a in ALG:
    for p in LV:
        g = d[(d.algo == a) & (d.level == p)]; r = {'algo': a, 'p': int(round(p * 100))}
        for m in ['precision', 'recall', 'ndcg']:
            x = g[m].values; lo, hi = boot_ci(x); r[m] = f'{x.mean():.3f} ± {(hi - lo) / 2:.3f}'
        idx = np.arange(len(g)); rm = []
        for _ in range(B): i = rng.integers(0, len(g), len(g)); rm.append(np.sqrt(g.sse.values[i].sum() / g.n.values[i].sum()))
        lo, hi = np.percentile(rm, [2.5, 97.5]); r['rmse'] = f'{np.sqrt(g.sse.sum() / g.n.sum()):.3f} ± {(hi - lo) / 2:.3f}'; rows.append(r)
pd.DataFrame(rows).to_csv('table2_metrics.csv', index=False)
# --- Таблица 3: парный Уилкоксон по пользователям + Холм (пользователи независимы)
W = {a: wide(d, a) for a in ALG}; tests = []
for a, b in [('SVD', 'Popularity'), ('Item-Based CF', 'Popularity'), ('SVD', 'Item-Based CF')]:
    for k, p in enumerate(LV):
        x, y = W[a][:, k], W[b][:, k]; tests.append([f'{a} − {b}', int(round(p * 100)), (x - y).mean(), stats.wilcoxon(x, y).pvalue])
t = pd.DataFrame(tests, columns=['pair', 'p', 'diff', 'pval']); o = t.pval.argsort().values; adj = np.empty(len(t)); run = 0
for k, i in enumerate(o): run = max(run, min(1, t.pval.iloc[i] * (len(t) - k))); adj[i] = run
t['p_holm'] = adj; t.to_csv('table3_tests.csv', index=False)
# --- Тесты тренда с учётом повторных измерений: наклон на каждого пользователя + Фридман
xc = LV - LV.mean(); trend = []
for a in ['Item-Based CF', 'SVD']:
    sl = (W[a] - W[a].mean(1, keepdims=True)) @ xc / (xc ** 2).sum()
    lo, hi = boot_ci(sl); fr = stats.friedmanchisquare(*[W[a][:, k] for k in range(5)])
    trend.append([a, sl.mean(), lo, hi, stats.wilcoxon(sl).pvalue, fr.statistic, fr.pvalue, (sl > 0).mean(), stats.spearmanr(np.tile(LV, len(sl)), W[a].ravel())[0]])
pd.DataFrame(trend, columns=['algo', 'slope_mean', 'ci_lo', 'ci_hi', 'p_wilcoxon', 'friedman_chi2', 'p_friedman', 'share_pos', 'spearman_desc']).to_csv('trend_tests.csv', index=False)
# --- Модели: подгонка по 5 средним (по пользователям), AICc, кластерный бутстреп по пользователям
M = {'(7) a+b·ln p': (lambda p, a, b: a + b * np.log(p), [0.1, 0.05], None),
     '(8) a·p^b': (lambda p, a, b: a * p ** b, [0.1, 0.3], ([0, -2], [2, 2])),
     '(9) Q∞−c·exp(−λp)': (lambda p, q, c, l: q - c * np.exp(-l * p), [0.25, 0.1, 1.0], ([0, 0, 0.01], [1, 5, 30])),
     '(10) a+b·p': (lambda p, a, b: a + b * p, [0.1, 0.1], None)}
def fit_all(y):
    out = {}
    for nm, (f, p0, bd) in M.items():
        try:
            par, _ = curve_fit(f, LV, y, p0=p0, bounds=bd if bd else (-np.inf, np.inf), maxfev=20000)
            rss = max(((y - f(LV, *par)) ** 2).sum(), 1e-12); n, k = 5, len(par)
            out[nm] = (par, 1 - rss / ((y - y.mean()) ** 2).sum(), n * np.log(rss / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1))
        except Exception: pass
    return out
fits = []; wins = {}
for a in ['Item-Based CF', 'SVD']:
    base = fit_all(W[a].mean(0)); cnt = {k: 0 for k in M}; nb = 0
    for _ in range(1000):
        r = fit_all(W[a][rng.integers(0, len(W[a]), len(W[a]))].mean(0))
        if len(r) == 4: cnt[min(r, key=lambda k: r[k][2])] += 1; nb += 1
    for nm in M: fits.append([a, nm, ' '.join(f'{x:.4f}' for x in base[nm][0]), round(base[nm][1], 4), round(base[nm][2], 1), cnt[nm] / max(nb, 1) * 100])
pd.DataFrame(fits, columns=['algo', 'model', 'params', 'R2', 'AICc', 'win_pct']).to_csv('table4_models.csv', index=False)
# --- Рисунок 3
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); pp = np.linspace(.2, 1, 100); cols = ['#2a6fb0', '#d1731c', '#3a9a5b', '#9a3a8c']
for j, a in enumerate(['SVD', 'Item-Based CF']):
    m = W[a].mean(0); ci = np.array([boot_ci(W[a][:, k]) for k in range(5)])
    ax[j].errorbar(LV, m, yerr=[m - ci[:, 0], ci[:, 1] - m], fmt='ko', capsize=3, label='эмпирика (95 % ДИ)')
    base = fit_all(m)
    for c_, nm in zip(cols, M): ax[j].plot(pp, M[nm][0](pp, *base[nm][0]), color=c_, label=nm.split(' ')[0], lw=1.5)
    ax[j].set(title=('а) ' if j == 0 else 'б) ') + a, xlabel='Полнота истории p', ylabel='NDCG@10'); ax[j].grid(alpha=.3); ax[j].legend(fontsize=9)
plt.tight_layout(); plt.savefig('fig3.png', dpi=200); plt.close()
# --- Описательные величины
ex = {}
for a in ALG:
    w = W[a]; m = w.mean(0); dif = w[:, -1] - w[:, 0]; ci = boot_ci(dif)
    ex[a] = dict(q20=m[0], q100=m[-1], delta=m[-1] - m[0], rel=(m[-1] - m[0]) / m[0] * 100, ci=list(ci), incr=list(np.diff(m)),
                 frac=list((m - m[0]) / (m[-1] - m[0])) if abs(m[-1] - m[0]) > 1e-9 else None, sd_between_reps=float(d[(d.algo == a) & (d.level == 1.0)].groupby('rep').ndcg.mean().std()))
    for met in ['precision', 'recall']: mm = d[d.algo == a].groupby('level')[met].mean(); ex[a][met + '20'] = mm[.2]; ex[a][met + '100'] = mm[1.0]
    g = d[d.algo == a].groupby('level')[['sse', 'n']].sum(); rm = np.sqrt(g.sse / g.n); ex[a]['rmse20'] = rm[.2]; ex[a]['rmse100'] = rm[1.0]
dd = W['SVD'].mean(0) - W['Item-Based CF'].mean(0); ex['svd_minus_item'] = list(dd)
k = np.where(dd > 0)[0][0]; ex['cross_p'] = LV[k - 1] + (LV[k] - LV[k - 1]) * (-dd[k - 1]) / (dd[k] - dd[k - 1])
# --- Контроль: маска по видимой истории
Wv = {a: wide(v, a) for a in ALG}; vis = []
for a in ALG:
    for k, p in enumerate(LV): vis.append([a, int(round(p * 100)), Wv[a][:, k].mean(), *boot_ci(Wv[a][:, k])])
pd.DataFrame(vis, columns=['algo', 'p', 'ndcg', 'lo', 'hi']).to_csv('table5_visible.csv', index=False)
mv = {a: Wv[a].mean(0) for a in ALG}; ddv = mv['SVD'] - mv['Item-Based CF']; kv = np.where(ddv > 0)[0][0]
ex['visible'] = dict(means={a: list(mv[a]) for a in ALG}, svd_minus_pop=list(mv['SVD'] - mv['Popularity']), item_minus_pop=list(mv['Item-Based CF'] - mv['Popularity']),
                     svd_minus_item=list(ddv), cross_p=LV[kv - 1] + (LV[kv] - LV[kv - 1]) * (-ddv[kv - 1]) / (ddv[kv] - ddv[kv - 1]))
json.dump(ex, open('extra.json', 'w'), indent=1, default=float)
for f in ['trend_tests.csv', 'table4_models.csv', 'table3_tests.csv']: print(open(f).read())
print(json.dumps({a: {k: v_ for k, v_ in ex[a].items() if k in ['q20', 'q100', 'delta', 'rel', 'ci', 'incr', 'frac', 'sd_between_reps']} for a in ALG}, indent=0, default=float)); print(ex['cross_p'], ex['visible'])
