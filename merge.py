"""Объединяет результаты повторов: res_full_rep*.csv -> results.csv, res_visible_rep*.csv -> results_visible.csv"""
import glob, pandas as pd
for tag, out in [('full', 'results.csv'), ('visible', 'results_visible.csv')]:
    pd.concat(pd.read_csv(f) for f in sorted(glob.glob(f'res_{tag}_rep*.csv'))).to_csv(out, index=False)
