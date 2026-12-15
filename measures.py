"""Performance measures for a temple_des.py run.

Usage (inside the des folder):  python measures.py results/december_week
Writes measures.csv into that results folder and prints the tables.
"""
import sys
import pandas as pd

d = sys.argv[1] if len(sys.argv) > 1 else 'results/december_week'
ALL = pd.read_csv(f'{d}/pilgrims.csv')
T = pd.read_csv(f'{d}/timeseries.csv')
P = ALL[ALL.darshan_s.notna() & ~ALL.balked]          # pilgrims who got darshan
hrs = (T.time_s.max() - T.time_s.min()) / 3600

W = (P.exit_s - P.entry_s) / 3600                     # time in system (h)
Wq = (P.darshan_s - P.entry_s) / 3600                 # wait until darshan (h)

rows = {}
for name, g in [('all', P), ('free (sarva+SSD)', P[P.walkin]), ('pre-registered', P[~P.walkin])]:
    w = Wq[g.index]
    rows[name] = dict(served=len(g),
                      throughput_per_h=len(g) / hrs,
                      Wq_mean_h=w.mean(), Wq_median_h=w.median(),
                      Wq_p90_h=w.quantile(.90), Wq_p95_h=w.quantile(.95),
                      W_mean_h=W[g.index].mean())
tab = pd.DataFrame(rows).round(2)
print(tab)

L = T.system.mean()                                   # avg pilgrims in system
Lq = T.holding.mean()                                 # avg in outside line
rooms = [c for c in T.columns if c.startswith('r1')]
lam = len(P) / hrs
extra = {
    'hours_simulated': round(hrs, 1),
    'L_avg_in_system': round(L),
    'Lq_avg_outside_line': round(Lq),
    'peak_in_system': int(T.system.max()),
    'avg_in_compartments': round(T[rooms].sum(axis=1).mean()) if rooms else None,
    'littles_law_lambda_x_W': round(lam * W.mean()),
    'turned_away': int(ALL.balked.sum()),
}
if 'vqc1' in T.columns:
    extra['avg_in_vqc1'] = round(T.vqc1.mean())
    extra['peak_in_vqc1'] = int(T.vqc1.max())
print()
for k, v in extra.items():
    print(f'{k:28s} {v}')
print("\nLittle's law check: L should be close to lambda x W.")

tab.to_csv(f'{d}/measures.csv')
pd.Series(extra).to_csv(f'{d}/measures_system.csv', header=['value'])
print(f'\nwrote {d}/measures.csv and measures_system.csv')
