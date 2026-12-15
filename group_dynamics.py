"""Group dynamics and age groups: the temple simulation with and without them, with normal and emergency plots.

The variant (temple_des.py CONFIG groups=True) changes who arrives and how they move:
  * pilgrims arrive in GROUPS of 2-12 (P(size) ~ exp(-(size-2)/3), mean about 4.4) that share their entry point and route;
  * every pilgrim is a CHILD, an ADULT or ELDERLY (15 / 70 / 15 %); a group has at least one non-child;
  * a group walks at its SLOWEST member's pace: children 0.8 x and elderly 0.7 x an adult's speed;
  * after each counter and after darshan a group WAITS until all its members are through, then walks on together.
Everything else (layout, arrivals per day, counters, compartments, darshan rate) is the same as the normal run.

Both runs use the same seed, the walking distances of the walled-channel layout and, by default, the twin's December
demand and calibration (as twin_build.py, so the normal run matches the player). Every 15 minutes
of the reported day the crowd on the enclosed route is snapshotted, each pilgrim with the pace class of their group,
and the busiest moment (or --alarm) is evacuated with evacuation.py's model: every combination of the 5 emergency exits,
with slow groups moving at their own pace.

  python group_dynamics.py                          # 11 Dec 2026, simulated from 28 Nov like the twin (about 30 minutes) -> group_results/
  python group_dynamics.py --warmup 3               # quicker (about 8 minutes), but the backlog has less time to build
  python group_dynamics.py --date 2026-12-05 --alarm 14:30
  python group_dynamics.py --fast                   # simple walking times (temple_des default) instead of layout distances
  python group_dynamics.py --set group_size_decay=5 'age_shares={"child":0.2,"adult":0.6,"elderly":0.2}'

Writes normal.png, emergency.png, by_age.csv, hourly.csv, compare.csv, emergency_summary.csv, emergency_timeseries.csv.
"""
import argparse, itertools, json, math
from datetime import date, timedelta
from pathlib import Path
import numpy as np, pandas as pd
import temple_des as td
import tirumala_layout as TL
import evacuation as EV
from pedestrians import Geometry, SPEED, PL

HERE = Path(__file__).resolve().parent
AGES = td.AGES                                    # child, adult, elderly
COL = {'child': '#f47230', 'adult': '#257de0', 'elderly': '#00b894', 'normal': '#7a7a7a', 'groups': '#6a4ce2'}   # validated (dataviz)
SNAP_S = 900


def run(groups, day, warmup, fast, sets, net, alarm_s=None, seed=42, twin=None):
    """One DES run. Returns people, per-minute series of the reported day, walking per pilgrim and evacuation snapshots."""
    topo = json.loads((HERE / 'Tirumala_Layout_31_Compartments.scenario').read_text())['scenario']['topography']
    G = Geometry(topo); c = json.loads(json.dumps(td.CONFIG)); c['servers'] = {int(k): v for k, v in c['servers'].items()}
    t0 = warmup * 86400; M = 1440
    c.update(start_date=(date.fromisoformat(day) - timedelta(days=warmup)).isoformat(), days=1 + warmup, seed=seed, groups=groups)
    replay = None
    if twin:   # same demand and calibration as the twin (twin_build.py): December forecast, 3,650 darshans/h, arrivals = count x 1.02
        c.update(darshan_rate=twin['rate'], darshan_rate_by_month={}, latent_demand=twin['latent']); replay = twin['plan']
    for k, v in sets.items(): c[k] = v
    speed, cur, walk_s, walk_v = {}, {}, {}, {}
    ser = {k: np.zeros(M, np.int32) for k in ('outside_line', 'compartments', 'free_line', 'prereg_line', 'walking', 'regroup')}
    snaps = {}; Cn = len(net['cells']); nf = len(net['feeders']); K = 3 if groups else 1
    times = set(range(t0, t0 + 86400, SNAP_S)) | ({t0 + alarm_s} if alarm_s is not None else set())

    def travel_time(p, j, route, src, room, rng):
        S = G.live
        if groups:
            k = -1 - int(S['grp'][p])
            if k not in speed: speed[k] = float(np.clip(rng.normal(SPEED, .15), .8, 1.4))
            v = speed[k] * S['pace'][p]
        else:
            if p not in speed: speed[p] = float(np.clip(rng.normal(SPEED, .15), .8, 1.4))
            v = speed[p]
        pl = G.leg(j, route, src, room); cur[p] = pl; d = pl.len / v + 5
        walk_s[p] = walk_s.get(p, 0.) + d; walk_v[p] = v
        return d

    def snapshot(t, S):
        """People per evacuation node and pace class, from the live state (exact, pilgrim by pilgrim)."""
        cls = (lambda ids: S['pace_cls'][ids]) if groups else (lambda ids: np.zeros(len(ids), int))
        n = np.zeros((K, Cn + nf)); pts, who = [], []
        for k, i in enumerate(G.rooms):
            ids = np.fromiter((x[0] for x in S['rooms'][i]), np.int64, len(S['rooms'][i])); np.add.at(n[:, Cn + k], cls(ids), 1)
        def line(seq, xy):
            ids = np.fromiter((x[0] for x in seq), np.int64, len(seq))
            if len(ids): pts.append(xy(np.arange(len(ids)))); who.append(ids)
        ho = S['holding']   # outside line packed from its head: its first stretch is the sheds (on the route), the rest the North road
        if ho: ids = np.fromiter((x[0] for x in ho), np.int64, len(ho)); pts.append(EV.outside_positions(len(ids), TL.OUTSIDE_QUEUE)); who.append(ids)
        line(S['q'][1200], lambda r: EV._at(TL.FREE_LANE, r * EV.LINE_ROW / EV.LINE_ABREAST))
        line(S['q_pre'], lambda r: EV._at(TL.PRE_LANE, r * EV.LINE_ROW / EV.LINE_ABREAST))
        line(S['q'][1300], lambda r: EV._at(EV.LADDU_Q[0], np.floor(r / EV.LADDU_Q[1]) * .6))
        at_station = [(p, i) for p, i in S['serving'].items()] + ([(p, S['routes'][p][j]) for (g, j), ps in S['held'].items() for p in ps] if groups else [])
        for p, i in at_station:   # being served, or waiting there for the rest of the group
            if i == 1300: n[cls(np.array([p]))[0], -1] += 1
            elif i == 1200: pts.append(np.array([[704., 480.]])); who.append(np.array([p]))
        wk = [(p, a, b) for p, (j, a, b) in S['walking'].items() if p in cur]
        if wk:
            ids = np.array([w[0] for w in wk]); pts.append(np.vstack([cur[p].at(cur[p].len * min(1, (t - a) / max(1, b - a)))[0] for p, a, b in wk])); who.append(ids)
        off = 0
        if pts:
            P = np.vstack(pts); ids = np.concatenate(who); cc = EV.nearest(net, P); ok = cc >= 0
            np.add.at(n, (cls(ids[ok]), cc[ok]), 1); off = int((~ok).sum())
        return n, off

    def frame(t, S):
        if len(cur) > 50000: [cur.pop(p) for p in [p for p in cur if p not in S['walking']]]   # keep only walks in progress
        if t < t0: return
        m = int(round((t - t0) / 60))
        if m < M:
            ser['outside_line'][m] = len(S['holding']); ser['compartments'][m] = sum(map(len, S['rooms'].values()))
            ser['free_line'][m] = len(S['q'][1200]); ser['prereg_line'][m] = len(S['q_pre']); ser['walking'][m] = len(S['walking'])
            if groups: ser['regroup'][m] = sum(map(len, S['held'].values()))
        if int(t) in times: snaps[int(t) - t0] = snapshot(t, S)

    c.update(_state_cb=lambda S: setattr(G, 'live', S), _frame_cb=frame, _frame_seconds=60, _frame_start=0, _frame_end=(warmup + 1) * 86400 - 60)
    if not fast: c['_travel_time'] = travel_time
    print(f"  {'groups and ages' if groups else 'normal'} run: {c['start_date']} + {warmup} warm-up day(s) ...", flush=True)
    h, stats, rs, summary, people = td.simulate(topo, c, replay)
    P = people[(people.entry_s >= t0) & (people.entry_s < t0 + 86400)].copy()
    P['walk_min'] = P.pilgrim_id.map(walk_s) / 60; P['walk_speed'] = P.pilgrim_id.map(walk_v)
    P['wait_h'] = (P.darshan_s - P.entry_s) / 3600; P['system_h'] = (P.exit_s - P.entry_s) / 3600
    D = people[(people.darshan_s >= t0) & (people.darshan_s < t0 + 86400)]
    ser['darshans'] = np.bincount(((D.darshan_s - t0) // 60).astype(int), minlength=M)[:M]
    return dict(people=P, series=pd.DataFrame(ser), snaps=snaps, summary=summary)


# ---------------------------------------------------------------- tables
def by_age(Rn, Rg):
    rows = []
    for name, P, grp in [('normal (no groups)', Rn['people'], None)] + [(f'groups: {a}', Rg['people'], a) for a in AGES] + [('groups: all', Rg['people'], 'all')]:
        X = P[~P.balked] if grp in (None, 'all') else P[~P.balked & (P.age == grp)]; W = X[X.walkin]
        rows.append(dict(pilgrims=name, count=len(X), walking_speed_m_s=round(X.walk_speed.mean(), 2), walking_min_median=round(X.walk_min.median(), 1),
                         free_wait_h_median=round(W.wait_h.median(), 2), free_wait_h_p90=round(W.wait_h.quantile(.9), 2), time_in_system_h_median=round(X.system_h.median(), 2),
                         turned_away=int(P[P.balked].shape[0]) if grp in (None, 'all') else int(P[P.balked & (P.age == grp)].shape[0])))
    return pd.DataFrame(rows)


def hourly(Rn, Rg):
    out = []
    for name, R in (('normal', Rn), ('groups', Rg)):
        S = R['series'].copy(); S['hour'] = np.arange(len(S)) // 60; g = S.groupby('hour')
        P = R['people']; W = P[~P.balked & P.walkin]; hr = (W.entry_s % 86400 // 3600).astype(int)
        t = g.agg(outside_line_max=('outside_line', 'max'), compartments_max=('compartments', 'max'), free_line_max=('free_line', 'max'), walking_mean=('walking', 'mean'),
                  regroup_mean=('regroup', 'mean'), darshans=('darshans', 'sum')).round(1)
        t['free_wait_h_median'] = W.wait_h.groupby(hr).median().reindex(t.index).round(2); t.insert(0, 'run', name); out.append(t.reset_index())
    return pd.concat(out)


# ---------------------------------------------------------------- plots
def style(ax, title):
    ax.set_title(title, fontsize=10, loc='left'); ax.grid(alpha=.2); ax.spines[['top', 'right']].set_visible(False)


def plot_normal(Rn, Rg, day, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5)); P = Rg['people']; Pn = Rn['people']
    # a. group sizes
    gs = P.groupby('group').size().value_counts().sort_index()
    ax[0, 0].bar(gs.index, gs.values, color=COL['groups'], width=.7); ax[0, 0].set(xlabel='People in the group', ylabel='Groups arriving that day', xticks=range(2, 13))
    ax[0, 0].text(.97, .95, f'{gs.sum():,} groups, mean {np.average(gs.index, weights=gs.values):.1f} people', transform=ax[0, 0].transAxes, ha='right', va='top', fontsize=9)
    style(ax[0, 0], 'Group sizes (groups and ages run)')
    # b. own age vs the age that sets the group's pace
    x = np.arange(3); own = [(P.age == a).mean() * 100 for a in AGES]; pace = [(P.pace_class == a).mean() * 100 for a in AGES]
    b1 = ax[0, 1].bar(x - .2, own, .38, color=[COL[a] for a in AGES], label='own age'); b2 = ax[0, 1].bar(x + .2, pace, .38, color=[COL[a] for a in AGES], alpha=.45, hatch='//', edgecolor='white', label="age of the member who sets the group's pace")
    for r, v in zip(list(b1) + list(b2), own + pace): ax[0, 1].annotate(f'{v:.0f}%', (r.get_x() + r.get_width() / 2, v), xytext=(0, 2), textcoords='offset points', ha='center', fontsize=8)
    ax[0, 1].set(xticks=x, xticklabels=AGES, ylabel='% of pilgrims', ylim=(0, 100)); ax[0, 1].legend(fontsize=8, frameon=False, loc='upper right')
    style(ax[0, 1], 'Pilgrims by age, and who their group waits for')
    # c, d, e: distributions by age, normal run in grey
    def boxes(a, col, ylabel, title, logy=False):
        data = [Pn[~Pn.balked][col].dropna()] + [P[~P.balked & (P.age == g)][col].dropna() for g in AGES]
        if col == 'wait_h': data = [Pn[~Pn.balked & Pn.walkin][col].dropna()] + [P[~P.balked & P.walkin & (P.age == g)][col].dropna() for g in AGES]
        bp = a.boxplot(data, patch_artist=True, widths=.55, showfliers=False, medianprops=dict(color='#191919', lw=1.5))
        for patch, cc in zip(bp['boxes'], [COL['normal']] + [COL[g] for g in AGES]): patch.set(facecolor=cc, alpha=.85, edgecolor='white')
        for k, d in enumerate(data): a.annotate(f'{d.median():.2f}' if col == 'walk_speed' else f'{d.median():.1f}', (k + 1.3, d.median()), xytext=(3, 0), textcoords='offset points', va='center', fontsize=8)
        a.set(xticks=range(1, 5), xticklabels=['no groups', 'child', 'adult', 'elderly'], ylabel=ylabel); style(a, title)
    boxes(ax[0, 2], 'walk_speed', 'Walking speed (m/s)', 'Walking speed: a group moves at its slowest member\'s pace')
    boxes(ax[1, 0], 'walk_min', 'Minutes walking per pilgrim', 'Time spent walking (arrival to exit)')
    boxes(ax[1, 1], 'wait_h', 'Hours from arrival to darshan', 'Free-darshan wait (sarva), by age')
    # f. the day: people waiting
    a = ax[1, 2]; hr = np.arange(1440) / 60
    for name, R, ls in (('no groups', Rn, '-'), ('groups and ages', Rg, '-')):
        S = R['series']; a.plot(hr, (S.outside_line + S.compartments + S.free_line) / 1000, color=COL['normal' if R is Rn else 'groups'], lw=2, ls=ls, label=name)
    a.set(xlabel='Hour of the day', ylabel='Thousands waiting', xticks=range(0, 25, 3), xlim=(0, 24), ylim=(0, None)); a.legend(fontsize=8, frameon=False)
    style(a, 'Waiting (outside line + compartments + free line)')
    s = Rg['summary']
    fig.suptitle(f'Group dynamics and age groups, {day}: {len(P[~P.balked]):,} arrivals with groups vs {len(Pn[~Pn.balked]):,} without '
                 f'(same seed; grey = run without groups)', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, .96]); fig.savefig(path, dpi=120); plt.close(fig)


def plot_emergency(summ, series, Rg_n0, alarm, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.4))
    a = ax[0]; dash = {'no emergency exit': ':', 'E1+E2': '--', 'E1+E2+E3+E4+E5': '-'}
    allp = [k for (_, k) in series if k.count('+') > 4]
    if allp: dash[allp[0]] = '-.'
    for (run, plan), s in series.items():
        if plan in dash: a.plot(s.time_s / 60, s.inside / 1000, color=COL[run], ls=dash[plan], lw=2)
    hs = [plt.Line2D([], [], color=COL[r], lw=2, label=l) for r, l in (('normal', 'no groups'), ('groups', 'groups and ages'))] + \
         [plt.Line2D([], [], color='#444444', ls=v, lw=1.5, label={'no emergency exit': 'normal ways out only', 'E1+E2': 'E1 + E2 open', 'E1+E2+E3+E4+E5': 'E1-E5 open'}.get(k, 'E1-E5 + optimised A, B')) for k, v in dash.items()]
    a.legend(handles=hs, fontsize=8, frameon=False); a.set(xlabel='Minutes after the alarm', ylabel='Thousands still inside the route', xlim=(0, None), ylim=(0, None))
    style(a, 'Pilgrims inside the route')
    a = ax[1]; s = series[('groups', 'E1+E2+E3+E4+E5')]
    for k in AGES:
        n0 = s[f'inside_{k}_pace'].iloc[0]
        if n0 > 0: a.plot(s.time_s / 60, s[f'inside_{k}_pace'] / n0 * 100, color=COL[k], lw=2, label=f'groups paced by {"a child" if k == "child" else "an adult" if k == "adult" else "an elderly member"} ({n0:,.0f})')
    a.set(xlabel='Minutes after the alarm', ylabel='% of that pace class still inside', xlim=(0, None), ylim=(0, 102)); a.legend(fontsize=8, frameon=False)
    style(a, 'Groups and ages run, all five exits: who is left behind')
    a = ax[2]
    for run in ('normal', 'groups'):
        b = summ[(summ.run == run) & (summ.exits_open <= 5)].sort_values('minutes_to_all_out').groupby('exits_open').head(1).sort_values('exits_open')
        a.plot(b.exits_open, b.minutes_to_all_out, color=COL[run], lw=2, marker='o', ms=7, mec='white', label='no groups' if run == 'normal' else 'groups and ages')
        for r in b.itertuples(): a.annotate(f'{r.minutes_to_all_out:g}', (r.exits_open, r.minutes_to_all_out), xytext=(0, 7 if run == 'groups' else -13), textcoords='offset points', ha='center', fontsize=8, color='#333333')
    a.set(xlabel='E1-E5 open (best placement; normal exit and sheds entry gate always open)', ylabel='Minutes until everyone is out', xticks=range(6), ylim=(0, None)); a.legend(fontsize=8, frameon=False)
    style(a, 'Time to empty the route, best plan for each number of exits')
    fig.suptitle(f'Emergency evacuation at {alarm}: with and without group dynamics and age groups', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, .94]); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--date', default='2026-12-11'); ap.add_argument('--warmup', type=int, help='days simulated before --date; default: from the first day of the twin plan (28 Nov), as in the twin, so the backlog builds up the same way; 3 with --demand ttd')
    ap.add_argument('--alarm', help='HH:MM of the evacuation; default the busiest 15-minute mark of the day (run without groups)')
    ap.add_argument('--fast', action='store_true', help='simple walking times instead of layout distances (faster, walking matters less)')
    ap.add_argument('--seed', type=int, default=42); ap.add_argument('--out', type=Path, default=Path('group_results'))
    ap.add_argument('--set', nargs='*', default=[], help='override temple_des CONFIG for the groups run, e.g. group_size_decay=5')
    ap.add_argument('--demand', choices=['twin', 'ttd'], default='twin', help="twin: the twin's daily demand plan and calibration (twin/data/demand_plan.csv, "
                    "--darshan-rate, --latent), so the run matches the player; ttd: temple_des defaults (TTD weekday x month averages)")
    ap.add_argument('--darshan-rate', type=float, help="darshans/h for every day (default: the twin's, twin/data/index.json)"); ap.add_argument('--latent', type=float, help="arrivals = count x this (default: the twin's)")
    a = ap.parse_args(); sets = {k: json.loads(v) for k, v in (kv.split('=', 1) for kv in a.set)}
    alarm_s = None
    if a.alarm: hh, mm = map(int, a.alarm.split(':')); alarm_s = hh * 3600 + mm * 60
    net = EV.network(); a.out.mkdir(parents=True, exist_ok=True)
    if 'age_speed' in sets: EV.EVAC['pace'] = [sets['age_speed'][k] for k in AGES]; net = EV.network()
    twin = None; tcfg = json.loads((HERE / 'twin' / 'data' / 'index.json').read_text())['config'] if (HERE / 'twin' / 'data' / 'index.json').exists() else {}
    a.darshan_rate = a.darshan_rate or tcfg.get('darshan_rate', 3400); a.latent = a.latent or tcfg.get('latent_demand', 1.02)
    f = HERE / 'twin' / 'data' / 'demand_plan.csv'; plan = pd.read_csv(f) if a.demand == 'twin' and f.exists() else None
    if a.warmup is None: a.warmup = (date.fromisoformat(a.date) - date.fromisoformat(plan.date.min())).days if plan is not None and a.date in set(plan.date) else td.CONFIG['warmup_days']
    if a.demand == 'twin':
        need = [(date.fromisoformat(a.date) - timedelta(days=k)).isoformat() for k in range(a.warmup + 1)]
        if plan is not None and set(need) <= set(plan.date): twin = dict(plan=dict(zip(plan.date, plan.pilgrims.astype(float))), rate=a.darshan_rate, latent=a.latent)
        else: print(f'{a.date} and its warm-up days are not all in {f.name}: using temple_des defaults (TTD weekday x month averages)', flush=True)
    print(f'Group dynamics on {a.date}: two simulations with the same seed ...', flush=True)
    Rn = run(False, a.date, a.warmup, a.fast, {}, net, alarm_s, a.seed, twin)
    Rg = run(True, a.date, a.warmup, a.fast, sets, net, alarm_s, a.seed, twin)
    # ---- normal
    tab = by_age(Rn, Rg); tab.to_csv(a.out / 'by_age.csv', index=False); hourly(Rn, Rg).to_csv(a.out / 'hourly.csv', index=False)
    cmp_ = pd.DataFrame([dict(run=n, arrivals=int((~R['people'].balked).sum()), turned_away=int(R['people'].balked.sum()), darshans=int(R['series'].darshans.sum()),
                              free_wait_h_median=round(R['people'][~R['people'].balked & R['people'].walkin].wait_h.median(), 2),
                              walking_min_median=round(R['people'][~R['people'].balked].walk_min.median(), 1), outside_line_max=int(R['series'].outside_line.max()),
                              compartments_max=int(R['series'].compartments.max()), regrouping_mean=round(R['series'].regroup.mean(), 1))
                         for n, R in (('normal', Rn), ('groups and ages', Rg))])
    cmp_.to_csv(a.out / 'compare.csv', index=False)
    pd.set_option('display.width', 220); print(cmp_.to_string(index=False)); print(tab.to_string(index=False), flush=True)
    plot_normal(Rn, Rg, a.date, a.out / 'normal.png')
    # ---- emergency
    if alarm_s is None: alarm_s = max(Rn['snaps'], key=lambda t: Rn['snaps'][t][0].sum())
    when = f'{a.date} {alarm_s // 3600:02d}:{alarm_s % 3600 // 60:02d}'
    ids = list(TL.EMERGENCY_EXITS); plans = [list(cmb) for k in range(len(ids) + 1) for cmb in itertools.combinations(ids, k)]
    ALL = ids + [g['id'] for g in TL.optimised_gates()]
    if len(ALL) > len(ids): plans.append(ALL)   # E1-E5 + the optimised gates A1.. B1..
    rows, series = [], {}
    for run_, R in (('normal', Rn), ('groups', Rg)):
        n0, off = R['snaps'][alarm_s]; N0 = n0.sum()
        print(f'{when}, {run_}: {N0:,.0f} inside the route ({off:,} walking on open roads not counted); evacuating with {len(plans)} exit plans ...', flush=True)
        summ, ts, ser = EV.study(net, n0 if len(n0) > 1 else n0[0], plans)
        summ.insert(0, 'run', run_); rows.append(summ)
        for k, s in ser.items(): series[(run_, k)] = s
    summ = pd.concat(rows); summ.to_csv(a.out / 'emergency_summary.csv', index=False)
    step = EV.EVAC['record_s']; grid = np.arange(0, max(s.time_s.iloc[-1] for s in series.values()) + step, step)   # pilgrims inside every 10 s, every run and plan
    pd.DataFrame({'time_s': grid, **{f'{r}: {k}': np.interp(grid, s.time_s, s.inside, right=0).round(1) for (r, k), s in series.items()}}).to_csv(a.out / 'emergency_timeseries.csv', index=False)
    best = summ.sort_values('minutes_to_all_out').groupby(['run', 'exits_open']).head(1).sort_values(['run', 'exits_open'])
    cols = ['run', 'exits_open', 'plan', 'start_inside', 'minutes_to_50pct', 'minutes_to_95pct', 'minutes_to_all_out'] + [c for c in summ.columns if c.endswith('_paced')]
    print(best[cols].to_string(index=False))
    plot_emergency(summ, series, None, when, a.out / 'emergency.png')
    (a.out / 'config.json').write_text(json.dumps(dict(date=a.date, warmup_days=a.warmup, alarm=when, fast=a.fast, seed=a.seed, groups_overrides=sets,
                                                       demand='twin demand plan, %g darshans/h, latent %g' % (a.darshan_rate, a.latent) if twin else 'temple_des defaults',
                                                       groups={k: td.CONFIG[k] for k in ('group_size', 'group_size_decay', 'age_shares', 'age_speed', 'group_regroup')}, evac=EV.EVAC), indent=2))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
