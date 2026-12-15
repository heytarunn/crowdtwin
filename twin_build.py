"""Multi-day Tirumala digital twin, 1-15 December 2026. Builds the data that twin/index.html plays.

What it does
  1. DATA   TTD daily darshan counts (news.tirumala.org, parsed by the TTDHistoricData project) are fetched from
            GitHub into data/ttd_darshan_daily.csv. Your own timestamped observations (daily counts, live-status
            bulletins) go in observations_dec2026.csv. A day with a TTD count is replayed; a day without one gets a
            forecast: the same weekday one and two years earlier, scaled by the year-on-year growth.
  2. DES    ONE continuous run of temple_des.py from 28 Nov (3 warm-up days) to 15 Dec on the walled-channel layout,
            with walking times from pedestrians.py. Darshan runs round the clock (closed 00-03 h), so pilgrims still
            in the outside line, the compartments or the darshan line at midnight carry over to the next day (backlog).
  3. FORECAST Every 5 minutes, a 30-minute-ahead forecast (300 Monte Carlo runs of a reduced queue model started from
            the twin's state, or from a bulletin when one is fresh): outside line, compartments, darshan lines and
            darshans, with 10-90 % ranges. Its error is scored against what the DES then did, next to a
            "no change" (persistence) baseline.
  4. EXPORT twin/data/index.json (layout, 15-day summary, forecast skill) and twin/data/day_YYYY-MM-DD.json (per-minute
            state, every walk of 1 in --sample pilgrims, forecasts, bulletins). Open twin/index.html via a local web
            server:  python -m http.server -d twin 8000   then http://localhost:8000/twin

  python twin_build.py                     # 1-15 Dec 2026, ~20 minutes
  python twin_build.py --refresh           # re-download the TTD counts first
  python twin_build.py --first 2026-12-01 --last 2026-12-15 --sample 10
"""
import argparse, json, math, pickle, urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path
import numpy as np, pandas as pd
import temple_des as td
import tirumala_layout as TL
from pedestrians import Geometry, SPEED, STATION_Q, OUT_ABREAST, OUT_ROW, LINE_ABREAST, LINE_ROW
import evacuation as EV

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'; OUT = HERE / 'twin' / 'data'
TTD_URL = 'https://raw.githubusercontent.com/shravancreddy/TTDHistoricData/main/darshan_daily.csv'
ROOM_CAP = 450


# ---------------------------------------------------------------- 1. data
def load_history(refresh=False):
    f = DATA / 'ttd_darshan_daily.csv'
    if refresh or not f.exists():
        DATA.mkdir(exist_ok=True); urllib.request.urlretrieve(TTD_URL, f)
    d = pd.read_csv(f, encoding='utf-8-sig', parse_dates=['darshan_date'])
    return d.drop_duplicates('darshan_date').set_index('darshan_date').sort_index()


def load_observations(path):
    if not path.exists(): return {}, []
    o = pd.read_csv(path)
    daily = {pd.Timestamp(r.timestamp_ist).date().isoformat(): float(r.daily_darshans) for r in o.itertuples() if r.kind == 'daily' and pd.notna(r.daily_darshans)}
    bulletins = [dict(time=str(r.timestamp_ist), source=r.source, inside=None if pd.isna(r.pilgrims_in_compartments) else int(r.pilgrims_in_compartments),
                      compartments=None if pd.isna(r.active_compartments) else int(r.active_compartments),
                      outside_comp=None if pd.isna(r.outside_line_compartments) else float(r.outside_line_compartments),
                      wait_low=None if pd.isna(r.wait_h_low) else float(r.wait_h_low), wait_high=None if pd.isna(r.wait_h_high) else float(r.wait_h_high),
                      note='' if pd.isna(r.note) else str(r.note)) for r in o.itertuples() if r.kind == 'bulletin']
    return daily, bulletins


def demand_plan(hist, daily_obs, first, last):
    """Pilgrims (TTD darshan count) per day: a TTD count when there is one, otherwise a forecast."""
    p = hist.pilgrims.dropna(); y = last.year
    g = p[f'{y}-01-01':f'{y}-08-31'].mean() / p[f'{y - 1}-01-01':f'{y - 1}-08-31'].mean()
    rows, d = [], first
    while d <= last:
        ts = pd.Timestamp(d); hol = hist.festival_name.get(ts) if 'festival_name' in hist else None
        if d.isoformat() in daily_obs: rows.append(dict(date=d.isoformat(), pilgrims=daily_obs[d.isoformat()], source='TTD count (observations file)'))
        elif ts in p.index: rows.append(dict(date=d.isoformat(), pilgrims=float(p[ts]), source='TTD count'))
        else:
            vals, used = [], []
            for k in (1, 2):
                v = p.get(ts - pd.Timedelta(days=364 * k))
                if v is None or np.isnan(v):   # that day missing: average the same weekday a week either side
                    nb = [p.get(ts - pd.Timedelta(days=364 * k + o)) for o in (-7, 7)]; nb = [x for x in nb if x is not None and not np.isnan(x)]
                    v = float(np.mean(nb)) if nb else None
                if v is not None: vals.append(v * g ** k); used.append(str((ts - pd.Timedelta(days=364 * k)).date()))
            rows.append(dict(date=d.isoformat(), pilgrims=round(float(np.mean(vals))), source=f"forecast: same weekday on {' and '.join(used)} x {g:.3f} growth per year"))
        d += timedelta(days=1)
    return pd.DataFrame(rows), g


# ---------------------------------------------------------------- 2. one continuous DES run
def run_des(plan, sample, seed, rate=None, latent=None, groups=False):
    topo = json.loads((HERE / 'Tirumala_Layout_31_Compartments.scenario').read_text())['scenario']['topography']
    G = Geometry(topo); nd = len(plan); M = nd * 1440
    speed, cur, legs, paths, pid = {}, {}, [], [], {}
    inH, inF, inP = (np.zeros(M + 1440, np.int32) for _ in range(3)); Tdiff = np.zeros(M + 1440, np.int32); room_walk = []
    rec = {k: np.zeros(M, np.int32) for k in ['H', 'F', 'P', 'q1000', 'q1001', 'q1002', 'q1300', 'b1000', 'b1001', 'b1002', 'b1200', 'b1300', 'walking']}
    rooms = np.zeros((M, 31), np.int16); vleg = set()
    MIX = ['H', 'F', 'P', 'C']   # groups: per-minute children / elderly by age, and by the pace their group walks at
    mix = {f'{k}_{x}': np.zeros(M, np.int32) for k in MIX for x in ('child', 'old', 'pchild', 'pold')} if groups else {}
    if groups: rec['regroup'] = np.zeros(M, np.int32)
    sampled = (lambda p: G.live['grp'][p] % sample == 0) if groups else (lambda p: p % sample == 0)   # groups: draw whole groups

    def register(pl):
        key = (tuple(np.round(pl.p * 2).astype(int).ravel()), tuple(np.round(pl.amp, 1)))
        if key not in pid: pid[key] = len(paths); paths.append(dict(p=[v / 2 for v in key[0]], a=list(key[1])))
        return pid[key]

    def travel_time(p, j, route, src, room, rng):
        if groups:   # one adult speed per group, times the pace of its slowest member
            k = -1 - int(G.live['grp'][p])
            if k not in speed: speed[k] = float(np.clip(rng.normal(SPEED, .15), .8, 1.4))
            v = speed[k] * G.live['pace'][p]
        else:
            if p not in speed: speed[p] = float(np.clip(rng.normal(SPEED, .15), .8, 1.4))
            v = speed[p]
        pl = G.leg(j, route, src, room)
        if room == 'vqc1': vleg.add(p)   # this walk is from a VQC-I hall to the pre-registered line
        if sampled(p): cur[p] = register(pl)
        return pl.len / v + 5

    def leg_cb(p, j, t0, t1):
        S = G.live; dest = S['routes'][p][j]; pre = bool(S['prereg'][p]); m1 = int(t1 // 60)
        if dest == 'room': inH[m1] += 1
        elif dest == 1200:
            if pre and S.get('vqc1_halls') and p not in vleg: pass   # walking into VQC-I: they join the line later, from a hall
            else: (inP if pre else inF)[m1] += 1
            vleg.discard(p)
            if not pre: Tdiff[int(t0 // 60)] += 1; Tdiff[m1] -= 1; room_walk.append(t1 - t0)
        if sampled(p): legs.append((t0, t1, cur[p], int(pre), p))

    def frame(t, S):
        m = int(round(t / 60))
        if m >= M: return
        rec['H'][m] = len(S['holding']); rec['F'][m] = len(S['q'][1200]); rec['P'][m] = len(S['q_pre']); rec['walking'][m] = len(S['walking'])
        for i in (1000, 1001, 1002, 1300): rec[f'q{i}'][m] = len(S['q'][i])
        sv = np.bincount(np.fromiter(S['serving'].values(), int), minlength=1301)
        for i in (1000, 1001, 1002, 1200, 1300): rec[f'b{i}'][m] = sv[i]
        rooms[m] = [len(S['rooms'][i]) for i in G.rooms]
        if groups:
            rec['regroup'][m] = sum(map(len, S['held'].values()))
            for k, seq in (('H', S['holding']), ('F', S['q'][1200]), ('P', S['q_pre']), ('C', [x for i in G.rooms for x in S['rooms'][i]])):
                ids = np.fromiter((x[0] for x in seq), np.int64, len(seq)); a = np.bincount(S['age'][ids], minlength=3); pc = np.bincount(S['pace_cls'][ids], minlength=3)
                mix[f'{k}_child'][m], mix[f'{k}_old'][m], mix[f'{k}_pchild'][m], mix[f'{k}_pold'][m] = a[0], a[2], pc[0], pc[2]

    c = json.loads(json.dumps(td.CONFIG)); c['servers'] = {int(k): v for k, v in c['servers'].items()}
    if rate: c.update(darshan_rate=rate, darshan_rate_by_month={})   # one rate for every day (see --darshan-rate)
    if latent: c['latent_demand'] = latent
    if groups: c['groups'] = True
    c.update(start_date=plan.date.iloc[0], days=nd, seed=seed, sample_seconds=60, _travel_time=travel_time, _leg_cb=leg_cb,
             _state_cb=lambda S: setattr(G, 'live', S), _frame_cb=frame, _frame_seconds=60, _frame_start=0, _frame_end=nd * 86400 - 60)
    replay = dict(zip(plan.date, plan.pilgrims.astype(float)))
    print(f'simulating {plan.date.iloc[0]} to {plan.date.iloc[-1]} in one continuous run ...', flush=True)
    h, stats, rs, summary, people = td.simulate(topo, c, replay)
    T = np.cumsum(Tdiff)[:M]
    out = dict(G=G, topo=topo, rec=rec, rooms=rooms, inH=inH[:M], inF=inF[:M], inP=inP[:M], T=T, legs=legs, paths=paths,
               people=people, hist=h, cfg=c, room_walk=np.array(room_walk))
    if groups:
        g = people.group.values; out.update(mix=mix, walk_speed=np.array([speed.get(-1 - x, np.nan) for x in g]) * people.pace.values)
    return out


# ---------------------------------------------------------------- 3. 30-minute forecast
def darshan_rate(c, day):
    return (c.get('darshan_rate_by_month') or {}).get(f'{day.month:02d}', c['darshan_rate'])


def forecasts(R, plan, bulletins, every=5, horizon=30, reps=300, seed=7):
    """Monte Carlo of a reduced queue model, started from the twin's state at each origin minute."""
    c = R['cfg']; rec = R['rec']; C_all = R['rooms'].sum(axis=1).astype(float); M = len(C_all)
    prof = np.array(c['hourly_profile'], float); prof /= prof.mean()
    d0 = date.fromisoformat(plan.date.iloc[0]); rng = np.random.default_rng(seed)
    walk_lo, walk_hi = np.percentile(R['room_walk'], [10, 90]) / 60 if len(R['room_walk']) else (6, 14)
    bl = []
    for b in bulletins:
        m = int((datetime.fromisoformat(b['time']) - datetime.combine(d0, datetime.min.time())).total_seconds() // 60)
        if 0 <= m < M: bl.append((m, b))
    out = {}; H_ = rec['H'].astype(float); F_ = rec['F'].astype(float); P_ = rec['P'].astype(float); T_ = R['T'].astype(float)
    cap = 31 * ROOM_CAP; buf = c['release_buffer']; share = c['prereg_share_when_both']
    for m in range(60, M - 1, every):
        hr = lambda k: ((m + k) // 60) % 24
        H = np.full(reps, H_[m]); C = np.full(reps, C_all[m]); F = np.full(reps, F_[m]); P = np.full(reps, P_[m]); synced = None
        for mb, b in bl:   # state reconciliation: a bulletin from the last 30 minutes overrides what it measured
            if 0 <= m - mb < 30:
                if b['inside'] is not None: C[:] = b['inside']
                if b['outside_comp'] is not None: H[:] = b['outside_comp'] * ROOM_CAP
                synced = b['time']
        pipe = np.zeros((reps, horizon + 20))       # walkers from released compartments, by arrival minute at the free line
        k_end = max(1, int(round(walk_hi)))
        pipe[:, :k_end] += T_[m] / k_end
        base = prof[[hr(-k) for k in range(1, 61)]].mean()
        # rates from the last hour, adjusted by the hour-of-day profile; each run draws its own rate error (+-25 %)
        lamH = R['inH'][m - 60:m].mean() / base * np.exp(rng.normal(0, .25, reps)); lamP = R['inP'][m - 60:m].mean() / base * np.exp(rng.normal(0, .3, reps))
        mu = darshan_rate(c, d0 + timedelta(minutes=m)) / 60 * np.exp(rng.normal(0, .04, reps))
        served = np.zeros(reps); arrived = np.zeros(reps); res = []
        for k in range(1, horizon + 1):
            a = rng.poisson(lamH * prof[hr(k)], reps); H += a; arrived += a; P += rng.poisson(lamP * prof[hr(k)], reps)
            adm = np.minimum(H, np.maximum(cap - C, 0)); H -= adm; C += adm
            F += pipe[:, k - 1]
            if not any(lo <= hr(k) < hi for lo, hi in c['darshan_closed']):
                both = (F > 0) & (P > 0)   # the two lines share the darshan counters when both have people
                sF = np.minimum(rng.poisson(mu * np.where(both, 1 - share, 1.0)), F)
                sP = np.minimum(rng.poisson(mu * np.where(both, share, 1.0)), P)
                F -= sF; P -= sP; served += sF + sP
            if k % 2 == 0:   # release check every 2 minutes, as in the DES
                transit = pipe[:, k:].sum(axis=1)
                rel = np.where((transit + F < buf) & (C > 0), np.minimum(C, ROOM_CAP), 0); C -= rel
                sh = rng.integers(-2, 3, reps)   # walk time from the compartments varies by run
                for r in np.flatnonzero(rel):
                    lo, hi = max(k + 1, k + int(walk_lo) + sh[r]), k + int(math.ceil(walk_hi)) + sh[r]; pipe[r, lo:hi] += rel[r] / max(1, hi - lo)
            if k % 5 == 0:
                res.append([np.percentile(x, [10, 50, 90]).round().astype(int).tolist() for x in (H, C, F, P, served, arrived)])
        out[m] = dict(q=res, synced=synced)
    return out


def skill(R, F, horizon=30):
    C = R['rooms'].sum(axis=1); rec = R['rec']; s = {}
    for name, k, act in [('outside line', 0, rec['H']), ('in compartments', 1, C), ('free darshan line', 2, rec['F'])]:
        e_f, e_p, inside = [], [], 0
        for m, f in F.items():
            if m + horizon >= len(act) or f['synced']: continue
            lo, med, hi = f['q'][-1][k]; a = act[m + horizon]
            e_f.append(abs(med - a)); e_p.append(abs(act[m] - a)); inside += lo <= a <= hi
        s[name] = dict(mae_forecast=round(float(np.mean(e_f))), mae_no_change=round(float(np.mean(e_p))), share_in_80pct_range=round(inside / len(e_f), 3), origins=len(e_f))
    return s


# ---------------------------------------------------------------- 4. export
def export(R, plan, F, bulletins, sk, growth, first_shown, sample, history_end=''):
    OUT.mkdir(parents=True, exist_ok=True)
    G, rec, people, c = R['G'], R['rec'], R['people'], R['cfg']; d0 = date.fromisoformat(plan.date.iloc[0]); M = len(rec['H'])
    C = R['rooms'].sum(axis=1)
    legs = np.array([l[:4] for l in R['legs']], float); lat = np.array([((l[4] * 2654435761) >> 7) % 17 - 8 for l in R['legs']], int)
    groups = 'mix' in R
    if groups:   # each walk's own age, its group's pace class and its place in the group (0 = first member)
        AG = {'child': 0, 'adult': 1, 'elderly': 2}; lp = np.array([l[4] for l in R['legs']], int)
        g_age = people.age.map(AG).values.astype(int); g_pc = people.pace_class.map(AG).values.astype(int)
        g_gi = (people.pilgrim_id - people.groupby('group').pilgrim_id.transform('min')).values.astype(int)
    ent = people.entry_s.values; dar = people.darshan_s.values; walk = people.walkin.values; bal = people.balked.values; ton = people.tonsure.values
    days = []
    for k, row in plan.iterrows():
        day = date.fromisoformat(row.date); t0 = k * 86400; m0 = k * 1440; sl = slice(m0, m0 + 1440)
        inday = (ent >= t0) & (ent < t0 + 86400); ok = inday & ~bal; wd = (dar - ent) / 3600
        dmask = (dar >= t0) & (dar < t0 + 86400)
        s = dict(date=row.date, dow=day.strftime('%a'), demand_source=row.source, ttd_pilgrims=int(row.pilgrims),
                 arrivals=int(ok.sum()), turned_away=int((inday & bal).sum()), darshans=int(dmask.sum()), tonsures=int((ok & ton).sum()),
                 free_wait_p50_h=round(float(np.nanmedian(wd[ok & walk])), 1), prereg_wait_p50_h=round(float(np.nanmedian(wd[ok & ~walk])), 1),
                 backlog_start=dict(outside=int(rec['H'][m0]), compartments=int(C[m0]), free_line=int(rec['F'][m0]), prereg_line=int(rec['P'][m0])),
                 backlog_end=dict(outside=int(rec['H'][min(m0 + 1439, M - 1)]), compartments=int(C[min(m0 + 1439, M - 1)]), free_line=int(rec['F'][min(m0 + 1439, M - 1)]), prereg_line=int(rec['P'][min(m0 + 1439, M - 1)])),
                 carried_in=int(((ent < t0) & ~bal & ((dar >= t0) | np.isnan(dar))).sum()))
        s['warmup'] = row.date < first_shown
        if groups:
            P = people[inday]; gs = P.groupby('group').size(); Pw = P[ok[inday] & P.walkin.values]
            s.update(groups=int(len(gs)), mean_group_size=round(float(gs.mean()), 2), group_sizes={str(k): int(v) for k, v in gs.value_counts().sort_index().items()},
                     ages={a: int((P.age == a).sum()) for a in AG}, pace_classes={a: int((P.pace_class == a).sum()) for a in AG},
                     free_wait_p50_h_by_age={a: round(float(np.nanmedian((Pw.darshan_s - Pw.entry_s)[Pw.age == a] / 3600)), 1) for a in AG},
                     walk_speed_by_age={a: round(float(np.nanmean(R['walk_speed'][P.index.values][(P.age == a).values])), 2) for a in AG})
        days.append(s)
        if s['warmup']: continue
        sel = (legs[:, 1] > t0) & (legs[:, 0] < t0 + 86400) if len(legs) else np.zeros(0, bool)
        L = legs[sel]; used = sorted(set(L[:, 2].astype(int))); remap = {p: i for i, p in enumerate(used)}
        series = {k2: v[sl].tolist() for k2, v in rec.items()}
        series.update(C=C[sl].tolist(), T=R['T'][sl].tolist(), inH=R['inH'][sl].tolist(), inF=R['inF'][sl].tolist(), inP=R['inP'][sl].tolist(),
                      arrivals=np.bincount(((ent[ok] - t0) // 60).astype(int), minlength=1440)[:1440].tolist(),
                      darshans=np.bincount(((dar[dmask] - t0) // 60).astype(int), minlength=1440)[:1440].tolist(),
                      posted_wait_h=np.interp(np.arange(1440) * 60 + t0, R['hist'].time_s, R['hist'].posted_wait_h).round(2).tolist())
        if groups: series.update({k2: v[sl].tolist() for k2, v in R['mix'].items()})
        fc = {str(m - m0): f for m, f in F.items() if m0 <= m < m0 + 1440}
        bl = [b for b in bulletins if b['time'][:10] == row.date]
        doc = dict(date=row.date, summary=s, series=series, rooms=R['rooms'][sl].T.tolist(), forecast=fc, forecast_every=5, bulletins=bl,
                   legs=dict(t0=(L[:, 0] - t0).round().astype(int).tolist(), t1=(L[:, 1] - t0).round().astype(int).tolist(),
                             path=[remap[int(x)] for x in L[:, 2]], pre=L[:, 3].astype(int).tolist(), lat=lat[sel].tolist()),
                   paths=[R['paths'][p] for p in used])
        if groups: pl_ = lp[sel]; doc['legs'].update(age=g_age[pl_].tolist(), pace=g_pc[pl_].tolist(), gi=g_gi[pl_].tolist())
        (OUT / f'day_{row.date}.json').write_text(json.dumps(doc, separators=(',', ':')))
        print(f"  {row.date}: {s['arrivals']:,} arrivals, {s['darshans']:,} darshans, free wait {s['free_wait_p50_h']} h, {len(L):,} walks drawn", flush=True)
    topo = R['topo']
    layout = dict(bounds=TL.LAYOUT['bounds'], walls=[[o['shape'][k] for k in ('x', 'y', 'width', 'height')] for o in topo['obstacles']],
                  floors=[[m['shape'][k] for k in ('x', 'y', 'width', 'height')] for m in topo['measurementAreas'] if m['name'].startswith('Channel')],
                  halls=[[m['shape'][k] for k in ('x', 'y', 'width', 'height')] for m in topo['measurementAreas'] if m['name'].startswith('VQC-I')],
                  rooms=[[G.room_area[i][k] for k in ('x', 'y', 'width', 'height')] for i in G.rooms],
                  stations={str(i): [G.st_rect[i][k] for k in ('x', 'y', 'width', 'height')] for i in G.st_rect},
                  sanctum=[703, 479, 2, 2], sources={x['name']: [x['shape'][k] for k in ('x', 'y', 'width', 'height')] for x in topo['sources']},
                  outside_queue=TL.OUTSIDE_QUEUE, free_lane=TL.FREE_LANE, pre_lane=TL.PRE_LANE, station_queues={str(i): v for i, v in STATION_Q.items()},
                  out_abreast=OUT_ABREAST, out_row=OUT_ROW, line_abreast=LINE_ABREAST, line_row=LINE_ROW, room_capacity=ROOM_CAP,
                  labels={'Outside line (north road)': (760, 1092), 'Narayanagiri sheds': (1195, 950), 'VQC-II (31 compartments)': (1065, 735), 'Temple': (720, 545),
                          'VQC-I halls': (560, 340), 'Kalyanakatta': (1010, 355), 'Laddu': (840, 600), 'Token + security': (1262, 880), 'RTC bus stand': (1360, 650),
                          'ATC parking': (345, 925), 'Footpaths': (1360, 290), 'Cottages': (1010, 95), 'Exit': (900, 520)})
    layout['evacuation'] = EV.network()   # emergency exits, optimised gates and the evacuation model's network (twin/index.html)
    idx = dict(title='Tirumala pilgrim-flow digital twin', first=first_shown, history_end=history_end, built=datetime.now().strftime('%Y-%m-%d %H:%M'), sample=sample,
               growth=round(growth, 3), days=days, layout=layout, skill=sk, config=dict(darshan_rate=c['darshan_rate'], darshan_rate_by_month=c['darshan_rate_by_month'],
               latent_demand=c['latent_demand'], walkin_share=c['walkin_share'], release_buffer=c['release_buffer'], darshan_closed=c['darshan_closed'], room_capacity_total=c['room_capacity_total']))
    if groups:
        cg = R['cfg']; idx.update(groups=dict(group_size=cg['group_size'], group_size_decay=cg['group_size_decay'], age_shares=cg['age_shares'], age_speed=cg['age_speed']))
    (OUT / 'index.json').write_text(json.dumps(idx, separators=(',', ':')))
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--first', default='2026-12-01'); ap.add_argument('--last', default='2026-12-15')
    ap.add_argument('--warmup', type=int, default=td.CONFIG['warmup_days']); ap.add_argument('--sample', type=int, default=10, help='draw the walks of 1 in n pilgrims')
    ap.add_argument('--seed', type=int, default=42); ap.add_argument('--refresh', action='store_true', help='re-download the TTD daily counts')
    ap.add_argument('--darshan-rate', type=float, default=3400, help='darshans per hour for every day (fitted for 1-15 Dec 2026, see README)')
    ap.add_argument('--latent', type=float, default=1.02, help='arrivals = TTD count x this (fitted for 1-15 Dec 2026; 1.16 in the saturated July 2026 fit)')
    ap.add_argument('--reuse', action='store_true', help='skip the DES and reuse data/twin_run.pkl from the last run (to re-do forecasts and export)')
    ap.add_argument('--observations', type=Path, default=HERE / 'observations_dec2026.csv')
    ap.add_argument('--groups', action='store_true', help='group dynamics and age groups (temple_des CONFIG groups=True); writes twin/data_groups/ for the player\'s toggle')
    a = ap.parse_args()
    global OUT
    if a.groups: OUT = HERE / 'twin' / 'data_groups'
    first, last = date.fromisoformat(a.first), date.fromisoformat(a.last)
    hist = load_history(a.refresh); daily_obs, bulletins = load_observations(a.observations)
    plan, g = demand_plan(hist, daily_obs, first - timedelta(days=a.warmup), last)
    print(plan.to_string(index=False)); print(f'TTD history ends {hist.index.max().date()}; year-on-year growth {g:.3f}', flush=True)
    cache = DATA / ('twin_run_groups.pkl' if a.groups else 'twin_run.pkl')
    if a.reuse and cache.exists():
        R = pickle.loads(cache.read_bytes()); topo = json.loads((HERE / 'Tirumala_Layout_31_Compartments.scenario').read_text())['scenario']['topography']
        R.update(topo=topo, G=Geometry(topo))
    else:
        R = run_des(plan, a.sample, a.seed, a.darshan_rate, a.latent, a.groups)
        R['cfg'] = {k: v for k, v in R['cfg'].items() if not k.startswith('_')}   # drop the callbacks
        try: cache.write_bytes(pickle.dumps({k: v for k, v in R.items() if k not in ('G', 'topo')}))
        except Exception as e: print('could not cache the run:', e)
    print('forecasting ...', flush=True); F = forecasts(R, plan, bulletins); sk = skill(R, F)
    print('30-minute forecast error (mean absolute, pilgrims):', json.dumps(sk), flush=True)
    export(R, plan, F, bulletins, sk, g, first.isoformat(), a.sample, hist.index.max().strftime('%d %b %Y'))
    plan.to_csv(OUT / 'demand_plan.csv', index=False); print('wrote', OUT)


if __name__ == '__main__':
    main()
