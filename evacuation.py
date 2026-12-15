"""Emergency evacuation of the enclosed pilgrim route, with emergency gates that can be opened or closed.

The route is the Narayanagiri sheds (from their entry gate to the head of the outside line at the compartments), the
31 VQC-II compartments and their corridor, the free-darshan corridor and bridge, the VQC-I / token corridor, the temple
lanes, the exit lane and the laddu counters (tirumala_layout.EVAC_NETWORK). Two ways out are always open: the normal
exit (Akhilandam, 1400) and the sheds entry gate. On top of them:
  * E1-E5, the hand-placed emergency exits (tirumala_layout.EMERGENCY_EXITS);
  * A1.. and B1.., the gates chosen by optimise_gates.py (optimised_gates.json), if it has been run;
  * any candidate position (tirumala_layout.gate_candidates) or, in the player, any point clicked on the route.
When the alarm sounds, entry is closed. The outside line on the North road, the roadside counter queues and the VQC-I
halls are not part of the route: the road has an open footway beside the line, and VQC-I is its own building.

Model: a cell-transmission model for pedestrians. The walkable lines are cut into cells of at most 5 m (every exit and
candidate position is a cell boundary). Pilgrims use all open gates: at the alarm the people in each cell are shared
between gates by the time to get out through each one (the walk, plus the longer of the queue at its door and the most
crowded corridor cell on the way), settled by 30 rounds of successive averages (EVAC choice_rounds; 0 = everyone to the
nearest gate). Each person keeps that gate and its shortest path, so when gate 1 is crowded some of those behind it walk
on to gate 2. People walking opposite ways between two cells pass each other. Each second a cell
passes on at most  min(people x free speed / cell length,  width x max specific flow)  and takes in at most
min(width x max specific flow,  free space x backward wave speed / cell length); when several cells feed one, the space is
shared in proportion to what each wants to send. Compartments empty through their 3 m door and the laddu hall through a
6 m door; a gate passes door width x max specific flow. Defaults (EVAC, ASSUMPTIONS from pedestrian-engineering practice):
free speed 1.2 m/s, max specific flow 1.3 persons per metre per second, jam density 5.4 persons/m2. Groups variant: three
pace classes (groups paced by a child, an adult, an elderly member) with their own free speed; when a flow limit binds,
all classes are slowed together.

The starting state is the twin at a chosen moment (twin/data*/day_*.json): the outside line packed from its head
(8 abreast, a row every 0.6 m), the compartments, the darshan lines, the laddu counters and the walkers on the route.
--full fills the sheds and all compartments (design case). twin/index.html runs the same model in the browser.

  python evacuation.py                          # 11 Dec 2026 at its busiest minute, every combination of E1-E5 (32 plans)
  python evacuation.py --date 2026-12-05 --time 14:30
  python evacuation.py --counts 2 3             # only the plans with 2 or 3 of E1-E5 open
  python evacuation.py --exits E1 E3 E4         # one plan
  python evacuation.py --plus A1 A2 A3 B1 B2    # optimised gates open in every plan
  python evacuation.py --full                   # design case: sheds and all 31 compartments full
  python evacuation.py --groups                 # the groups-and-ages twin (twin/data_groups)
  python evacuation.py --patch-twin             # add the gates to twin/data*/index.json without re-simulating

Writes (to --out, default evac_results/): timeseries.csv (pilgrims still inside every 10 s, one column per plan),
summary.csv (times to clear 50/90/95/100 %, mean time out, people through each gate), evacuation.png, config.json.
"""
import argparse, itertools, json, math
from pathlib import Path
import numpy as np, pandas as pd
import tirumala_layout as TL

HERE = Path(__file__).resolve().parent
TWIN = HERE / 'twin' / 'data'
EVAC = dict(speed=1.2, q_max=1.3, rho_jam=5.4, dt=1.0, response_s=0.0, cell_len=5.0, room_door=3.0, laddu_door=6.0,
            tol=1.0, max_s=4 * 3600, record_s=10,
            choice_rounds=30,         # gate choice at the alarm: rounds of successive averages; 0 = everyone to the nearest gate
            pace=[0.80, 1.0, 0.70])   # groups variant: free speed of groups paced by a child, an adult, an elderly member (temple_des age_speed)
PACES = ['child', 'adult', 'elderly']   # class order when the groups variant is on (same codes as temple_des AGES)
LINE_ROW, LINE_ABREAST = 0.6, 3          # darshan lines, as in pedestrians.py
OUT_ROW, OUT_ABREAST = 0.6, 8            # outside line, as in pedestrians.py
LADDU_Q = ([(840, 553), (840, 540), (790, 540)], 3)


# ---------------------------------------------------------------- network
def _on(p, a, b):
    """Distance along a-b of point p if p lies on the segment, else None."""
    (ax, ay), (bx, by) = a, b; L = math.dist(a, b); u = ((p[0] - ax) * (bx - ax) + (p[1] - ay) * (by - ay)) / (L * L)
    if not 0 <= u <= 1: return None
    return u * L if math.dist(p, (ax + u * (bx - ax), ay + u * (by - ay))) < 1e-6 else None


def network():
    """Cells, their adjacency, vertices, gates (fixed and candidate) and feeders. JSON-ready; the player uses the same dict."""
    fixed = [dict(id=e, name=n, x=p[0], y=p[1], door=list(d), width=dw, out=list(o), why=why, kind='E', normal=False) for e, (n, p, d, dw, o, why) in TL.EMERGENCY_EXITS.items()]
    fixed += [dict(id=g['id'], name=f"Optimised gate {g['id']}", x=g['x'], y=g['y'], door=list(g['door']), width=g['width'], out=list(g['out']), why=g['where'], kind='opt', normal=False) for g in TL.optimised_gates()]
    fixed.append(dict(id=TL.NORMAL_EXIT[0], name=TL.NORMAL_EXIT[1], x=TL.NORMAL_EXIT[2][0], y=TL.NORMAL_EXIT[2][1], door=None, width=4.0, out=[1, 0], why='end of the exit lane', kind='normal', normal=True))
    fixed.append(dict(id=TL.ENTRY_GATE[0], name=TL.ENTRY_GATE[1], x=TL.ENTRY_GATE[2][0], y=TL.ENTRY_GATE[2][1], door=None, width=float(TL.ENTRY_GATE[3]), out=[0, 1], why='back out through the entry of the sheds', kind='normal', normal=True))
    cand = {s: [dict(c, door=list(c['door']), out=list(c['out'])) for c in cs] for s, cs in TL.gate_candidates().items()}
    marks = [(g['x'], g['y']) for g in fixed] + [(c['x'], c['y']) for cs in cand.values() for c in cs]
    cells, cseg, vid, ends = [], [], {}, []
    key = lambda p: vid.setdefault((round(p[0], 3), round(p[1], 3)), len(vid))
    for si, (pts, w) in enumerate(TL.EVAC_NETWORK.values()):
        for a, b in zip(pts, pts[1:]):
            ds = sorted({0.0, math.dist(a, b)} | {d for p in marks if (d := _on(p, a, b)) is not None})
            L = math.dist(a, b); pt = lambda d: (a[0] + (b[0] - a[0]) * d / L, a[1] + (b[1] - a[1]) * d / L)
            for d0, d1 in zip(ds, ds[1:]):
                if d1 - d0 < 1e-6: continue
                k = max(1, math.ceil((d1 - d0) / EVAC['cell_len'] - 1e-9))
                for j in range(k):
                    p0, p1 = pt(d0 + (d1 - d0) * j / k), pt(d0 + (d1 - d0) * (j + 1) / k); ln = (d1 - d0) / k
                    assert ln >= EVAC['speed'] * EVAC['dt'], f'cell of {ln:.2f} m near {p0}: candidate points too close'
                    cells.append([round(p0[0], 3), round(p0[1], 3), round(p1[0], 3), round(p1[1], 3), float(w), ln]); cseg.append(si); ends.append((key(p0), key(p1)))
    C = len(cells); by_v = {}
    for i, (va, vb) in enumerate(ends): by_v.setdefault(va, []).append(i); by_v.setdefault(vb, []).append(i)
    cadj = [set() for _ in range(C)]
    for cs in by_v.values():
        for i in cs: cadj[i].update(j for j in cs if j != i)
    verts = [None] * len(vid)
    for (x, y), v in vid.items(): verts[v] = [x, y, sorted(by_v[v])]
    for g in fixed + [c for cs in cand.values() for c in cs]: g['vert'] = vid[(round(g['x'], 3), round(g['y'], 3))]
    net = dict(params=dict(EVAC), cells=cells, cseg=cseg, segs=list(TL.EVAC_NETWORK), cadj=[sorted(a) for a in cadj], verts=verts,
               exits=fixed, candidates=cand, feeders=[])
    for x, y, cw, ch, row in TL.compartment_boxes():   # door on the corridor side
        net['feeders'].append([int(nearest(net, np.array([[x + cw / 2, y + ch if row == 0 else y]]))[0]), EVAC['room_door']])
    net['feeders'].append([int(nearest(net, np.array([[840, 556]]))[0]), EVAC['laddu_door']])
    return net


def nearest(net, pts):
    """Index of the nearest cell to each point, -1 if the point is not on the enclosed route."""
    pts = np.asarray(pts, float).reshape(-1, 2); c = np.array(net['cells']); tol = net['params']['tol']
    if not len(pts): return np.zeros(0, int)
    x0, y0, x1, y1, w = (c[:, k][None, :] for k in range(5)); px, py = pts[:, :1], pts[:, 1:]
    dx, dy = x1 - x0, y1 - y0; u = np.clip(((px - x0) * dx + (py - y0) * dy) / (dx * dx + dy * dy), 0, 1)
    ex, ey = px - (x0 + u * dx), py - (y0 + u * dy); d2 = ex * ex + ey * ey
    i = d2.argmin(axis=1); lim = (w[0, i] / 2 + tol) ** 2
    return np.where(d2[np.arange(len(pts)), i] <= lim, i, -1)


def gates(net, open_ids=(), extra=()):
    """The open gates: the two normal ways out, the fixed gates named in open_ids, and extra candidate dicts."""
    out = [g for g in net['exits'] if g['normal'] or g['id'] in set(open_ids)] + list(extra)
    seen, res = set(), []
    for g in out:   # one gate per place: the first one listed wins
        if g['vert'] not in seen: seen.add(g['vert']); res.append(g)
    return res


def route_all(net, gs):
    """For every open gate k: walking distance from every cell (metres) and the next node on the shortest path to it.
    Gate k is node C + k; ties go to the lowest node index. Unreachable: distance inf, next node C + k (never used)."""
    import heapq
    C = len(net['cells']); E = len(gs); ln = [c[5] for c in net['cells']]
    Dd = np.full((C, E), np.inf); H = np.zeros((C, E), int)
    for k, g in enumerate(gs):
        dist = [math.inf] * C; nxt = [C + k] * C; done = [False] * C; h = []
        for v in net['verts'][g['vert']][2]: dist[v] = ln[v] / 2; h.append((dist[v], v))
        heapq.heapify(h)
        while h:
            d, u = heapq.heappop(h)
            if done[u] or d != dist[u]: continue
            done[u] = True
            for v in net['cadj'][u]:
                if not done[v]:
                    nd = d + (ln[u] + ln[v]) / 2
                    if nd < dist[v]: dist[v] = nd; nxt[v] = u; heapq.heappush(h, (nd, v))
        Dd[:, k] = dist; H[:, k] = nxt
    return Dd, H


def assign(net, gs, Dd, H, own, p):
    """Share of the people in each cell that heads for each gate (rows sum to 1). The time to get out through gate k from
    cell i = walk Dd[i, k] / speed + the longer of (a) everyone heading to k / its door flow and (b) the worst cell on the
    way: everyone passing that cell (to any gate) / its flow. Shares move by successive averages towards the quickest gate.
    own: people starting in each cell (compartments and laddu counted at their corridor cell)."""
    C, E = Dd.shape; eye = np.eye(E); cap = p['q_max'] * np.array([g['width'] for g in gs], float)
    Qc = p['q_max'] * np.array(net['cells'])[:, 4]; ok = np.isfinite(Dd)
    X = eye[np.argmin(Dd, axis=1)]
    order = [np.argsort(-np.where(ok[:, g], Dd[:, g], -1), kind='stable') for g in range(E)]   # far cells first
    for r in range(int(p.get('choice_rounds') or 0)):
        load = (own[:, None] * X).sum(0); thr = np.zeros(C)
        for g in range(E):   # people passing each cell on the way to g: sums down the tree of g
            acc = own * X[:, g]
            for i in order[g]:
                if not ok[i, g]: break
                thr[i] += acc[i]; j = H[i, g]
                if j < C: acc[j] += acc[i]
        tc = thr / Qc; pm = np.full((C, E), np.inf)
        for g in range(E):   # worst cell between each cell and gate g
            for i in order[g][::-1]:
                if not ok[i, g]: continue
                j = H[i, g]; pm[i, g] = max(tc[i], pm[j, g] if j < C else 0.0)
        cost = Dd / p['speed'] + np.maximum(load / cap, pm)
        X = X + (eye[np.argmin(cost, axis=1)] - X) / (r + 2)
    return X


# ---------------------------------------------------------------- starting state from the twin
def _at(pts, d):
    """Points at distances d along a polyline (same rule as the player)."""
    p = np.asarray(pts, float).reshape(-1, 2); seg = np.hypot(*np.diff(p, axis=0).T); cum = np.r_[0, np.cumsum(seg)]
    d = np.clip(np.atleast_1d(np.asarray(d, float)), 0, cum[-1]); k = np.clip(np.searchsorted(cum, d, 'left'), 1, len(p) - 1)
    a, b = p[k - 1], p[k]; L = np.maximum(cum[k] - cum[k - 1], 1e-9)[:, None]
    return a + (b - a) / L * (d - cum[k - 1])[:, None]


def outside_positions(n, qpts):
    """The outside line packed from its head at the compartments: 8 abreast, a row every 0.6 m (squeezed if longer than the road)."""
    qlen = float(np.hypot(*np.diff(np.asarray(qpts, float), axis=0).T).sum()); sp = min(OUT_ROW / OUT_ABREAST, qlen / max(n, 1))
    i = np.arange(n); return _at(qpts, (i - i % OUT_ABREAST) * sp)


def sheds_capacity():
    """People the sheds hold when the outside line fills them (8 abreast, 0.6 m rows)."""
    q = TL.OUTSIDE_QUEUE; return int(math.dist(q[0], q[1]) / (OUT_ROW / OUT_ABREAST))


def pace_mix(S, key, m):
    """Share of a line (H, F, P, C) whose group walks at a child's, an adult's and an elderly member's pace (groups variant)."""
    tot = S[key][m]
    if not tot: return np.array([0., 1., 0.])
    a, e = S[f'{key}_pchild'][m] / tot, S[f'{key}_pold'][m] / tot
    return np.array([a, 1 - a - e, e])


def initial_state(net, doc, layout, t, sample, full=False):
    """People per cell and per feeder at second t of the day; also how many are on open roads (not inside).
    Twin data from the groups variant (series C_pchild ...) gives one row per pace class (child, adult, elderly); otherwise one row."""
    C = len(net['cells']); F = net['feeders']; m = min(1439, int(t // 60)); S = doc['series']; K = 3 if 'C_pchild' in S else 1
    one = np.ones(1); mix = {k: (pace_mix(S, k, m) if K > 1 else one) for k in ('H', 'F', 'P', 'C')}
    n = np.zeros((K, C + len(F)))
    for k in range(len(F) - 1): n[:, C + k] = (layout['room_capacity'] if full else doc['rooms'][k][m]) * mix['C']
    n[:, C + len(F) - 1] = S['b1300'][m] * mix['F']
    pts, wts = [], []
    def add(xy, wt, mx): pts.append(np.asarray(xy, float).reshape(-1, 2)); wts.append(np.outer(np.full(len(pts[-1]), float(wt)), mx))
    H = max(S['H'][m], sheds_capacity()) if full else S['H'][m]
    if H: add(outside_positions(H, layout['outside_queue']), 1, mix['H'])
    for key, lane in (('F', layout['free_lane']), ('P', layout['pre_lane'])):
        if S[key][m]: add(_at(lane, np.arange(S[key][m]) * LINE_ROW / LINE_ABREAST), 1, mix[key])
    if S['q1300'][m]: add(_at(LADDU_Q[0], np.floor(np.arange(S['q1300'][m]) / LADDU_Q[1]) * .6), 1, mix['F'])
    if S['b1200'][m]: add([(704, 480)], S['b1200'][m], mix['F'])
    G = doc['legs']; t0, t1 = np.array(G['t0'], float), np.array(G['t1'], float)
    for i in np.flatnonzero((t0 <= t) & (t1 > t)):
        pl = doc['paths'][G['path'][i]]['p']; seg = np.hypot(*np.diff(np.reshape(pl, (-1, 2)), axis=0).T).sum()
        add(_at(pl, (t - t0[i]) / max(1, t1[i] - t0[i]) * seg), sample, np.eye(3)[G['pace'][i]] if K > 1 else one)
    off = 0.
    if pts:
        P, W = np.vstack(pts), np.vstack(wts); c = nearest(net, P)
        for k in range(K): np.add.at(n[k], c[c >= 0], W[c >= 0, k])
        off = float(W[c < 0].sum())
    return (n[0] if K == 1 else n), off


# ---------------------------------------------------------------- the model
def simulate(net, n0, gs, record_s=None, max_s=None, until=None, state=None):
    """Evacuate from state n0 through the open gates gs (gates()). Returns (series DataFrame, people out per gate id).
    n0 is one row of people per node, or three rows (groups variant): groups paced by a child, an adult, an elderly member.
    Every person keeps the gate chosen at the alarm (assign()) and follows the shortest path to it, so people for different
    gates share a corridor; people walking in opposite directions between two cells pass each other without needing free space.
    until: stop once this share is out."""
    p = net['params']; dt = p['dt']; record_s = record_s or p['record_s']; max_s = max_s or p['max_s']
    c = np.array(net['cells']); C = len(c); E = len(gs); F = np.array(net['feeders']); NF = len(F); fc = F[:, 0].astype(int)
    sheds = np.array(net['cseg']) == net['segs'].index('Narayanagiri sheds')
    w, ln = c[:, 4], c[:, 5]; wb = p['q_max'] / (p['rho_jam'] - p['q_max'] / p['speed'])   # backward wave speed of a triangular diagram
    Qc = p['q_max'] * w * dt; Ncap = p['rho_jam'] * w * ln; fwd = p['speed'] * dt / ln; back = wb * dt / ln
    Qf = p['q_max'] * F[:, 1] * dt; Qe = p['q_max'] * np.array([g['width'] for g in gs], float) * dt
    n0 = np.atleast_2d(np.array(n0, float)); K = len(n0); sp = np.ones(1) if K == 1 else np.array(p['pace'], float)
    Dd, H = route_all(net, gs); tot0 = n0.sum(0)
    X = assign(net, gs, Dd, H, tot0[:C] + np.bincount(fc, tot0[C:], minlength=C), p)
    n = np.zeros((K, E, C + NF)); n[:, :, :C] = n0[:, None, :C] * X.T[None]; n[:, :, C:] = n0[:, None, C:] * X[fc].T[None]
    hc = H < C   # commodity (gate) g in cell i moves to cell H[i, g]; otherwise into gate g
    src = np.repeat(np.arange(C), E).reshape(C, E)
    pairs, ei = np.unique(np.stack([src[hc], H[hc]], 1), axis=0, return_inverse=True); NE = len(pairs)
    EI = np.zeros((C, E), int); EI[hc] = ei.ravel()
    lut = {(int(a), int(b)): e for e, (a, b) in enumerate(pairs)}; rev = np.array([lut.get((int(b), int(a)), -1) for a, b in pairs], int); dst = pairs[:, 1]
    into = [(np.flatnonzero(hc[:, g]), H[hc[:, g], g]) for g in range(E)]
    outk = np.zeros((K, E)); rows = []; t = 0.; nr = NF - 1; N0 = n.sum()
    def rec():
        r = dict(time_s=t, inside=n.sum(), in_sheds=n[:, :, :C][:, :, sheds].sum(), in_compartments=n[:, :, C:C + nr].sum(), **{f'out_{g["id"]}': outk[:, e].sum() for e, g in enumerate(gs)})
        if K > 1: r.update({f'inside_{PACES[k]}_pace': n[k].sum() for k in range(K)})
        rows.append(r)
    rec()
    while n.sum() >= 0.5 and t < max_s and not (until and n.sum() <= N0 * (1 - until)):
        if t >= p['response_s']:
            raw = n[:, :, :C] * fwd * sp[:, None, None]; tc = raw.sum((0, 1))
            S = raw * np.where(tc > Qc, Qc / np.maximum(tc, 1e-300), 1.0)   # a cell passes at most its flow, shared by everyone in it
            nf = n[:, :, C:]; wf = nf * sp[:, None, None]; ws = wf.sum((0, 1)); St = np.minimum(nf.sum((0, 1)), Qf)
            Sf = np.minimum(nf, wf * np.where(ws > 0, St / np.maximum(ws, 1e-300), 0))   # faster groups leave a compartment first
            Sg = S.sum(0).T   # (C, E) people wanting to leave each cell for each gate
            fe = np.bincount(ei.ravel(), Sg[hc], minlength=NE)
            m = np.where(rev >= 0, np.minimum(fe, fe[np.maximum(rev, 0)]), 0)   # passing each other: needs no space
            Dn = np.bincount(dst, fe - m, minlength=C) + np.bincount(fc, Sf.sum((0, 1)), minlength=C)
            R = np.maximum(0, np.minimum(Qc, (Ncap - n[:, :, :C].sum((0, 1))) * back))
            rc = np.where(Dn > R, R / np.maximum(Dn, 1e-300), 1.0)
            DG = np.where(hc, 0, Sg).sum(0); rg = np.where(DG > Qe, Qe / np.maximum(DG, 1e-300), 1.0)
            fac = np.where(hc, np.where(fe > 0, (m + (fe - m) * rc[dst]) / np.maximum(fe, 1e-300), 1.0)[EI], rg[None, :])
            f = S * fac.T[None]; ff = Sf * rc[fc][None, None]
            n[:, :, :C] -= f; n[:, :, C:] -= ff
            for k_ in range(K):
                for g in range(E):
                    a, b = into[g]; n[k_, g, :C] += np.bincount(b, f[k_, g, a], minlength=C) + np.bincount(fc, ff[k_, g], minlength=C)
                    outk[k_, g] += f[k_, g, ~hc[:, g]].sum()
        t += dt
        if t % record_s < dt / 2 or n.sum() < .5: rec()
    if rows[-1]['time_s'] != t: rec()
    if state is not None: state.update(n=n, X=X, t=t)   # final state, for inspection
    return pd.DataFrame(rows), {g['id']: float(outk[:, e].sum()) for e, g in enumerate(gs)}


def clear_time(s, frac, n0):
    left = s.inside.values; hit = np.flatnonzero(left <= n0 * (1 - frac) + (0.5 if frac == 1 else 0))
    return float(s.time_s.values[hit[0]]) if len(hit) else math.nan


def mean_time_out(s, n0):
    """Average minutes from the alarm until a pilgrim is out = area under the 'still inside' curve / people inside at the alarm."""
    t, y = s.time_s.values, s.inside.values
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(t)) / max(n0, 1) / 60)


# ---------------------------------------------------------------- study
def plan_name(ids): return '+'.join(ids) if ids else 'no emergency exit'


def study(net, n0, plans, plus=()):
    N0 = n0.sum(); series, rows = {}, []
    for ids in plans:
        s, used = simulate(net, n0, gates(net, list(ids) + list(plus))); name = plan_name(ids); series[name] = s
        rows.append(dict(plan=name, exits_open=len(ids), start_inside=round(N0), mean_minutes_out=round(mean_time_out(s, N0), 1),
                         **{f'minutes_to_{q}pct': round(clear_time(s, q / 100, N0) / 60, 1) for q in (50, 90, 95)},
                         minutes_to_all_out=round(clear_time(s, 1, N0) / 60, 1), **{f'via_{k}': round(v) for k, v in used.items()},
                         **({f'minutes_to_all_out_{a}_paced': round(float(s.time_s[s[f'inside_{a}_pace'] < .5].iloc[0]) / 60, 1) if (s[f'inside_{a}_pace'] < .5).any() else math.nan
                             for a in PACES} if 'inside_child_pace' in s else {})))
    summ = pd.DataFrame(rows).sort_values(['exits_open', 'minutes_to_all_out', 'minutes_to_95pct']).reset_index(drop=True)
    step = net['params']['record_s']; T = max(s.time_s.iloc[-1] for s in series.values())
    ts = pd.DataFrame({'time_s': np.arange(0, T + step, step)})
    for k, s in series.items(): ts[k] = np.interp(ts.time_s, s.time_s, s.inside, right=0).round(1)
    return summ, ts, series


def plot(summ, ts, title, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    ramp = ['#9a9a9a', '#8fbbef', '#5c9be6', '#257de0', '#1a5fae', '#0f3f78']   # grey = no emergency exit; one hue, light -> dark = more exits open
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw=dict(width_ratios=[1.5, 1]))
    x = ts.time_s / 60; best = summ.groupby('exits_open').head(1)
    for r in summ.itertuples():
        bold = r.plan in set(best.plan)
        a.plot(x, ts[r.plan] / 1000, color=ramp[r.exits_open], lw=2 if bold else .7, alpha=1 if bold else .45, zorder=3 if bold else 2)
    a.set(xlabel='Minutes after the alarm', ylabel='Pilgrims still inside (thousands)', title='Pilgrims inside the route, every exit plan (bold: best plan for each number of exits)', xlim=(0, None), ylim=(0, None))
    a.title.set_fontsize(10); a.grid(alpha=.2); a.spines[['top', 'right']].set_visible(False)
    hs = [plt.Line2D([], [], color=ramp[r.exits_open], lw=2, label=f'{r.exits_open} open, best {r.plan}: {r.minutes_to_all_out:g} min' if r.exits_open else f'{r.plan}: {r.minutes_to_all_out:g} min') for r in best.itertuples()]
    a.legend(handles=hs, fontsize=8, frameon=False, title='Emergency exits', title_fontsize=8, alignment='left')
    for k, g in summ.groupby('exits_open'):
        b.scatter(np.full(len(g), k), g.minutes_to_all_out, s=36, color=ramp[k], edgecolor='white', lw=1, zorder=3)
        b.scatter([k], [g.minutes_to_95pct.min()], s=36, marker='_', color='#333333', zorder=4)
    b.plot(best.exits_open, best.minutes_to_all_out, color='#666666', lw=1, zorder=2)
    for r in best.itertuples(): b.annotate(r.plan if r.exits_open < 5 else 'all five', (r.exits_open, r.minutes_to_all_out), xytext=(5, -10), textcoords='offset points', fontsize=7.5, color='#333333')
    b.set(xlabel='Emergency exits open (normal exit and sheds entry gate always open)', ylabel='Minutes until everyone is out', title='Time to empty the route, by number and placement of exits\n(dots: each placement; dash: fastest time to get 95 % out)', ylim=(0, None))
    b.title.set_fontsize(10); b.set_xticks(sorted(summ.exits_open.unique())); b.grid(alpha=.2); b.spines[['top', 'right']].set_visible(False)
    fig.suptitle(title, fontsize=11); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def patch_twin():
    """Add the evacuation network and the new walls (with exit doors) to twin/data*/index.json, nothing else."""
    topo = json.loads((HERE / 'Tirumala_Layout_31_Compartments.scenario').read_text())['scenario']['topography']
    for f in (TWIN / 'index.json', TWIN.with_name('data_groups') / 'index.json'):   # the normal twin and the groups variant
        if not f.exists(): continue
        idx = json.loads(f.read_text())
        idx['layout']['walls'] = [[o['shape'][k] for k in ('x', 'y', 'width', 'height')] for o in topo['obstacles']]
        idx['layout']['evacuation'] = network()
        f.write_text(json.dumps(idx, separators=(',', ':'))); print('updated', f)


def busiest_minute(net, doc, layout, sample):
    """Minute of the day with most pilgrims inside the route (rooms, sheds part of the outside line, darshan lines, laddu)."""
    S = doc['series']; cap = sheds_capacity()
    z = np.array(S['C']) + np.minimum(S['H'], cap) + S['F'] + np.array(S['P']) + S['q1300'] + np.array(S['b1300']) + S['b1200']
    return int(np.argmax(z))


def load_twin(date_, groups=False):
    tw = TWIN.with_name('data_groups') if groups else TWIN
    idx_f, day_f = tw / 'index.json', tw / f'day_{date_}.json'
    if not day_f.exists(): raise SystemExit(f'{day_f} not found: run twin_build.py{" --groups" if groups else ""} first, or pick a date it covers')
    return json.loads(idx_f.read_text()), json.loads(day_f.read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--date', default='2026-12-11'); ap.add_argument('--time', help='HH:MM; default the minute with most pilgrims inside the route that day')
    ap.add_argument('--exits', nargs='*', help='run only this plan, e.g. --exits E1 E3 (none = normal ways out only)')
    ap.add_argument('--counts', nargs='*', type=int, help='numbers of E1-E5 open to compare (default 0 to 5)')
    ap.add_argument('--plus', nargs='*', default=[], help='gates open in every plan, e.g. the optimised A1 A2 A3 B1 B2')
    ap.add_argument('--full', action='store_true', help='design case: sheds and all 31 compartments full, whatever the twin shows')
    ap.add_argument('--response', type=float, default=EVAC['response_s'], help='seconds before anyone moves (alarm and reaction)')
    ap.add_argument('--set', nargs='*', default=[], help='override EVAC, e.g. speed=1.0 q_max=1.1')
    ap.add_argument('--out', type=Path, default=Path('evac_results')); ap.add_argument('--patch-twin', action='store_true')
    ap.add_argument('--groups', action='store_true', help='use the groups-and-ages twin (twin/data_groups, made by twin_build.py --groups)')
    a = ap.parse_args()
    EVAC['response_s'] = a.response
    for kv in a.set: k, v = kv.split('=', 1); EVAC[k] = json.loads(v)
    if a.patch_twin: patch_twin(); return
    idx, doc = load_twin(a.date, a.groups); L = idx['layout']; net = network()
    if a.time: hh, mm = map(int, a.time.split(':')); m = hh * 60 + mm
    else: m = busiest_minute(net, doc, L, idx['sample'])
    n0, off = initial_state(net, doc, L, m * 60, idx['sample'], a.full)
    ids = list(TL.EMERGENCY_EXITS); known = {g['id'] for g in net['exits']}
    plans = [list(a.exits)] if a.exits is not None else [list(c) for k in (a.counts if a.counts else range(len(ids) + 1)) for c in itertools.combinations(ids, k)]
    for p in plans + [a.plus]:
        bad = set(p) - known
        if bad: ap.error(f'unknown gate(s) {sorted(bad)}; choose from {sorted(known)}')
    when = f'{a.date} {m // 60:02d}:{m % 60:02d}'
    C = len(net['cells']); n2 = np.atleast_2d(n0); sh = np.array(net['cseg']) == net['segs'].index('Narayanagiri sheds')
    print(f'{when}: {n0.sum():,.0f} pilgrims inside the route ({n2[:, :C][:, sh].sum():,.0f} in the sheds, {n2[:, C:C + len(net["feeders"]) - 1].sum():,.0f} in compartments, '
          f'{n2[:, :C][:, ~sh].sum() + n2[:, -1].sum():,.0f} in corridors, temple and laddu); {off:,.0f} on open roads are not counted. Running {len(plans)} exit plan(s) ...', flush=True)
    summ, ts, series = study(net, n0, plans, a.plus)
    a.out.mkdir(parents=True, exist_ok=True)
    ts.to_csv(a.out / 'timeseries.csv', index=False); summ.to_csv(a.out / 'summary.csv', index=False)
    best = summ.sort_values(['minutes_to_all_out', 'exits_open']).iloc[0].plan; series[best].to_csv(a.out / f'exits_{best.replace("+", "_").replace(" ", "_")}.csv', index=False)
    (a.out / 'config.json').write_text(json.dumps(dict(date=a.date, time=when[-5:], full=a.full, groups=a.groups, plus=a.plus, start_inside=round(n0.sum()), on_open_roads=round(off), params=EVAC,
                                                       exits={g['id']: dict(name=g['name'], point=[g['x'], g['y']], door_width_m=g['width'], why=g['why']) for g in net['exits']}), indent=2))
    pd.set_option('display.width', 200); print(summ.to_string(index=False))
    if len(plans) > 1: plot(summ, ts, f'Evacuation of the enclosed pilgrim route{" (groups and ages)" if a.groups else ""}{" + " + "+".join(a.plus) if a.plus else ""}, {when}{" (sheds and compartments full)" if a.full else ""}: {n0.sum():,.0f} pilgrims inside at the alarm', a.out / 'evacuation.png')
    print('wrote', a.out)


if __name__ == '__main__':
    main()
