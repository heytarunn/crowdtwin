"""Moving pedestrians for the Tirumala DES: one day, every pilgrim kept inside the walled channels.

The discrete-event model (temple_des.py) decides WHEN each pilgrim arrives, queues, is served, waits in a
compartment and has darshan. This script decides WHERE they are, and feeds the walking back into the DES:
  * every walk follows the channel network of tirumala_layout.py (shortest path on the footways, never across
    a wall); the DES uses that path length / the pilgrim's own speed as the walking time;
  * a pilgrim joining a line walks to the CURRENT TAIL of that line (outside line, free darshan line,
    pre-registered line), so walking time grows as the lines grow;
  * people waiting stand in their line inside its channel: station queues along the road, the outside line
    8 abreast along the north road, a seat in their compartment, the darshan lines 3 abreast in the lanes.
It is a DES-driven animation, not a force-based crowd model: people do not avoid each other inside a channel.

  python pedestrians.py                        # one day, 2027-06-07 after 3 warm-up days -> pedestrians.mp4 (~2.5 min)
  python pedestrians.py --date 2026-12-14 --sample 2
  python pedestrians.py --step 120             # faster video: 20 simulated minutes per second
"""
import argparse, heapq, json, math
from datetime import date, timedelta
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, PillowWriter
import temple_des as td
import tirumala_layout as TL

HERE = Path(__file__).resolve().parent
SPEED = 0.8                        # m/s mean walking speed (ASSUMPTION); each pilgrim 0.8-1.4
OUT_ABREAST, OUT_ROW = 8, 0.6      # outside line: 8 abreast, a row every 0.6 m
LINE_ABREAST, LINE_ROW = 3, 0.6    # darshan lines: 3 abreast in the 4 m lanes
STATION_Q = {1000: ([(1320, 855), (1320, 700)], 8), 1001: ([(1320, 895), (1320, 866)], 8),   # queue centre line, people abreast
             1002: ([(1042, 320), (1310, 320)], 6), 1300: ([(840, 553), (840, 540), (790, 540)], 3)}


class PL:
    """Polyline with arc length. amp = sideways spread (m) of each segment."""
    def __init__(self, pts, amp=0.4):
        self.p = np.asarray(pts, float); seg = np.hypot(*np.diff(self.p, axis=0).T)
        self.cum = np.r_[0, np.cumsum(seg)]; self.len = float(self.cum[-1])
        self.amp = np.broadcast_to(np.asarray(amp, float), (max(1, len(seg)),)).copy()
    def at(self, d, lateral=0.):
        """Point(s) at distance d, shifted sideways by lateral (-1..1) x the segment's spread."""
        d = np.clip(np.atleast_1d(np.asarray(d, float)), 0, self.len); k = np.clip(np.searchsorted(self.cum, d, 'right') - 1, 0, len(self.p) - 2)
        a, b = self.p[k], self.p[k + 1]; L = np.maximum(np.hypot(*(b - a).T), 1e-9)[:, None]; u = (b - a) / L
        xy = a + u * (d - self.cum[k])[:, None]; n = np.c_[-u[:, 1], u[:, 0]]
        return xy + n * (np.broadcast_to(lateral, d.shape) * self.amp[k])[:, None]
    def cut(self, d0, d1):
        """Vertices from distance d0 to d1 (either direction)."""
        lo, hi = sorted((d0, d1)); inner = [tuple(q) for q, c in zip(self.p, self.cum) if lo < c < hi]
        pts = [tuple(self.at(lo)[0])] + inner + [tuple(self.at(hi)[0])]
        return pts if d0 <= d1 else pts[::-1]


class Network:
    """Footway graph inside the channels; Dijkstra between any two of its points."""
    def __init__(self, lines):
        self.adj = {}; self.cache = {}
        for line in lines:
            for a, b in zip(line, line[1:]):
                w = math.dist(a, b); self.adj.setdefault(a, []).append((b, w)); self.adj.setdefault(b, []).append((a, w))
    def path(self, a, b):
        if (a, b) not in self.cache:
            dist, prev, h = {a: 0}, {}, [(0, a)]
            while h:
                d, u = heapq.heappop(h)
                if u == b: break
                if d > dist[u]: continue
                for v, w in self.adj[u]:
                    if d + w < dist.get(v, 1e18): dist[v] = d + w; prev[v] = u; heapq.heappush(h, (d + w, v))
            out = [b]
            while out[-1] != a: out.append(prev[out[-1]])
            self.cache[a, b] = out[::-1]
        return self.cache[a, b]


class Geometry:
    def __init__(self, topo):
        tg = {x['id']: x for x in topo['targets']}; areas = {m.get('name'): m['shape'] for m in topo['measurementAreas']}
        self.rooms = sorted(i for i in tg if 1100 <= i < 1200)
        self.room_area = {i: areas[f'Compartment {k + 1}'] for k, i in enumerate(self.rooms)}
        self.room_c = {i: (a['x'] + a['width'] / 2, a['y'] + a['height'] / 2) for i, a in self.room_area.items()}
        self.st_rect = {i: tg[i]['shape'] for i in (1000, 1001, 1002, 1300, 1400)}
        self.src_pt = [TL.SOURCE_POINT[x['name']] for x in topo['sources']]
        self.net = Network(TL.NETWORK)
        self.Q = PL(TL.OUTSIDE_QUEUE, 3.5)
        self.free = PL(TL.FREE_LANE); self.pre = PL(TL.PRE_LANE)
        self.halls = [m['shape'] for m in sorted(topo['measurementAreas'], key=lambda m: m['id']) if m.get('name', '').startswith('VQC-I hall')]
        self.d_corr0 = float(self.free.cum[-2])        # distance of (890, 785) along the free lane
        self.stq = {i: (PL(pts, (k - 1) / 2 * .9), k) for i, (pts, k) in STATION_Q.items()}
        self.exit_pl = PL(TL.EXIT_LANE + [(840, 553)]); self.leave_pl = PL([(840, 556), (840, 540), (880, 540)])
        self.live = None

    def out_spacing(self, n):   # metres of outside line per person; squeezes if the line is longer than the road
        return max(OUT_ROW / OUT_ABREAST, self.Q.len / max(n, 1))

    def leg(self, j, route, src, room):
        """PL walked to reach route[j], given the live queues (self.live)."""
        S = self.live; dest = route[j]; prev = route[j - 1] if j else None; NET = 2.0
        start = self.src_pt[src] if prev is None else TL.STATION_POINT.get(prev)
        if dest in (1000, 1001, 1002):
            return PL(self.net.path(start, TL.STATION_POINT[dest]), NET)
        if dest == 'room':      # to the tail of the outside line
            n = len(S['holding']); d = min(n * self.out_spacing(n), self.Q.len); (tx, ty), = self.Q.at(d)
            head = self.net.path(start, TL.FOOTWAY_JOIN)
            if d <= self.Q.cum[1]: tail = [(1240, 1075), (1240, ty)]
            elif d <= self.Q.cum[2]: tail = [(tx, 1075), (tx, ty)]
            else: tail = [(285, 1075), (285, ty), (tx, ty)]
            return PL(head + tail, NET)
        if dest == 1200 and prev == 'room':     # compartment -> corridor -> tail of the free darshan line
            rx, ry = self.room_c[room]; d_room = self.d_corr0 + (rx - 890); d_tail = len(S['q'][1200]) * LINE_ROW / LINE_ABREAST
            return PL([(rx, ry), (rx, 785)] + self.free.cut(d_room, min(d_tail, d_room)))
        if dest == 1200 and room == 'vqc1':     # released from a VQC-I hall: token corridor -> south Mada street -> temple, to the tail of their line
            d_tail = min(len(S['q_pre']) * LINE_ROW / LINE_ABREAST, self.pre.len - 1)
            return PL(self.pre.cut(self.pre.len, d_tail), .4)
        if dest == 1200:                        # pre-registered: south road -> VQC-I -> token corridor, to the tail of their line
            head = self.net.path(start, (560, 200))
            if S.get('vqc1_halls'): return PL(head, NET)   # VQC-I on: they stop at the VQC-I entrance and wait in a hall; released, they walk on (above)
            d_tail = min(len(S['q_pre']) * LINE_ROW / LINE_ABREAST, self.pre.len)
            lane = self.pre.cut(self.pre.len, d_tail)
            return PL(head + lane[1:], [NET] * (len(head) - 1) + [.4] * (len(lane) - 1))
        if dest == 1300: return self.exit_pl
        if dest == 1400: return self.leave_pl if prev == 1300 else PL(TL.EXIT_LANE + [(880, 540)])
        raise ValueError(dest)


def hsh(p, k=0):   # stable pseudo-random number in [0,1) per pilgrim (splitmix64)
    M = 2 ** 64 - 1; z = (int(p) + 1 + k * 0x9E3779B97F4A7C15) & M
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M; z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M
    return (z ^ (z >> 31)) / 2 ** 64


def walkable_mask(topo, res=0.5):
    floor, res = TL.floor_grid(res)
    rects = [dict(x=x, y=y, width=w, height=h) for x, y, w, h, _ in TL.compartment_boxes()] + \
            [m['shape'] for m in topo['measurementAreas'] if m['name'].startswith('VQC-I')] + \
            [x['shape'] for x in topo['targets'] if not 1100 <= x['id'] < 1200] + [s['shape'] for s in topo['sources']]
    for a in rects: floor[int(a['y'] / res):int(math.ceil((a['y'] + a['height']) / res)), int(a['x'] / res):int(math.ceil((a['x'] + a['width']) / res))] = True
    return floor, res


def run(day, sample, step, warmup, out, fps, dpi):
    topo = json.loads((HERE / 'Tirumala_Layout_31_Compartments.scenario').read_text())['scenario']['topography']
    G = Geometry(topo); speed = {}; legs = {}; frames = []

    def travel_time(p, j, route, src, room, rng):
        if p not in speed: speed[p] = float(np.clip(rng.normal(SPEED, .15), .51, 1.09))
        pl = G.leg(j, route, src, room)
        if p % sample == 0: legs[p] = pl
        return pl.len / speed[p] + 5

    def snap(t, S):
        xs, kinds = [], []
        def add(xy, kind):
            if len(xy): xs.append(np.asarray(xy, float).reshape(-1, 2)); kinds.append(np.full(len(xs[-1]), kind))
        for p, (j, t0, t1) in S['walking'].items():
            if p % sample: continue
            pl = legs[p]; f = 1 if t1 <= t0 else min(1, (t - t0) / (t1 - t0))
            add(pl.at(f * pl.len, 2 * hsh(p) - 1), 'walk_pre' if S['prereg'][p] else 'walk')
        for i, (pl, k) in G.stq.items():      # station queues along the road
            r = np.array([n for n, (p, _, _) in enumerate(S['q'][i]) if p % sample == 0])
            if len(r): add(pl.at(r // k * .6, (r % k - (k - 1) / 2) / ((k - 1) / 2)), 'queue')
        for p, i in S['serving'].items():      # inside the station building, or at the sanctum
            if p % sample: continue
            if i == 1200: add([(703 + 2 * hsh(p), 479 + 2 * hsh(p, 1))], 'serve'); continue
            a = G.st_rect[i]; add([(a['x'] + .5 + (a['width'] - 1) * hsh(p), a['y'] + .5 + (a['height'] - 1) * hsh(p, 1))], 'serve')
        n = len(S['holding']); sp = G.out_spacing(n)
        r = np.array([k for k, (p, _, _) in enumerate(S['holding']) if p % sample == 0])
        if len(r): add(G.Q.at(r // OUT_ABREAST * OUT_ABREAST * sp, (r % OUT_ABREAST - (OUT_ABREAST - 1) / 2) / ((OUT_ABREAST - 1) / 2)), 'outside')
        for i, rq in S['rooms'].items():
            s = G.room_area[i]; rx, ry = G.room_c[i]; walk = None
            for k, (p, _, ta) in enumerate(rq):
                if p % sample: continue
                dt = (t - ta) * SPEED
                if dt < 360 + 30:      # just admitted: walking from the head of the outside line to the compartment
                    walk = walk or PL([(1240, 790), (1240, 785), (rx, 785), (rx, ry)])
                    if dt < walk.len: add(walk.at(dt, 2 * hsh(p) - 1), 'walk'); continue
                add([(s['x'] + .4 + k % 18 * (s['width'] - .8) / 17.5, s['y'] + .4 + k // 18 % 26 * (s['height'] - .8) / 25.5)], 'room')
        for k, hq in (S.get('vqc1_halls') or {}).items():   # VQC-I halls (pre-registered), drawn in the layout's halls
            if not G.halls: break
            s = G.halls[k % len(G.halls)]; nx = max(2, int(s['width'] / .7)); ny = max(2, int(s['height'] / .7))
            for n, (p, _, _, _) in enumerate(hq):
                if p % sample: continue
                m = n // sample % (nx * ny); add([(s['x'] + .35 + m % nx * (s['width'] - .7) / (nx - 1), s['y'] + .35 + m // nx * (s['height'] - .7) / (ny - 1))], 'hall')
        for qq, pl, kind in [(S['q'][1200], G.free, 'line'), (S['q_pre'], G.pre, 'line_pre')]:
            r = np.array([k for k, (p, _, _) in enumerate(qq) if p % sample == 0])
            if len(r): add(pl.at(np.minimum(r * LINE_ROW / LINE_ABREAST, pl.len), r % LINE_ABREAST - 1), kind)
        xy = np.vstack(xs) if xs else np.zeros((0, 2)); kd = np.concatenate(kinds) if kinds else np.array([], str)
        cnt = dict(outside=n, rooms=sum(map(len, S['rooms'].values())), full=sum(len(v) >= 450 for v in S['rooms'].values()),
                   line=len(S['q'][1200]), pre=len(S['q_pre']), walking=len(S['walking']),
                   vqc1=sum(map(len, (S.get('vqc1_halls') or {}).values())) + len(S.get('vqc1_out') or ()))
        frames.append((t, xy.astype(np.float32), kd, cnt))

    c = json.loads(json.dumps(td.CONFIG)); c['servers'] = {int(k): v for k, v in c['servers'].items()}
    w = warmup; c.update(start_date=(date.fromisoformat(day) - timedelta(days=w)).isoformat(), days=1 + w,
                         _travel_time=travel_time, _state_cb=lambda S: setattr(G, 'live', S), _frame_cb=snap,
                         _frame_seconds=step, _frame_start=w * 86400, _frame_end=(w + 1) * 86400)
    print(f'simulating {day} after {w} warm-up day(s) ...', flush=True)
    h, s, rr, m, people = td.simulate(topo, c)
    # wall check: every drawn position must be on a channel floor, in a compartment, hall, station or arrival point
    mask, res = walkable_mask(topo); bad = tot = 0
    for _, xy, kd, _ in frames:
        ij = np.floor(xy / res).astype(int); ok = mask[np.clip(ij[:, 1], 0, mask.shape[0] - 1), np.clip(ij[:, 0], 0, mask.shape[1] - 1)]
        bad += int((~ok).sum()); tot += len(xy)
        if (~ok).any() and bad <= 5: print('  off-channel:', [(tuple(np.round(q, 1)), k) for q, k in zip(xy[~ok], kd[~ok])][:5])
    print(f'wall check: {bad:,} of {tot:,} drawn positions off the walkable area ({100 * bad / max(tot, 1):.3f}%)', flush=True)
    report(h, people, G, w, day, out)
    render(frames, topo, day, w, out, fps, dpi, sample, step)


def report(h, people, G, w, day, out):
    """One-day DES summary, hour by hour."""
    t0 = w * 86400; P = people[(people.entry_s >= t0) & (people.entry_s < t0 + 86400)]; ok = ~P.balked
    wd = (P.darshan_s - P.entry_s) / 3600; hr = ((P.entry_s - t0) // 3600).astype(int)
    D = people[(people.darshan_s >= t0) & (people.darshan_s < t0 + 86400)]
    H = h[(h.time_s >= t0) & (h.time_s < t0 + 86400)].copy(); H['hour'] = ((H.time_s - t0) // 3600).astype(int)
    H['rooms'] = H[[f'r{i}' for i in G.rooms]].sum(axis=1); g = H.groupby('hour')
    tab = pd.DataFrame(dict(hour=range(24)))
    tab['arrivals'] = tab.hour.map(hr[ok].value_counts()).fillna(0).astype(int)
    tab['turned_away'] = tab.hour.map(hr[P.balked].value_counts()).fillna(0).astype(int)
    tab['darshans'] = tab.hour.map(((D.darshan_s - t0) // 3600).astype(int).value_counts()).fillna(0).astype(int)
    tab['outside_line_max'] = tab.hour.map(g.holding.max()).fillna(0).astype(int)
    tab['in_compartments_max'] = tab.hour.map(g.rooms.max()).fillna(0).astype(int)
    tab['free_wait_h_median'] = tab.hour.map(wd[ok & P.walkin].groupby(hr).median()).round(1)
    tab['prereg_wait_h_median'] = tab.hour.map(wd[ok & ~P.walkin].groupby(hr).median()).round(1)
    csv = out.with_name(out.stem + '_hourly.csv'); tab.to_csv(csv, index=False)
    print(f"{int(ok.sum()):,} pilgrims arrived on {day} ({int(P.balked.sum()):,} turned away), {len(D):,} darshans that day; median wait to darshan: "
          f"free line {wd[ok & P.walkin].median():.1f} h, pre-registered {wd[ok & ~P.walkin].median():.1f} h; wrote {csv.name}", flush=True)


COL = dict(walk='#dc2626', walk_pre='#2563eb', queue='#7c3aed', serve='#16a34a', outside='#ea580c', room='#b91c1c', line='#9f1239', line_pre='#1d4ed8', hall='#0891b2')


def render(frames, topo, day, w, out, fps, dpi, sample, step):
    fig = plt.figure(figsize=(16, 9)); gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1], height_ratios=[1, 1])
    axS = fig.add_subplot(gs[:, 0]); axT = fig.add_subplot(gs[0, 1]); axV = fig.add_subplot(gs[1, 1])
    W, H = TL.LAYOUT['bounds']
    views = [(axS, (0, W, 0, H), 'Whole site (walled channels)', 1.5, .5),
             (axT, (660, 900, 395, 565), 'Temple: lanes through Mahadwaram, Vendi Vakili, Bangaru Vakili; exit to laddu', 4, .3),
             (axV, (880, 1260, 745, 830), 'Vaikuntam Queue Complex II: 31 compartments and corridor', 4, .3)]
    labels = {'Outside line': (760, 1090), 'Sheds': (1200, 950), 'VQC-II': (1060, 735), 'Temple': (720, 545), 'VQC-I': (560, 335),
              'Kalyanakatta': (1010, 355), 'Laddu': (840, 600), 'Token + security': (1262, 880), 'Bus': (1365, 650), 'ATC': (345, 925),
              'Footpaths': (1360, 290), 'Cottages': (1010, 95)}
    scs = []
    for ax, (x0, x1, y0, y1), title, ms, lw in views:
        TL.draw(ax, topo, labels if ax is axS else None, 7, lw); ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect='equal'); ax.set_title(title, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([]); scs.append(ax.scatter([], [], s=ms, lw=0, zorder=4))
    handles = [plt.Line2D([], [], marker='o', ls='', color=COL[k], label=l) for k, l in
               [('walk', 'Walking (free darshan)'), ('walk_pre', 'Walking (pre-registered)'), ('outside', 'Outside line'), ('room', 'In a compartment'), ('hall', 'In a VQC-I hall (pre-registered)'),
                ('line', 'Darshan line (free)'), ('line_pre', 'Darshan line (pre-registered)'), ('queue', 'Station queue'), ('serve', 'Being served')]]
    axS.legend(handles=handles, loc='upper center', bbox_to_anchor=(.45, .94), fontsize=8, framealpha=.9)
    clock = fig.text(.01, .985, '', fontsize=14, va='top', weight='bold'); info = fig.text(.01, .95, '', fontsize=10, va='top')
    fig.text(.99, .005, f'Each dot = {sample} pilgrim(s). Timing from the discrete-event model; every walk follows the walled channels. '
             f'Video: {step * fps / 60:.0f} simulated minutes per second.', ha='right', fontsize=8, color='#475569')
    fig.subplots_adjust(left=.01, right=.99, top=.92, bottom=.03, wspace=.04, hspace=.14)
    gif = not FFMpegWriter.isAvailable()
    writer = PillowWriter(fps=fps) if gif else FFMpegWriter(fps=fps, bitrate=4000)
    if gif: out = out.with_suffix('.gif'); print('ffmpeg not found: writing a GIF instead')
    with writer.saving(fig, str(out), dpi):
        for k, (t, xy, kd, cnt) in enumerate(frames):
            col = np.array([COL[x] for x in kd]) if len(kd) else []
            for sc in scs: sc.set_offsets(xy); sc.set_color(col)
            mins = int(round((t - w * 86400) / 60))
            clock.set_text(f'{day}  {mins // 60 % 24:02d}:{mins % 60:02d}')
            info.set_text(f"Walking {cnt['walking']:,}   Outside line {cnt['outside']:,}   In compartments {cnt['rooms']:,} ({cnt['full']}/31 full)   "
                          f"Free darshan line {cnt['line']:,}   In VQC-I {cnt['vqc1']:,}   Pre-registered line {cnt['pre']:,}")
            writer.grab_frame()
            if k % 120 == 0: print(f'  frame {k}/{len(frames)}', flush=True)
    plt.close(fig); print('wrote', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', default='2027-06-07', help='day to animate (demand from TTD weekday x month data)')
    ap.add_argument('--sample', type=int, default=3, help='draw every n-th pilgrim (1 = everyone)')
    ap.add_argument('--step', type=int, default=60, help='simulated seconds per frame (60 at 10 fps = 10 simulated minutes per second of video)')
    ap.add_argument('--fps', type=int, default=10); ap.add_argument('--dpi', type=int, default=100)
    ap.add_argument('--warmup', type=int, default=td.CONFIG.get('warmup_days', 3), help='days simulated before the animated day so it starts with realistic queues (default 3, as in temple_des.py)')
    ap.add_argument('--no-warmup', action='store_true', help='start the day with the temple empty')
    ap.add_argument('--out', type=Path, default=Path('pedestrians.mp4'))
    a = ap.parse_args()
    run(a.date, a.sample, a.step, 0 if a.no_warmup else a.warmup, a.out, a.fps, a.dpi)
