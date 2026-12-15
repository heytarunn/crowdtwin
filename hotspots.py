"""Congestion hotspots, bottlenecks and crowd density (persons/m2, Fruin level of service) for the Tirumala DES.

A new standalone script: it does not change temple_des.py, tirumala_layout.py or any of your files.
Put it in the des folder next to temple_des.py (the VQC-I version) and run:

    python hotspots.py                                  # 14 Dec 2026 (default), your settings
    python hotspots.py --start 2027-06-07               # a summer peak day
    python hotspots.py --start 2026-12-14 --set darshan_rate=4200    # what-if, same --set syntax as temple_des.py
    python hotspots.py --gate-width 2                   # Bangaru Vakili clear width in metres (layout uses 4)

What it does
  1. Runs temple_des.simulate() for the chosen day (after its warm-up days) and reads the live queues every
     minute through the model's own _frame_cb hook (the same hook pedestrians.py uses).
  2. BOTTLENECKS: for every stage (token, security, tonsure, outside line, compartments, darshan line, VQC-I,
     darshan, laddu) it reports mean and peak number of pilgrims (L), throughput (lambda), mean time spent
     there (W = L / lambda, Little's law), server utilisation, and each stage's share of total waiting.
     The bottleneck is the server with utilisation near 100 % whose upstream queues hold most of the waiting.
  3. DENSITY: for every physical zone, pilgrims in it / its floor area (m2), minute by minute, then mean,
     95th percentile and peak density with the Fruin level of service (queueing LOS for standing crowds,
     walkway LOS for moving crowds). The darshan gate gets two measures: density in the temple lanes
     (Mahadwaram -> Bangaru Vakili) and the flow through Bangaru Vakili (persons per metre per minute).
  4. HOTSPOTS: zones ranked by 95th-percentile density and by minutes spent at LOS E or F.

Outputs (in --out, default hotspots_results/<date>):
  bottlenecks.csv, density_summary.csv, density_minutes.csv, compartments_density.csv, gate_flow.csv,
  density_heatmap.png (zone x hour), hotspot_map.png (layout coloured by 95th-percentile LOS)

AREAS ARE APPROXIMATE. They come from tirumala_layout.py (no surveyed plan is public) plus the
assumptions in AREA_ASSUMPTIONS below. Pilgrims are assumed spread evenly inside each zone, so a zone's
density is an average: a local crush inside a zone (at a door, a turn) will be higher. For local density,
use the pedestrian model (pedestrians.py) or Vadere on the same layout.
"""
import argparse, json, math
from datetime import date, timedelta
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
import sys; sys.path.insert(0, str(HERE))
import temple_des as td
import tirumala_layout as TL

# ---------------------------------------------------------------------------------------------------------
# Your local settings (from your edits to temple_des.py). Change here or with --set.
LOCAL = dict(walkin_share=0.60, balk=False, darshan_closed=[[0, 1.5]])

AREA_ASSUMPTIONS = dict(          # ASSUMPTIONS, metres; replace with surveyed numbers
    outside_line_lane_w=5.0,      # the outside line uses this width of the 25 m North road (rest = footway); sheds use their full 10 m
    vqc1_outside_lane_w=5.0,      # VQC-I outside line on the South road
    token_queue_len=200.0,        # East road length in front of the SSD token / QR check that its queue may use (10 m wide)
    security_queue_len=40.0,      # East road between token check and security
)
FRUIN_QUEUE = [(0.83, 'A'), (1.11, 'B'), (1.54, 'C'), (3.57, 'D'), (5.26, 'E'), (1e9, 'F')]   # p/m2, standing (Fruin 1971)
FRUIN_WALK = [(0.31, 'A'), (0.43, 'B'), (0.72, 'C'), (1.08, 'D'), (2.17, 'E'), (1e9, 'F')]    # p/m2, moving
FRUIN_FLOW = [(23, 'A'), (33, 'B'), (49, 'C'), (66, 'D'), (82, 'E'), (1e9, 'F')]              # p/m/min, walkway flow
LOS_COLOR = dict(A='#1a9850', B='#91cf60', C='#d9ef8b', D='#fee08b', E='#fc8d59', F='#d73027')
def los(x, table): return next(g for lim, g in table if x <= lim)

def polyline_len(pts): return sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))

def zones():
    """Physical zones: name -> (area m2, kind 'queue'/'walk', rectangles for the map)."""
    L, A, CH = TL.LAYOUT, AREA_ASSUMPTIONS, TL.CHANNELS
    ch = lambda n: CH[n]
    rects = lambda n: TL.channel_rects(*ch(n))
    sheds_pts, sheds_w = ch('Narayanagiri sheds'); north_pts, _ = ch('North road (outside line + footway)')
    out_len = polyline_len(TL.OUTSIDE_QUEUE)
    sheds_len = polyline_len(sheds_pts)
    z = {}
    z['Outside line (Narayanagiri sheds + North road)'] = (sheds_len * sheds_w + (out_len - sheds_len) * A['outside_line_lane_w'], 'queue',
                                                          rects('Narayanagiri sheds') + rects('North road (outside line + footway)'))
    comp = TL.compartment_boxes(L); ca = (L['comp_size'][0] - .6) * (L['comp_size'][1] - .6)
    z['VQC-II compartments (31, all)'] = (ca * len(comp), 'queue', [b[:4] for b in comp])
    vq_pts, vq_w = ch('VQC-II corridor'); fr_pts, fr_w = ch('Free-darshan corridor and bridge'); tk_pts, tk_w = ch('VQC-I and token corridor')
    tl_pts, tl_w = ch('Temple lanes: Mahadwaram, Vendi Vakili, Bangaru Vakili')
    z['Walk-in darshan line (VQC-II corridor + bridge)'] = (polyline_len(vq_pts) * vq_w + polyline_len(fr_pts) * fr_w, 'walk',
                                                             rects('VQC-II corridor') + rects('Free-darshan corridor and bridge'))
    z['Pre-registered darshan line (token corridor)'] = (polyline_len(tk_pts) * tk_w, 'walk', rects('VQC-I and token corridor'))
    z['DARSHAN GATE: temple lanes Mahadwaram -> Bangaru Vakili'] = (polyline_len(tl_pts) * tl_w, 'walk', rects('Temple lanes: Mahadwaram, Vendi Vakili, Bangaru Vakili'))
    halls = TL.hall_boxes(L)
    z['VQC-I halls (19, all)'] = (sum(w * h for _, _, w, h in halls), 'queue', halls)
    sr_pts, _ = ch('South road')
    z['VQC-I outside line (South road)'] = (polyline_len(sr_pts) * A['vqc1_outside_lane_w'], 'queue', rects('South road'))
    ex, ey = TL.STATION_POINT[1000]; er_w = ch('East road')[1]
    z['Token / QR check queue (1000)'] = (A['token_queue_len'] * er_w, 'queue', [(ex - er_w / 2, ey - A['token_queue_len'], er_w, A['token_queue_len'])])
    z['Security queue (1001)'] = (A['security_queue_len'] * er_w, 'queue', [(ex - er_w / 2, ey, er_w, A['security_queue_len'])])
    kx, ky, kw, kh = L['kalyanakatta']; z['Kalyanakatta (1002)'] = (kw * kh, 'queue', [(kx, ky, kw, kh)])
    lx, ly, lw, lh = L['laddu']; z['Laddu counters (1300)'] = (lw * lh, 'queue', [(lx, ly, lw, lh)])
    ex_pts, ex_w = ch('Exit lane'); lk_pts, lk_w = ch('Laddu link')
    z['Exit lane (darshan -> laddu -> exit 1400)'] = (polyline_len(ex_pts) * ex_w + polyline_len(lk_pts) * lk_w, 'walk', rects('Exit lane') + rects('Laddu link'))
    lens = dict(walk=polyline_len(vq_pts) + polyline_len(fr_pts), pre=polyline_len(tk_pts), lanes=polyline_len(tl_pts))
    return z, lens, ca

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--start', default='2026-12-14', help='day to analyse (warm-up days run before it)')
    p.add_argument('--scenario', type=Path, default=HERE / 'Tirumala_Layout_31_Compartments.scenario')
    p.add_argument('--out', type=Path, default=None)
    p.add_argument('--gate-width', type=float, default=TL.LAYOUT['bangaru_vakili'], help='clear width of Bangaru Vakili, m (layout: 4)')
    p.add_argument('--step', type=int, default=60, help='sampling interval, seconds')
    p.add_argument('--set', nargs='*', default=[], help='override CONFIG, e.g. darshan_rate=4200')
    a = p.parse_args()
    out = a.out or Path('hotspots_results') / a.start; out.mkdir(parents=True, exist_ok=True)

    c = json.loads(json.dumps(td.CONFIG)); c['servers'] = {int(k): v for k, v in c['servers'].items()}
    c.update(LOCAL)
    for kv in a.set: k, v = kv.split('=', 1); c[k] = json.loads(v)
    w = c.get('warmup_days', 3)
    c.update(start_date=(date.fromisoformat(a.start) - timedelta(days=w)).isoformat(), days=1 + w)
    Z, lens, comp_area = zones()
    rows, comp_rows = [], []

    def snap(t, S):
        exiting = sum(1 for pp, (j, _, _) in S['walking'].items() if S['routes'][pp][j] in (1300, 1400))
        walk_to_darshan = sum(1 for pp, (j, _, _) in S['walking'].items() if S['routes'][pp][j] == 1200 and not S['prereg'][pp])
        busy = {i: 0 for i in td.S}
        for i in S['serving'].values(): busy[i] += 1
        line_w = len(S['q'][1200]) + walk_to_darshan; line_p = len(S['q_pre'])
        # darshan lines spread evenly along their approach; the temple lanes hold the last stretch of both
        in_lanes_w = line_w * lens['lanes'] / (lens['walk'] + lens['lanes']); in_lanes_p = line_p * lens['lanes'] / (lens['pre'] + lens['lanes'])
        rooms = {i: len(v) for i, v in S['rooms'].items()}
        rows.append({'time_s': t,
            'Outside line (Narayanagiri sheds + North road)': len(S['holding']),
            'VQC-II compartments (31, all)': sum(rooms.values()),
            'Walk-in darshan line (VQC-II corridor + bridge)': line_w - in_lanes_w,
            'Pre-registered darshan line (token corridor)': line_p - in_lanes_p,
            'DARSHAN GATE: temple lanes Mahadwaram -> Bangaru Vakili': in_lanes_w + in_lanes_p + busy[1200],
            'VQC-I halls (19, all)': sum(map(len, S['vqc1_halls'].values())),
            'VQC-I outside line (South road)': len(S['vqc1_out']),
            'Token / QR check queue (1000)': len(S['q'][1000]) + busy[1000],
            'Security queue (1001)': len(S['q'][1001]) + busy[1001],
            'Kalyanakatta (1002)': len(S['q'][1002]) + busy[1002],
            'Laddu counters (1300)': len(S['q'][1300]) + busy[1300],
            'Exit lane (darshan -> laddu -> exit 1400)': exiting,
            **{f'busy{i}': busy[i] for i in td.S}, **{f'q{i}': len(S['q'][i]) for i in td.S}, 'q_pre': line_p,
            'walk_to_darshan': walk_to_darshan, 'full_compartments': sum(v >= c['room_capacity'] for v in rooms.values() if c.get('room_capacity'))})
        comp_rows.append([t] + [rooms[i] for i in sorted(rooms)])

    c.update(_frame_cb=snap, _frame_seconds=a.step, _frame_start=w * 86400 + a.step / 2, _frame_end=(w + 1) * 86400)
    topo = json.loads(a.scenario.read_text())['scenario']['topography']
    print(f'simulating {a.start} after {w} warm-up day(s) ...', flush=True)
    h, st, rr, summ, people = td.simulate(topo, c)
    M = pd.DataFrame(rows); M['hour'] = (M.time_s - w * 86400) / 3600
    cap = c['room_capacity']; hrs = 24.0

    # ---------------- 1. bottlenecks (Little's law over the analysed day) ----------------
    day = people[(people.darshan_s >= w * 86400) & (people.darshan_s < (w + 1) * 86400) & ~people.balked]
    lam_w, lam_p = day.walkin.sum() / hrs, (~day.walkin).sum() / hrs; lam = lam_w + lam_p
    lam_ton = day.tonsure.sum() / hrs
    stages = [  # name, mean-count column, throughput/h, servers (None = waiting area), who
        ('Token / QR check 1000', 'Token / QR check queue (1000)', lam_w, c['servers'][1000], 'walk-in'),
        ('Security 1001', 'Security queue (1001)', lam, c['servers'][1001], 'all'),
        ('Kalyanakatta 1002 (tonsure)', 'Kalyanakatta (1002)', lam_ton, c['servers'][1002], 'tonsure'),
        ('Outside line (waiting for a compartment)', 'Outside line (Narayanagiri sheds + North road)', lam_w, None, 'walk-in'),
        ('VQC-II compartments', 'VQC-II compartments (31, all)', lam_w, None, 'walk-in'),
        ('Walk-in darshan line', '_wline', lam_w, None, 'walk-in'),
        ('VQC-I outside line', 'VQC-I outside line (South road)', lam_p, None, 'pre-registered'),
        ('VQC-I halls', 'VQC-I halls (19, all)', lam_p, None, 'pre-registered'),
        ('Pre-registered darshan line', 'q_pre', lam_p, None, 'pre-registered'),
        ('Darshan 1200 (Bangaru Vakili)', 'busy1200', lam, c['servers'][1200], 'all'),
        ('Laddu 1300', 'Laddu counters (1300)', lam, c['servers'][1300], 'all'),
        ('Exit lane (walking out)', 'Exit lane (darshan -> laddu -> exit 1400)', lam, None, 'all'),
    ]
    M['_wline'] = M['q1200'] + M['walk_to_darshan']
    B = []
    for name, col, lmb, srv, who in stages:
        Lm = M[col].mean(); W_h = Lm / lmb if lmb else float('nan')
        sid = {'Token / QR check 1000': 1000, 'Security 1001': 1001, 'Kalyanakatta 1002 (tonsure)': 1002, 'Darshan 1200 (Bangaru Vakili)': 1200, 'Laddu 1300': 1300}.get(name)
        util = float(st.set_index('station').loc[sid, 'utilization_pct']) if sid else float('nan')   # exact time-average from the DES
        B.append(dict(stage=name, pilgrims=who, mean_in_stage=round(Lm), peak_in_stage=int(M[col].max()), throughput_per_h=round(lmb),
                      mean_time_in_stage_h=round(W_h, 2), servers=srv, utilisation_pct=round(util, 1)))
    B = pd.DataFrame(B)
    wait_rows = B.servers.isna()
    for who in ['walk-in', 'pre-registered']:
        m = wait_rows & (B.pilgrims == who) & ~B.stage.str.startswith('Exit'); tot = B.loc[m, 'mean_time_in_stage_h'].sum()
        B.loc[m, 'share_of_wait_pct'] = (100 * B.loc[m, 'mean_time_in_stage_h'] / tot).round(1)
    open_mask = ~M.hour.apply(lambda x: any(a0 <= x % 24 < b0 for a0, b0 in c['darshan_closed']))
    line_nonempty = ((M.q1200 + M.q_pre) > 0)[open_mask].mean() * 100
    full_all = (M.full_compartments >= len(td.R))[open_mask].mean() * 100 if cap else float('nan')
    cyc = c.get('door_cycle') or []; cl = sum(i + o for i, o in cyc); ci = sum(i for i, o in cyc)
    if cyc:
        k = B.stage.str.startswith('Darshan')
        B.loc[k, 'utilisation_when_door_in_pct'] = round(B.loc[k, 'utilisation_pct'].iloc[0] / (open_mask.mean() * ci / cl), 1)
    B.to_csv(out / 'bottlenecks.csv', index=False)

    # ---------------- 2. density by zone ----------------
    D, S_rows = pd.DataFrame({'time_s': M.time_s, 'hour': M.hour}), []
    for zname, (area, kind, _) in Z.items():
        D[zname] = M[zname] / area
        tab = FRUIN_QUEUE if kind == 'queue' else FRUIN_WALK
        g = D[zname].apply(lambda x: los(x, tab))
        S_rows.append(dict(zone=zname, area_m2=round(area), crowd=('standing' if kind == 'queue' else 'moving line'),
                           mean_persons=round(M[zname].mean()), peak_persons=int(M[zname].max()),
                           mean_density=round(D[zname].mean(), 2), p95_density=round(D[zname].quantile(.95), 2), peak_density=round(D[zname].max(), 2),
                           LOS_mean=los(D[zname].mean(), tab), LOS_p95=los(D[zname].quantile(.95), tab), LOS_peak=los(D[zname].max(), tab),
                           minutes_LOS_E_or_F=int(g.isin(['E', 'F']).sum() * a.step / 60),
                           peak_time=f"{int(M.hour[M[zname].idxmax()]):02d}:{int(M.hour[M[zname].idxmax()] % 1 * 60):02d}"))
    S_ = pd.DataFrame(S_rows)
    rank = {g: k for k, g in enumerate('ABCDEF')}
    S_['_r'] = S_.LOS_p95.map(rank); S_ = S_.sort_values(['_r', 'minutes_LOS_E_or_F', 'p95_density'], ascending=False).drop(columns='_r')
    S_.to_csv(out / 'density_summary.csv', index=False); D.round(3).to_csv(out / 'density_minutes.csv', index=False)

    # compartments one by one
    C = pd.DataFrame(comp_rows, columns=['time_s'] + [f'C{k + 1}' for k in range(len(td.R))])
    CS = pd.DataFrame([dict(compartment=k, area_m2=round(comp_area), capacity=cap, density_at_capacity=round(cap / comp_area, 2),
                            mean_density=round(C[k].mean() / comp_area, 2), peak_density=round(C[k].max() / comp_area, 2),
                            LOS_peak=los(C[k].max() / comp_area, FRUIN_QUEUE), hours_full=round((C[k] >= cap).sum() * a.step / 3600, 1)) for k in C.columns[1:]])
    CS.to_csv(out / 'compartments_density.csv', index=False)

    # ---------------- 3. darshan gate flow (Bangaru Vakili) ----------------
    ds = day.darshan_s - w * 86400
    per_min = np.bincount((ds // 60).astype(int), minlength=1440)[:1440]
    G = pd.DataFrame(dict(minute=np.arange(1440), hour=np.arange(1440) / 60, darshans=per_min))
    G['flow_p_per_m_per_min'] = G.darshans / a.gate_width
    act = G[G.darshans > 0]
    peak_f = G.flow_p_per_m_per_min.max(); p95_f = act.flow_p_per_m_per_min.quantile(.95); mean_f = act.flow_p_per_m_per_min.mean()
    G['LOS'] = G.flow_p_per_m_per_min.apply(lambda x: los(x, FRUIN_FLOW))
    G.to_csv(out / 'gate_flow.csv', index=False)

    # ---------------- print ----------------
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(f'\n=== BOTTLENECKS, {a.start} (warm-up {w} days; walk-ins {lam_w * 24:,.0f}, pre-registered {lam_p * 24:,.0f} darshans) ===')
    print(B.to_string(index=False))
    print(f'\nDarshan line non-empty for {line_nonempty:.0f}% of open hours; all {len(td.R)} compartments full for {full_all:.0f}% of open hours.')
    print('Reading: the server at ~100% utilisation whose line is never empty is the bottleneck; waiting areas upstream of it'
          ' (outside line, compartments, VQC-I) are where the queue it causes is stored.')
    print(f'\n=== DENSITY BY ZONE (persons/m2, Fruin LOS; hotspots first) ===')
    print(S_.to_string(index=False))
    print(f'\n=== DARSHAN GATE FLOW through Bangaru Vakili ({a.gate_width:g} m wide) ===')
    print(f'peak minute {G.darshans.max()} pilgrims = {peak_f:.0f} p/m/min (LOS {los(peak_f, FRUIN_FLOW)}); '
          f'95th pct of active minutes {p95_f:.0f} p/m/min (LOS {los(p95_f, FRUIN_FLOW)}); mean of active minutes {mean_f:.0f} p/m/min (LOS {los(mean_f, FRUIN_FLOW)})')
    print(f'\nCompartments: area {comp_area:.0f} m2 each, {cap} pilgrims at capacity = {cap / comp_area:.2f} p/m2 (LOS {los(cap / comp_area, FRUIN_QUEUE)})')

    # ---------------- 4. pictures ----------------
    names = list(S_.zone)
    hourly = D.assign(h=D.hour.astype(int).clip(0, 23)).groupby('h')[names].mean().T
    codes = np.array([[rank[los(v, FRUIN_QUEUE if Z[n][1] == 'queue' else FRUIN_WALK)] for v in hourly.loc[n]] for n in names])
    from matplotlib.colors import ListedColormap
    fig, ax = plt.subplots(figsize=(15, 6.5))
    ax.imshow(codes, cmap=ListedColormap([LOS_COLOR[g] for g in 'ABCDEF']), vmin=-.5, vmax=5.5, aspect='auto')
    for i, n in enumerate(names):
        for j in range(24): ax.text(j, i, f'{hourly.loc[n].iloc[j]:.2f}', ha='center', va='center', fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=8); ax.set_xticks(range(24), [f'{j:02d}' for j in range(24)], fontsize=8)
    ax.set_xlabel('Hour of day'); ax.set_title(f'Mean density by hour (persons/m2), coloured by Fruin LOS A (green) to F (red): {a.start}')
    fig.tight_layout(); fig.savefig(out / 'density_heatmap.png', dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 11)); TL.draw(ax, topo, None)
    for n, (area, kind, rects_) in Z.items():
        g = S_.set_index('zone').loc[n, 'LOS_p95']
        for x, y, ww, hh in rects_: ax.add_patch(Rectangle((x, y), ww, hh, fc=LOS_COLOR[g], ec='k', lw=.3, alpha=.85, zorder=4))
        x, y, ww, hh = rects_[0]; ax.annotate(f'{n.split(" (")[0].split(":")[0]}\np95 {S_.set_index("zone").loc[n, "p95_density"]:.2f} p/m2 ({g})',
                                             (x + ww / 2, y + hh / 2), fontsize=7, ha='center', zorder=6, bbox=dict(fc='white', ec='none', alpha=.8, pad=1))
    W_, H_ = TL.LAYOUT['bounds']; ax.set(xlim=(0, W_), ylim=(0, H_), aspect='equal', title=f'Hotspots: 95th-percentile density and Fruin LOS by zone, {a.start} (areas approximate)')
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=LOS_COLOR[g]) for g in 'ABCDEF'], labels=[f'LOS {g}' for g in 'ABCDEF'], loc='lower left', fontsize=8)
    fig.tight_layout(); fig.savefig(out / 'hotspot_map.png', dpi=110); plt.close(fig)
    print(f'\nwrote {out}/: bottlenecks.csv density_summary.csv density_minutes.csv compartments_density.csv gate_flow.csv density_heatmap.png hotspot_map.png')

if __name__ == '__main__':
    main()
