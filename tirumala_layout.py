"""Tirumala temple layout -> Vadere-style .scenario that temple_des.py and pedestrians.py read.

Everyone walks inside WALLED CHANNELS. The channel network is CHANNELS below (centre line + width). Walls are
generated automatically along every channel edge, with openings only where a channel meets a compartment door,
a VQC-I hall, a station building or an arrival point, so pilgrims cannot cut across the site.

Route (same order as Kundan's scenario):
  arrival points -> east road -> 1000 SSD token / QR check -> 1001 security -> [1002 Kalyanakatta]
  -> north road (outside line + footway) -> Narayanagiri sheds -> 31 compartments of VQC-II (1100-1130)
  -> VQC-II corridor -> free-darshan corridor and overhead bridge -> Mahadwaram -> Vendi Vakili
  -> Bangaru Vakili -> 1200 darshan -> exit lane -> 1300 laddu counters -> 1400 exit.
  Pre-registered pilgrims (Rs 300 SED, VIP): security -> south road -> VQC-I halls -> token corridor -> Mahadwaram.

Geometry status: TOPOLOGY and SEQUENCE follow public descriptions (Wikipedia 'Vaikuntam Queue Complex',
'Architecture of Tirumala Venkateswara Temple', TTD bulletins). POSITIONS AND SIZES ARE APPROXIMATE (no surveyed
plan is public); every number is in LAYOUT / CHANNELS / NETWORK / SOURCES so it can be replaced from a survey.

  python tirumala_layout.py      # writes Tirumala_Layout_31_Compartments.scenario + layout.png
"""
import json, math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / 'Temple_Pilgrim_Flow_Sequential_Rooms_500_v2.scenario'   # model settings are reused from Kundan's file

LAYOUT = dict(                       # metres; ALL APPROXIMATE, replace with surveyed values
    bounds=(1400, 1100),
    temple=(700, 480),               # garbhagriha centre; the temple faces east
    outer_wall=(120, 84), mahadwaram=6,   # Sampangi prakaram enclosure, east gopuram opening
    inner_wall=(62, 46), vendi_vakili=4,  # Vimana prakaram enclosure, silver door
    sanctum=(8, 8), bangaru_vakili=4,     # garbhagriha block, golden door
    mada_street=25, pushkarini=(95, 64),  # Swami Pushkarini north of the temple
    vqc2_origin=(900, 760), vqc2_corridor=6, compartments=31, comp_size=(18, 22), comp_capacity=450,
    vqc1_centre=(560, 330), vqc1_halls=19, hall_size=(10, 14),
    kalyanakatta=(980, 300, 60, 40), laddu=(815, 555, 50, 30), exit=(876, 532, 8, 16),
    token_check=(1315, 856, 10, 8), security=(1315, 896, 10, 8),
)
# Walled channels: name -> (centre line, width m). Orthogonal segments only.
CHANNELS = {
    'East road':                 ([(1320, 150), (1320, 1080)], 10),
    'Bus stand link':            ([(1345, 630), (1320, 630)], 6),
    'Footpath arrivals link':    ([(1345, 310), (1320, 310)], 6),
    'Cottages link':             ([(1010, 125), (1010, 200)], 6),
    'South road':                ([(555, 200), (1320, 200)], 10),
    'Kalyanakatta road':         ([(1040, 320), (1320, 320)], 8),
    'North road (outside line + footway)': ([(1332, 1067.5), (292.5, 1067.5), (292.5, 245)], 25),
    'ATC link':                  ([(335, 905), (292.5, 905)], 6),
    'Narayanagiri sheds':        ([(1240, 1060), (1240, 782)], 10),
    'VQC-II corridor':           ([(1245, 785), (887, 785)], 6),
    'Free-darshan corridor and bridge': ([(890, 785), (890, 420), (800, 420), (800, 480), (782, 480)], 4),
    'VQC-I and token corridor':  ([(560, 200), (560, 258), (640, 258), (640, 410), (790, 410), (790, 478.8), (782, 478.8)], 4),
    'Temple lanes: Mahadwaram, Vendi Vakili, Bangaru Vakili': ([(786, 480), (702, 480)], 4),
    'Exit lane':                 ([(784, 481.2), (784, 540), (840, 540), (880, 540)], 4),
    'Laddu link':                ([(840, 540), (840, 556)], 6),
}
# Walkable network used to route walkers between stations (footway lines that lie inside the channels)
NETWORK = [[(1345, 630), (1320, 630)], [(1345, 310), (1320, 310)], [(1010, 125), (1010, 200)], [(335, 905), (285, 905)],
           [(1320, 200), (1320, 310), (1320, 320), (1320, 630), (1320, 860), (1320, 900), (1320, 1075)],
           [(560, 200), (1010, 200), (1320, 200)], [(1040, 320), (1320, 320)], [(1320, 1075), (285, 1075), (285, 905), (285, 250)]]
STATION_POINT = {1000: (1320, 860), 1001: (1320, 900), 1002: (1040, 320), 1300: (840, 556), 1400: (880, 540)}
SOURCE_POINT = {'RTC bus stand': (1345, 630), 'ATC car parking': (335, 905), 'Alipiri / Srivari Mettu footpaths': (1345, 310), 'Rooms and cottages': (1010, 125)}
FOOTWAY_JOIN = (1320, 1075)
OUTSIDE_QUEUE = [(1240, 790), (1240, 1062), (300, 1062), (300, 250)]     # centre line: head at the compartments, tail past ATC
FREE_LANE = [(704, 480), (782, 480), (800, 480), (800, 420), (890, 420), (890, 785), (1240, 785)]   # sanctum -> back along corridor
PRE_LANE = [(704, 478.8), (782, 478.8), (790, 478.8), (790, 410), (640, 410), (640, 258), (560, 258), (560, 200)]
EXIT_LANE = [(704, 481.2), (784, 481.2), (784, 540), (840, 540)]
SOURCES = {   # name: (x, y, w, h, share of arrivals). ASSUMPTION
    'RTC bus stand': (1345, 625, 10, 10, .30), 'ATC car parking': (335, 900, 10, 10, .25),
    'Alipiri / Srivari Mettu footpaths': (1345, 305, 10, 10, .10), 'Rooms and cottages': (1005, 115, 10, 10, .35),
}

# Emergency exits on the enclosed pilgrim route (VQC-II, corridors, temple lanes). ASSUMPTION: positions chosen where
# the route is longest or densest with no other way out, each opening onto open ground (no channel beyond the door).
# id: (name, point on the walkable line, door rect (x, y, w, h) cut through the channel wall, door width m, outward direction, why)
EMERGENCY_EXITS = {
    'E1': ('VQC-II west end', (884, 785), (881.5, 782, 3, 6), 6, (-1, 0), 'west end of the 31-compartment corridor (compartments 1-16)'),
    'E2': ('VQC-II east end', (1248, 785), (1247.5, 782, 3, 6), 6, (1, 0), 'east end of the compartment corridor, by the Narayanagiri sheds'),
    'E3': ('Free-darshan corridor', (890, 600), (891.5, 598, 3, 4), 4, (1, 0), 'half-way along the 365 m corridor to the bridge'),
    'E4': ('Bridge landing by Mahadwaram', (800, 450), (801.5, 448, 3, 4), 4, (1, 0), 'where the bridge comes down beside the temple, before the lanes merge at Mahadwaram; serves the temple lanes'),
    'E5': ('South Mada street corner', (790, 410), (787.5, 405.5, 5, 3), 4, (0, -1), 'where the pre-registered corridor leaves the south Mada street for Mahadwaram; the pre-registered line reaches this far'),
}
NORMAL_EXIT = ('X', 'Normal exit (Akhilandam)', (880, 540))   # always open in an evacuation
ENTRY_GATE = ('G', 'Sheds entry gate (Narayanagiri)', (1240, 1062), 6)   # where the outside line enters the sheds; always open. ASSUMPTION: 6 m
# Candidate gate positions for optimise_gates.py and the player's "Gate optimiser" tab.
#   A: between the entry gate and the compartments (Narayanagiri sheds), every 10 m, 4 m door on the east side.
#   B: after the compartments: the 2 m gaps between compartments (a passage out between two compartments), the two ends
#      of the compartment corridor (6 m) and the free-darshan corridor every 10 m (4 m door). ASSUMPTION: open ground behind each.
def gate_candidates(L=None):
    L = L or LAYOUT; out = {'A': [], 'B': []}
    for y in range(1052, 795, -10): out['A'].append(dict(x=1240, y=y, door=(1244.5, y - 2, 3, 4), width=4, out=(1, 0), where='Narayanagiri sheds'))
    boxes = compartment_boxes(L)
    for row, wy, oy in ((0, 779.5, -1), (1, 787.5, 1)):
        xs = sorted((b[0], b[0] + b[2]) for b in boxes if b[4] == row)
        for (a0, a1), (b0, b1) in zip(xs, xs[1:]):
            if b0 - a1 >= 1.5: xc = (a1 + b0) / 2; out['B'].append(dict(x=xc, y=785, door=(a1, wy, b0 - a1, 3), width=round(b0 - a1, 2), out=(0, oy),
                                                                      where=f'between compartments ({"south" if oy < 0 else "north"} side)'))
    out['B'] += [dict(x=884, y=785, door=(881.5, 782, 3, 6), width=6, out=(-1, 0), where='VQC-II corridor, west end'),
                 dict(x=1248, y=785, door=(1247.5, 782, 3, 6), width=6, out=(1, 0), where='VQC-II corridor, east end')]
    for y in range(775, 425, -10): out['B'].append(dict(x=890, y=y, door=(891.5, y - 2, 3, 4), width=4, out=(1, 0), where='Free-darshan corridor'))
    for x in range(880, 805, -10): out['B'].append(dict(x=x, y=420, door=(x - 2, 415.5, 4, 3), width=4, out=(0, -1), where='Bridge, south side'))
    for y in (430, 440, 460, 470): out['B'].append(dict(x=800, y=y, door=(801.5, y - 2, 3, 4), width=4, out=(1, 0), where='Bridge landing by Mahadwaram'))
    for seg, cs in out.items():
        for k, c_ in enumerate(cs): c_['id'] = f'{seg}{k:02d}'
    return out


def optimised_gates():
    """Gates chosen by optimise_gates.py (optimised_gates.json next to this file): ids A1.. (sheds) and B1.. (after the compartments)."""
    f = HERE / 'optimised_gates.json'
    return json.loads(f.read_text())['gates'] if f.exists() else []


# Walkable lines of the enclosed route used by the evacuation model (centre line, width m). They share vertices at
# junctions; every exit point above is a vertex. The outside line, sheds and roads are open ground, not part of it.
EVAC_NETWORK = {
    'Narayanagiri sheds':               ([(1240, 1062), (1240, 785)], 10),   # entry gate -> head of the outside line at the compartments
    'VQC-II corridor':                  ([(1248, 785), (1240, 785), (890, 785), (884, 785)], 6),
    'Free-darshan corridor and bridge': ([(890, 785), (890, 600), (890, 420), (800, 420), (800, 450), (800, 480), (790, 480), (784, 480)], 4),
    'VQC-I and token corridor':         ([(560, 200), (560, 258), (640, 258), (640, 410), (790, 410), (790, 480)], 4),
    'Temple lanes':                     ([(784, 480), (703, 480)], 4),
    'Exit lane':                        ([(784, 480), (784, 540), (840, 540), (880, 540)], 4),
    'Laddu link':                       ([(840, 540), (840, 556)], 6),
}

CONST = 'org.vadere.state.attributes.distributions.AttributesConstantDistribution'
def rect(x, y, w, h): return dict(x=round(float(x), 2), y=round(float(y), 2), width=round(float(w), 2), height=round(float(h), 2), type='RECTANGLE')
def target(i, r, servers, service_s, name):
    return dict(id=i, shape=r, visible=True, absorber=dict(enabled=i == 1400, deletionDistance=0.1),
                waiter=dict(enabled=i != 1400, distribution=dict(type=CONST, updateFrequency=service_s), individualWaiting=True),
                leavingSpeed=-1.0, parallelEvents=servers, name=name)
def walls(cx, cy, w, h, gap, t=1.5):
    """Enclosure with one opening of width gap in the east wall."""
    x0, y0 = cx - w / 2, cy - h / 2; g = (h - gap) / 2
    return [rect(x0, y0, w, t), rect(x0, y0 + h - t, w, t), rect(x0, y0, t, h), rect(x0 + w - t, y0, t, g), rect(x0 + w - t, y0 + h - g, t, g)]
def channel_rects(pts, w):
    return [(min(xa, xb) - w / 2, min(ya, yb) - w / 2, abs(xb - xa) + w, abs(yb - ya) + w) for (xa, ya), (xb, yb) in zip(pts, pts[1:])]

def compartment_boxes(L=LAYOUT):
    x0, y0 = L['vqc2_origin']; cw, ch = L['comp_size']; corr = L['vqc2_corridor']; out = []
    for k in range(L['compartments']):
        row, col = (0, k) if k < 16 else (1, k - 16)
        x = x0 + col * (cw + 2) + (0 if row == 0 else (cw + 2) / 2); y = y0 + (0 if row == 0 else ch + corr)
        out.append((x, y, cw, ch, row))
    return out

def hall_boxes(L=LAYOUT):
    cx, cy = L['vqc1_centre']; hw, hh = L['hall_size']; n = L['vqc1_halls']; out = []
    for k in range(n):
        a = math.pi * (0.1 + 0.8 * k / (n - 1)); out.append((cx + 70 * math.cos(a) - hw / 2, cy - 70 * math.sin(a) - hh / 2 - 3, hw, hh))
    return out

def floor_grid(res=0.5):
    W, H = LAYOUT['bounds']; f = np.zeros((int(H / res), int(W / res)), bool)
    for pts, w in CHANNELS.values():
        for x, y, ww, hh in channel_rects(pts, w): f[int(round(y / res)):int(round((y + hh) / res)), int(round(x / res)):int(round((x + ww) / res))] = True
    return f, res

def channel_walls(opens, res=0.5, t=0.4):
    """Walls along the edge of the union of all channels, left open where a channel meets a room, hall, station or source."""
    floor, res = floor_grid(res); op = np.zeros_like(floor)
    for x, y, w, h in opens: op[max(0, int(y / res)):int(math.ceil((y + h) / res)), max(0, int(x / res)):int(math.ceil((x + w) / res))] = True
    blocked = ~floor & ~op; out = []
    def runs(v):
        d = np.diff(np.r_[0, v.astype(np.int8), 0]); return zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))
    pad = lambda a: np.pad(a, 1, constant_values=True)
    B = pad(blocked)
    up, down = floor & B[2:, 1:-1], floor & B[:-2, 1:-1]; right, left = floor & B[1:-1, 2:], floor & B[1:-1, :-2]
    for j in range(floor.shape[0]):
        for a, b in runs(up[j]): out.append(rect(a * res, (j + 1) * res - t / 2, (b - a) * res, t))
        for a, b in runs(down[j]): out.append(rect(a * res, j * res - t / 2, (b - a) * res, t))
    for i in range(floor.shape[1]):
        for a, b in runs(right[:, i]): out.append(rect((i + 1) * res - t / 2, a * res, t, (b - a) * res))
        for a, b in runs(left[:, i]): out.append(rect(i * res - t / 2, a * res, t, (b - a) * res))
    return out

def build(L=LAYOUT):
    tx, ty = L['temple']; obs, tg, src, meas, labels = [], [], [], [], {}
    W, H = L['bounds']
    obs += [rect(0, 0, W, 1), rect(0, H - 1, W, 1), rect(0, 0, 1, H), rect(W - 1, 0, 1, H)]
    # temple: outer prakaram (Mahadwaram), inner prakaram (Vendi Vakili), sanctum block (Bangaru Vakili), all opening east
    obs += walls(tx + 20, ty, *L['outer_wall'], L['mahadwaram']); labels['Mahadwaram'] = (tx + 92, ty - 30)
    obs += walls(tx + 6, ty, *L['inner_wall'], L['vendi_vakili']); labels['Vendi Vakili'] = (tx + 37, ty + 30)
    sw, sh = L['sanctum']; obs += walls(tx, ty, sw + 6, sh + 6, L['bangaru_vakili']); labels['Bangaru Vakili'] = (tx + 8, ty - 16)
    labels['Ananda Nilayam (1200 darshan)'] = (tx + 20, ty - 55)
    tg.append(target(1200, rect(tx + 2, ty - 2, 4, 4), 6, 10.0, 'Darshan at garbhagriha'))
    ow, oh = L['outer_wall']; m = L['mada_street']; by1 = ty + oh / 2 + m
    pw, ph = L['pushkarini']; obs.append(rect(tx + 20 - pw / 2, by1 + 10, pw, ph)); labels['Swami Pushkarini'] = (tx + 20, by1 + 10 + ph / 2)
    obs.append(rect(tx + 20 - ow / 2 - m - 60, by1 + 15, 50, 60))
    halls = hall_boxes(L)
    for k, hb in enumerate(halls): meas.append(dict(id=500 + k, shape=rect(*hb), visible=True, name=f'VQC-I hall {k + 1}'))
    labels['VQC-I halls (pre-registered)'] = (560, 345)
    rooms = []
    for k, (x, y, cw, ch, row) in enumerate(compartment_boxes(L)):
        tg.append(target(1100 + k, rect(x + 1, y + (ch - 1.6 if row == 0 else 1.2), cw - 2, 0.4), 0, 3600.0, f'VQC-II compartment {k + 1}'))
        meas.append(dict(id=401 + k, shape=rect(x + 1, y + 1, cw - 2, ch - 2), visible=True, name=f'Compartment {k + 1}'))
        door_y = y + ch - .3 if row == 0 else y; back_y = y if row == 0 else y + ch - .3
        obs += [rect(x, back_y, cw, .3), rect(x, y, .3, ch), rect(x + cw - .3, y, .3, ch), rect(x, door_y, cw / 2 - 1.5, .3), rect(x + cw / 2 + 1.5, door_y, cw / 2 - 1.5, .3)]
        rooms.append((x + .3, y + .3, cw - .6, ch - .6))
    labels['VQC-II: 31 compartments'] = (1065, 830); labels['Narayanagiri sheds'] = (1200, 930)
    labels['North road: outside line + footway'] = (760, 1040); labels['Free-darshan corridor + bridge'] = (1000, 560)
    labels['Token / SED corridor'] = (700, 395); labels['East road'] = (1365, 760); labels['South road'] = (900, 185)
    stations = [(1000, L['token_check'], 40, 10.0, 'SSD token / QR check'), (1001, L['security'], 40, 8.0, 'Security and baggage scan'),
                (1002, L['kalyanakatta'], 300, 90.0, 'Kalyanakatta (tonsure)'), (1300, L['laddu'], 60, 20.0, 'Laddu prasadam counters'),
                (1400, L['exit'], 0, 0.0, 'Exit (Akhilandam)')]
    for i, r, sv, st, name in stations: tg.append(target(i, rect(*r), sv, st, name))
    labels['1002 Kalyanakatta'] = (1010, 350); labels['1300 Laddu'] = (840, 592); labels['1000 token / 1001 security'] = (1270, 880)
    for k, (name, (pts, w)) in enumerate(CHANNELS.items()):
        for r in channel_rects(pts, w): meas.append(dict(id=700 + k, shape=rect(*r), visible=True, name=f'Channel: {name}'))
    for k, (eid, (name, _, door, *_)) in enumerate(EMERGENCY_EXITS.items()):
        meas.append(dict(id=900 + k, shape=rect(*door), visible=True, name=f'Emergency exit {eid}: {name}'))
    og = optimised_gates()
    for k, g in enumerate(og): meas.append(dict(id=950 + k, shape=rect(*g['door']), visible=True, name=f'Optimised gate {g["id"]}: {g["where"]}'))
    opens = rooms + halls + [s[1] for s in stations] + [s[:4] for s in SOURCES.values()] + [e[2] for e in EMERGENCY_EXITS.values()] + [tuple(g['door']) for g in og]
    obs += channel_walls(opens)
    sid = 3000
    for name, (x, y, w, h, share) in SOURCES.items():
        for walk in (True, False):
            for ton in (True, False):
                route = ([1000] if walk else []) + [1001] + ([1002] if ton else []) + [1100] + [1200, 1300, 1400]
                wt = share * (.62 if walk else .38) * (.38 if ton else .62) * 100
                src.append(dict(id=sid, shape=rect(x, y, w, h), visible=True, targetIds=route, name=name,
                                spawner=dict(type='org.vadere.state.attributes.spawner.AttributesRegularSpawner', constraintsElementsMax=max(1, round(wt)),
                                             constraintsTimeStart=0.0, constraintsTimeEnd=86400.0, eventPositionRandom=True, eventPositionGridCA=False,
                                             eventPositionFreeSpace=True, eventElementCount=1, eventElement=None,
                                             distribution=dict(type=CONST, updateFrequency=10.0)), groupSizeDistribution=[1.0]))
                sid += 1
        labels[name] = (x + 5, y + 22)
    return obs, tg, src, meas, labels

def draw(ax, topo, labels=None, label_size=8, wall_lw=.6):
    from matplotlib.patches import Rectangle
    for mm in topo['measurementAreas']:
        a = mm['shape']; n = mm.get('name', '')
        fc = '#e2e8f0' if n.startswith('Channel') else '#fde7c4' if n.startswith('Compartment') else '#dbeafe' if n.startswith('VQC-I') else '#f1f5f9'
        ax.add_patch(Rectangle((a['x'], a['y']), a['width'], a['height'], fc=fc, ec='none', zorder=0))
    for x in topo['targets']:
        if 1100 <= x['id'] < 1200: continue
        a = x['shape']; ax.add_patch(Rectangle((a['x'], a['y']), a['width'], a['height'], fc='#fcd34d' if x['id'] != 1200 else '#f59e0b', ec='#b45309', lw=.4, zorder=1))
    for o in topo['obstacles']:
        a = o['shape']; ax.add_patch(Rectangle((a['x'], a['y']), a['width'], a['height'], fc='#1e293b', ec='#1e293b', lw=wall_lw, zorder=2))
    for s in topo['sources']:
        a = s['shape']; ax.add_patch(Rectangle((a['x'], a['y']), a['width'], a['height'], fc='#16a34a', ec='none', zorder=1))
    for k, (x, y) in (labels or {}).items():
        ax.annotate(k, (x, y), fontsize=label_size, ha='center', zorder=6, bbox=dict(fc='white', ec='none', alpha=.75, pad=1))
    ogd = {g['id']: g for g in optimised_gates()}
    for mm in topo['measurementAreas']:   # emergency exits and optimised gates: door gap, arrow out, id
        n = mm.get('name', '')
        if not (n.startswith('Emergency exit') or n.startswith('Optimised gate')): continue
        eid = n.split()[2].rstrip(':')
        if eid in EMERGENCY_EXITS: _, (px, py), _, _, (dx, dy), _ = EMERGENCY_EXITS[eid]
        elif eid in ogd: px, py, (dx, dy) = ogd[eid]['x'], ogd[eid]['y'], ogd[eid]['out']
        else: continue
        ax.annotate('', (px + dx * 22, py + dy * 22), (px, py), zorder=7, arrowprops=dict(arrowstyle='-|>', color='#047857', lw=1.6))
        ax.annotate(eid, (px + dx * 30, py + dy * 30), fontsize=label_size, ha='center', va='center', color='white', weight='bold', zorder=8,
                    bbox=dict(boxstyle='round,pad=.25', fc='#047857' if eid in EMERGENCY_EXITS else '#6a4ce2', ec='white', lw=.8))

def write(path=HERE / 'Tirumala_Layout_31_Compartments.scenario', png=HERE / 'layout.png'):
    obs, tg, src, meas, labels = build()
    sc = json.loads(TEMPLATE.read_text()); t = sc['scenario']['topography']
    W, H = LAYOUT['bounds']; t['attributes']['bounds'] = dict(x=0.0, y=0.0, width=float(W), height=float(H))
    t['obstacles'] = [dict(id=10000 + k, shape=s, visible=True) for k, s in enumerate(obs)]
    t['targets'] = tg; t['sources'] = src; t['measurementAreas'] = meas
    sc['name'] = path.stem
    sc['description'] = ('Tirumala pilgrim flow, 31 VQC-II compartments (targets 1100-1130), walled channels. Geometry approximate: '
                         'topology and sequence from public descriptions, positions and sizes to be replaced from a survey. See tirumala_layout.py.')
    path.write_text(json.dumps(sc))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(20, 9), gridspec_kw=dict(width_ratios=[1.3, 1]))
    draw(axs[0], t, labels, 8, .6); axs[0].set(xlim=(0, W), ylim=(0, H), aspect='equal')
    draw(axs[1], t, {k: v for k, v in labels.items() if 640 < v[0] < 920 and 380 < v[1] < 600}, 9, .3); axs[1].set(xlim=(640, 920), ylim=(380, 600), aspect='equal')
    axs[0].set_title('Tirumala pilgrim flow: walled channels, 31 compartments (approximate geometry)'); axs[1].set_title('Temple close-up: lanes through Mahadwaram, Vendi Vakili, Bangaru Vakili')
    fig.tight_layout(); fig.savefig(png, dpi=110); plt.close(fig)
    print(f'wrote {path.name}: {len(obs)} obstacles, {len(meas)} areas, {len(tg)} targets, {len(src)} sources; {png.name}')
    return path

if __name__ == '__main__':
    write()
