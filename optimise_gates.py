"""Where to put emergency gates: any number between the entry gate and the compartments, then any number after them.

Stage A looks at the Narayanagiri sheds, the walled stretch from the sheds entry gate to the head of the outside line at the
compartments (candidates every 10 m, 4 m doors). Stage B looks after the compartments (candidates: the 2 m gaps between
compartments, the two ends of the compartment corridor, and every 10 m of the free-darshan corridor and bridge). Every
candidate is evacuated with evacuation.py's model from the same starting state:
  1. greedy: add the gate that helps most, one at a time (--a-max gates in A, default 3; --b in B, default 2), stopping
     early if no gate helps or no candidate is left at the minimum spacing;
  2. refine: move each gate in turn to its best position with the others fixed, until no move helps;
  3. stage B starts from the base exits plus the 3 A gates and adds 2 more the same way.
Gates stay at least --min-spacing (30 m) from any other open gate. The score is the average time a pilgrim needs to get out (--objective mean; or p95 = time until 95 % are out, all =
time until everyone is out). Gates already open in the base plan (--base, default E1-E5) stay open and their places are
not candidates. The starting state is the design case by default: the busiest minute of the day with the sheds and all
31 compartments full (--state twin uses the twin as it is at that minute).

  python optimise_gates.py                          # 11 Dec 2026, design case, base E1-E5 -> gate_results/
  python optimise_gates.py --base none              # from scratch: only the normal exit and the sheds entry gate open
  python optimise_gates.py --a-max 5 --b 4 --objective p95
  python optimise_gates.py --save                   # also write optimised_gates.json, rebuild the layout, update the twin

Writes: results.csv (every stage), scans.csv (score of every candidate position in the final pass), gates.csv, and
figures gate_map.png, gate_scans.png, gate_gain.png, gate_curves.png.
"""
import argparse, json, math, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import tirumala_layout as TL
import evacuation as EV

HERE = Path(__file__).resolve().parent
COL = dict(A='#6a4ce2', B='#f47230', base='#047857', grey='#7a7a7a')


def route_pos(x, y):
    """Metres along the walk-in route from the sheds entry gate (for plotting candidates on one axis)."""
    if x == 1240 and y >= 785: return 1062 - y
    if y == 785 and x >= 890: return 277 + (1240 - x)
    if y == 785: return 277 + 350 + (890 - x) * -1   # west of the free corridor junction (E1 end): just past the junction
    if x == 890: return 627 + (785 - y)
    if y == 420: return 992 + (890 - x)
    return 1082 + (y - 420)


class Search:
    def __init__(self, net, n0, base, objective, spacing=30.0):
        self.net, self.n0, self.base, self.obj, self.spacing = net, n0, base, objective, spacing; self.memo = {}; self.runs = 0
        self.N0 = float(np.sum(n0))

    def run(self, extra):
        key = tuple(sorted(c['id'] for c in extra))
        if key not in self.memo:
            s, used = EV.simulate(self.net, self.n0, EV.gates(self.net, self.base, extra)); self.runs += 1
            m = dict(mean=EV.mean_time_out(s, self.N0), p95=EV.clear_time(s, .95, self.N0) / 60, all=EV.clear_time(s, 1, self.N0) / 60)
            self.memo[key] = (m, s, used)
        return self.memo[key]

    def score(self, extra):
        m = self.run(extra)[0]; return (m[self.obj], m['mean'])   # ties broken by the mean time out

    def place(self, fixed, cands, k, label, log):
        """Greedy then refine k gates from cands, with the gates in fixed kept open. Returns gates, per-k results, final scans."""
        chosen, per_k = [], []
        for i in range(k):
            allowed = [c for c in cands if self.ok(c, fixed, chosen)]
            if not allowed: log(f'  {label}{i + 1}: no candidate position left at least {self.spacing:g} m from the other gates; stopping at {len(chosen)}'); break
            best = min(allowed, key=lambda c: self.score(fixed + chosen + [c]))
            if self.score(fixed + chosen + [best]) >= self.score(fixed + chosen):   # 'up to k': stop when another gate no longer helps
                log(f'  {label}{i + 1}: no position improves on {len(chosen)} gate(s); stopping'); break
            chosen.append(best)
            chosen = self.refine(fixed, cands, chosen)
            m = self.run(fixed + chosen)[0]; per_k.append((list(chosen), m))
            log(f'  {label}{i + 1}: {", ".join(f"{c["where"]} ({c["x"]:.0f}, {c["y"]:.0f})" for c in chosen)} -> mean {m["mean"]:.1f} min, 95 % out {m["p95"]:.1f} min, all out {m["all"]:.1f} min  [{self.runs} runs]')
        scans = []
        for i, g in enumerate(chosen):   # final pass: score of every position for gate i, the others fixed
            others = [c for j, c in enumerate(chosen) if j != i]
            for c in cands:
                if not self.ok(c, fixed, others): continue
                m = self.run(fixed + others + [c])[0]; scans.append(dict(gate=f'{label}{i + 1}', candidate=c['id'], x=c['x'], y=c['y'], where=c['where'], route_m=route_pos(c['x'], c['y']), **m, chosen=c['id'] == g['id']))
        return chosen, per_k, scans

    def ok(self, c, fixed, same):
        """A candidate is allowed if it is at least --min-spacing (straight line) from every other open gate."""
        others = list(fixed) + list(same) + [g for g in self.net['exits'] if g['id'] in self.base]
        return all(math.dist((c['x'], c['y']), (o['x'], o['y'])) >= self.spacing for o in others)

    def refine(self, fixed, cands, chosen):
        improved = True
        while improved and len(chosen) > 1:
            improved = False
            for i in range(len(chosen)):
                others = chosen[:i] + chosen[i + 1:]
                best = min((c for c in cands if self.ok(c, fixed, others)), key=lambda c: self.score(fixed + others + [c]))
                if best['id'] != chosen[i]['id'] and self.score(fixed + others + [best]) < self.score(fixed + chosen):
                    chosen = others[:i] + [best] + others[i:]; improved = True
        return chosen


def figures(net, S, base, A, B, res, scans, title, out):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    topo = json.loads((HERE / 'Tirumala_Layout_31_Compartments.scenario').read_text())['scenario']['topography']
    # 1. map
    fig, ax = plt.subplots(figsize=(12, 10)); TL.draw(ax, topo, None, wall_lw=.5)
    sc = pd.DataFrame(scans)
    for seg, col in (('A', COL['A']), ('B', COL['B'])):
        for c in net['candidates'][seg]: ax.plot(c['x'], c['y'], 'o', ms=3, color='#9a9a9a', zorder=6)
    for lab, gs, col in (('A', A, COL['A']), ('B', B, COL['B'])):
        for i, g in enumerate(gs):
            dx, dy = g['out']; ax.annotate('', (g['x'] + dx * 25, g['y'] + dy * 25), (g['x'], g['y']), zorder=8, arrowprops=dict(arrowstyle='-|>', color=col, lw=2))
            ax.annotate(f'{lab}{i + 1}', (g['x'] + dx * 36, g['y'] + dy * 36), ha='center', va='center', color='white', weight='bold', fontsize=9, zorder=9,
                        bbox=dict(boxstyle='round,pad=.3', fc=col, ec='white'))
    for gid in base:
        g = next(x for x in net['exits'] if x['id'] == gid); ax.plot(g['x'], g['y'], 's', ms=7, color=COL['base'], zorder=7)
    for g in net['exits']:
        if g['normal']: ax.plot(g['x'], g['y'], 'D', ms=7, color='#191919', zorder=7); ax.annotate(g['name'], (g['x'] + 8, g['y'] + 8), fontsize=8, zorder=9, bbox=dict(fc='white', ec='none', alpha=.8))
    ax.set(xlim=(560, 1340), ylim=(370, 1090), title=title + '\nviolet: gates between the entry gate and the compartments (A); orange: gates after the compartments (B);\n'
           'green squares: base exits kept open; black diamonds: normal ways out; grey dots: candidate positions'); ax.title.set_fontsize(10)
    fig.tight_layout(); fig.savefig(out / 'gate_map.png', dpi=120); plt.close(fig)
    # 2. scans
    gates_ = list(dict.fromkeys(sc.gate)); fig, axs = plt.subplots(1, len(gates_), figsize=(4.2 * len(gates_), 4), sharey=True, squeeze=False)
    for a, gname in zip(axs[0], gates_):
        d = sc[sc.gate == gname].sort_values('route_m'); col = COL[gname[0]]
        a.plot(d.route_m, d['mean'], 'o-', ms=3, lw=1, color=col); ch = d[d.chosen]
        a.plot(ch.route_m, ch['mean'], 'o', ms=10, mfc='none', mec='#191919', mew=2)
        a.annotate(f'{gname}: {ch["mean"].iloc[0]:.2f} min', (ch.route_m.iloc[0], ch['mean'].iloc[0]), xytext=(0, 12), textcoords='offset points', ha='center', fontsize=8)
        a.set(title=f'Moving {gname}, the others fixed', xlabel='Metres from the sheds entry gate along the route'); a.grid(alpha=.2); a.spines[['top', 'right']].set_visible(False); a.title.set_fontsize(10)
    axs[0][0].set_ylabel('Average minutes to get out'); fig.suptitle('Why each gate is where it is: score of every candidate position (circled: chosen)', fontsize=11)
    fig.tight_layout(); fig.savefig(out / 'gate_scans.png', dpi=120); plt.close(fig)
    # 3. gain
    fig, ax = plt.subplots(figsize=(10, 4.6)); x = np.arange(len(res)); w = .38
    b1 = ax.bar(x - w / 2, res['mean'], w, color=COL['grey'], label='average minutes to get out'); b2 = ax.bar(x + w / 2, res['all'], w, color='#257de0', label='minutes until everyone is out')
    for r_, v in list(zip(b1, res['mean'])) + list(zip(b2, res['all'])): ax.annotate(f'{v:.1f}', (r_.get_x() + r_.get_width() / 2, v), xytext=(0, 2), textcoords='offset points', ha='center', fontsize=8)
    ax.set_xticks(x, res.stage, fontsize=8); ax.set_ylabel('Minutes'); ax.legend(frameon=False, fontsize=8); ax.grid(axis='y', alpha=.2); ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('What each added gate buys', fontsize=10, loc='left'); fig.tight_layout(); fig.savefig(out / 'gate_gain.png', dpi=120); plt.close(fig)
    # 4. curves
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    for lab, extra, col, ls in (('base' if base else 'normal ways out only', [], COL['grey'], '-'), (f'+ A1-A{len(A)}', A, COL['A'], '-'), (f'+ A1-A{len(A)} + B1-B{len(B)}', A + B, COL['B'], '-')):
        s = S.run(extra)[1]; axs[0].plot(s.time_s / 60, s.inside / 1000, color=col, lw=2, ls=ls, label=lab); axs[1].plot(s.time_s / 60, s.in_sheds / 1000, color=col, lw=2, label=lab)
    for a, t_ in zip(axs, ('Pilgrims still inside the route', 'Pilgrims still in the sheds (entry gate to compartments)')):
        a.set(xlabel='Minutes after the alarm', ylabel='Thousands', xlim=(0, None), ylim=(0, None), title=t_); a.legend(frameon=False, fontsize=8); a.grid(alpha=.2); a.spines[['top', 'right']].set_visible(False); a.title.set_fontsize(10)
    fig.tight_layout(); fig.savefig(out / 'gate_curves.png', dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--date', default='2026-12-11'); ap.add_argument('--time', help='HH:MM; default the busiest minute of the day')
    ap.add_argument('--state', choices=['design', 'twin'], default='design', help='design: sheds and compartments full; twin: as the twin shows it')
    ap.add_argument('--groups', action='store_true', help='start from the groups-and-ages twin (slow groups at their own pace)')
    ap.add_argument('--base', nargs='*', default=list(TL.EMERGENCY_EXITS), help='gates kept open (default E1-E5); --base none for only the normal ways out')
    ap.add_argument('--a-max', type=int, default=3, help='gates between the entry gate and the compartments (any number)'); ap.add_argument('--b', type=int, default=2, help='gates after the compartments (any number)')
    ap.add_argument('--objective', choices=['mean', 'p95', 'all'], default='mean')
    ap.add_argument('--min-spacing', type=float, default=30, help='metres between any two gates (so one blocked gate does not take out both)')
    ap.add_argument('--out', type=Path, default=Path('gate_results')); ap.add_argument('--save', action='store_true', help='write optimised_gates.json, rebuild the layout and update the twin')
    a = ap.parse_args(); base = [] if a.base in (['none'], []) else a.base
    idx, doc = EV.load_twin(a.date, a.groups); L = idx['layout']; net = EV.network()
    net['exits'] = [g for g in net['exits'] if g['kind'] != 'opt']   # optimise from E1-E5 and the normal ways out, not from an earlier result
    m = (lambda h, mm: h * 60 + mm)(*map(int, a.time.split(':'))) if a.time else EV.busiest_minute(net, doc, L, idx['sample'])
    n0, off = EV.initial_state(net, doc, L, m * 60, idx['sample'], a.state == 'design')
    when = f'{a.date} {m // 60:02d}:{m % 60:02d}'; a.out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    log = lambda s: print(s, flush=True)
    log(f'{when} ({"design case: sheds and compartments full" if a.state == "design" else "as in the twin"}): {np.sum(n0):,.0f} pilgrims inside the route; base open: {", ".join(base) or "none"} + normal exit + sheds entry gate')
    S = Search(net, n0, base, a.objective, a.min_spacing)
    m0 = S.run([])[0]; log(f'  base: mean {m0["mean"]:.1f} min, 95 % out {m0["p95"]:.1f} min, all out {m0["all"]:.1f} min')
    log(f'Stage A: up to {a.a_max} gates between the entry gate and the compartments ({len(net["candidates"]["A"])} candidates)')
    A, perA, scA = S.place([], net['candidates']['A'], a.a_max, 'A', log)
    log(f'Stage B: {a.b} gates after the compartments ({len(net["candidates"]["B"])} candidates)')
    B, perB, scB = S.place(A, net['candidates']['B'], a.b, 'B', log)
    rows = [dict(stage='base' if base else 'normal ways out', gates='', **m0)] + [dict(stage=f'+A1-A{k + 1}' if k else '+A1', gates=' '.join(c['id'] for c in g), **mm) for k, (g, mm) in enumerate(perA)] + \
           [dict(stage=f'+A1-A{len(A)}+B1' + (f'-B{k + 1}' if k else ''), gates=' '.join(c['id'] for c in A + g), **mm) for k, (g, mm) in enumerate(perB)]
    res = pd.DataFrame(rows).round(2); res.to_csv(a.out / 'results.csv', index=False); pd.DataFrame(scA + scB).round(3).to_csv(a.out / 'scans.csv', index=False)
    final = [dict(c, id=f'{s}{i + 1}', candidate=c['id']) for s, gs in (('A', A), ('B', B)) for i, c in enumerate(gs)]
    used = S.run(A + B)[2]
    gt = pd.DataFrame([dict(gate=g['id'], where=g['where'], x=g['x'], y=g['y'], door_width_m=g['width'], route_m=route_pos(g['x'], g['y']), pilgrims_out=round(used.get(g['candidate'], 0))) for g in final])
    gt.to_csv(a.out / 'gates.csv', index=False)
    print(res.to_string(index=False)); print(gt.to_string(index=False))
    title = f'Optimised emergency gates, {when} ({"design case" if a.state == "design" else "twin"}), objective: {a.objective}'
    figures(net, S, base, A, B, res, scA + scB, title, a.out)
    cfg = dict(date=a.date, time=when[-5:], state=a.state, groups=a.groups, base=base, objective=a.objective, start_inside=round(float(np.sum(n0))), runs=S.runs,
               gates=[dict(id=g['id'], where=g['where'], x=g['x'], y=g['y'], door=list(g['door']), width=g['width'], out=list(g['out'])) for g in final])
    (a.out / 'config.json').write_text(json.dumps(cfg, indent=2))
    if a.save:
        (HERE / 'optimised_gates.json').write_text(json.dumps(cfg, indent=2))
        subprocess.run([sys.executable, str(HERE / 'tirumala_layout.py')], check=True, cwd=HERE)
        subprocess.run([sys.executable, str(HERE / 'evacuation.py'), '--patch-twin'], check=True, cwd=HERE)
        log('saved optimised_gates.json; the layout and twin/data*/index.json now include A1.. and B1..')
    log(f'{S.runs} evacuations in {time.time() - t0:.0f} s; wrote {a.out}')


if __name__ == '__main__':
    main()
