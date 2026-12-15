"""Fit darshan_rate and latent_demand by replaying TTD's daily counts through temple_des.simulate.
Compares the walk-in (free) wait of pilgrims arriving 05:00-08:00 with TTD's morning 'sarva darshan hours',
and simulated darshans per day with TTD's published count.
  python calibrate_des.py --from 2026-07-06 --to 2026-07-26 --rates 3500 3700 3900 --latent 1.08 1.16"""
import argparse, itertools, json
from datetime import date, timedelta
from multiprocessing import Pool
from pathlib import Path
import pandas as pd
import temple_des as td
HERE=Path(__file__).resolve().parent

def run(args):
    rate,lat,frm,to,warm=args
    r=pd.read_csv(HERE/'ttd_daily_2026-03_to_08.csv'); replay=dict(zip(r.date,r.pilgrims.astype(float)))
    c=json.loads(json.dumps(td.CONFIG)); c['servers']={int(k):v for k,v in c['servers'].items()}
    start=date.fromisoformat(frm)-timedelta(days=warm); c.update(darshan_rate=rate,latent_demand=lat,start_date=start.isoformat(),days=(date.fromisoformat(to)-start).days+1)
    topo=json.loads((HERE/'Temple_Pilgrim_Flow_Sequential_Rooms_500_v2.scenario').read_text())['scenario']['topography']
    h,s,rr,m,people=td.simulate(topo,c,replay); d=td.daily_table(h,people,c)
    d=d[d.date>=frm].merge(r,on='date'); w=d.dropna(subset=['sarva_hours','walkin_wait_morning_h'])
    return dict(rate=rate,latent=lat,wait_mae_h=round((w.walkin_wait_morning_h-w.sarva_hours).abs().mean(),2),
                sim_wait_med_h=round(w.walkin_wait_morning_h.median(),1),ttd_wait_med_h=w.sarva_hours.median(),
                darshan_err_pct=round(100*(d.darshans.sum()/d.pilgrims.sum()-1),1),balked_per_day=round(d.balked.mean())),d

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--from',dest='frm',default='2026-07-06'); ap.add_argument('--to',default='2026-07-26')
    ap.add_argument('--rates',type=float,nargs='+',default=[3500,3700,3900]); ap.add_argument('--latent',type=float,nargs='+',default=[1.08,1.16]); ap.add_argument('--warmup',type=int,default=4)
    a=ap.parse_args(); out=HERE/'results'/'calibration'; out.mkdir(parents=True,exist_ok=True)
    with Pool(4) as p: res=p.map(run,[(r,l,a.frm,a.to,a.warmup) for r,l in itertools.product(a.rates,a.latent)])
    t=pd.DataFrame([x[0] for x in res]); t['score']=t.wait_mae_h+0.5*t.darshan_err_pct.abs(); t=t.sort_values('score')
    print(t.to_string(index=False)); t.to_csv(out/f'grid_{a.frm}_{a.to}.csv',index=False)
    best=min(res,key=lambda x:x[0]['wait_mae_h']+0.5*abs(x[0]['darshan_err_pct'])); best[1].to_csv(out/f'best_daily_{a.frm}_{a.to}.csv',index=False)
