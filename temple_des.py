"""Configurable discrete-event temple simulation; no trajectory input.

Kundan's DES, extended (v2). The model is still: scenario sources -> stations 1000-1300 ->
waiting rooms 1100-1104 -> darshan 1200 -> prasad 1300 -> exit 1400, read from the .scenario file.
What changed (all switchable in CONFIG, defaults reproduce a calibrated full-scale day):
  1. command-line arguments work (parse_args() was called with [])
  2. --days > 1 and arrivals from TTD data: daily pilgrims by weekday x month (2023-26) or a
     day-by-day replay of TTD bulletins, spread over the day by an hour-of-day profile
  3. source weights re-balanced so tonsure (1002) share and walk-in (1000) share match the data
  4. full-scale station sizes (scenario is a 500-pilgrim layout) and a calibrated darshan rate
  5. rooms fill in sequence and are released whole when the darshan line runs short ('demand');
     the original fixed release ('timed') is still available; holding = outside line
  6. pre-registered pilgrims (sources without 1000) skip the rooms and share darshan slots
  7. darshan closed hours, optional balking (pilgrims postponing when the queue is very long)
  8. daily.csv with darshans, tonsures, walk-in waits, rooms at 06:00 for comparison with TTD
  10. VQC-I (vqc1=True): pre-registered pilgrims (SED Rs 300, Divya, VIP) wait in their own halls
     (Vaikuntam Queue Complex I) instead of skipping straight to the darshan line. Each one arrives
     prereg_early_min minutes before the slot time on the ticket; halls fill in turn and a hall is released
     whole once its first pilgrim's slot has come and the pre-registered darshan line is below
     vqc1_release_buffer. Hall full -> VQC-I outside line. prereg_share_when_both sets how much of the darshan
     the pre-registered line gets when both lines have people. vqc1=False gives the v2 behaviour.
  9. door_cycle: the main temple has one door for entry and exit, used in turns (3 min in, 4 out;
     3 in, 4 out; 3 in, 5 out = 22 min, 9 min in). Darshan starts new pilgrims only in 'in' minutes.
     darshan_rate stays the average per open hour (the calibrated number), so the rate while the door
     lets pilgrims in is darshan_rate x cycle/in; set door_rate to give that in-minute rate directly.
     door_cycle=None switches it off (v2 behaviour).
"""
import argparse, json, heapq, itertools
from datetime import date, timedelta
from pathlib import Path
from collections import deque
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import imageio_ffmpeg, matplotlib as mpl
mpl.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.animation import FuncAnimation, FFMpegWriter

HERE = Path(__file__).resolve().parent
CONFIG = dict(population=None, hours=24, days=1, start_date='2026-12-14', seed=42, batch_min=1, batch_max=10,
              gamma_shape=4, room_capacity=None, room_capacity_total=13950,   # 31 compartments x 450; split over the rooms in the scenario
              release_size=40, release_interval=120,
              travel_mean=30, sample_seconds=300, frames=100, fps=10,
              # --- v2 additions -------------------------------------------------------------
              latent_demand=1.16,          # TTD counts darshans served; arrivals = count x this (fitted)
              hourly_profile=[1,1,1,2,4,6,8,8,8,7,6,5,5,5,5,6,7,8,8,7,5,3,2,1],   # ASSUMPTION
              walkin_share=0.62,           # sources with ticket counter 1000 (sarva + SSD). ASSUMPTION
              tonsure_share=0.38,          # TTD tonsures / darshans, median 2023-26
              servers={1000: 40, 1001: 40, 1002: 300, 1200: 6, 1300: 60},  # full scale. ASSUMPTION
              darshan_rate=3650,           # darshans per hour, fitted on a July 2026 replay (calibrate_des.py)
              darshan_rate_by_month={'12': 3350},   # December tuned to its 12 h median sarva wait (TTD 2023-25)
              warmup_days=3,               # simulated before start_date so the week does not begin with empty rooms
              darshan_closed=[[0, 1.5]],     # hours with no darshan. ASSUMPTION
              release_policy='demand', release_buffer=3000,   # 'demand' or 'timed' (original)
              room_fill='sequential',      # 'sequential' or 'least' (original)
              prereg_skip_rooms=True,
              prereg_share_when_both=0.5,   # darshan share of the pre-registered line when both lines wait (was 0.5; calibrated with VQC-I)
              # --- VQC-I halls for pre-registered pilgrims -------------------------------------
              vqc1=True,                   # False = old behaviour (pre-registered go straight to their darshan line)
              vqc1_halls=19,               # halls in VQC-I. ASSUMPTION: 19 per floor (Wikipedia); TTD gives no official count
              vqc1_hall_capacity=140,      # pilgrims per hall; 19 x 740 = 14,060 ~ the 14,000 VQC-I was planned for. ASSUMPTION
              vqc1_release_buffer=1500,    # release the next hall when fewer than this are in (or walking to) the pre-registered darshan line
              vqc1_walk_min=8,             # walk from a VQC-I hall to the tail of the pre-registered line when no layout distances are given. ASSUMPTION (~500 m)
              prereg_early_min=[30, 120],  # pilgrims reach VQC-I this many minutes (uniform) before their slot time. ASSUMPTION
              balk=False, balk_start_h=18, balk_span_h=24, balk_max=0.5,
              # --- door cycle (single door, entry and exit in turns) ---------------------------
              door_cycle=[[3,4],[3,4],[3,5]],   # [in, out] minutes, repeated; None = door always lets pilgrims in
              door_offset_min=0,           # minutes into the cycle at midnight (shifts the windows)
              door_rate=None,              # darshans per hour while the door is 'in'; None = darshan_rate x cycle/in
              # --- group dynamics and age groups (off by default; --groups) ---------------------
              groups=False,                # pilgrims arrive in groups that share entry point, route and VQC-I slot
              group_size=[2, 12], group_size_decay=3.0,   # size 2-12, P(size) ~ exp(-(size-2)/decay): mean 4.4. ASSUMPTION
              age_shares={'child': 0.15, 'adult': 0.70, 'elderly': 0.15},   # every group has at least one non-child. ASSUMPTION
              age_speed={'child': 0.80, 'adult': 1.0, 'elderly': 0.70},     # walking speed relative to an adult. ASSUMPTION
              group_regroup=True)          # after each counter / darshan a group waits until all its members are through
S=[1000,1001,1002,1200,1300]; R=list(range(1100,1105)); AGES=['child','adult','elderly']
DOW=['Mon','Tue','Wed','Thu','Fri','Sat','Sun']

def daily_population(c, replay=None):
    """Pilgrims arriving each simulated day: fixed, TTD weekday x month average, or TTD replay."""
    cal=json.loads((HERE/'ttd_calibration_2023_2026.json').read_text()); d0=date.fromisoformat(c['start_date']); out=[]
    for d in range(c['days']):
        day=d0+timedelta(days=d)
        if c['population']: n=c['population']
        elif replay is not None and day.isoformat() in replay: n=replay[day.isoformat()]*c['latent_demand']
        else: n=cal['weekday_mean_median_p90'][DOW[day.weekday()]][0]*cal['month_mean'][f'{day.month:02d}']/np.mean(list(cal['month_mean'].values()))*c['latent_demand']
        out.append(int(round(n)))
    return out

def source_weights(sources,c):
    """Keep the scenario's routes but re-weight sources so walk-in and tonsure shares match the data."""
    w=np.array([x['spawner']['constraintsElementsMax'] for x in sources],float)
    walk=np.array([1000 in x['targetIds'] for x in sources]); ton=np.array([1002 in x['targetIds'] for x in sources])
    if c.get('walkin_share') is None: return w/w.sum()
    for mask,share in [(walk,c['walkin_share']),(ton,c['tonsure_share'])]:
        for grp in [walk,~walk] if mask is ton else [np.ones(len(w),bool)]:   # tonsure share within each group
            m=grp&mask; n=grp&~mask; tot=w[grp].sum()
            if m.any() and n.any(): w[m]*=share*tot/w[m].sum(); w[n]*=(1-share)*tot/w[n].sum()
    return w/w.sum()

def simulate(topo,c,replay=None):
    global R
    R=sorted(x['id'] for x in topo['targets'] if 1100<=x['id']<1200)   # rooms come from the scenario: 5 in v2, 31 in the Tirumala layout
    if not c.get('room_capacity'): c['room_capacity']=int(c['room_capacity_total']//len(R))
    rng=np.random.default_rng(c['seed']); targets={x['id']:x for x in topo['targets']}
    servers={i:c['servers'].get(i,targets[i]['parallelEvents']) if c.get('servers') else targets[i]['parallelEvents'] for i in S}
    means={i:targets[i]['waiter']['distribution']['updateFrequency'] for i in S}
    if c.get('darshan_rate'): means[1200]=servers[1200]*3600/c['darshan_rate']
    sources=topo['sources']; weights=source_weights(sources,c)
    pops=daily_population(c,replay) if c['days']>1 or not c['population'] else [c['population']]
    N=sum(pops); prof=np.array(c['hourly_profile'],float); prof/=prof.sum()
    sizes=[]; times=[]; G=bool(c.get('groups'))
    if G:   # group size distribution and age classes
        gs=np.arange(c['group_size'][0],c['group_size'][1]+1); gp=np.exp(-(gs-gs[0])/c['group_size_decay']); gp/=gp.sum()
        ash=np.array([c['age_shares'][a] for a in AGES],float); ash/=ash.sum(); asp=np.array([c['age_speed'][a] for a in AGES],float)
    for d,n in enumerate(pops):
        rem=n; ks=[]
        while rem:
            k=min(rem,int(rng.choice(gs,p=gp)) if G else int(rng.integers(c['batch_min'],c['batch_max']+1))); ks.append(k); rem-=k
        if c['days']==1 and c['population'] and c['hours']!=24: tt=rng.uniform(0,c['hours']*3600,len(ks))   # original behaviour
        else: tt=d*86400+(rng.choice(24,len(ks),p=prof)+rng.random(len(ks)))*3600
        sizes+=ks; times+=list(tt)
    o=np.argsort(times); sizes=[sizes[i] for i in o]; times=[times[i] for i in o]; end_arrivals=c['days']*86400 if c['days']>1 or not c['population'] else c['hours']*3600
    agenda=[]; seq=itertools.count()
    def push(t,event,data=None): heapq.heappush(agenda,(t,next(seq),event,data))
    for t,k in zip(times,sizes): push(t,'arrival',k)
    q={i:deque() for i in S}; q_pre=deque(); b=dict.fromkeys(S,0); rooms={i:deque() for i in R}; holding=deque(); routes=[]; prereg=np.zeros(N,bool)
    entry=np.empty(N); exit=np.full(N,np.nan); darshan=np.full(N,np.nan); balked=np.zeros(N,bool); tons=np.zeros(N,bool)
    src_of=[]; room_of={}; serving={}; walking={}; track=c.get('_frame_cb') is not None   # pedestrian tracking (pedestrians.py)
    if G:   # age class, group, group pace (slowest member, relative to an adult) and the class that sets that pace
        age=np.full(N,1,np.int8); grp=np.full(N,-1,np.int64); pace=np.ones(N); pace_cls=np.full(N,1,np.int8); members=[]; held={}; last_leg={}; gslot={}
    regroup=0; vtransit=0   # vtransit: released from a VQC-I hall, walking to the pre-registered line
    VH=list(range(c.get('vqc1_halls') or 0)) if c.get('vqc1') else []; vhalls={k:deque() for k in VH}; vqc1_out=deque(); vfill=None; vorder=deque(); vw=[]; vpeak=vop=0
    A=D=transit=0; last=0.; history=[]; to_darshan=0; filling=None; fill_order=deque(); done_walkin=deque()
    visits=dict.fromkeys(S,0); waits=dict.fromkeys(S,0.); qa=dict.fromkeys(S,0.); ba=dict.fromkeys(S,0.); peak=dict.fromkeys(S,0); ra=dict.fromkeys(R,0.); rp=dict.fromkeys(R,0); rw=[]; hw=[]; hp=sp=0; system_area=0.
    cyc=c.get('door_cycle') or []; cyc_len=sum(i+o for i,o in cyc); cyc_in=sum(i for i,o in cyc)
    wins=[]; m0=0   # 'in' windows as [start, end) minutes within one cycle
    for i,o in cyc: wins.append((m0,m0+i)); m0+=i+o
    def door_in(t):
        if not cyc: return True
        m=(t/60+c.get('door_offset_min',0)+1e-9)%cyc_len; return any(a<=m<bb for a,bb in wins)
    def is_open(t): h=(t/3600)%24; return not any(a<=h<bb for a,bb in c['darshan_closed']) and door_in(t)
    def darshan_mean(t):   # mean service time per darshan server at time t
        mon=f"{(date.fromisoformat(c['start_date'])+timedelta(seconds=t)).month:02d}"; rate=(c.get('darshan_rate_by_month') or {}).get(mon,c['darshan_rate'])
        if cyc: rate=c.get('door_rate') or rate*cyc_len/cyc_in   # same throughput per open hour, squeezed into the 'in' minutes
        return servers[1200]*3600/rate
    def travel(p,j,t):
        nonlocal transit,to_darshan
        transit+=1; m=c['travel_mean']
        if routes[p][j]==1200 and not prereg[p]: to_darshan+=1
        if G and not c.get('_travel_time'):   # a group walks together, at its slowest member's pace
            g=grp[p]; ll=last_leg.get(g)
            if ll and ll[0]==j and ll[1]==t: dur=ll[2]
            else: dur=(rng.triangular(.5*m,m,1.5*m) if m else 0)/pace[p]; last_leg[g]=(j,t,dur)
        else: dur=c['_travel_time'](p,j,routes[p],src_of[p],room_of.get(p),rng) if c.get('_travel_time') else (rng.triangular(.5*m,m,1.5*m) if m else 0)   # walking time from layout distances when given
        if track: walking[p]=(j,t,t+dur)
        if c.get('_leg_cb'): c['_leg_cb'](p,j,t,t+dur)   # every walk with its start and end time (twin_build.py)
        push(t+dur,'reach',(p,j))
    def vwalk(p,j,t):   # released from a VQC-I hall: walk the token corridor to the tail of the pre-registered line
        nonlocal transit,vtransit
        transit+=1; vtransit+=1; m=c['vqc1_walk_min']*60
        if c.get('_travel_time'): dur=c['_travel_time'](p,j,routes[p],src_of[p],'vqc1',rng)   # 'vqc1': the layout's walk from VQC-I
        elif G:
            g=grp[p]; ll=last_leg.get(g)
            if ll and ll[0]==('v',j) and ll[1]==t: dur=ll[2]
            else: dur=rng.triangular(.5*m,m,1.5*m)/pace[p]; last_leg[g]=(('v',j),t,dur)
        else: dur=rng.triangular(.5*m,m,1.5*m)
        if track: walking[p]=(j,t,t+dur)
        if c.get('_leg_cb'): c['_leg_cb'](p,j,t,t+dur)
        push(t+dur,'vreach',(p,j))
    def start(i,t):
        if i==1200 and not is_open(t): return
        while (q[i] or (i==1200 and q_pre)) and b[i]<servers[i]:
            if i==1200 and q_pre and (not q[i] or rng.random()<c['prereg_share_when_both']): p,j,at=q_pre.popleft()
            else: p,j,at=q[i].popleft()
            b[i]+=1; visits[i]+=1; waits[i]+=t-at
            if track: serving[p]=i
            if i==1200: darshan[p]=t
            mean=means[i]
            if i==1200 and c.get('darshan_rate'): mean=darshan_mean(t)
            elif i==1200 and cyc: mean=means[1200]*cyc_in/cyc_len   # --original with a door cycle: same squeeze
            push(t+rng.gamma(c['gamma_shape'],mean/c['gamma_shape']),'done',(p,j,i))
    def admit(t):
        nonlocal filling
        while holding:
            if c['room_fill']=='sequential':
                if filling is None or len(rooms[filling])>=c['room_capacity']:
                    empty=[i for i in R if not rooms[i] and i!=filling]
                    if not empty: break
                    filling=empty[0]; fill_order.append(filling)
                i=filling
            else:
                available=[i for i in R if len(rooms[i])<c['room_capacity']]
                if not available: break
                i=min(available,key=lambda i:(len(rooms[i]),i))
            p,j,at=holding.popleft(); hw.append(t-at); rooms[i].append((p,j,t)); room_of[p]=i
    def release_room(i,t,k=None):
        nonlocal filling
        for _ in range(len(rooms[i]) if k is None else min(k,len(rooms[i]))):
            p,j,at=rooms[i].popleft(); rw.append(t-at); travel(p,j+1,t)
        if not rooms[i]:
            if i in fill_order: fill_order.remove(i)
            if filling==i: filling=None
    def vadmit(t):   # VQC-I: fill halls in turn from the VQC-I outside line
        nonlocal vfill
        while vqc1_out:
            if vfill is None or len(vhalls[vfill])>=c['vqc1_hall_capacity']:
                empty=[k for k in VH if not vhalls[k] and k!=vfill]
                if not empty: break
                vfill=empty[0]; vorder.append(vfill)
            vhalls[vfill].append(vqc1_out.popleft())
    def vrelease(t):   # VQC-I: release the oldest hall whose slot has come, while the pre-registered line is short
        nonlocal vfill
        while len(q_pre)+vtransit<c['vqc1_release_buffer']:
            k=next((k for k in vorder if vhalls[k] and vhalls[k][0][3]<=t),None)
            if k is None: break
            while vhalls[k]:
                p,j,at,slot=vhalls[k].popleft(); vw.append(t-at); vwalk(p,j,t)
            vorder.remove(k)
            if vfill==k: vfill=None
            vadmit(t)
        start(1200,t)
    def posted_wait_h(t):
        while done_walkin and done_walkin[0]<t-3*3600: done_walkin.popleft()
        rate=max(len(done_walkin)/(3*3600),0.25*(c['darshan_rate'] or 3600*servers[1200]/means[1200])/3600*(c['walkin_share'] or .5))
        return (len(holding)+sum(map(len,rooms.values()))+to_darshan+len(q[1200]))/rate/3600
    def record(t):
        row=dict(time_s=t,arrived=A,departed=D,system=A-D,holding=len(holding),transit=transit,balked=int(balked.sum()),posted_wait_h=posted_wait_h(t),
                 vqc1=sum(map(len,vhalls.values())),vqc1_halls_used=sum(1 for k in VH if vhalls[k]),vqc1_outside=len(vqc1_out))
        for i in S: row.update({f'q{i}':len(q[i])+(len(q_pre) if i==1200 else 0),f'b{i}':b[i]})
        for i in R: row[f'r{i}']=len(rooms[i])
        if G: row['regroup']=regroup   # done at a counter or darshan, waiting for the rest of their group
        assert A-D==transit+len(holding)+sum(map(len,rooms.values()))+sum(map(len,q.values()))+len(q_pre)+sum(b.values())+row['vqc1']+len(vqc1_out)+regroup
        history.append(row)
    push(0,'sample'); push(c['release_interval'],'release')
    if track: push(c.get('_frame_start',0),'frame')
    state=dict(q=q,q_pre=q_pre,vqc1_halls=vhalls,vqc1_out=vqc1_out,rooms=rooms,holding=holding,serving=serving,walking=walking,routes=routes,src_of=src_of,room_of=room_of,prereg=prereg,tons=tons)
    if G: state.update(age=age,grp=grp,pace=pace,pace_cls=pace_cls,members=members,held=held)
    if c.get('_state_cb'): c['_state_cb'](state)   # lets a walking-time model see the live queues (pedestrians.py)
    for d in range(c['days']+5):
        for a,bb in c['darshan_closed']: push(d*86400+bb*3600,'open')
    if cyc:   # door turns to 'in': restart darshan at the start of every 'in' window
        off=c.get('door_offset_min',0)*60; k0=-int(off//(cyc_len*60))-1
        for k in range(k0,int((c['days']+5)*86400/(cyc_len*60))+2):
            for a,bb in wins:
                t0=(k*cyc_len+a)*60-off
                if t0>=0: push(t0,'open')
    while agenda:
        t,_,event,data=heapq.heappop(agenda); dt=t-last; last=t
        for i in S: qa[i]+=dt*len(q[i]); ba[i]+=dt*b[i]
        for i in R: ra[i]+=dt*len(rooms[i])
        system_area+=dt*(A-D)
        if event=='arrival' and G:   # one group: same entry point and route, ages drawn per member
            pw=posted_wait_h(t) if c['balk'] else 0; g=len(members); si=rng.choice(len(sources),p=weights); ag=rng.choice(3,data,p=ash)
            if (ag==0).all(): ag[0]=1   # children come with an adult
            f=asp[ag].min(); pc=int(ag[np.argmin(asp[ag])]); route0=['room' if i in R else i for i in sources[si]['targetIds']]; mem=[]
            pr=1000 not in route0; gone=c['balk'] and not pr and rng.random()<min(c['balk_max'],max(0,(pw-c['balk_start_h'])/c['balk_span_h']))
            for k in range(data):
                p=A; A+=1; entry[p]=t; src_of.append(si); route=list(route0); prereg[p]=pr; tons[p]=1002 in route
                if prereg[p] and c['prereg_skip_rooms']: route=[i for i in route if i!='room']
                routes.append(route); age[p]=ag[k]; grp[p]=g; pace[p]=f; pace_cls[p]=pc; mem.append(p)
                if gone: balked[p]=True; D+=1; exit[p]=t; continue
                travel(p,0,t)
            members.append(mem)
        elif event=='arrival':
            pw=posted_wait_h(t) if c['balk'] else 0
            for _ in range(data):
                p=A; A+=1; entry[p]=t; si=rng.choice(len(sources),p=weights); src_of.append(si); route=['room' if i in R else i for i in sources[si]['targetIds']]
                prereg[p]=1000 not in route; tons[p]=1002 in route
                if prereg[p] and c['prereg_skip_rooms']: route=[i for i in route if i!='room']
                routes.append(route)
                if c['balk'] and not prereg[p] and rng.random()<min(c['balk_max'],max(0,(pw-c['balk_start_h'])/c['balk_span_h'])):
                    balked[p]=True; D+=1; exit[p]=t; continue
                travel(p,0,t)
        elif event=='reach':
            transit-=1; p,j=data; i=routes[p][j]
            if track: walking.pop(p,None)
            if i==1200 and not prereg[p]: to_darshan-=1
            if i==1400: D+=1; exit[p]=t
            elif i=='room': holding.append((p,j,t)); admit(t)
            elif i==1200 and prereg[p] and VH:   # into VQC-I; slot time = now + early arrival
                vqc1_out.append((p,j,t,(gslot.setdefault(grp[p],t+rng.uniform(*c['prereg_early_min'])*60) if G else t+rng.uniform(*c['prereg_early_min'])*60))); vadmit(t)   # a group shares one slot
            elif i==1200 and prereg[p]: q_pre.append((p,j,t)); start(i,t)
            else: q[i].append((p,j,t)); start(i,t)
        elif event=='vreach':   # from a VQC-I hall into the pre-registered line
            transit-=1; vtransit-=1; p,j=data
            if track: walking.pop(p,None)
            q_pre.append((p,j,t)); start(1200,t)
        elif event=='done':
            p,j,i=data; b[i]-=1
            if track: serving.pop(p,None)
            start(i,t)
            if G and c['group_regroup'] and len(members[grp[p]])>1:   # wait for the whole group, then walk on together
                h=held.setdefault((grp[p],j),[]); h.append(p); regroup+=1
                if len(h)==len(members[grp[p]]):
                    for x in held.pop((grp[p],j)): regroup-=1; travel(x,j+1,t)
            else: travel(p,j+1,t)
            if i==1200 and not prereg[p]: done_walkin.append(t)
        elif event=='open': start(1200,t)
        elif event=='release':
            if c['release_policy']=='timed':
                for i in R: release_room(i,t,c['release_size'])
            else:   # release the room that filled first, whole, whenever the walk-in darshan line is short
                while to_darshan+len(q[1200])<c['release_buffer']:
                    full=[i for i in fill_order if rooms[i] and i!=filling]
                    i=full[0] if full else (filling if filling is not None and rooms[filling] else None)
                    if i is None: break
                    release_room(i,t)
            admit(t)
            if VH: vrelease(t)
            push(t+c['release_interval'],'release')
        elif event=='sample': record(t); push(t+c['sample_seconds'],'sample')
        elif event=='frame':
            c['_frame_cb'](t,state)
            if t+c['_frame_seconds']<=c['_frame_end']: push(t+c['_frame_seconds'],'frame')
        for i in S: peak[i]=max(peak[i],len(q[i]))
        for i in R: rp[i]=max(rp[i],len(rooms[i]))
        hp=max(hp,len(holding)); sp=max(sp,A-D)
        if VH: vpeak=max(vpeak,sum(map(len,vhalls.values()))); vop=max(vop,len(vqc1_out))
        if D==N: record(t); break
    assert np.isfinite(exit).all() and np.isclose(system_area,(exit-entry).sum())
    stats=pd.DataFrame([dict(station=i,servers=servers[i],visits=visits[i],mean_wait_s=waits[i]/max(1,visits[i]),mean_queue=qa[i]/last,peak_queue=peak[i],utilization_pct=100*ba[i]/last/servers[i]) for i in S])
    roomstats=pd.DataFrame([dict(room=i,capacity=c['room_capacity'],mean_occupancy=ra[i]/last,peak_occupancy=rp[i]) for i in R])
    ok=~balked; wd=(darshan-entry)/3600
    summary=dict(population=N,departed=D,balked=int(balked.sum()),clearance_hours=last/3600,mean_system_minutes=float(np.mean((exit-entry)[ok])/60),p95_system_minutes=float(np.percentile((exit-entry)[ok],95)/60),peak_system=sp,departed_by_arrival_end=int((exit[ok]<=end_arrivals).sum()),peak_room_admission_queue=hp,mean_room_admission_wait_s=float(np.mean(hw)) if hw else 0.,mean_room_wait_s=float(np.mean(rw)) if rw else 0.,
                 walkin_wait_to_darshan_p50_h=float(np.nanmedian(wd[ok&~prereg])),walkin_wait_to_darshan_p90_h=float(np.nanpercentile(wd[ok&~prereg],90)),prereg_wait_to_darshan_p50_h=float(np.nanmedian(wd[ok&prereg])),prereg_wait_to_darshan_p90_h=float(np.nanpercentile(wd[ok&prereg],90)),
                 vqc1_capacity=len(VH)*(c.get('vqc1_hall_capacity') or 0),vqc1_peak=vpeak,vqc1_outside_peak=vop,mean_vqc1_hall_wait_h=float(np.mean(vw)/3600) if vw else 0.,tonsure_share=float(tons[ok].mean()),walkin_share=float((~prereg).mean()))
    people=pd.DataFrame(dict(pilgrim_id=np.arange(N),entry_s=entry,darshan_s=darshan,exit_s=exit,walkin=~prereg,tonsure=tons,balked=balked))
    if G:
        gsz=np.array([len(x) for x in members]); people['age']=np.array(AGES)[age]; people['group']=grp; people['group_size']=gsz[grp]; people['pace']=pace; people['pace_class']=np.array(AGES)[pace_cls]
        summary.update(groups=len(members),mean_group_size=float(gsz.mean()),age_shares={a:float((age==k).mean()) for k,a in enumerate(AGES)},
                       **{f'walkin_wait_to_darshan_p50_h_{a}':float(np.nanmedian(wd[ok&~prereg&(age==k)])) for k,a in enumerate(AGES)})
    return pd.DataFrame(history),stats,roomstats,summary,people

def daily_table(h,people,c):
    """One row per simulated day, in the same terms as TTD's bulletin."""
    d0=date.fromisoformat(c['start_date']); rows=[]; P=people[~people.balked]
    for d in range(c['days']):
        served=P[(P.darshan_s>=d*86400)&(P.darshan_s<(d+1)*86400)]
        pre=P[~P.walkin&(P.entry_s>=d*86400)&(P.entry_s<(d+1)*86400)]
        morning=P[P.walkin&(P.entry_s>=d*86400+5*3600)&(P.entry_s<d*86400+8*3600)]
        snap=h.iloc[(h.time_s-(d*86400+6*3600)).abs().idxmin()]
        rows.append(dict(date=(d0+timedelta(days=d)).isoformat(),dow=DOW[(d0+timedelta(days=d)).weekday()],arrivals=int((people.entry_s//86400==d).sum()),
            balked=int(((people.entry_s//86400)==d).values[people.balked.values].sum()),darshans=len(served),tonsures=int(served.tonsure.sum()),
            walkin_wait_morning_h=float(((morning.darshan_s-morning.entry_s)/3600).median()),prereg_wait_h=round(float(((pre.darshan_s-pre.entry_s)/3600).median()),2),rooms_in_use_6am=int(sum(snap[f'r{i}']>0 for i in R)),
            in_rooms_6am=int(sum(snap[f'r{i}'] for i in R)),outside_line_6am=int(snap.holding),vqc1_6am=int(snap.get('vqc1',0)),posted_wait_6am_h=round(float(snap.posted_wait_h),1)))
    return pd.DataFrame(rows)

def visuals(topo,h,s,out,c,video):
    x=h.time_s/3600
    fig,ax=plt.subplots(2,1,figsize=(10,7),sharex=True); ax[0].plot(x,h.arrived,label='Arrivals'); ax[0].plot(x,h.departed,label='Departures'); ax[0].legend(); ax[0].set_ylabel('Cumulative pilgrims'); ax[1].plot(x,h.system,label='System population'); ax[1].plot(x,h.holding,label='Room admission queue (outside line)'); ax[1].plot(x,h[[f'r{i}' for i in R]].sum(axis=1),label='In waiting rooms'); ax[1].legend(); ax[1].set(xlabel='Simulation time (hours)',ylabel='Pilgrims'); fig.tight_layout(); fig.savefig(out/'flow.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4)); ax.bar(s.station.astype(str),s.mean_wait_s/60); ax.set(xlabel='Station ID',ylabel='Mean queue wait (minutes)'); fig.tight_layout(); fig.savefig(out/'station_wait.png',dpi=180); plt.close(fig)
    if not video: return
    fig,(ax,g)=plt.subplots(1,2,figsize=(12,6),gridspec_kw={'width_ratios':[1.35,1]}); b=topo['attributes']['bounds']; ax.set(xlim=(b['x'],b['x']+b['width']),ylim=(b['y'],b['y']+b['height']),aspect='equal',xlabel='x (m)',ylabel='y (m)',title=('Tirumala layout' if len(R)>5 else 'Original layout')+' | station counters')
    many=len(R)>5; cmap=plt.get_cmap('YlOrRd')
    for m in topo.get('measurementAreas',[]):   # corridors, outside line, halls (Tirumala layout)
        a=m['shape']; ax.add_patch(Rectangle((a['x'],a['y']),a['width'],a['height'],facecolor={'Outside line':'#fed7aa','Corridor':'#fecaca','Token corridor':'#bfdbfe'}.get(m.get('name'),'#f1f5f9'),edgecolor='none'))
    for category,color in [('obstacles','#475569'),('sources','#16a34a'),('targets','#efc483')]:
        for obj in topo[category]:
            a=obj['shape']; w,hh=max(a['width'],b['width']/300),max(a['height'],b['height']/300)   # keep thin walls visible at site scale
            if not(category=='targets' and many and obj['id'] in R): ax.add_patch(Rectangle((a['x'],a['y']),w,hh,facecolor=color,edgecolor='none',alpha=.85))
    roompatch={}
    if many:   # colour each compartment by occupancy instead of a text label
        areas={m.get('name'):m['shape'] for m in topo.get('measurementAreas',[])}
        for k,i in enumerate(R):
            a=areas.get(f'Compartment {k+1}',next(o['shape'] for o in topo['targets'] if o['id']==i))
            roompatch[i]=ax.add_patch(Rectangle((a['x'],a['y']),a['width'],a['height'],facecolor=cmap(0),edgecolor='#7c2d12',lw=.3))
        a=areas.get('Compartment 1'); vqc=ax.text(a['x'],a['y']-40,'',fontsize=8,bbox=dict(boxstyle='round,pad=.2',fc='white',ec='#94a3b8')) if a else None
    labels={}
    for obj in topo['targets']:
        i=obj['id']; a=obj['shape']
        if many and i in R: continue
        labels[i]=ax.text(a['x']+a['width']/2,a['y']+a['height']/2,str(i),ha='center',va='center',fontsize=7,bbox=dict(boxstyle='round,pad=.2',fc='white',ec='#94a3b8'))
    g.plot(x,h.system,color='#dce4eb'); line,=g.plot([],[],color='#087f8c',lw=2); g.set(xlim=(0,x.max()),ylim=(0,max(1,h.system.max()*1.15)),xlabel='Time (hours)',ylabel='System population'); g.grid(alpha=.2); info=g.text(.02,.98,'',transform=g.transAxes,va='top',fontsize=10,bbox=dict(fc='white',ec='none',alpha=.9)); fig.tight_layout(rect=[0,.06,1,.94]); fig.text(.5,.025,'Service: ID / Q waiting / B busy   |   Rooms: ID / occupancy   |   No pedestrian trajectories',ha='center',fontsize=9)
    idx=np.unique(np.linspace(0,len(h)-1,c['frames'],dtype=int))
    def update(k):
        j=idx[k]; r=h.iloc[j]; fig.suptitle(f'Discrete-event temple simulation | day {int(r.time_s//86400)+1}, {r.time_s%86400/3600:05.2f} h',fontsize=15)
        for i,l in labels.items():
            if i in S: l.set_text(f'{i}\nQ {int(r[f"q{i}"])} | B {int(r[f"b{i}"])}')
            elif i in R: l.set_text(f'{i}: {int(r[f"r{i}"])}')
            else: l.set_text('1400\nExit')
        for i,pt in roompatch.items(): pt.set_facecolor(cmap(float(min(1.0,r[f'r{i}']/c['room_capacity']))))
        if roompatch and vqc: vqc.set_text(f"Compartments full {sum(r[f'r{i}']>=c['room_capacity'] for i in R)}/{len(R)} | outside line {int(r.holding):,}")
        line.set_data(x.iloc[:j+1],h.system.iloc[:j+1]); info.set_text(f'Arrived: {int(r.arrived):,}\nDeparted: {int(r.departed):,}\nIn system: {int(r.system):,}\nOutside line: {int(r.holding):,}\nPosted wait: {r.posted_wait_h:.1f} h')
    anim=FuncAnimation(fig,update,frames=len(idx),interval=1000/c['fps']); anim.save(out/'temple_des.mp4',writer=FFMpegWriter(fps=c['fps']),dpi=90); plt.close(fig)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--scenario',type=Path,default=HERE/'Tirumala_Layout_31_Compartments.scenario',help='layout file; use Temple_Pilgrim_Flow_Sequential_Rooms_500_v2.scenario for the original 5-room layout'); p.add_argument('--out',type=Path,default=Path('results/december_week'))
    p.add_argument('--population',type=int,default=CONFIG['population'],help='pilgrims per day; omit to use TTD data'); p.add_argument('--hours',type=float,default=CONFIG['hours']); p.add_argument('--days',type=int,default=CONFIG['days'])
    p.add_argument('--start',default=CONFIG['start_date'],help='first reported day (warm-up days run before it)'); p.add_argument('--replay',type=Path,help='TTD daily CSV: replay its pilgrim counts from --start')
    p.add_argument('--original',action='store_true',help="run with the original v1 settings (500-pilgrim station sizes, timed release, uniform arrivals)")
    p.add_argument('--groups',action='store_true',help='group dynamics: groups of 2-12 with children, adults and elderly; a group walks at its slowest member\'s pace')
    p.add_argument('--set',nargs='*',default=[],help='override CONFIG, e.g. darshan_rate=4200 release_policy=\\"timed\\"'); p.add_argument('--no-video',action='store_true')
    a=p.parse_args(); c=json.loads(json.dumps(CONFIG)); c['servers']={int(k):v for k,v in c['servers'].items()}
    c.update(population=a.population,hours=a.hours,days=a.days,start_date=a.start)
    if a.original and a.scenario.name.startswith('Tirumala_Layout'): a.scenario=HERE/'Temple_Pilgrim_Flow_Sequential_Rooms_500_v2.scenario'   # v1 ran on the 5-room layout
    if a.original: c.update(darshan_rate_by_month=None,population=a.population or 50000,room_capacity=100,servers=None,darshan_rate=None,darshan_closed=[],release_policy='timed',room_fill='least',prereg_skip_rooms=False,vqc1=False,balk=False,walkin_share=None,hourly_profile=[1]*24)
    if a.groups: c['groups']=True
    for kv in a.set: k,v=kv.split('=',1); c[k]=json.loads(v)
    if (c['population'] or 1)<1 or a.hours<=0 or c['days']<1: p.error('Population, hours and days must be positive')
    w=0 if a.original or (c['population'] and c['days']==1) else c.get('warmup_days',0)
    if w: c['start_date']=(date.fromisoformat(c['start_date'])-timedelta(days=w)).isoformat(); c['days']+=w
    replay=None
    if a.replay: r=pd.read_csv(a.replay); replay=dict(zip(r.date,r.pilgrims.astype(float)))
    a.out.mkdir(parents=True,exist_ok=True)
    topo=json.loads(a.scenario.read_text())['scenario']['topography']; h,s,r,m,people=simulate(topo,c,replay)
    daily=daily_table(h,people,c).iloc[w:].reset_index(drop=True)   # warm-up days dropped from the daily table
    if w:   # summary over the reported days only
        P=people[(people.entry_s>=w*86400)&~people.balked]; wd=(P.darshan_s-P.entry_s)/3600
        m.update(reported_days=c['days']-w,warmup_days=w,walkin_wait_to_darshan_p50_h=float(wd[P.walkin].median()),walkin_wait_to_darshan_p90_h=float(wd[P.walkin].quantile(.9)),
                 prereg_wait_to_darshan_p50_h=float(wd[~P.walkin].median()),prereg_wait_to_darshan_p90_h=float(wd[~P.walkin].quantile(.9)),mean_daily_darshans=float(daily.darshans.mean()),mean_daily_balked=float(daily.balked.mean()))
    for name,data in [('timeseries',h),('stations',s),('rooms',r),('pilgrims',people),('daily',daily)]: data.to_csv(a.out/f'{name}.csv',index=False)
    (a.out/'summary.json').write_text(json.dumps(m,indent=2)); (a.out/'config.json').write_text(json.dumps(c,indent=2)); print(json.dumps(m,indent=2),flush=True); print(s.round(1).to_string(index=False)); print(daily.to_string(index=False),flush=True)
    visuals(topo,h,s,a.out,c,not a.no_video)
if __name__=='__main__': main()
