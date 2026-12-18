# Backtest of the NY open two-candle drive + AMD reversal on MNQ 1-minute bars.
# Data: 1-minute MNQ JSON files from github.com/burnxwallpaper/mnq-replay (docs/data), checked against Yahoo NQ=F.
# Usage: python ny_open_two_candle.py <folder with mnq-1m-bars-YYYY.json>
import json,sys,itertools,pandas as pd,numpy as np
D=sys.argv[1]
fr=[pd.DataFrame(json.load(open(f"{D}/mnq-1m-bars-{y}.json"))) for y in range(2021,2027)]
m=pd.concat(fr).drop_duplicates('t').sort_values('t')
m['dt']=pd.to_datetime(m.t,unit='s',utc=True).dt.tz_convert('America/New_York')
m['mins']=m.dt.dt.hour*60+m.dt.dt.minute-570
m=m[(m.mins>=0)&(m.mins<390)].copy(); m['day']=m.dt.dt.date
TICK=0.25; PV=2.0; FEE=0.62*2
days={d:g.reset_index(drop=True) for d,g in m.groupby('day') if len(g)>=380}

def three(g):
    g=g.copy(); g['b']=g.mins//3
    return g.groupby('b').agg(o=('o','first'),h=('h','max'),l=('l','min'),c=('c','last'),s=('mins','min')).reset_index()

C3={d:three(g) for d,g in days.items()}

def strong(r,P):
    rng=r.h-r.l
    if rng<=0 or rng<P['minr']: return False
    body=abs(r.c-r.o); up=r.h-max(r.o,r.c); dn=min(r.o,r.c)-r.l
    return body>=rng*P['body'] and up<=rng*P['wick'] and dn<=rng*P['wick']
def sgn(r): return 1 if r.c>r.o else -1 if r.c<r.o else 0

def sim(g1,entry_min,d,entry,dist,P):
    stop=entry-d*dist; tgt=entry+d*dist*P['rr']
    seg=g1[(g1.mins>=entry_min)&(g1.mins<P['flat'])]
    for r in seg.itertuples():
        hs = r.l<=stop if d==1 else r.h>=stop
        ht = r.h>=tgt if d==1 else r.l<=tgt
        if hs: return -dist - TICK  # stop slippage 1 tick, worst case if both
        if ht: return dist*P['rr']
    last=seg.c.iloc[-1] if len(seg) else entry
    return d*(last-entry)

def run(P,mode='drive'):
    out=[]
    for day,c3 in C3.items():
        g1=days[day]; drive=0; dbar=None
        for i in range(1,len(c3)):
            a,b=c3.iloc[i-1],c3.iloc[i]
            if b.s+3>P['win']: break
            if sgn(a)!=0 and sgn(a)==sgn(b) and strong(a,P) and strong(b,P):
                drive=sgn(b); dbar=i; break
        if not drive: continue
        b=c3.iloc[dbar]
        if mode=='drive':
            d=drive; entry=b.c+d*TICK
            lvl=b.l if d==1 else b.h
            if P['stop']=='both': lvl=min(b.l,c3.iloc[dbar-1].l) if d==1 else max(b.h,c3.iloc[dbar-1].h)
            dist=P['fixed'] if P['stop']=='fixed' else abs(entry-lvl)+P['buf']
            dist=max(dist,P['mins'])
            if dist>P['maxs']:
                if P['big']=='skip': continue
                dist=P['maxs']
            pts=sim(g1,b.s+3,d,entry,dist,P); out.append((day,'drive',d,dist,pts,pts/dist))
        else:
            cnt=0;hi=-1e9;lo=1e9
            for j in range(dbar+1,len(c3)):
                r=c3.iloc[j]
                if r.s+3>P['amdend']: break
                if sgn(r)==-drive: cnt+=1;hi=max(hi,r.h);lo=min(lo,r.l)
                else: cnt=0;hi=-1e9;lo=1e9
                if cnt>=P['amdn']:
                    d=-drive; entry=r.c+d*TICK; lvl=lo if d==1 else hi
                    dist=P['fixed'] if P['stop']=='fixed' else abs(entry-lvl)+P['buf']
                    dist=max(dist,P['mins'])
                    if dist>P['maxs']:
                        if P['big']=='skip': break
                        dist=P['maxs']
                    pts=sim(g1,r.s+3,d,entry,dist,P); out.append((day,'amd',d,dist,pts,pts/dist)); break
    t=pd.DataFrame(out,columns=['day','setup','dir','risk','pts','R'])
    t['usd']=t.pts*PV-FEE
    return t

def summ(t,label):
    if not len(t): print(label,"no trades"); return
    yrs=pd.to_datetime(t.day).dt.year
    print(f"{label}: n={len(t)} win%={100*(t.pts>0).mean():.1f} avgR={t.R.mean():+.3f} totR={t.R.sum():+.1f} net$={t.usd.sum():+.0f} avg risk={t.risk.mean():.1f}pts PF={t.usd[t.usd>0].sum()/-t.usd[t.usd<0].sum():.2f}")
    print("   by year avgR:",{y:round(v,3) for y,v in t.R.groupby(yrs).mean().items()}, " n:",dict(t.R.groupby(yrs).size()))

base=dict(body=.55,wick=.30,minr=5,win=12,stop='second',buf=1,mins=5,maxs=40,big='cap',rr=2.0,flat=120,fixed=20,amdn=3,amdend=90)
print("days",len(C3))
summ(run(base),"DEFAULT drive (matches Pine defaults)")
summ(run(base,'amd'),"DEFAULT AMD reversal")
for rr in (1.0,1.5,3.0): summ(run({**base,'rr':rr}),f"drive rr={rr}")
summ(run({**base,'stop':'both'}),"drive stop=both candles")
summ(run({**base,'stop':'fixed','fixed':20}),"drive fixed 20pt stop")
summ(run({**base,'big':'skip'}),"drive skip if stop>40")
summ(run({**base,'body':.7,'wick':.2}),"drive strict candles (70/20)")
# null: random direction at same time
rng=np.random.default_rng(1); t=run(base); 
print("----- significance")
t=run(base); print("drive t-stat",round(t.R.mean()/(t.R.std()/np.sqrt(len(t))),2),"std R",round(t.R.std(),2))
a=run(base,'amd'); print("amd t-stat",round(a.R.mean()/(a.R.std()/np.sqrt(len(a))),2))
# placebo: loose filter (any 2 same-direction candles)
p=run({**base,'body':0,'wick':1,'minr':0}); summ(p,"PLACEBO any 2 same-dir candles")
# drawdown in R for default
eq=t.R.cumsum(); print("max drawdown R",round((eq-eq.cummax()).min(),1), "longest losing streak", max(len(list(g)) for k,g in itertools.groupby(t.pts<=0) if k))
# both (max 2 trades)
