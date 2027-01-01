import argparse
from collections import defaultdict
from settings import CACHE, CONFIG, OUT
from tug_core import POOLS, RET, ANOMALIES, MICRO, deciles, standardize, nw, checkpoint_dir
import numpy as np
import pandas as pd
from scipy.stats import rankdata

US = {"MOM":(.98,-.02),"STR":(.93,-1.05),"ME":(.11,.43),"BM":(-.10,.48),
      "ROE":(-.95,1.42),"BETA":(-.49,.70),"IVOL":(-1.46,2.48),"TURNOVER":(-.29,.57)}
MODES = {"OPEN":["night","day","cc"],"VWAP_OPEN":["vnight","vday","cc"]}


def market_stats(r):
    mu,t = nw(r)
    sd = np.std(r,ddof=1)
    nav = np.prod(1+r)
    return dict(months=len(r),nav=nav,mean=mu,t=t,cagr=nav**(12/len(r))-1,
                volatility=sd*np.sqrt(12),sharpe=mu/sd*np.sqrt(12),win=np.mean(r>0))


def portfolios(r, cap, sort):
    d = deciles(sort)
    for weight,w in (("VW",cap),("EW",np.ones(len(cap)))):
        tails = []
        for i in [1,10]:
            mask = d==i
            tails.append(np.average(r[mask],axis=0,weights=w[mask]) if mask.any()
                         else np.full(r.shape[1],np.nan))
        yield weight,np.stack([*tails,tails[1]-tails[0]])


def ff3(f,r):
    w = f.cap.to_numpy()
    big = f.me.to_numpy()>f.me.median()
    b = f.btm.to_numpy()
    style = np.searchsorted(np.nanquantile(b,[.3,.7]),b)
    cells = np.array([[np.average(r[m],weights=w[m],axis=0)
                       for j in range(3) for m in [(big==i)&(style==j)&np.isfinite(b)]]
                      for i in range(2)])
    smb = (cells[0]-cells[1]).mean(0)
    hml = (cells[:,2]-cells[:,0]).mean(0)
    return np.stack([np.average(r,axis=0,weights=w),smb,hml],axis=1)


def alpha(y,factors,three):
    m,t = nw(y)
    a,ta = nw(y,factors[:,0])
    row = dict(months=int(np.isfinite(y).sum()),raw=m,t_raw=t,capm=a,t_capm=ta)
    if three:
        row["ff3"],row["t_ff3"] = nw(y,factors)
    return row


def analyze(pool, panel, factors):
    tables = defaultdict(list)
    series = defaultdict(list)
    for signal,f in panel.groupby(level=0):
        month = str(pd.Period(signal,freq="M")+1)
        r = f[["next_"+k for k in RET]].to_numpy()
        cap = f.cap.to_numpy()
        for weight,w in [("VW",cap),("EW",None)]:
            if pool==POOLS[1] and weight=="EW":
                continue
            market = dict(zip(RET,np.average(r,axis=0,weights=w)))
            for mode,cols in MODES.items():
                tables["market_monthly"].append(dict(pool=pool,month=month,weight=weight,mode=mode,
                    **dict(zip(RET[:3],[market[c] for c in cols]))))
        if signal<"201612":
            continue
        for mode,cols in MODES.items():
            for src in cols[:2]:
                for k in CONFIG["lags"]:
                    for weight,arr in portfolios(r,cap,f[f"{src}_{k}"].to_numpy()):
                        series["lag",mode,weight,src,k].append(arr)
        signals = [-f.me,f.btm,f.mom,-f.cc,f.roe,f.rev_yoy,f.roe_imp,-f.beta,
                   -f.ivol,-f.turn_20,f.amihud,f.night-f.day]
        for name,s in zip(ANOMALIES,signals,strict=True):
            for weight,arr in portfolios(r[:,:3],cap,s.to_numpy()):
                series["anomaly",name,weight].append(arr)
        x = np.column_stack([np.ones(len(f)),r[:,:2]])
        for name in MICRO:
            y = f["next_"+name].to_numpy()
            valid = np.isfinite(y)
            params = {}
            if valid.sum()>=3 and np.ptp(y[valid])>0:
                z = standardize(y[valid])
                for method,scale in [("OLS",np.ones(len(cap))),("WLS",np.sqrt(cap))]:
                    w = scale[valid]
                    b = np.linalg.lstsq(x[valid]*w[:,None],z*w,rcond=None)[0]
                    params[method] = [b[1],b[2],b[1]-b[2]]
            for method in ["OLS","WLS"]:
                series["fm",name,method].append(params.get(method,[np.nan]*3))
            lag = f[name].to_numpy()
            good = np.isfinite(lag)
            ic = np.full(3,np.nan)
            if good.sum()>2 and np.ptp(lag[good])>0:
                ranked = rankdata(np.column_stack([lag[good],r[good,:3]]),axis=0)
                ic = np.corrcoef(ranked.T)[0,1:]
            series["forecast",name,"RankIC"].append(ic)
            for weight,arr in portfolios(r[:,:3],cap,lag):
                series["forecast",name,weight].append(arr[-1])
    markets = pd.DataFrame(tables["market_monthly"])
    for (weight,mode),g in markets.groupby(["weight","mode"]):
        for period,data in [("2010-2026",g),("2017-2026",g.iloc[-120:]),
                            *g.iloc[-120:].groupby(g.month.str[:4])]:
            for target in RET[:3]:
                tables["market"].append(dict(pool=pool,weight=weight,mode=mode,period=period,
                    target=target,**market_stats(data[target].to_numpy())))
    for key,values in series.items():
        a = np.stack(values)
        assert len(a)==120
        if key[0]=="lag":
            _,mode,weight,src,k = key
            for target,col in zip(RET,MODES[mode]):
                j = RET.index(col)
                base = dict(pool=pool,mode=mode,weight=weight,source=src.lstrip("v"),target=target)
                if target!="cc":
                    mu,t = nw(a[:,2,j])
                    tables["lags"].append(dict(**base,lag=k,raw=mu,t=t))
                if k==1:
                    for i,group in enumerate(["D1","D10","D10-D1"]):
                        tables["table1"].append(dict(**base,group=group,
                            **alpha(a[:,i,j],factors[:,j],True)))
        elif key[0]=="anomaly":
            _,name,weight = key
            for j,target in enumerate(RET[:3]):
                us = US[name][j]/100 if name in US and j<2 else None
                tables["anomalies"].append(dict(pool=pool,factor=name,weight=weight,target=target,
                    us_capm=us,**alpha(a[:,2,j],factors[:,j],False)))
        else:
            kind,name,method = key
            targets = ["night","day","difference"] if kind=="fm" else RET[:3]
            for target,y in zip(targets,a.T):
                mu,t = nw(y)
                tables[kind].append(dict(pool=pool,factor=name,method=method,target=target,
                    months=int(np.isfinite(y).sum()),mean=mu,t=t))
    return pd.concat({k:pd.DataFrame(v) for k,v in tables.items()},names=["table","row"])


def run(resume):
    folder = checkpoint_dir(__file__)
    main = pd.read_parquet(CACHE/f"{POOLS[0]}.parquet")
    months = main.loc["201612":].groupby(level=0)
    factors = np.stack([ff3(f,f[["next_"+c for c in RET]].to_numpy()) for _,f in months])
    assert factors.shape==(120,5,3)
    pd.DataFrame(factors.reshape(120,-1),columns=[f"{k}_{s}" for k in RET for s in ("mkt","smb","hml")],
                 index=list(months.groups)).to_csv(OUT/"ff3.csv",index_label="signal")
    frames = []
    for pool in POOLS:
        path = folder/f"{pool}.parquet"
        if not resume or not path.exists():
            frame = analyze(pool,main if pool==POOLS[0] else pd.read_parquet(CACHE/f"{pool}.parquet"),factors)
            tmp = path.with_suffix(".part")
            frame.to_parquet(tmp)
            tmp.replace(path)
        else:
            print("复用",pool)
        frames.append(pd.read_parquet(path))
    for name,df in pd.concat(frames).groupby(level=0):
        df = df.dropna(axis=1,how="all")
        df.to_csv(OUT/f"{name}.csv",index=False)
        print(name,len(df))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume",action="store_true")
    run(parser.parse_args().resume)
