import json
from settings import CACHE, OUT, PAID, CONFIG
from tug_core import POOLS, RET, MICRO, save_json
import numpy as np
import pandas as pd


def risk(returns, market, window, minimum):
    y = returns.tail(window).to_numpy()
    x = market.tail(window).to_numpy()[:,None]
    ok = np.isfinite(y) & np.isfinite(x)
    n = ok.sum(0)
    def center(a):
        a = np.where(ok,a,0)
        return np.where(ok,a-a.sum(0)/np.maximum(n,1),0)
    x,y = center(x),center(y)
    ss = (x*x).sum(0)
    beta = (x*y).sum(0)/np.where((ss>0)&(n>=minimum),ss,np.nan)
    resid = y-x*beta
    return beta,np.sqrt((resid**2).sum(0)/np.maximum(n-1,1))


def logged(s):
    return np.log(s.where(s>0))


def build():
    cal, audit, history = [], [], []
    panels = {p:{} for p in POOLS}
    market = {p:pd.Series(dtype=float) for p in POOLS}
    age = pd.Series(dtype=float)
    prices, amount, daily = (pd.DataFrame() for _ in range(3))
    for month in pd.period_range("200801","202612",freq="M"):
        key = month.strftime("%Y%m")
        frame = pd.read_parquet(CACHE/f"{key}.parquet").replace([np.inf,-np.inf],np.nan)
        frame = frame.loc[frame.Close.notna() | frame.post_close.notna()].sort_index()
        dates = frame.index.unique("date")
        assert all(d.startswith(key) for d in dates)
        d = dates[-1]
        cal.extend(dates)
        ids = frame.index.unique("ukey").union(prices.columns).sort_values()
        wide = frame.unstack().reindex(columns=pd.MultiIndex.from_product([frame.columns,ids]))
        op,c,raw,flag = [wide[k] for k in ("post_open","post_close","Close","rq_is_suspended")]
        ok = (flag==1)&(op>0)&(c>0)&(raw>0)
        flat = ok & (wide.Open==raw)&(wide.High==raw)&(wide.Low==raw)
        halted = (flag==0)&raw.notna()
        age = age.add(ok.sum(),fill_value=0)
        prices = pd.concat([prices,c.where(ok)]).ffill().tail(253)
        last = prices.shift().loc[dates,ids]
        cc = (c/last).where(ok,1).fillna(1)
        v = wide.tick_vwap_price_925_1000
        fallback = ok & ~(v>0)
        vop = (v*c/raw).where(v>0,op)
        ret = pd.DataFrame({"cc":cc.prod()-1})
        err = 0.
        for prefix,opening in [("",op),("v",vop)]:
            day = (c/opening).where(ok & ~flat & last.notna(),1)
            night = cc/day
            ret[prefix+"night"] = night.prod()-1
            ret[prefix+"day"] = day.prod()-1
            delta = (1+ret[prefix+"night"])*(1+ret[prefix+"day"])-(1+ret.cc)
            assert np.isfinite(delta).all() and delta.abs().max()<1e-12, (d,delta.abs().max())
            err = max(err,delta.abs().max())
        present = raw.notna().any()
        audit.append(dict(month=key,identity_max=err,stock_days=int(raw.count().sum()),
                          active=int(ok.sum().sum()),flat=int(flat.sum().sum()),
                          suspension_share=halted.any().sum()/present.sum(),
                          fallback=int(fallback.sum().sum())))
        # 上月末持仓在本月冻结缺价，恢复成交时由上次有效收盘价计算隔夜跳变。
        data = frame.xs(d).reindex(index=ids,columns=PAID)
        small = wide.get("feat_l2mf_34")
        for name,code in MICRO.items():
            if code=="feat_drop_tco_ma21":
                ret[name] = data[code]
                continue
            field = wide.get(code)
            if code=="small_net_ratio" and small is not None:
                field = small*10000/wide.amount.where(wide.amount>0)
            if field is None:
                ret[name] = np.nan
            else:
                vals = field.where(ok)
                ret[name] = vals.mean().where(vals.count()>=10)
        daily = pd.concat([daily,(cc-1).where(ok & last.notna())]).tail(252)
        if history:
            for pool in POOLS:
                if panels[pool]:
                    prev = panels[pool][prev_d]
                    prev[["next_"+k for k in ret]] = ret.loc[prev.index].to_numpy()
                    w = prev.cap/prev.cap.sum()
                    bench = (cc[prev.index]-1).mul(w).sum(axis=1)
                    market[pool] = pd.concat([market[pool],bench]).tail(252)
        amount = pd.concat([amount,wide.amount]).tail(20)
        if "200912"<=key<="202611":
            size,cap = data.feat_fval_29,data.feat_fval_31
            avg = amount.mean(skipna=False)
            valid = ok.loc[d] & (age>=180) & (size>0) & (cap>0) & avg.notna()
            keep = valid & size.gt(size[valid].quantile(.30)) & avg.gt(avg[valid].quantile(.20))
            stocks = ids[keep.reindex(ids)]
            top = cap[stocks].nlargest(800,keep="first").index.sort_values()
            assert len(top)==800
            x = ret.copy()
            x["cap"],x["me"],x["btm"] = cap,logged(size),data.feat_fval_18
            x["mom"] = prices.iloc[-22]/prices.iloc[-253]-1
            x["rev_1m"] = prices.iloc[-1]/prices.iloc[-22]-1
            x["vol_3m"] = logged(prices.tail(64).pct_change(fill_method=None).iloc[1:].std(skipna=False))
            x["turn_20"],x["amihud"] = logged(data.feat_tima_76),logged(data.feat_dtpv_45)
            x["roe"],x["roe_imp"],x["rev_yoy"] = data.feat_fopr_24,data.feat_fimp_04,data.feat_fyoy_17
            for k in ("night","day"):
                past = pd.concat([r[k] for r in history[-11:]],axis=1)
                x["mom_"+k+"_12_1"] = (1+past).prod(axis=1,min_count=11)-1
            if key>="201612":
                for k in CONFIG["lags"]:
                    old = ret if k==1 else history[1-k]
                    for name in ("night","day","vnight","vday"):
                        x[f"{name}_{k}"] = old[name]
            for pool,members in zip(POOLS,[stocks,top]):
                part = x.loc[members].copy()
                if key>="201612":
                    y = daily[members]
                    part["beta"] = risk(y,market[pool],252,120)[0]
                    part["ivol"] = risk(y,market[pool],63,40)[1]
                panels[pool][d] = part
        history = (history+[ret[RET].where(present,axis=0)])[-60:]
        prev_d = d
        if month.month==12:
            print(d,err,flush=True)
    pd.DataFrame(dict(date=cal)).to_csv(CACHE/"calendar.csv",index=False)
    assert cal[-1]=="20261231"
    for pool,parts in panels.items():
        signals = list(parts)
        assert len(signals)==204 and signals[-120]=="20161230" and signals[-1]=="20261130"
        result = pd.concat(parts,names=["signal","ukey"])
        assert np.isfinite(result[["next_"+k for k in RET]]).all().all()
        result.to_parquet(CACHE/f"{pool}.parquet")
        print(pool,len(result))
    a = pd.DataFrame(audit)
    a.to_csv(OUT/"decomposition.csv",index=False)
    report = OUT/"sdk_parity_check.json"
    diag = dict(identity_max=float(a.identity_max.max()),
                sdk_parity_passed=report.exists() and json.loads(report.read_text())["passed"])
    for start in ("201001","201701"):
        sub = a[a.month>=start]
        diag[start] = dict(flat_share=sub.flat.sum()/sub.stock_days.sum(),
                           suspension_share=sub.suspension_share.mean(),
                           vwap_fallback=sub.fallback.sum()/sub.active.sum())
    save_json(OUT/"diagnostics.json",diag)
    print(diag)


if __name__=="__main__":
    build()
