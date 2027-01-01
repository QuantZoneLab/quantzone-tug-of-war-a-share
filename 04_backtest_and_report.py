import argparse
import json
import shutil
from settings import CACHE, OUT, ROOT, CONFIG, connect, load_matching
from tug_core import POOLS, TUG, MICRO, DAILY10, checkpoint_dir, save_json, nw, ridge, standardize, deciles
import numpy as np
import pandas as pd

HF = list(MICRO)[:9]
MODELS = {"TUG_LINEAR":TUG,"TUG_PLUS_HF":TUG+HF,"DAILY10_BASE":DAILY10,
          "DAILY10_PLUS_TUG_HF":DAILY10+TUG+HF,"TUG_PLUS_HF_CA":TUG+list(MICRO)}
REV = {"STR_CC":"cc","STR_NIGHT_REV":"night","STR_DAY_REV":"day"}
BENCH = "VW_Bench"
CA = "TUG_PLUS_HF_CA"


def predict(panel,pool):
    sample = panel.loc["201612":]
    scores = pd.DataFrame({name:-sample[key] for name,key in REV.items()})
    audit = []
    for model,names in MODELS.items():
        start = "201601" if model==CA else "201301" if "HF" in model else "201012"
        f = panel.loc[start:]
        dates = f.index.unique(0)
        periods = pd.to_datetime(dates).to_period("M")
        assert periods.equals(pd.period_range(start,"202611",freq="M"))
        xs,ys = [],[]
        for _,g in f.groupby(level=0):
            z = standardize(g[names].to_numpy())
            xs.append(np.nan_to_num(z,nan=0.))
            y = g.next_cc.to_numpy()
            ys.append(y.clip(*np.quantile(y,[.01,.99])))
        offsets = np.cumsum([0]+list(map(len,ys)))
        x,y = np.vstack(xs),np.concatenate(ys)
        def batch(i,j):
            sl = slice(offsets[i],offsets[j])
            return x[sl],y[sl]
        for year in range(2019 if model==CA else 2017,2027):
            test = periods.get_loc(f"{year-1}-12")
            cut = test-24
            assert cut>0 and periods[cut-1]==pd.Period(f"{year-3}-11","M")
            assert periods[test-1]+1==periods[test] and periods[test+11].month==11
            beta,intercept,grid,mse,best = ridge(batch(0,cut),batch(cut,test))
            for j,a in enumerate(grid):
                audit.append(dict(pool=pool,model=model,year=year,train_start=dates[0],
                    train_end=dates[cut-1],train_months=cut,valid_start=dates[cut],
                    valid_end=dates[test-1],test_start=dates[test],test_end=dates[test+11],
                    alpha=a,mse=mse[j],selected=j==best,boundary=best in (0,len(grid)-1)))
            scores.loc[dates[test]:dates[test+11],model] = batch(test,test+12)[0]@beta+intercept
    return scores,pd.DataFrame(audit)


def metrics(r,base,frequency,years):
    nav = (1+r).cumprod()
    rel = nav/(1+base).cumprod()
    active = r-base
    return dict(total=nav.iloc[-1]-1,cagr=nav.iloc[-1]**(1/years)-1,
                drawdown=(nav/nav.cummax().clip(lower=1)-1).min(),
                sharpe=r.mean()/r.std()*np.sqrt(frequency),
                excess=rel.iloc[-1]-1,excess_cagr=rel.iloc[-1]**(1/years)-1,
                excess_dd=(rel/rel.cummax().clip(lower=1)-1).min(),
                ir=active.mean()/active.std()*np.sqrt(frequency) if active.std()>0 else None)


def monthly(pool,frame,scores):
    groups,rows,targets = [],[],{}
    for date,f in frame.groupby(level=0):
        ids = f.index.get_level_values(1)
        cap,y = f.cap.to_numpy(),f.next_cc.to_numpy()
        w = {BENCH:cap/cap.sum()}
        for model,score in scores.loc[date].items():
            if model==CA and date<"201812":
                continue
            assert np.isfinite(score).all() and score.index.equals(ids)
            d = deciles(score.to_numpy())
            for weight,size in [("VW",cap),("EW",np.ones(len(cap)))]:
                avg = np.bincount(d,size*y)[1:]/np.bincount(d,size)[1:]
                assert len(avg)==10 and np.isfinite(avg).all()
                groups.append(dict(pool=pool,signal=date,model=model,weight=weight,
                                   **{f"D{i+1}":v for i,v in enumerate(avg)}))
                chosen = size*(d==10)
                w[model+"_"+weight] = chosen/chosen.sum()
        targets[date] = pd.DataFrame(w,index=ids)
    weights = pd.concat(targets,names=["signal","ukey"])
    gross = weights.mul(frame.next_cc,axis=0).groupby(level=0).sum(min_count=1)
    costs = {}
    for name in weights:
        pos = weights[name].dropna().unstack(fill_value=0.)
        assert np.allclose(pos.sum(1),1,rtol=0,atol=1e-12)
        y = frame.next_cc.unstack().reindex_like(pos).fillna(0)
        prev = pos.mul(1+y).div(1+gross.loc[pos.index,name],axis=0).shift(1,fill_value=0)
        trade = pos-prev
        costs[name] = .0001*trade.clip(lower=0).sum(1)-.0006*trade.clip(upper=0).sum(1)
    net = gross-pd.DataFrame(costs)
    for name in weights:
        r = net[name].dropna()
        model,weight = split_name(name)
        assert len(r)==(96 if model==CA else 120)
        rows.append(dict(pool=pool,model=model,weight=weight,months=len(r),
                         **metrics(r,net.loc[r.index,BENCH],12,len(r)/12),
                         gross_total=(1+gross[name]).prod()-1))
    gross.to_csv(OUT/f"{pool}_monthly_gross.csv")
    net.to_csv(OUT/f"{pool}_monthly_net.csv")
    return weights,pd.DataFrame(rows),pd.DataFrame(groups)


def split_name(name):
    return (BENCH,"VW") if name==BENCH else name.rsplit("_",1)


def run_sdk(qz,bt,pool,weights,folder,resume,ca):
    prices = bt.data["close_price"]
    start = "201812" if ca else "201612"
    targets = weights.loc[start:]
    signals = targets.index.unique(0)
    days = prices.loc[signals[0]:"20261231"].index
    cal = pd.read_csv(CACHE/"calendar.csv",dtype=str).date
    assert days.equals(pd.Index(cal[cal.between(days[0],days[-1])]))
    assert len(signals)==(96 if ca else 120) and signals[-1]<days[-1]
    mapped = signals[signals.searchsorted(days,side="right")-1]
    changed = np.flatnonzero(np.r_[True,mapped[1:]!=mapped[:-1]])
    assert mapped[changed].equals(signals) and (mapped<=days).all()
    assert days[changed[1:]].equals(signals[1:])
    first_trading = cal.groupby(cal.str[:6]).first()
    holding = (pd.to_datetime(signals).to_period("M")+1).strftime("%Y%m")
    expected = pd.Index(first_trading.loc[holding])
    if days[0]>signals[0]:
        assert not ca and days[0]==expected[0] and changed[0]==0
        assert days[changed[1:]+1].equals(expected[1:])
    else:
        assert days[changed+1].equals(expected)
    tag = pool+("_ca" if ca else "")
    pd.DataFrame(dict(signal=signals,submitted=days[changed],execution=days[changed+1])).to_csv(
        OUT/f"{tag}_execution.csv",index=False)
    daily = pd.DataFrame(index=days[1:])
    names = [BENCH,"TUG_PLUS_HF_VW","TUG_PLUS_HF_EW",CA+"_VW",CA+"_EW"] if ca else [
        n for n in targets if not n.startswith(CA)]
    for name in names:
        monthly_weights = targets[name].unstack(fill_value=0.)
        assert monthly_weights.columns.isin(prices.columns).all()
        assert np.isfinite(monthly_weights).all().all() and monthly_weights.min().min()>=0
        assert (monthly_weights.sum(1)-1).abs().max()<1e-12
        strategy = monthly_weights.reindex(mapped).set_axis(days)
        for mode in ("net","free"):
            key = name+"_"+mode
            path = folder/f"{tag}_{days[0]}_{days[-1]}_{key}.parquet"
            if resume and path.exists():
                r = pd.read_parquet(path).r
                print("复用",tag,key)
            else:
                result = qz.backtest_strategy(strategy,bt,days[0],days[-1],output_dir=OUT,
                    plot_filename=key,total_money=CONFIG["initial_equity"],sizing_mode="current_equity",
                    fee=.0001 if mode=="net" else 0.,rule_fee=.0005 if mode=="net" else 0.,
                    benchmark="000300",plot=None)
                r = result.daily_return
                print(tag,key,len(r),(1+r).prod())
            assert r.index.equals(days[1:]) and np.isfinite(r).all() and r.min()>-1
            daily[key] = r
            if not (resume and path.exists()):
                tmp = path.with_suffix(".part")
                r.to_frame("r").to_parquet(tmp)
                tmp.replace(path)
    daily.to_csv(OUT/f"{tag}_daily.csv",index_label="date")
    return daily,names,days[0]


def summary(pool,daily,names,first,annual=False):
    years = 1 if annual else (pd.Timestamp(daily.index[-1])-pd.Timestamp(first)).days/365.25
    for name in names:
        net,free = [metrics(daily[name+mode],daily[BENCH+mode],252,years) for mode in ("_net","_free")]
        model,weight = split_name(name)
        yield dict(pool=pool,model=model,weight=weight,first=daily.index[0],last=daily.index[-1],
                   days=len(daily),**net,**{"free_"+k:v for k,v in free.items()},
                   drag_pp=(free["total"]-net["total"])*100,annual_drag_pp=(free["cagr"]-net["cagr"])*100)


def backtest(args):
    qz = connect()
    bt = load_matching(qz,args.prepare_backtest_data)
    folder = checkpoint_dir(__file__)
    grids,monthly_rows,details,rows,robust,annual = [],[],[],[],[],[]
    for pool in POOLS:
        panel = pd.read_parquet(CACHE/f"{pool}.parquet")
        score_path = folder/f"{pool}_scores.parquet"
        grid_path = folder/f"{pool}_grid.parquet"
        if args.resume and grid_path.exists() and score_path.exists():
            scores,grid = pd.read_parquet(score_path),pd.read_parquet(grid_path)
            print("复用预测",pool)
        else:
            scores,grid = predict(panel,pool)
            for data,path in [(scores,score_path),(grid,grid_path)]:
                tmp = path.with_suffix(".part")
                data.to_parquet(tmp)
                tmp.replace(path)
        assert len(grid)==48*13 and grid.selected.sum()==48
        grids.append(grid)
        weights,a,detail = monthly(pool,panel.loc["201612":],scores)
        weights.to_parquet(CACHE/f"{pool}_weights.parquet")
        monthly_rows.append(a)
        details.append(detail)
        for ca in [False,True]:
            daily,names,first = run_sdk(qz,bt,pool,weights,folder,args.resume,ca)
            (robust if ca else rows).extend(summary(pool,daily,names,first))
            for year,g in daily.groupby(daily.index.str[:4]):
                annual.extend(dict(year=year,ca=ca,**r) for r in summary(pool,g,names,first,True))
    pd.concat(grids).to_csv(OUT/"ridge_grid.csv",index=False)
    pd.concat(monthly_rows).to_csv(OUT/"metrics_a.csv",index=False)
    pd.DataFrame(rows).to_csv(OUT/"metrics_b.csv",index=False)
    pd.DataFrame(robust).to_csv(OUT/"ca_robustness.csv",index=False)
    pd.DataFrame(annual).to_csv(OUT/"annual_b.csv",index=False)
    ds = pd.concat(details)
    ds.to_csv(OUT/"deciles_monthly.csv",index=False)
    mono = []
    for (pool,model,weight),g in ds.groupby(["pool","model","weight"]):
        for i in range(1,11):
            mean,t = nw(g[f"D{i}"])
            mono.append(dict(pool=pool,model=model,weight=weight,decile=i,mean=mean,t=t,months=len(g)))
    pd.DataFrame(mono).to_csv(OUT/"decile_monotonicity.csv",index=False)


def report(sync):
    from figures import charts
    diag = json.loads((OUT/"diagnostics.json").read_text())
    assert diag["identity_max"]<1e-12
    metrics = {"data_diagnostics":diag}
    for section,file in [("exp1_market_decomp","market"),("exp2_table1_persistence","table1"),
                         ("exp2_lag_tstats","lags"),("exp3_anomalies_12","anomalies"),
                         ("exp4a_microstructure_fm","fm"),("exp4a_prediction","forecast"),
                         ("exp4b_monthly_a","metrics_a"),("exp4b_backtest_b","metrics_b"),
                         ("exp4b_ca_robustness_2019_2026","ca_robustness"),
                         ("exp4b_deciles","decile_monotonicity")]:
        df = pd.read_csv(OUT/f"{file}.csv",float_precision="round_trip")
        metrics[section] = df.astype(object).where(df.notna(),None).to_dict("records")
    save_json(OUT/"metrics.json",metrics)
    charts(sync)
    if sync:
        folder = ROOT/"expected_output"
        folder.mkdir(exist_ok=True)
        shutil.copyfile(OUT/"metrics.json",folder/"expected_metrics.json")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for name in ("resume","prepare-backtest-data","report-only","sync-docs"):
        parser.add_argument("--"+name,action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        backtest(args)
    report(args.sync_docs)
