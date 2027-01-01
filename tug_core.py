import hashlib
import json
from settings import CACHE, CHECKPOINTS, ROOT
import numpy as np
import pandas as pd

POOLS = ("ALL_EX_MICRO", "TOP800")
DAILY10 = "me btm mom rev_1m turn_20 vol_3m amihud roe roe_imp rev_yoy".split()
TUG = "night day mom_night_12_1 mom_day_12_1".split()
MICRO = dict(zip(
    "open_large_mf tail_large_mf all_large_mf all_small_mf open_active_mf tail_active_mf "
    "drop_tco intraday_tone intraday_sem ca_buy_cancel ca_sell_cancel ca_p2_buy ca_p2_large_buy".split(),
    "feat_l2mf_69 feat_l2mf_75 feat_l2mf_63 small_net_ratio feat_l2mf_51 feat_l2mf_53 "
    "feat_drop_tco_ma21 feat_mliq_08 feat_mliq_01 feat_l2ca_002 feat_l2ca_006 feat_l2ca_012 feat_l2ca_020".split(),
    strict=True))
ANOMALIES = "ME BM MOM STR ROE REV_YOY ROE_IMP BETA IVOL TURNOVER ILLIQ TUG_1M".split()
RET = ["night","day","cc","vnight","vday"]


def checkpoint_dir(script):
    h = hashlib.sha256()
    for p in [ROOT/"config.yaml", ROOT/"settings.py", ROOT/"tug_core.py", ROOT/script,
              CACHE/"calendar.csv", *(CACHE/f"{pool}.parquet" for pool in POOLS)]:
        with open(p,"rb") as stream:
            h.update(hashlib.file_digest(stream,"sha256").digest())
    folder = CHECKPOINTS / h.hexdigest()
    folder.mkdir(exist_ok=True)
    return folder


def save_json(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)+"\n",encoding="utf8")
    tmp.replace(path)


def standardize(x):
    lo,hi = np.nanquantile(x,[.01,.99],axis=0)
    c = np.clip(x,lo,hi)
    s = np.nanstd(c,axis=0)
    return (c-np.nanmean(c,axis=0))/np.where(s>0,s,np.nan)


def ridge(train, valid):
    x,y = train
    u,v = valid
    assert np.all(x.std(axis=0)>0) and np.isfinite(y).all() and np.isfinite(v).all()
    center,avg = x.mean(0),y.mean()
    x = x-center
    gram,rhs = x.T@x,x.T@(y-avg)
    grid = np.logspace(-2,6,13)
    coefs = np.stack([np.linalg.solve(gram+a*np.eye(len(center)),rhs) for a in grid],axis=1)
    offsets = avg-center@coefs
    mse = np.mean((u@coefs+offsets-v[:,None])**2,axis=0)
    assert np.isfinite(mse).all()
    best = np.argmin(mse)
    return coefs[:,best],offsets[best],grid,mse,best


def deciles(x):
    # 输入按代码升序，并列时保持原顺序。
    valid = np.flatnonzero(np.isfinite(x))
    order = valid[np.argsort(x[valid],kind="stable")]
    groups = np.zeros(len(x),dtype=int)
    groups[order] = np.arange(len(order))*10//len(order)+1
    return groups


def nw(y, factors=None):
    y = np.asarray(y,float)
    x = np.ones((len(y),1))
    if factors is not None:
        x = np.column_stack([x,factors])
    valid = np.isfinite(y) & np.isfinite(x).all(1)
    y,x = y[valid],x[valid]
    if len(y) <= x.shape[1]:
        raise ValueError("有效月份不足")
    inv = np.linalg.pinv(x)
    b = inv@y
    u = inv[0]*(y-x@b)
    v = u@u + 2*sum((1-k/13)*(u[k:]@u[:-k]) for k in range(1,13))
    return b[0], b[0]/np.sqrt(v) if v>0 else np.nan
