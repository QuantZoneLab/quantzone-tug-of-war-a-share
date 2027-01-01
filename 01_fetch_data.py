import argparse
import json
import time
from datetime import datetime, timezone

from settings import CACHE, MARKET, OUT, PAID, connect
import numpy as np
import pandas as pd
from quantzone.exceptions import QuantError, QuotaExceededError

REPORT = OUT / "sdk_parity_check.json"
LIMIT = 50_000_000
SAMPLES = [("paid_20261030", PAID), ("paid_20261130", PAID), ("market_202611", MARKET)]


def fetch(qz, fields, start, end, retry=False):
    for attempt in range(6):
        try:
            df = qz.get_factors(factor=fields, start_date=start, end_date=end)
            break
        except QuantError as exc:
            status = exc.status_code or 0
            if (not retry or attempt == 5 or isinstance(exc, QuotaExceededError)
                    or not (status == 429 or 500 <= status < 600)):
                raise
            time.sleep(2**attempt)
    missing = sorted(set(fields) - set(df["factor"]))
    if missing:
        raise ValueError("SDK 缺少字段 " + ", ".join(missing))
    df["date"] = pd.to_datetime(df.date.astype(str)).dt.strftime("%Y%m%d")
    df["ukey"] = df.ukey.astype(str).str[:6].str.zfill(6)
    return df.pivot(index=["date", "ukey"], columns="factor", values="value")[fields]


def check(local, remote, row):
    a, b = local.align(remote, join="outer")
    row["fields"] = {}
    for name in local:
        x, y = a[name].to_numpy(float), b[name].to_numpy(float)
        mask = np.isfinite(x) & np.isfinite(y)
        delta = np.abs(x[mask] - y[mask])
        scale = np.maximum(np.abs(x[mask]), np.abs(y[mask]))
        relative = np.divide(delta, scale, out=np.zeros_like(delta), where=scale > 0)
        diff = float(delta.max()) if delta.size else None
        rel = float(relative.max()) if delta.size else None
        outside = int((delta > 1e-6 + 1e-12 * scale).sum())
        mismatch = int((np.isnan(x) != np.isnan(y)).sum())
        bad = int((np.isinf(x) | np.isinf(y)).sum())
        row["fields"][name] = dict(finite=int(mask.sum()), max_abs_diff=diff,
                                   max_rel_diff=rel, outside=outside, nan_mismatch=mismatch, inf=bad)
        if mismatch or bad or diff is None or outside:
            raise ValueError(f"{name} max_abs_diff={diff} max_rel_diff={rel} outside={outside} "
                             f"nan_mismatch={mismatch} inf={bad}")
    row["passed"] = True


def verify():
    if REPORT.exists():
        previous = json.loads(REPORT.read_text())
        if previous.get("passed") is True:
            raise SystemExit("已有通过记录，禁止重复请求")
        raise SystemExit(f"已有未通过的抽检记录，请先核查异常和已用流量，清理 {REPORT} 后再运行")
    samples = [(key, i, pd.read_parquet(CACHE / (key+".parquet"), columns=fields[i:i+n]))
               for key, fields in SAMPLES for n in [4 if key.startswith("market") else 15]
               for i in range(0, len(fields), n)]
    audit = dict(time=datetime.now(timezone.utc).isoformat(), samples={}, passed=False,
                 atol=1e-6, rtol=1e-12, prior_bytes=0, used_bytes=0, limit_bytes=LIMIT)

    def save():
        tmp = REPORT.with_suffix(".part")
        tmp.write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False))
        tmp.replace(REPORT)

    qz = connect()
    try:
        available = audit["before_bytes"] = int(qz.get_quota()["available_bytes"])
        for key, i, local in samples:
            dates = local.index.unique("date").sort_values()
            if key.startswith("paid"):
                assert list(dates) == [key[5:]]
            else:
                assert (dates[0], dates[-1], len(dates)) == ("20261102", "20261130", 21)
            # 给每个长表观测预留 40 字节，另留协议和元数据空间。
            reserve = 40 * len(dates) * 6500 * len(local.columns) + 500_000
            if reserve > min(available, LIMIT - audit["used_bytes"]):
                raise ValueError(f"{key} 预计 {reserve} 字节，超出剩余预算")
            row = audit["samples"][f"{key}_{i}"] = dict(reserved_bytes=reserve, passed=False)
            save()
            remote = fetch(qz, list(local.columns), dates[0], dates[-1])
            after = int(qz.get_quota()["available_bytes"])
            row["delta_bytes"] = available - after
            audit["used_bytes"] += max(available - after, 0)
            if after > available or audit["used_bytes"] > LIMIT:
                raise ValueError("配额重置或流量超限")
            available = after
            check(local, remote, row)
            print(key, row["delta_bytes"], "通过", flush=True)
            save()
        audit["passed"] = True
    except Exception as exc:
        audit["error"] = dict(kind=type(exc).__name__, status=getattr(exc, "status_code", None),
                              cause=type(getattr(exc, "cause", None)).__name__)
        if isinstance(exc, QuantError):
            audit["error"]["fields_in_error"] = [k for k in PAID + MARKET if k in str(exc)]
            audit["error"]["code"] = exc.code
        if isinstance(exc, ValueError) and str(exc).startswith(("SDK 缺少", "配额重置", "paid_", "market_", *PAID, *MARKET)):
            audit["error"]["detail"] = str(exc)
        raise SystemExit(audit["error"]) from None
    finally:
        save()


def download_full():
    if input("全量下载将消耗大量配额。确认配额充足后输入 DOWNLOAD 确认：") != "DOWNLOAD":
        raise SystemExit("已取消")
    qz = connect()
    for m in pd.period_range("2008-01", "2026-12", freq="M"):
        path = CACHE / f"{m.strftime('%Y%m')}.parquet"
        if path.exists():
            continue
        start, end = m.start_time.strftime("%Y%m%d"), m.end_time.strftime("%Y%m%d")
        fields = MARKET + ["High","Low"]
        blocks = [fetch(qz, fields[i:i+4], start, end, retry=True) for i in range(0,len(fields),4)]
        names = [k for k in PAID if not (k.startswith("feat_l2ca") and start < "20160101")
                 and not (k.startswith("feat_l2mf") and start < "20121001")
                 and not (k == "feat_fimp_04" and start < "20080401")
                 and not (k == "feat_dtpv_45" and start < "20080201")]
        for i in range(0, len(names), 5):
            blocks.append(fetch(qz, names[i:i+5], start, end, retry=True))
        tmp = path.with_suffix(".part")
        pd.concat(blocks, axis=1).sort_index().to_parquet(tmp)
        tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-sdk", action="store_true")
    mode.add_argument("--download-full", action="store_true")
    if parser.parse_args().verify_sdk:
        verify()
    else:
        download_full()
