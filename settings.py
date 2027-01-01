import logging
import os
from pathlib import Path
import shlex
import yaml

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "4"

ROOT = Path(__file__).resolve().parent
WORK = Path(os.getenv("TUG_WORK", ROOT / "work")).resolve()
CACHE, OUT, LOGS, CHECKPOINTS = (WORK / name for name in ("cache", "results", "logs", "checkpoints"))
for folder in (CACHE, OUT, LOGS, CHECKPOINTS):
    folder.mkdir(exist_ok=True, parents=True)

CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf8"))
MARKET, DAILY, CA, FLOW = (CONFIG[k] for k in ("market", "daily", "auction", "flow"))
HF = CA + FLOW + ["feat_drop_tco_ma21", "feat_mliq_08", "feat_mliq_01"]
PAID = DAILY + HF


def connect():
    for key in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        if os.environ.get(key, "").lower().startswith("socks"):
            del os.environ[key]
    import quantzone as qz
    from quantzone.logger import logger
    logger.setLevel(logging.CRITICAL)
    keys = {}
    secret_file = ROOT / ".secrets" / "quantzone_sdk.env"
    for line in secret_file.read_text().splitlines():
        k, _, v = line.strip().removeprefix("export ").partition("=")
        if k.strip() in ("QUANT_ACCESS_KEY", "QUANT_SIGN_SECRET"):
            keys[k.strip()] = shlex.split(v, comments=True)[0]
    try:
        qz.init(keys["QUANT_ACCESS_KEY"], keys["QUANT_SIGN_SECRET"],
                base_url="https://api.quantzonetech.com")
    except Exception as exc:
        raise SystemExit("SDK 初始化失败 " + type(exc).__name__) from None
    return qz


def load_matching(qz, prepare=False):
    if prepare:
        qz.prepare_backtest_data()
    try:
        return qz.load_backtest_data()
    except FileNotFoundError:
        raise SystemExit("缺少本地撮合包，请传 --prepare-backtest-data") from None
