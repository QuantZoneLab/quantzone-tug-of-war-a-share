import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    for name in ("demo","resume","sync-docs","prepare-backtest-data"):
        parser.add_argument("--"+name,action="store_true")
    args = parser.parse_args()
    if args.demo:
        os.environ.setdefault("TUG_WORK", str(Path.cwd()/"demo_output"))
        from demo import run
        run()
        return
    from settings import ROOT,CACHE
    if not (CACHE/"200801.parquet").exists():
        parser.error("请先准备每月行情与因子缓存，详见 README.md")
    tasks = [("02_build_panel.py",[]),("03_analyze_tug_of_war.py",[]),
             ("04_backtest_and_report.py",["--sync-docs"] if args.sync_docs else [])]
    if args.prepare_backtest_data:
        tasks[-1][1].append("--prepare-backtest-data")
    for script,opts in tasks:
        if args.resume and not script.startswith("02"):
            opts.append("--resume")
        subprocess.run([sys.executable,str(ROOT/script),*opts],check=True)


if __name__=="__main__":
    main()
