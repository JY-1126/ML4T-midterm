"""setup v2（先分群再選股）的驗證期實驗，一次跑完。不讀 holdout（所有 v2 程式只讀到 2024-10-31）。

順序：s21 第 1 層（真的族群？）→ s22 第 2、3 層（族群動能、延伸 vs 反轉）→ s23 回測
      → s24 第 4 層（200 次隨機族群安慰劑）→ s25 ML 版本
結果寫到 results/v2/，試驗寫進 research_ledger.csv（strategy = tw-cluster-extension）。
用法：.venv/Scripts/python run_v2.py
"""
import os
import subprocess
import sys
import time

STAGES = ["s21_groups", "s22_evidence", "s23_backtest", "s24_placebo", "s25_ml"]

if __name__ == "__main__":
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    for s in STAGES:
        t = time.time()
        print(f"== {s}", flush=True)
        r = subprocess.run([sys.executable, "-m", f"src.v2.{s}"], env=env)
        if r.returncode:
            sys.exit(f"{s} failed ({r.returncode})")
        print(f"   {s} done in {time.time() - t:.0f}s", flush=True)
