"""setup v2（先分群再選股）的驗證期實驗，一次跑完。不讀 holdout（所有 v2 程式只讀到 2024-10-31）。

順序：s21 第 1 層（真的族群？）→ s22 第 2、3 層（族群動能、延伸 vs 反轉）→ s23 回測
      → s24 第 4 層（200 次隨機族群安慰劑）→ s25 ML 版本
      → s26 探索 A／B → s27 族群分散 C → s28 衰減 D → s29 龍頭 E → s30 對照 F → s31 成本圖
      → s32 模型比較 → s33 集成 → s34 beta 標籤 → s35 beta 目標 → s36 期末總表（全部試驗數的 DSR）
結果寫到 results/v2/，試驗寫進 research_ledger.csv（strategy = tw-cluster-extension）。
用法：.venv/Scripts/python run_v2.py            全部階段（重跑會在帳本附加重複列；s36 的 N 會因此變大，正式數字以第一次執行為準）
      .venv/Scripts/python run_v2.py s36_final  只跑指定階段
"""
import os
import subprocess
import sys
import time

STAGES = [["s21_groups"], ["s22_evidence"], ["s23_backtest"], ["s24_placebo"], ["s25_ml"],
          ["s26_explore", "A"], ["s26_explore", "B"], ["s27_cluster_cap"], ["s28_decay"], ["s29_leader"], ["s30_control"],
          ["s31_cost_figure"], ["s32_models"], ["s33_ensemble"], ["s34_beta_label"], ["s35_beta_target"], ["s36_final"]]

if __name__ == "__main__":
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    only = sys.argv[1:]
    for st in STAGES:
        if only and st[0] not in only:
            continue
        t = time.time()
        print(f"== {' '.join(st)}", flush=True)
        r = subprocess.run([sys.executable, "-m", f"src.v2.{st[0]}", *st[1:]], env=env)
        if r.returncode:
            sys.exit(f"{st[0]} failed ({r.returncode})")
        print(f"   {st[0]} done in {time.time() - t:.0f}s", flush=True)
