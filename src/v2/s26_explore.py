"""v2 探索性試驗（setup_v2.yaml exploratory_trials；看過驗證期結果後才提出，執行前已寫定並提交）。

A_cluster_momentum  每 20 日取 cmean20 前 5 群，每群買成交金額最大的 4 檔（純族群動能，不挑落後股）
比較：主版本規則策略（強勢族群 × 落後股）、0050。驗證期 2012-01 ~ 2024-10，不讀 holdout。
用法：python -m src.v2.s26_explore
"""
import warnings

import numpy as np
import pandas as pd

from src.config import VAL_END, VAL_START
from src.engine import Spec, benchmarks, simulate
from src.panel import load
from src.stats import perf, sharpe_inference
from src.v2.clusters import signals, two_stage_scores
from src.v2.common import ledger2, log_run2, save2
from src.v2.s21_groups import get_clusters

warnings.simplefilter("ignore")
PHASES = (0, 5, 10, 15)


def main():
    d = load(VAL_END)
    S = signals(d, get_clusters(d, "kmeans30"))
    c = d.close
    r60 = (c / c.shift(60) - 1).values
    no_filter = np.ones_like(r60)  # A 版不做 ret60 過濾
    scores = {"A_cluster_momentum": two_stage_scores(d, S, d.adv20.values, no_filter, n_strong=5, cap=4),
              "rule_kmeans30（主版本）": two_stage_scores(d, S, S["gap20"], r60)}
    rows = []
    for k, s in scores.items():
        sh = [perf(simulate(d, s, Spec(phase=p), VAL_START, VAL_END)["equity"])["Sharpe"] for p in PHASES]
        r = simulate(d, s, Spec(), VAL_START, VAL_END)
        g = simulate(d, s, Spec(cost_mult=0), VAL_START, VAL_END)
        rows.append({"策略": k, **perf(r["equity"]), "毛 Sharpe": perf(g["equity"])["Sharpe"],
                     "毛 CAGR": perf(g["equity"])["CAGR"],
                     "Sharpe 95% CI": "[{lo:.2f}, {hi:.2f}]".format(**sharpe_inference(r["equity"].pct_change())),
                     "Sharpe（4 相位平均）": np.mean(sh), "相位最差": min(sh), "相位最好": max(sh),
                     "年換手(雙向)": r["turnover_2way"], "平均持有天數": r["avg_hold_days"]})
        idx = r["equity"].index
    bench = benchmarks(d, idx)
    for b in ("0050", "可投資池等權"):
        rows.append({"策略": b, **perf(bench[b])})
    tbl = pd.DataFrame(rows)
    save2(tbl, "26_explore_A")
    a = tbl.iloc[0]
    rid = log_run2("26_explore", {"trial": "A_cluster_momentum", "n_strong": 5, "per_cluster": 4, "order": "adv20"},
                   tbl.set_index("策略").Sharpe.to_dict(), "exploratory (post-hoc)", "descriptive")
    ledger2("v2 exploratory", "A_cluster_momentum", rid, "selection rule (post-hoc)", "net Sharpe (phase 0)",
            a.Sharpe, "exploratory", notes=f"phase-avg {a['Sharpe（4 相位平均）']:.3f}; gross {a['毛 Sharpe']:.3f}; "
                                            f"turnover {a['年換手(雙向)']:.1f}")
    print(tbl.drop(columns=["Sharpe 95% CI"]).round(3).to_string())


if __name__ == "__main__":
    main()
