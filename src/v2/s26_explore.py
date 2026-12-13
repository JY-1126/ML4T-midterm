"""v2 探索性試驗（setup_v2.yaml exploratory_trials；看過驗證期結果後才提出，執行前已寫定並提交）。

A_cluster_momentum       每 20 日取 cmean20 前 5 群，每群買成交金額最大的 4 檔（純族群動能，不挑落後股）
B_long_cluster_momentum  每 60 日取 cmean120 前 5 群，每群買成交金額最大的 4 檔；相位 0/15/30/45
比較：主版本規則策略（強勢族群 × 落後股）、0050。驗證期 2012-01 ~ 2024-10，不讀 holdout。
用法：python -m src.v2.s26_explore [A|B]   （預設 A）
"""
import sys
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
PH20 = (0, 5, 10, 15)
PH60 = (0, 15, 30, 45)


def cluster_mean(S: dict, R: np.ndarray) -> np.ndarray:
    """有族群成員（有效群內）在 R 上的群等權平均，攤回每檔股票；群無效處為 NaN（與 cmean20 同樣的遮罩）。"""
    T, N = R.shape
    out = np.full((T, N), np.nan)
    for t in range(T):
        cid = S["clu_id"][t]
        ok = np.isfinite(S["cmean20"][t]) & np.isfinite(cid)
        m = ok & (S["member"][t] == 1) & np.isfinite(R[t])
        if not m.any():
            continue
        g = cid.astype(int, copy=False) if np.isfinite(cid).all() else np.where(np.isfinite(cid), cid, 0).astype(int)
        K = g[ok].max() + 1
        cnt = np.bincount(g[m], minlength=K).astype(float)
        s = np.bincount(g[m], R[t, m], minlength=K)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = s / cnt
        out[t, ok] = mean[g[ok]]
    return out


def row(d, name, s, review, phases):
    sh = [perf(simulate(d, s, Spec(review=review, phase=p), VAL_START, VAL_END)["equity"])["Sharpe"] for p in phases]
    r = simulate(d, s, Spec(review=review), VAL_START, VAL_END)
    g = simulate(d, s, Spec(review=review, cost_mult=0), VAL_START, VAL_END)
    return {"策略": name, "調整週期": review, **perf(r["equity"]), "毛 Sharpe": perf(g["equity"])["Sharpe"],
            "毛 CAGR": perf(g["equity"])["CAGR"],
            "Sharpe 95% CI": "[{lo:.2f}, {hi:.2f}]".format(**sharpe_inference(r["equity"].pct_change())),
            "Sharpe（4 相位平均）": np.mean(sh), "相位最差": min(sh), "相位最好": max(sh),
            "年換手(雙向)": r["turnover_2way"], "平均持有天數": r["avg_hold_days"]}, r["equity"].index


def main(trial: str = "A"):
    d = load(VAL_END)
    S = signals(d, get_clusters(d, "kmeans30"))
    c = d.close
    r60 = (c / c.shift(60) - 1).values
    no_filter = np.ones_like(r60)  # A／B 版不做 ret60 過濾
    adv = d.adv20.values
    specs = [("A_cluster_momentum", two_stage_scores(d, S, adv, no_filter, n_strong=5, cap=4), 20, PH20)]
    if trial == "B":
        SB = {**S, "cmean20": cluster_mean(S, (c / c.shift(120) - 1).values)}
        specs.insert(0, ("B_long_cluster_momentum", two_stage_scores(d, SB, adv, no_filter, n_strong=5, cap=4), 60, PH60))
    specs.append(("rule_kmeans30（主版本）", two_stage_scores(d, S, S["gap20"], r60), 20, PH20))
    rows = []
    for name, s, rv, ph in specs:
        rw, idx = row(d, name, s, rv, ph)
        rows.append(rw)
    bench = benchmarks(d, idx)
    for b in ("0050", "可投資池等權"):
        rows.append({"策略": b, **perf(bench[b])})
    tbl = pd.DataFrame(rows)
    a = tbl.iloc[0]
    if trial == "A":
        tbl = tbl.drop(columns=["調整週期"])
        save2(tbl, "26_explore_A")
        cfg = {"trial": "A_cluster_momentum", "n_strong": 5, "per_cluster": 4, "order": "adv20"}
    else:
        save2(tbl, "26_explore_B")
        cfg = {"trial": "B_long_cluster_momentum", "n_strong": 5, "per_cluster": 4, "order": "adv20",
               "cluster_rank": "cmean120", "review": 60, "phases": list(PH60)}
    rid = log_run2("26_explore", cfg, tbl.set_index("策略").Sharpe.to_dict(), "exploratory (post-hoc)", "descriptive")
    ledger2("v2 exploratory", cfg["trial"], rid, "selection rule (post-hoc)", "net Sharpe (phase 0)",
            a.Sharpe, "exploratory", notes=f"phase-avg {a['Sharpe（4 相位平均）']:.3f}; gross {a['毛 Sharpe']:.3f}; "
                                            f"turnover {a['年換手(雙向)']:.1f}")
    print(tbl.drop(columns=["Sharpe 95% CI"]).round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "A")
