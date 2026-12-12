"""v2 回測（驗證期 2012-01 ~ 2024-10）：規則策略（兩階段：前 5 強族群 × 落後股）與對照組。

策略
  rule_kmeans30   主版本（setup_v2 strategy_rule）
  rule_kmeans20 / rule_kmeans50 / rule_louvain   敏感度
  reversal        拿掉族群那一層：全市場依 −ret20（同樣排除 ret60 後 10%）= 純個股反轉
  v1_peer_gap     全市場依 v1 的 peer_gap20 排序
  v1_lgbm         期中部署的 LightGBM（data/preds_val.parquet）
引擎、成本、Spec 全部沿用 v1。4 個相位都跑；毛／淨都報告。
用法：python -m src.v2.s23_backtest
"""
import pickle
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DATA, VAL_END, VAL_START
from src.engine import Spec, benchmarks, score_matrix, simulate
from src.panel import load
from src.stats import perf, sharpe_inference
from src.v2.clusters import signals, two_stage_scores
from src.v2.common import CACHE2, FIG2, ledger2, log_run2, save2
from src.v2.s21_groups import VARIANTS, get_clusters

warnings.simplefilter("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
PHASES = (0, 5, 10, 15)


def market_scores(d, x: np.ndarray, ret60: np.ndarray) -> np.ndarray:
    """全市場依 x 排序；ret60 後 10% 降到最後（與規則版相同的過濾）。"""
    U = d.univ.values
    rk = pd.DataFrame(np.where(U, x, np.nan)).rank(axis=1, pct=True).values
    r6 = pd.DataFrame(np.where(U, ret60, np.nan)).rank(axis=1, pct=True).values
    return np.where(U, np.where(r6 >= 0.10, rk, np.nan_to_num(rk, nan=0) - 2), np.nan)


def all_scores(d) -> dict:
    c = d.close
    r20, r60 = (c / c.shift(20) - 1).values, (c / c.shift(60) - 1).values
    S = {}
    for name in VARIANTS:
        sig = signals(d, get_clusters(d, name))
        S[f"rule_{name}"] = two_stage_scores(d, sig, sig["gap20"], r60)
    S["reversal"] = market_scores(d, -r20, r60)
    panel = pd.read_parquet(DATA / "panel_dev.parquet", columns=["date", "stock_id", "peer_gap20"])
    S["v1_peer_gap"] = score_matrix(panel.rename(columns={"peer_gap20": "score"}), d)
    pv = pd.read_parquet(DATA / "preds_val.parquet")
    S["v1_lgbm"] = score_matrix(pv[pv.model == "lgbm"], d)
    return S


def run(d, S: dict) -> tuple[pd.DataFrame, dict]:
    rows, eqs = [], {}
    for k, s in S.items():
        sh = []
        for p in PHASES:
            r = simulate(d, s, Spec(phase=p), VAL_START, VAL_END)
            sh.append(perf(r["equity"])["Sharpe"])
            if p == 0:
                g = simulate(d, s, Spec(cost_mult=0), VAL_START, VAL_END)
                eqs[k] = r["equity"]
                base = {"策略": k, **perf(r["equity"]), "毛 Sharpe": perf(g["equity"])["Sharpe"],
                        "Sharpe 95% CI": "[{lo:.2f}, {hi:.2f}]".format(**sharpe_inference(r["equity"].pct_change())),
                        "年換手(雙向)": r["turnover_2way"], "平均持有天數": r["avg_hold_days"]}
        rows.append({**base, "Sharpe（4 相位平均）": np.mean(sh), "相位最差": min(sh), "相位最好": max(sh)})
    bench = benchmarks(d, eqs["rule_kmeans30"].index)
    for b in ("0050", "可投資池等權"):
        rows.append({"策略": b, **perf(bench[b])})
        eqs[b] = bench[b]
    return pd.DataFrame(rows), eqs


def figure(eqs: dict):
    fig, ax = plt.subplots(figsize=(9, 4))
    for k, lab in [("rule_kmeans30", "規則：強勢族群 × 落後股"), ("reversal", "純個股反轉（無族群）"),
                   ("v1_lgbm", "期中 LightGBM"), ("0050", "0050"), ("可投資池等權", "可投資池等權")]:
        ax.plot(eqs[k].index, eqs[k] / eqs[k].iloc[0], label=lab, lw=1.6 if k.startswith("rule") else 1)
    ax.set_yscale("log"); ax.legend(fontsize=8); ax.set_title("驗證期淨值（成本後，對數尺度）", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG2 / "23_equity_val.png", dpi=150); plt.close(fig)


def main():
    d = load(VAL_END)
    S = all_scores(d)
    tbl, eqs = run(d, S)
    save2(tbl, "23_backtest")
    (CACHE2 / "23_equity.pkl").write_bytes(pickle.dumps(eqs))
    figure(eqs)
    t = tbl.set_index("策略")
    contrib = t.loc["rule_kmeans30", "Sharpe（4 相位平均）"] - t.loc["reversal", "Sharpe（4 相位平均）"]
    rid = log_run2("23_backtest", {"spec": Spec().__dict__, "phases": PHASES}, t.Sharpe.to_dict(),
                   f"cluster-stage contribution (phase-avg Sharpe) = {contrib:.3f}", "descriptive")
    for k in S:
        ledger2("v2 strategy backtest" if not k.startswith("rule_kmeans") or k == "rule_kmeans30" else "v2 sensitivity",
                k, rid, "selection rule", "net Sharpe (phase 0)", t.loc[k, "Sharpe"],
                "main (pre-registered)" if k == "rule_kmeans30" else "comparison",
                notes=f"phase-avg {t.loc[k, 'Sharpe（4 相位平均）']:.3f}; gross {t.loc[k, '毛 Sharpe']:.3f}")
    print(tbl.drop(columns=["Sharpe 95% CI"]).round(3).to_string())
    print("cluster-stage contribution", round(contrib, 3))


if __name__ == "__main__":
    main()
