"""成本前 vs 扣成本後對照圖（只讀已存的結果表，不重跑、不記帳）。

左：族群內 5 日落後補漲（s28 的 S4）每筆超額，成本前 vs 扣一趟成本 0.785%。
右：各策略成本前 vs 扣成本後 Sharpe，與 0050、可投資池等權比較。
用法：python -m src.v2.s31_cost_figure
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.v2.common import FIG2, OUT2

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    dc = pd.read_csv(OUT2 / "28_decay.csv")
    s4 = dc[dc.代號 == "S4_laggard5"].sort_values("持有天數")
    bt = pd.read_csv(OUT2 / "23_backtest.csv").set_index("策略")
    ex = pd.read_csv(OUT2 / "26_explore_B.csv").set_index("策略")
    cc = pd.read_csv(OUT2 / "27_cluster_cap.csv").set_index("策略")
    strat = [("強勢族群×落後股\n（主版本）", bt.loc["rule_kmeans30"]),
             ("A 20 日\n族群動能", ex.loc["A_cluster_momentum"]),
             ("B 120 日\n族群動能", ex.loc["B_long_cluster_momentum"]),
             ("C 期中 LightGBM\n＋每群最多 3 檔", cc.loc["C_cap3（主設定）"]),
             ("期中 LightGBM", bt.loc["v1_lgbm"])]

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})
    x = np.arange(len(s4))
    g, n = s4["每筆超額(%)"].values, s4["扣成本後(%)"].values
    err = [g - s4["95% CI 下限(%)"].values, s4["95% CI 上限(%)"].values - g]
    a.bar(x - 0.2, g, 0.4, yerr=err, capsize=3, color="#2b7bba", label="成本前（含 95% CI）")
    a.bar(x + 0.2, n, 0.4, color="#d7472f", label="扣一趟成本 0.785% 後")
    for i, (gi, ni) in enumerate(zip(g, n)):
        a.text(i - 0.2, max(gi, 0) + err[1][i] + 0.03, f"{gi:.2f}", ha="center", fontsize=7)
        a.text(i + 0.2, ni - 0.08, f"{ni:.2f}", ha="center", fontsize=7)
    a.axhline(0, color="grey", lw=0.8)
    a.set_xticks(x); a.set_xticklabels([f"{h} 天" for h in s4.持有天數])
    a.set_ylabel("每筆超額（%，相對可投資池等權）"); a.set_xlabel("持有天數（t+1 開盤進場）")
    a.set_title("族群內落後補漲：1～5 天成本前顯著為正，扣成本後全部為負", fontsize=10)
    a.set_ylim(-1.0, 0.4); a.legend(fontsize=8, loc="lower left")

    y = np.arange(len(strat))
    gs = np.array([r["毛 Sharpe"] for _, r in strat]); ns = np.array([r["Sharpe"] for _, r in strat])
    b.bar(y - 0.2, gs, 0.4, color="#2b7bba", label="成本前")
    b.bar(y + 0.2, ns, 0.4, color="#d7472f", label="扣成本後")
    for i, (gi, ni) in enumerate(zip(gs, ns)):
        b.text(i - 0.2, gi + 0.02, f"{gi:.2f}", ha="center", fontsize=7)
        b.text(i + 0.2, max(ni, 0) + 0.02, f"{ni:.2f}", ha="center", fontsize=7)
    b.axhline(bt.loc["0050", "Sharpe"], color="black", ls="--", lw=1, label=f"0050（{bt.loc['0050', 'Sharpe']:.2f}）")
    b.axhline(bt.loc["可投資池等權", "Sharpe"], color="grey", ls=":", lw=1.2,
              label=f"可投資池等權（{bt.loc['可投資池等權', 'Sharpe']:.2f}）")
    b.set_xticks(y); b.set_xticklabels([s for s, _ in strat], fontsize=8)
    b.set_ylabel("Sharpe"); b.set_title("策略層級：純族群策略連成本前都輸大盤", fontsize=10)
    b.legend(fontsize=8, loc="upper left")
    fig.suptitle("成本前 vs 扣成本後（驗證期 2012-01 ~ 2024-10）", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG2 / "31_cost_effect.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
