"""v2 歸因對照 F（setup_v2.yaml exploratory_trials.F_breakout_control；執行前已寫定並提交）。

同樣的帶量突破條件，比較：L 族群龍頭（= E2）、A 全部突破股、N 非龍頭突破股、M 非龍頭但近期強勢的突破股。
主檢定：同日配對差 L − N，h = 10、20，t > 1.96。驗證期 2012-01 ~ 2024-10，不讀 holdout。
用法：python -m src.v2.s30_control [--figure-only]
"""
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import VAL_END, VAL_START
from src.engine import LIMIT_CHANGE
from src.panel import exit_open, load
from src.stats import nw_mean
from src.v2.clusters import signals
from src.v2.common import FIG2, OUT2, ledger2, log_run2, save2
from src.v2.s21_groups import get_clusters
from src.v2.s28_decay import COST, HS
from src.v2.s29_leader import BO_RET, BO_VOL, HI_WIN, N_HOT

warnings.simplefilter("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PRIMARY_H, T_PASS, M_PCT = (10, 20), 1.96, 0.80
GROUPS = {"L_leader": "L 族群龍頭突破（= E2）", "A_all": "A 全部突破股", "N_nonleader": "N 非龍頭突破股",
          "M_matched": "M 非龍頭、60 日報酬前 20% 的突破股"}


def figure(tbl: pd.DataFrame):
    lv = tbl[tbl.類型 == "水準"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, k in enumerate(GROUPS):
        g = lv[lv.代號 == k]
        ax.errorbar(g.持有天數 * (1 + 0.03 * i), g["每筆超額(%)"],
                    yerr=[g["每筆超額(%)"] - g["95% CI 下限(%)"], g["95% CI 上限(%)"] - g["每筆超額(%)"]],
                    marker="o", ms=4, capsize=2, lw=1.4 if k == "L_leader" else 1, label=GROUPS[k])
    ax.axhline(100 * COST, color="red", ls="--", lw=1, label=f"一趟來回成本 {100 * COST:.3f}%")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xscale("log"); ax.set_xticks(HS); ax.set_xticklabels(HS)
    ax.set_xlabel("持有天數（t+1 開盤進場）"); ax.set_ylabel("每筆成本前超額（%）")
    ax.set_title("帶量突破：族群龍頭 vs 一般股票（驗證期 2012-01 ~ 2024-10）", fontsize=10); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG2 / "30_control.png", dpi=150); plt.close(fig)


def main():
    d = load(VAL_END)
    S = signals(d, get_clusters(d, "kmeans30"))
    C, O, V = d.close.values, d.open.values, d.volume.values
    with np.errstate(invalid="ignore", divide="ignore"):
        R1 = (d.close / d.close.shift(1) - 1).values
        R60 = (d.close / d.close.shift(60) - 1).values
        HI = d.close.rolling(HI_WIN, min_periods=HI_WIN).max().shift(1).values
        VA = d.volume.rolling(20, min_periods=15).mean().shift(1).values
        BO = (C >= HI) & (R1 >= BO_RET) & (V >= BO_VOL * VA)
    UNIV = d.univ.values
    with np.errstate(invalid="ignore"):
        R60_pct_prev = pd.DataFrame(np.where(UNIV, R60, np.nan)).rank(axis=1, pct=True).shift(1).values
    E = exit_open(d).values
    T = len(d.dates)
    LIM = np.where(d.dates < LIMIT_CHANGE, 0.07, 0.10)
    t0, t1 = d.dates.searchsorted(pd.Timestamp(VAL_START)), d.dates.searchsorted(pd.Timestamp(VAL_END), "right")
    lev = {k: {h: {} for h in HS} for k in GROUPS}
    cnt = {k: 0 for k in GROUPS}
    for t in range(max(t0, 1), min(t1, T - 2)):
        bo_all = UNIV[t] & BO[t]
        if not bo_all.any():
            continue
        lead = np.zeros(len(bo_all), bool)
        mem = UNIV[t] & (S["member"][t] == 1) & (S["valid"][t] == 1)
        if mem.sum() >= 10:
            g = np.where(mem, S["clu_id"][t], -1).astype(int)
            cm = S["cmean20"][t]
            cl = pd.Series(cm[mem], index=g[mem]).groupby(level=0).first().dropna()
            hot = set(cl.sort_values(ascending=False, kind="stable").index[:N_HOT])
            for c in np.unique(g[mem]):
                if c in hot:
                    continue
                j = np.flatnonzero(mem & (g == c) & np.isfinite(R60[t - 1]))
                if len(j) < 2:
                    continue
                l = j[np.argmax(R60[t - 1, j])]
                if BO[t, l]:
                    lead[l] = True
        sets = {"L_leader": lead, "A_all": bo_all, "N_nonleader": bo_all & ~lead,
                "M_matched": bo_all & ~lead & (R60_pct_prev[t] >= M_PCT)}
        for k, s in sets.items():
            cnt[k] += int(s.sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            buy = np.isfinite(O[t + 1]) & (O[t + 1] / C[t] - 1 < LIM[t + 1] - 0.002)
        base = UNIV[t] & buy
        for h in HS:
            if t + 1 + h >= T:
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                fw = E[t + 1 + h] / E[t + 1] - 1
            ok = base & np.isfinite(fw)
            if ok.sum() < 30:
                continue
            um = fw[ok].mean()
            for k, s in sets.items():
                j = s & ok
                if j.any():
                    lev[k][h][d.dates[t]] = fw[j].mean() - um
    yrs = (t1 - t0) / 252
    rows = []
    for k in GROUPS:
        for h in HS:
            s = pd.Series(lev[k][h]).sort_index()
            r = nw_mean(s.values, lags=h)
            tc = (r["mean"] - COST) / r["se"] if r["se"] > 0 else np.nan
            rows.append({"類型": "水準", "代號": k, "說明": GROUPS[k], "持有天數": h, "每筆超額(%)": 100 * r["mean"],
                         "95% CI 下限(%)": 100 * r["lo"], "95% CI 上限(%)": 100 * r["hi"], "t": r["t"],
                         "相對成本 t": tc, "日數": r["n"], "每年股票事件數": cnt[k] / yrs})
    for other in ("N_nonleader", "M_matched"):
        for h in HS:
            a, b = pd.Series(lev["L_leader"][h]), pd.Series(lev[other][h])
            dd = (a - b).dropna().sort_index()
            r = nw_mean(dd.values, lags=h)
            rows.append({"類型": "配對差", "代號": f"L − {other[0]}", "說明": f"龍頭 − {GROUPS[other]}", "持有天數": h,
                         "每筆超額(%)": 100 * r["mean"], "95% CI 下限(%)": 100 * r["lo"],
                         "95% CI 上限(%)": 100 * r["hi"], "t": r["t"], "日數": r["n"]})
    tbl = pd.DataFrame(rows)
    save2(tbl, "30_control")
    figure(tbl)

    pr = tbl[(tbl.代號 == "L − N") & tbl.持有天數.isin(PRIMARY_H)]
    ok = (pr.t > T_PASS).any()
    verdict = "PASS（族群龍頭有加分）" if ok else "FAIL（族群龍頭沒有比一般突破股好）"
    rid = log_run2("30_control", {"control": "F_breakout_control", "primary_h": list(PRIMARY_H), "t_pass": T_PASS,
                                  "m_pct": M_PCT},
                   {f"{r.代號}@{r.持有天數}": round(r._5, 5) for r in tbl.itertuples()}, verdict, "exploratory")
    p10, p20 = pr.set_index("持有天數").loc[10], pr.set_index("持有天數").loc[20]
    ledger2("v2 exploratory", "F_breakout_control", rid, "attribution control (post-hoc)",
            "paired L−N excess t (max of h=10,20)", pr.t.max(), verdict,
            notes=f"L−N h10 {p10['每筆超額(%)']:.3f}% (t {p10.t:.2f}); h20 {p20['每筆超額(%)']:.3f}% (t {p20.t:.2f})")
    print(tbl.drop(columns=["說明"]).round(3).to_string())
    print("判定：", verdict)


if __name__ == "__main__":
    if "--figure-only" in sys.argv:
        figure(pd.read_csv(OUT2 / "30_control.csv"))
    else:
        main()
