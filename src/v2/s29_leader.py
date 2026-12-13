"""v2 診斷 E（setup_v2.yaml exploratory_trials.E_leader_breakout；執行前已寫定並提交）。

每個族群各自看龍頭（t−1 日 60 日報酬最高的成員）；龍頭在 t 日帶量創 60 日新高（報酬 ≥ 5%、量 ≥ 2 倍）
且族群還不在 cmean20 前 5 名時，t+1 開盤買：E1 = 還沒大漲的跟漲股、E2 = 龍頭本身。
衰減曲線框架同 s28_decay。驗證期 2012-01 ~ 2024-10，不讀 holdout。
用法：python -m src.v2.s29_leader [--figure-only]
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

warnings.simplefilter("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

T_PASS = 2.64      # 12 格 Bonferroni，單邊 5%
N_HOT = 5
BO_RET, BO_VOL, HI_WIN = 0.05, 2.0, 60
NAMES = {"E1_followers": "E1 龍頭發動 → 買還沒大漲的跟漲股",
         "E2_leader": "E2 龍頭發動 → 買龍頭本身"}


def figure(tbl: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, k in enumerate(NAMES):
        g = tbl[tbl.代號 == k]
        ax.errorbar(g.持有天數 + 0.08 * i, g["每筆超額(%)"],
                    yerr=[g["每筆超額(%)"] - g["95% CI 下限(%)"], g["95% CI 上限(%)"] - g["每筆超額(%)"]],
                    marker="o", ms=4, capsize=2, lw=1.2, label=NAMES[k])
    ax.axhline(100 * COST, color="red", ls="--", lw=1, label=f"一趟來回成本 {100 * COST:.3f}%")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xscale("log"); ax.set_xticks(HS); ax.set_xticklabels(HS)
    ax.set_xlabel("持有天數（t+1 開盤進場）"); ax.set_ylabel("每筆成本前超額（%）")
    ax.set_title("族群龍頭發動訊號的衰減曲線（驗證期 2012-01 ~ 2024-10）", fontsize=10); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG2 / "29_leader.png", dpi=150); plt.close(fig)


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
    E = exit_open(d).values
    T = len(d.dates)
    LIM = np.where(d.dates < LIMIT_CHANGE, 0.07, 0.10)
    UNIV = d.univ.values
    t0, t1 = d.dates.searchsorted(pd.Timestamp(VAL_START)), d.dates.searchsorted(pd.Timestamp(VAL_END), "right")
    ex = {k: {h: [] for h in HS} for k in NAMES}
    nsel = {k: [] for k in NAMES}
    n_events, ev_dates = 0, []
    for t in range(max(t0, 1), min(t1, T - 2)):
        mem = UNIV[t] & (S["member"][t] == 1) & (S["valid"][t] == 1)
        if mem.sum() < 10:
            continue
        g = np.where(mem, S["clu_id"][t], -1).astype(int)
        cm = S["cmean20"][t]
        cl = pd.Series(cm[mem], index=g[mem]).groupby(level=0).first().dropna()
        hot = set(cl.sort_values(ascending=False, kind="stable").index[:N_HOT])
        fol = np.zeros(len(g), bool)
        lead = np.zeros(len(g), bool)
        for c in np.unique(g[mem]):
            if c in hot:
                continue
            j = np.flatnonzero(mem & (g == c) & np.isfinite(R60[t - 1]))
            if len(j) < 2:
                continue
            l = j[np.argmax(R60[t - 1, j])]
            if not BO[t, l]:
                continue
            n_events += 1
            lead[l] = True
            f = np.flatnonzero(mem & (g == c))
            f = f[(f != l) & np.isfinite(R1[t, f]) & (R1[t, f] < BO_RET)]
            fol[f] = True
        if not lead.any():
            continue
        ev_dates.append(d.dates[t])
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
            for k, s in (("E1_followers", fol), ("E2_leader", lead)):
                j = s & ok
                if j.any():
                    ex[k][h].append((d.dates[t], fw[j].mean() - um))
                    if h == 1:
                        nsel[k].append(j.sum())
    yrs = (t1 - t0) / 252
    rows = []
    for k in NAMES:
        for h in HS:
            s = pd.Series(dict(ex[k][h])).sort_index()
            r = nw_mean(s.values, lags=h)
            tc = (r["mean"] - COST) / r["se"] if r["se"] > 0 else np.nan
            rows.append({"訊號": NAMES[k], "代號": k, "持有天數": h, "每筆超額(%)": 100 * r["mean"],
                         "95% CI 下限(%)": 100 * r["lo"], "95% CI 上限(%)": 100 * r["hi"], "超額 t": r["t"],
                         "扣成本後(%)": 100 * (r["mean"] - COST), "相對成本 t": tc, "通過": bool(tc > T_PASS),
                         "事件日數": r["n"], "每年事件數": n_events / yrs,
                         "平均選股數": float(np.mean(nsel[k])) if nsel[k] else np.nan})
    tbl = pd.DataFrame(rows)
    save2(tbl, "29_leader")
    figure(tbl)
    passed = tbl[tbl.通過]
    verdict = "PASS: " + ", ".join(f"{r.代號}@{r.持有天數}" for r in passed.itertuples()) if len(passed) else "FAIL（12 格全部未通過）"
    rid = log_run2("29_leader", {"diagnostic": "E_leader_breakout", "horizons": list(HS), "cost": COST,
                                 "t_pass": T_PASS, "bo_ret": BO_RET, "bo_vol": BO_VOL, "hi_win": HI_WIN, "n_hot": N_HOT},
                   {f"{r.代號}@{r.持有天數}": round(r._4, 5) for r in tbl.itertuples()}, verdict, "exploratory")
    for k in NAMES:
        g = tbl[tbl.代號 == k]
        b = g.loc[g["每筆超額(%)"].idxmax()]
        ledger2("v2 exploratory", f"E_{k}", rid, "leader-breakout diagnostic (post-hoc)",
                "max over h of (excess − cost) t", g["相對成本 t"].max(), "PASS" if g.通過.any() else "FAIL",
                notes=f"largest excess at h {b.持有天數}: {b['每筆超額(%)']:.3f}% vs cost {100 * COST:.3f}%; "
                      f"events {n_events} ({n_events / yrs:.0f}/yr) on {len(ev_dates)} days")
    print(tbl.drop(columns=["訊號"]).round(3).to_string())
    print(f"事件 {n_events} 次（每年 {n_events / yrs:.0f}），事件日 {len(ev_dates)} 天；判定：{verdict}")


if __name__ == "__main__":
    if "--figure-only" in sys.argv:
        figure(pd.read_csv(OUT2 / "29_leader.csv"))
    else:
        main()
