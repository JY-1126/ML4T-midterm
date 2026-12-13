"""v2 診斷 D（setup_v2.yaml exploratory_trials.D_short_decay；執行前已寫定並提交）。

族群訊號在短持有期（1～20 天）的成本前超額報酬衰減曲線，和一趟來回成本 0.785% 比較。
t 日收盤算訊號，t+1 開盤進場，t+1+h 開盤出場；超額 = 減去同期間可投資池等權平均。
驗證期 2012-01 ~ 2024-10，不讀 holdout。用法：python -m src.v2.s28_decay [--figure-only]
"""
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
from src.v2.common import FIG2, ledger2, log_run2, save2
from src.v2.s21_groups import get_clusters

warnings.simplefilter("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HS = (1, 2, 3, 5, 10, 20)
COST = 2 * 0.001425 + 2 * 0.0010 + 0.0030   # 0.785%
T_PASS = 2.87                               # 24 格 Bonferroni，單邊 5%
N_TOP, PER = 5, 4
NAMES = {"S1_cluster_mom1": "S1 族群昨日動能（前 5 群全買）",
         "S2_limitup_spill": "S2 漲停外溢（同群 2 檔以上漲停 → 買沒漲停的）",
         "S3_big_lead_small": "S3 大股領先小股（大股強的群 → 買小的一半）",
         "S4_laggard5": "S4 5 日落後補漲（前 5 群 × 落後 4 檔）"}


def grp_mean(g, x, m, K):
    cnt = np.bincount(g[m], minlength=K).astype(float)
    s = np.bincount(g[m], x[m], minlength=K)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / cnt, cnt, s


def top_k(v, k):
    ok = np.flatnonzero(np.isfinite(v))
    return ok[np.argsort(-v[ok], kind="stable")[:k]]


def selections(d, S, t, R1, R5, lim):
    """回傳 {訊號: t 日選中的股票欄位布林陣列}（尚未套用買不到／缺值）。"""
    mem = d.univ.values[t] & (S["member"][t] == 1) & (S["valid"][t] == 1)
    out = {k: None for k in NAMES}
    if mem.sum() < 10:
        return out
    g = np.where(mem, S["clu_id"][t], 0).astype(int)
    K = g[mem].max() + 1
    r1, r5, adv = R1[t], R5[t], d.adv20.values[t]
    m1 = mem & np.isfinite(r1)
    # S1
    mu1, _, _ = grp_mean(g, r1, m1, K)
    out["S1_cluster_mom1"] = m1 & np.isin(g, top_k(mu1, N_TOP))
    # S2
    lu = m1 & (r1 >= lim - 0.01)
    nlu = np.bincount(g[lu], minlength=K)
    ev = np.flatnonzero(nlu >= 2)
    if len(ev):
        out["S2_limitup_spill"] = m1 & ~lu & np.isin(g, ev)
    # S3
    ma = m1 & np.isfinite(adv)
    big = np.zeros_like(ma)
    for c in np.unique(g[ma]):
        j = np.flatnonzero(ma & (g == c))
        if len(j) >= 4:
            big[j] = adv[j] >= np.median(adv[j])
    small = ma & ~big
    mub, nb, _ = grp_mean(g, r1, big, K)
    _, ns, _ = grp_mean(g, r1, small, K)
    mub = np.where((nb >= 2) & (ns >= 2), mub, np.nan)
    out["S3_big_lead_small"] = small & np.isin(g, top_k(mub, N_TOP))
    # S4
    m5 = mem & np.isfinite(r5)
    mu5, c5, s5 = grp_mean(g, r5, m5, K)
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = (s5[g] - np.where(m5, r5, 0)) / (c5[g] - 1) - r5
    cand = m5 & np.isin(g, top_k(mu5, N_TOP)) & np.isfinite(gap)
    sel = np.zeros_like(cand)
    for c in np.unique(g[cand]):
        j = np.flatnonzero(cand & (g == c))
        sel[j[np.argsort(-gap[j], kind="stable")[:PER]]] = True
    out["S4_laggard5"] = sel
    return out


def figure(tbl: pd.DataFrame):
    """衰減曲線圖（只讀結果表；--figure-only 可從 28_decay.csv 重畫，不重跑、不記帳）。"""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k in NAMES:
        g = tbl[tbl.代號 == k]
        ax.errorbar(g.持有天數 + 0.08 * list(NAMES).index(k), g["每筆超額(%)"],
                    yerr=[g["每筆超額(%)"] - g["95% CI 下限(%)"], g["95% CI 上限(%)"] - g["每筆超額(%)"]],
                    marker="o", ms=4, capsize=2, lw=1.2, label=NAMES[k])
    ax.axhline(100 * COST, color="red", ls="--", lw=1, label=f"一趟來回成本 {100 * COST:.3f}%")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xscale("log"); ax.set_xticks(HS); ax.set_xticklabels(HS)
    ax.set_xlabel("持有天數（t+1 開盤進場）"); ax.set_ylabel("每筆成本前超額（%）")
    ax.set_title("族群訊號的衰減曲線（驗證期 2012-01 ~ 2024-10）", fontsize=10); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG2 / "28_decay.png", dpi=150); plt.close(fig)


def main():
    d = load(VAL_END)
    S = signals(d, get_clusters(d, "kmeans30"))
    C, O = d.close.values, d.open.values
    with np.errstate(invalid="ignore", divide="ignore"):
        R1 = C / np.vstack([np.full((1, C.shape[1]), np.nan), C[:-1]]) - 1
        R5 = (d.close / d.close.shift(5) - 1).values
    E = exit_open(d).values
    T = len(d.dates)
    LIM = np.where(d.dates < LIMIT_CHANGE, 0.07, 0.10)
    UNIV = d.univ.values
    t0, t1 = d.dates.searchsorted(pd.Timestamp(VAL_START)), d.dates.searchsorted(pd.Timestamp(VAL_END), "right")
    ex = {k: {h: [] for h in HS} for k in NAMES}
    nsel = {k: [] for k in NAMES}
    for t in range(t0, min(t1, T - 2)):
        with np.errstate(invalid="ignore", divide="ignore"):
            buy = np.isfinite(O[t + 1]) & (O[t + 1] / C[t] - 1 < LIM[t + 1] - 0.002)
        sel = selections(d, S, t, R1, R5, LIM[t])
        base = UNIV[t] & buy
        for h in HS:
            if t + 1 + h >= T:
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                f = E[t + 1 + h] / E[t + 1] - 1
            ok = base & np.isfinite(f)
            if ok.sum() < 30:
                continue
            um = f[ok].mean()
            for k, s in sel.items():
                if s is None:
                    continue
                j = s & ok
                if j.any():
                    ex[k][h].append((d.dates[t], f[j].mean() - um))
                    if h == 1:
                        nsel[k].append(j.sum())
    rows, series = [], {}
    for k in NAMES:
        for h in HS:
            s = pd.Series(dict(ex[k][h])).sort_index()
            series[(k, h)] = s
            r = nw_mean(s.values, lags=h)
            tc = (r["mean"] - COST) / r["se"] if r["se"] > 0 else np.nan
            rows.append({"訊號": NAMES[k], "代號": k, "持有天數": h, "每筆超額(%)": 100 * r["mean"],
                         "95% CI 下限(%)": 100 * r["lo"], "95% CI 上限(%)": 100 * r["hi"], "超額 t": r["t"],
                         "扣成本後(%)": 100 * (r["mean"] - COST), "相對成本 t": tc, "通過": bool(tc > T_PASS),
                         "樣本日數": r["n"], "平均選股數": float(np.mean(nsel[k])) if nsel[k] else np.nan})
    tbl = pd.DataFrame(rows)
    save2(tbl, "28_decay")

    figure(tbl)

    passed = tbl[tbl.通過]
    verdict = "PASS: " + ", ".join(f"{r.代號}@{r.持有天數}" for r in passed.itertuples()) if len(passed) else "FAIL（24 格全部未通過）"
    rid = log_run2("28_decay", {"diagnostic": "D_short_decay", "horizons": list(HS), "cost": COST, "t_pass": T_PASS},
                   {f"{r.代號}@{r.持有天數}": round(r._4, 5) for r in tbl.itertuples()}, verdict, "exploratory")
    for k in NAMES:
        g = tbl[tbl.代號 == k]
        b = g.loc[g["相對成本 t"].idxmax()]
        ledger2("v2 exploratory", f"D_{k}", rid, "short-horizon diagnostic (post-hoc)",
                "max over h of (excess − cost) t", b["相對成本 t"], "PASS" if g.通過.any() else "FAIL",
                notes=f"best h {b.持有天數}: excess {b['每筆超額(%)']:.3f}% vs cost {100 * COST:.3f}%; "
                      f"h1 excess {g.iloc[0]['每筆超額(%)']:.3f}%; days {int(g.iloc[0]['樣本日數'])}")
    print(tbl.drop(columns=["訊號"]).round(3).to_string())
    print("判定：", verdict)


if __name__ == "__main__":
    import sys
    from src.v2.common import OUT2
    if "--figure-only" in sys.argv:
        figure(pd.read_csv(OUT2 / "28_decay.csv"))
    else:
        main()
