"""v2 第 2、3 層（驗證期 2012-01 ~ 2024-10）。

L2 族群動能   每日在各群之間：群平均 ret20（cmean20）與群成員未來 fwd20 等權平均的 Spearman 相關；NW（lag 20）
L3 延伸 vs 反轉 每日：群依 cmean20 三等分（強／弱），群內依 in_clu_rank20 三等分（落後／領先）；
             報酬 = fwd20 − 當日可投資池平均。A 強×落後、B 弱×落後、C 強×領先、D 弱×領先
             主檢定 A − B；另報 B、(A − C) − (B − D)
             Fama-MacBeth：rank(fwd20) ~ r_own + r_clu + r_own × r_clu（置中排名）
主版本 kmeans30；敏感度 kmeans20、kmeans50、louvain。
用法：python -m src.v2.s22_evidence
"""
import pickle
import warnings

import numpy as np
import pandas as pd

from src.config import VAL_END, VAL_START
from src.panel import load
from src.stats import nw_mean
from src.v2.clusters import forward20, signals
from src.v2.common import CACHE2, ledger2, log_run2, save2
from src.v2.s21_groups import VARIANTS, get_clusters

warnings.simplefilter("ignore")


def _rank_c(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank(pct=True).values - 0.5


def evidence(d, S: dict, fwd: np.ndarray, r20: np.ndarray) -> dict:
    """回傳每日序列：L2 IC、四格報酬、FM 係數。"""
    U = d.univ.values
    t0 = int(np.searchsorted(d.dates, np.datetime64(VAL_START)))
    t1 = int(np.searchsorted(d.dates, np.datetime64(VAL_END), side="right"))
    ic, cells, fm, idx = [], [], [], []
    for t in range(t0, t1):
        f = fwd[t]
        el = U[t] & np.isfinite(f)
        if el.sum() < 100:
            continue
        mu = f[el].mean()
        ok = el & (S["member"][t] == 1) & (S["valid"][t] == 1) & np.isfinite(S["cmean20"][t])
        j = np.flatnonzero(ok)
        if len(j) < 100:
            continue
        cid = S["clu_id"][t, j].astype(int)
        df = pd.DataFrame({"c": cid, "cm": S["cmean20"][t, j], "f": f[j] - mu, "rk": S["in_clu_rank20"][t, j],
                           "own": r20[t, j], "clu": S["clu_ret20"][t, j]})
        g = df.groupby("c").agg(cm=("cm", "first"), f=("f", "mean"))
        if len(g) < 10:
            continue
        ic.append(g.cm.rank().corr(g.f.rank()))
        q = g.cm.rank(pct=True)
        df["strong"] = df.c.map(q > 2 / 3)
        df["weak"] = df.c.map(q <= 1 / 3)
        lag, lead = df.rk <= 1 / 3, df.rk > 2 / 3
        cells.append([df.f[df.strong & lag].mean(), df.f[df.weak & lag].mean(),
                      df.f[df.strong & lead].mean(), df.f[df.weak & lead].mean()])
        z = df.dropna(subset=["own", "clu"])
        X = np.c_[np.ones(len(z)), _rank_c(z.own.values), _rank_c(z.clu.values)]
        X = np.c_[X, X[:, 1] * X[:, 2]]
        y = _rank_c(z.f.values)
        fm.append(np.linalg.lstsq(X, y, rcond=None)[0][1:])
        idx.append(d.dates[t])
    idx = pd.DatetimeIndex(idx)
    cells = pd.DataFrame(cells, index=idx, columns=["A 強×落後", "B 弱×落後", "C 強×領先", "D 弱×領先"])
    return {"ic": pd.Series(ic, index=idx), "cells": cells,
            "fm": pd.DataFrame(fm, index=idx, columns=["b_own", "b_clu", "b_own×clu"])}


def summarize(ev: dict) -> dict:
    c = ev["cells"]
    ser = {"L2 族群 IC": ev["ic"], "A 強×落後": c.iloc[:, 0], "B 弱×落後": c.iloc[:, 1],
           "C 強×領先": c.iloc[:, 2], "D 弱×領先": c.iloc[:, 3], "A − B（主檢定）": c.iloc[:, 0] - c.iloc[:, 1],
           "(A − C) − (B − D)": (c.iloc[:, 0] - c.iloc[:, 2]) - (c.iloc[:, 1] - c.iloc[:, 3]),
           "FM b_own": ev["fm"].b_own, "FM b_clu": ev["fm"].b_clu, "FM b_own×clu": ev["fm"]["b_own×clu"]}
    return {k: nw_mean(v) for k, v in ser.items()}


def main():
    d = load(VAL_END)
    r20 = (d.close / d.close.shift(20) - 1).values
    fwd = forward20(d)
    rows, keep = [], {}
    for name in VARIANTS:
        S = signals(d, get_clusters(d, name))
        ev = evidence(d, S, fwd, r20)
        keep[name] = ev
        for k, s in summarize(ev).items():
            rows.append({"版本": name, "統計量": k, "平均": s["mean"], "lo": s["lo"], "hi": s["hi"], "t": s["t"],
                         "日數": s["n"]})
    tbl = pd.DataFrame(rows)
    (CACHE2 / "22_evidence.pkl").write_bytes(pickle.dumps(keep))
    save2(tbl, "22_L2_L3", floatfmt=".4f")
    main_t = tbl[tbl.版本 == "kmeans30"].set_index("統計量")
    print(tbl.pivot(index="統計量", columns="版本", values="平均").round(4).to_string())
    print(main_t[["平均", "lo", "hi", "t"]].round(4).to_string())

    l2 = main_t.loc["L2 族群 IC"]
    l2_read = "族群動能" if l2.lo > 0 else ("族群反轉" if l2.hi < 0 else "無")
    l3 = main_t.loc["A − B（主檢定）"]
    l3_read = "PASS（族群延伸）" if l3.lo > 0 else "FAIL"
    run = log_run2("22_evidence", {"variants": list(VARIANTS)}, tbl.to_dict("records"),
                   f"L2={l2_read}; L3={l3_read}", "L2: NW CI of cluster IC; L3: NW CI lower of A−B > 0")
    for name in VARIANTS:
        t = tbl[tbl.版本 == name].set_index("統計量")
        main = name == "kmeans30"
        ledger2("v2 L2 cluster momentum", name, run, "clustering method / k", "cluster-level daily IC",
                t.loc["L2 族群 IC", "平均"], l2_read if main else "sensitivity", "NW CI excludes 0",
                f"CI [{t.loc['L2 族群 IC', 'lo']:.4f}, {t.loc['L2 族群 IC', 'hi']:.4f}]")
        ledger2("v2 L3 extension", name, run, "clustering method / k", "A−B (strong vs weak laggards), fwd20",
                t.loc["A − B（主檢定）", "平均"], l3_read if main else "sensitivity", "NW CI lower > 0",
                f"CI [{t.loc['A − B（主檢定）', 'lo']:.4f}, {t.loc['A − B（主檢定）', 'hi']:.4f}]; "
                f"B={t.loc['B 弱×落後', '平均']:.4f}; FM b_own×clu={t.loc['FM b_own×clu', '平均']:.4f}")
    print("L2", l2_read, "| L3", l3_read)


if __name__ == "__main__":
    main()
