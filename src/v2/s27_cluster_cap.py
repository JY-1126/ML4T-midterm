"""v2 探索性試驗 C（setup_v2.yaml exploratory_trials.C_lgbm_cluster_cap；執行前已寫定並提交）。

期中 LightGBM 選股，但同一族群最多持有 cap 檔（主設定 3；敏感度 2、5）。
族群在這裡是風險分散工具，不是選股訊號。驗證期 2012-01 ~ 2024-10，不讀 holdout。
用法：python -m src.v2.s27_cluster_cap
"""
import warnings

import numpy as np
import pandas as pd

from src.config import DATA, VAL_END, VAL_START
from src.engine import Spec, benchmarks, score_matrix, simulate
from src.panel import load
from src.stats import perf, sharpe_inference
from src.v2.clusters import signals
from src.v2.common import ledger2, log_run2, save2
from src.v2.s21_groups import get_clusters

warnings.simplefilter("ignore")
PH20 = (0, 5, 10, 15)
CAPS = (3, 2, 5)  # 第一個是主設定


def cap_scores(d, S: dict, base: np.ndarray, cap: int) -> np.ndarray:
    """族群內名次 ≤ cap（或非族群成員）分數 + 2，其餘 − 2；分數本身用每日百分位排名。"""
    UNIV = d.univ.values
    with np.errstate(invalid="ignore"):
        o = pd.DataFrame(np.where(UNIV, base, np.nan)).rank(axis=1, pct=True).values
    out = np.full_like(o, np.nan)
    for t in range(o.shape[0]):
        ok = UNIV[t] & np.isfinite(o[t])
        if not ok.any():
            continue
        mem = ok & (S["member"][t] == 1) & (S["valid"][t] == 1)
        bonus = np.where(ok, 2.0, np.nan)
        j = np.flatnonzero(mem)
        if len(j):
            within = pd.Series(o[t, j]).groupby(S["clu_id"][t, j].astype(int)).rank(ascending=False, method="first").values
            bonus[j] = np.where(within <= cap, 2.0, -2.0)
        out[t] = o[t] + bonus
    return out


def max_same_cluster(d, S: dict, res: dict, review: int = 20) -> float:
    """每次調整日 t：t+1 開盤成交後的持股中，同一族群（用 t 日的族群標籤）最多幾檔（只算有族群成員），取平均。"""
    tr = res["trades"]
    col = {s: i for i, s in enumerate(d.stocks)}
    dates = res["equity"].index
    pos = d.dates.get_indexer(dates)
    j = tr.stock_id.map(col).values
    ent, ex = tr.entry.values, tr.exit.values
    vals = []
    for k in range(0, len(dates) - 1, review):
        t, dt = pos[k], dates[k + 1]
        h = j[(ent <= dt) & (ex > dt)]
        if len(h) == 0:
            continue
        m = (S["member"][t, h] == 1) & (S["valid"][t, h] == 1)
        vals.append(np.bincount(S["clu_id"][t, h[m]].astype(int)).max() if m.any() else 0)
    return float(np.mean(vals))


def row(d, S, name, s):
    sh = [perf(simulate(d, s, Spec(phase=p), VAL_START, VAL_END)["equity"])["Sharpe"] for p in PH20]
    r = simulate(d, s, Spec(), VAL_START, VAL_END)
    g = simulate(d, s, Spec(cost_mult=0), VAL_START, VAL_END)
    return {"策略": name, **perf(r["equity"]), "毛 Sharpe": perf(g["equity"])["Sharpe"],
            "毛 CAGR": perf(g["equity"])["CAGR"],
            "Sharpe 95% CI": "[{lo:.2f}, {hi:.2f}]".format(**sharpe_inference(r["equity"].pct_change())),
            "Sharpe（4 相位平均）": np.mean(sh), "相位最差": min(sh), "相位最好": max(sh),
            "年換手(雙向)": r["turnover_2way"], "平均持有天數": r["avg_hold_days"],
            "單一族群最多持股（平均）": max_same_cluster(d, S, r)}, r["equity"].index


def main():
    d = load(VAL_END)
    S = signals(d, get_clusters(d, "kmeans30"))
    pv = pd.read_parquet(DATA / "preds_val.parquet")
    base = score_matrix(pv[pv.model == "lgbm"], d)
    specs = [(f"C_cap{c}" + ("（主設定）" if i == 0 else "（敏感度）"), cap_scores(d, S, base, c)) for i, c in enumerate(CAPS)]
    specs.append(("v1_lgbm（不限族群）", base))
    rows = []
    for name, s in specs:
        rw, idx = row(d, S, name, s)
        rows.append(rw)
    bench = benchmarks(d, idx)
    for b in ("0050", "可投資池等權"):
        rows.append({"策略": b, **perf(bench[b])})
    tbl = pd.DataFrame(rows)
    save2(tbl, "27_cluster_cap")

    t = tbl.set_index("策略")
    c3, v1 = t.iloc[0], t.loc["v1_lgbm（不限族群）"]
    useful = (c3["Sharpe（4 相位平均）"] >= v1["Sharpe（4 相位平均）"] - 0.05) and (c3.vol < v1.vol) and (c3.MDD > v1.MDD)
    verdict = "PASS（族群分散有用）" if useful else "FAIL（族群分散沒有達到事先定義的標準）"
    rid = log_run2("27_cluster_cap", {"trial": "C_lgbm_cluster_cap", "caps": list(CAPS), "main_cap": CAPS[0]},
                   t.Sharpe.to_dict(), verdict, "exploratory")
    for i, c in enumerate(CAPS):
        r = tbl.iloc[i]
        ledger2("v2 exploratory", f"C_lgbm_cluster_cap{c}", rid,
                "per-cluster cap (post-hoc)" + ("" if i == 0 else ", sensitivity"), "net Sharpe (phase 0)", r.Sharpe,
                verdict if i == 0 else "descriptive",
                notes=f"phase-avg {r['Sharpe（4 相位平均）']:.3f} (v1 {v1['Sharpe（4 相位平均）']:.3f}); "
                      f"vol {r.vol:.3f} (v1 {v1.vol:.3f}); MDD {r.MDD:.3f} (v1 {v1.MDD:.3f}); "
                      f"turnover {r['年換手(雙向)']:.1f}")
    print(tbl.drop(columns=["Sharpe 95% CI"]).round(3).to_string())
    print("判定：", verdict)


if __name__ == "__main__":
    main()
