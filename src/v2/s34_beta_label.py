"""beta 調整標籤（setup_v2.yaml beta_label；執行前已寫定並提交；期中診斷寫定的下一步）。

ex20 = fwd20 − β_adj × mkt20（β：過去 120 日對 tri 的 OLS，Blume 調整）；訓練目標 = ex20 的每日排名。
特徵、walk-forward、LightGBM 格點與期中完全相同，只換標籤。驗證期 2012-01 ~ 2024-10，不讀 holdout。
用法：python -m src.v2.s34_beta_label   （V2_DRY=1 時只跑前 2 個 fold）
"""
import json
import pickle
import warnings

import numpy as np
import pandas as pd

from src.config import DATA, OUT, TRAIN_START, VAL_END, VAL_START
from src.engine import Spec, benchmarks, score_matrix, simulate
from src.models import walk_forward
from src.panel import load
from src.stats import daily_ic, folds, ic_summary, nw_mean, perf
from src.v2.common import CACHE2, DRY, ledger2, log_run2, save2

warnings.simplefilter("ignore")
PHASES = (0, 5, 10, 15)
BWIN, BMIN, BLUME = 120, 80, (0.67, 0.33)


def beta_long(d) -> pd.DataFrame:
    r = d.close.pct_change(fill_method=None)
    m = d.bench.tri.pct_change()
    rm = r.mul(m, axis=0).rolling(BWIN, min_periods=BMIN).mean()
    cov = rm - r.rolling(BWIN, min_periods=BMIN).mean().mul(m.rolling(BWIN, min_periods=BMIN).mean(), axis=0)
    b = cov.div(m.rolling(BWIN, min_periods=BMIN).var(ddof=0), axis=0)
    b = BLUME[0] * b + BLUME[1]
    keep = d.univ & (d.dates >= pd.Timestamp(TRAIN_START))[:, None]
    out = b.where(keep).stack().rename("beta").reset_index()
    out.columns = ["date", "stock_id", "beta"]
    mk = (d.bench.tri.shift(-20) / d.bench.tri - 1).rename("mkt20")
    return out.merge(mk.rename_axis("date").reset_index(), on="date", how="left")


def port_beta(eq: pd.Series, tri: pd.Series) -> float:
    x = pd.concat([eq.pct_change(), tri.pct_change()], axis=1).dropna()
    return float(np.polyfit(x.iloc[:, 1], x.iloc[:, 0], 1)[0])


def main():
    d = load(VAL_END)
    feats = json.loads((OUT / "04_deployed.json").read_text(encoding="utf-8"))["features"]
    panel = pd.read_parquet(DATA / "panel_dev.parquet",
                            columns=list(dict.fromkeys(["date", "stock_id", "fwd20", "y", "peer_ret20"] + feats)))
    panel = panel.merge(beta_long(d), on=["date", "stock_id"], how="left")
    panel["ex20"] = (panel.fwd20 - panel.beta * panel.mkt20).astype("float32")
    pb = panel.drop(columns=["y"]).rename(columns={"fwd20": "fwd20_raw"})
    pb["fwd20"] = pb["ex20"]                                   # 內部驗證選參數用 ex20 的 IC
    pb["y"] = pb.groupby("date").ex20.rank(pct=True).astype("float32")
    dates = pd.DatetimeIndex(sorted(panel.date.unique()))
    F = folds(dates, VAL_START, VAL_END)
    if DRY:
        F = F[:2]
    preds, info = walk_forward(pb, dates, feats, F)
    preds.to_parquet(CACHE2 / f"{'dry_' if DRY else ''}34_preds.parquet", index=False)
    with open(CACHE2 / f"{'dry_' if DRY else ''}34_info.pkl", "wb") as f:
        pickle.dump([{k: v for k, v in i.items() if not k.endswith(("_model", "_prep"))} for i in info], f)

    end = F[-1][1]
    pv = pd.read_parquet(DATA / "preds_val.parquet")
    pv = pv[(pv.date <= end) & pv.model.isin(["lgbm", "ridge"])].assign(model=lambda x: x.model + "_v1")
    newp = preds[preds.model.isin(["lgbm", "ridge"])].assign(model=lambda x: x.model + "_beta")
    allp = pd.concat([newp, pv], ignore_index=True)
    NAMES = {"lgbm_beta": "LightGBM＋beta 調整標籤（新）", "lgbm_v1": "LightGBM（期中）",
             "ridge_beta": "Ridge＋beta 調整標籤（描述）", "ridge_v1": "Ridge（期中）"}
    lab = panel[["date", "stock_id", "fwd20", "ex20"]]
    ic, rows = {}, {}
    for m in NAMES:
        x = allp[allp.model == m].merge(lab, on=["date", "stock_id"])
        for L in ("fwd20", "ex20"):
            ic[(m, L)] = daily_ic(x, "score", label=L)
        rows[NAMES[m]] = {**{f"{k}（對 fwd20）": v for k, v in ic_summary(ic[(m, "fwd20")], F).items() if k in ("IC", "lo", "hi")},
                          **{f"{k}（對 ex20）": v for k, v in ic_summary(ic[(m, "ex20")], F).items() if k in ("IC", "lo", "hi")}}
    tic = pd.DataFrame(rows).T
    for L in ("fwd20", "ex20"):
        dl = nw_mean((ic[("lgbm_beta", L)] - ic[("lgbm_v1", L)]).dropna())
        tic.loc[NAMES["lgbm_beta"], [f"ΔIC vs 期中（對 {L}）", f"Δ lo（{L}）", f"Δ hi（{L}）"]] = [dl["mean"], dl["lo"], dl["hi"]]
    save2(tic.reset_index(names="模型"), "34_beta_ic", floatfmt=".4f")

    tri = d.bench.tri
    bt, pa, eqs = [], {}, {}
    for m in NAMES:
        s = score_matrix(allp[allp.model == m], d)
        sh = [perf(simulate(d, s, Spec(phase=p), VAL_START, end)["equity"])["Sharpe"] for p in PHASES]
        r = simulate(d, s, Spec(), VAL_START, end)
        g = simulate(d, s, Spec(cost_mult=0), VAL_START, end)
        pa[m], eqs[m] = float(np.mean(sh)), r["equity"]
        bt.append({"模型": NAMES[m], **perf(r["equity"]), "毛 Sharpe": perf(g["equity"])["Sharpe"],
                   "Sharpe（4 相位平均）": pa[m], "相位最差": min(sh), "相位最好": max(sh),
                   "年換手(雙向)": r["turnover_2way"], "平均持有天數": r["avg_hold_days"],
                   "投組 beta（對 tri）": port_beta(r["equity"], tri.reindex(r["equity"].index))})
    idx = eqs["lgbm_v1"].index
    bench = benchmarks(d, idx)
    for bname in ("0050", "可投資池等權"):
        bt.append({"模型": bname, **perf(bench[bname]), "投組 beta（對 tri）": port_beta(bench[bname], tri.reindex(idx))})
    bt = pd.DataFrame(bt)
    save2(bt, "34_beta_backtest")

    mon = lambda e: e.resample("ME").last().pct_change()
    M = pd.DataFrame({"new": mon(eqs["lgbm_beta"]), "v1": mon(eqs["lgbm_v1"]), "e0050": mon(bench["0050"]),
                      "pool": mon(bench["可投資池等權"])}).dropna()
    bull = (tri / tri.rolling(200, min_periods=150).mean() - 1 > 0).resample("ME").last().shift(1).reindex(M.index)
    M["權值股領漲多頭月"] = bull.fillna(False).astype(bool) & (M.e0050 > M.pool)
    reg = []
    for name, mask in (("權值股領漲多頭月", M["權值股領漲多頭月"]), ("其他月份", ~M["權值股領漲多頭月"]), ("全部月份", M.index == M.index)):
        sub = M[mask]
        dd = nw_mean((sub.new - sub.v1).values, lags=2)
        reg.append({"月份": name, "月數": len(sub), "新 − 0050（月均）": (sub.new - sub.e0050).mean(),
                    "期中 − 0050（月均）": (sub.v1 - sub.e0050).mean(), "新 − 期中（月均）": dd["mean"],
                    "lo": dd["lo"], "hi": dd["hi"], "t": dd["t"]})
    reg = pd.DataFrame(reg)
    save2(reg, "34_beta_regime", floatfmt=".4f")

    r0 = reg.iloc[0]
    primary = bool(r0.t > 1.645 and r0["新 − 期中（月均）"] > 0)
    g_ic = bool(tic.loc[NAMES["lgbm_beta"], "lo（對 fwd20）"] > 0)
    g_sh = bool(pa["lgbm_beta"] >= pa["lgbm_v1"] - 0.10)
    adopt = primary and g_ic and g_sh
    verdict = (f"primary {'PASS' if primary else 'FAIL'} (t {r0.t:.2f}); guardrail IC {'PASS' if g_ic else 'FAIL'}; "
               f"guardrail Sharpe {'PASS' if g_sh else 'FAIL'} ({pa['lgbm_beta']:.3f} vs {pa['lgbm_v1']:.3f}); "
               f"adopt={adopt}")
    rid = log_run2("34_beta_label", {"beta_win": BWIN, "blume": BLUME, "folds": len(F), "label": "rank(fwd20 − β·mkt20)"},
                   {m: round(v, 4) for m, v in pa.items()}, verdict, "beta label")
    t = tic.loc[NAMES["lgbm_beta"]]
    ledger2("v2 beta label", "lgbm_beta", rid, "beta-adjusted label (midterm next step)", "bull-month excess vs v1 t",
            r0.t, "ADOPT" if adopt else "NOT ADOPTED", notes=verdict + f"; IC fwd20 {t['IC（對 fwd20）']:.4f}, ex20 {t['IC（對 ex20）']:.4f}")
    ledger2("v2 beta label", "ridge_beta", rid, "beta-adjusted label, descriptive", "phase-avg net Sharpe",
            pa["ridge_beta"], "descriptive", notes=f"ridge_v1 {pa['ridge_v1']:.3f}")
    print(tic.round(4).to_string())
    print(bt.round(3).to_string())
    print(reg.round(4).to_string())
    print("判定：", verdict)


if __name__ == "__main__":
    main()
