"""集成試驗（setup_v2.yaml model_comparison.ensemble_trials；執行前已寫定並提交）。

主設定 lgbm + rf + mlp；敏感度再加 ridge。每日 z 分數等權平均，不調權重、不重新訓練。
驗證期 2012-01 ~ 2024-10，不讀 holdout。用法：python -m src.v2.s33_ensemble
"""
import itertools
import warnings

import numpy as np
import pandas as pd

from src.config import DATA, VAL_END, VAL_START
from src.engine import Spec, benchmarks, score_matrix, simulate
from src.models import zscore
from src.panel import load
from src.stats import daily_ic, folds, ic_summary, nw_mean, perf
from src.v2.common import CACHE2, ledger2, log_run2, save2

warnings.simplefilter("ignore")
PHASES = (0, 5, 10, 15)
MAIN, SENS = ["lgbm", "rf", "mlp"], ["lgbm", "rf", "mlp", "ridge"]
NAMES = {"ens_main": "集成：LightGBM＋隨機森林＋MLP（主設定）", "ens_sens": "集成：再加 Ridge（敏感度）",
         "lgbm": "LightGBM（期中部署）", "rf": "隨機森林", "mlp": "神經網路 MLP", "ridge": "Ridge（期中）",
         "ensemble": "集成（期中：規則＋Ridge＋LightGBM）"}


def main():
    d = load(VAL_END)
    pv = pd.read_parquet(DATA / "preds_val.parquet")
    new = pd.read_parquet(CACHE2 / "32_preds.parquet")
    allp = pd.concat([pv[pv.model.isin(["lgbm", "ridge", "ensemble"])], new[new.model.isin(["rf", "mlp"])]],
                     ignore_index=True)
    w = allp.pivot_table(index=["date", "stock_id"], columns="model", values="score").reset_index()
    for m in ["lgbm", "rf", "mlp", "ridge"]:
        w[f"z_{m}"] = zscore(w[m], w.date)
    w["ens_main"] = w[[f"z_{m}" for m in MAIN]].mean(axis=1, skipna=False)
    w["ens_sens"] = w[[f"z_{m}" for m in SENS]].mean(axis=1, skipna=False)

    lab = pd.read_parquet(DATA / "panel_dev.parquet", columns=["date", "stock_id", "fwd20"])
    w = w.merge(lab, on=["date", "stock_id"], how="left")
    dates = pd.DatetimeIndex(sorted(lab.date.unique()))
    F = folds(dates, VAL_START, VAL_END)
    ic, rows = {}, {}
    for m in NAMES:
        ic[m] = daily_ic(w, m)
        rows[NAMES[m]] = ic_summary(ic[m], F)
    tic = pd.DataFrame(rows).T
    for m in NAMES:
        if m != "lgbm":
            dl = nw_mean((ic[m] - ic["lgbm"]).dropna())
            tic.loc[NAMES[m], ["ΔIC vs lgbm", "Δ lo", "Δ hi"]] = [dl["mean"], dl["lo"], dl["hi"]]
    save2(tic.reset_index(names="模型"), "33_ensemble_ic", floatfmt=".4f")

    cor = pd.DataFrame(index=SENS, columns=SENS, dtype=float)
    for a, b in itertools.combinations(SENS, 2):
        cor.loc[a, b] = cor.loc[b, a] = daily_ic(w, a, label=b).mean()
    for m in SENS:
        cor.loc[m, m] = 1.0
    save2(cor.rename_axis("模型").reset_index(), "33_score_corr", floatfmt=".3f")

    bt, pa = [], {}
    for m in NAMES:
        s = score_matrix(w[["date", "stock_id", m]].rename(columns={m: "score"}), d)
        sh = [perf(simulate(d, s, Spec(phase=p), VAL_START, VAL_END)["equity"])["Sharpe"] for p in PHASES]
        r = simulate(d, s, Spec(), VAL_START, VAL_END)
        g = simulate(d, s, Spec(cost_mult=0), VAL_START, VAL_END)
        pa[m] = float(np.mean(sh))
        bt.append({"模型": NAMES[m], **perf(r["equity"]), "毛 Sharpe": perf(g["equity"])["Sharpe"],
                   "Sharpe（4 相位平均）": pa[m], "相位最差": min(sh), "相位最好": max(sh),
                   "年換手(雙向)": r["turnover_2way"], "平均持有天數": r["avg_hold_days"]})
        idx = r["equity"].index
    bench = benchmarks(d, idx)
    for bname in ("0050", "可投資池等權"):
        bt.append({"模型": bname, **perf(bench[bname])})
    bt = pd.DataFrame(bt)
    save2(bt, "33_ensemble_backtest")

    better = {k: bool(tic.loc[NAMES[k], "Δ lo"] > 0) for k in ("ens_main", "ens_sens")}
    verdict = "; ".join(f"{k}: {'better than lgbm' if v else 'not better than lgbm'}" for k, v in better.items())
    rid = log_run2("33_ensemble", {"main": MAIN, "sensitivity": SENS, "combine": "daily z-score equal weight"},
                   {k: round(v, 4) for k, v in pa.items()}, verdict, "model comparison")
    for k in ("ens_main", "ens_sens"):
        r, b = tic.loc[NAMES[k]], bt.set_index("模型").loc[NAMES[k]]
        ledger2("v2 model comparison", k, rid, "equal-weight z ensemble (post-hoc)" + ("" if k == "ens_main" else ", sensitivity"),
                "daily IC (NW)", r.IC, "better than lgbm" if better[k] else "not better than lgbm",
                notes=f"ΔIC vs lgbm {r['ΔIC vs lgbm']:.4f} [{r['Δ lo']:.4f}, {r['Δ hi']:.4f}]; "
                      f"phase-avg net Sharpe {pa[k]:.3f} (lgbm {pa['lgbm']:.3f}); MDD {b.MDD:.3f}; vol {b.vol:.3f}")
    print(tic[["IC", "lo", "hi", "ΔIC vs lgbm", "Δ lo", "Δ hi"]].round(4).to_string())
    print(cor.round(3).to_string())
    print(bt.round(3).to_string())
    print("判定：", verdict)


if __name__ == "__main__":
    main()
