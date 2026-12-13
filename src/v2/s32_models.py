"""模型比較（setup_v2.yaml model_comparison；執行前已寫定並提交）。

期中同一組 16 個特徵、同一套 walk-forward（驗證期 25 folds），新增：
  rf      隨機森林（4 組格點，內部驗證每日 IC 選）
  mlp     神經網路 MLP（4 組格點，同上）
  lowvol  單一低波動因子 score = −vol60（不訓練）
與期中已有的 rule、ridge、lgbm、ensemble 比較 IC 與回測。驗證期 2012-01 ~ 2024-10，不讀 holdout。
用法：python -m src.v2.s32_models          （V2_DRY=1 時只跑前 2 個 fold，用來除錯）
"""
import itertools
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor

from src.config import DATA, OUT, VAL_END, VAL_START
from src.engine import Spec, benchmarks, score_matrix, simulate
from src.models import Prep, _ic, split
from src.panel import load
from src.stats import daily_ic, folds, ic_summary, nw_mean, perf
from src.v2.common import CACHE2, DRY, ledger2, log_run2, save2

warnings.simplefilter("ignore")
SEED = 42
PHASES = (0, 5, 10, 15)
RF_GRID = [dict(max_depth=a, min_samples_leaf=b) for a, b in itertools.product([6, 10], [500, 2000])]
MLP_GRID = [dict(hidden_layer_sizes=a, alpha=b) for a, b in itertools.product([(32, 16), (64, 32)], [1e-4, 1e-2])]
NAMES = {"rule": "規則（同伴動能，期中）", "ridge": "Ridge（期中）", "lgbm": "LightGBM（期中部署）",
         "ensemble": "集成（期中）", "rf": "隨機森林（新）", "mlp": "神經網路 MLP（新）", "lowvol": "單一低波動因子 −vol60（新）"}


def make(kind: str, g: dict):
    if kind == "rf":
        return RandomForestRegressor(n_estimators=300, max_samples=0.2, max_features=0.5, n_jobs=-1, random_state=SEED, **g)
    return MLPRegressor(batch_size=4096, max_iter=50, early_stopping=True, n_iter_no_change=5, random_state=SEED, **g)


def fit_one(kind, grid, tr, itr, iva, te, feats):
    pi = Prep().fit(itr[feats])
    Xi, Xv = pi.transform(itr[feats]).astype("float32"), pi.transform(iva[feats]).astype("float32")
    sweep = {}
    for g in grid:
        sweep[str(g)] = _ic(iva, make(kind, g).fit(Xi, itr.y.values).predict(Xv))
    best = max(grid, key=lambda g: np.nan_to_num(sweep[str(g)], nan=-9))
    pf = Prep().fit(tr[feats])
    m = make(kind, best).fit(pf.transform(tr[feats]).astype("float32"), tr.y.values)
    return m.predict(pf.transform(te[feats]).astype("float32")), best, sweep


def main():
    d = load(VAL_END)
    feats = json.loads((OUT / "04_deployed.json").read_text(encoding="utf-8"))["features"]
    panel = pd.read_parquet(DATA / "panel_dev.parquet", columns=list(dict.fromkeys(["date", "stock_id", "fwd20", "y"] + feats)))
    dates = pd.DatetimeIndex(sorted(panel.date.unique()))
    F = folds(dates, VAL_START, VAL_END)
    if DRY:
        F = F[:2]
    preds, info = [], []
    for k, (a, b) in enumerate(F):
        t0 = time.time()
        tr, itr, iva = split(panel, dates, a)
        te = panel[(panel.date >= a) & (panel.date <= b)]
        out = te[["date", "stock_id"]].copy()
        for kind, grid in (("rf", RF_GRID), ("mlp", MLP_GRID)):
            out[kind], best, sweep = fit_one(kind, grid, tr, itr, iva, te, feats)
            info.append({"fold": k, "model": kind, "best": str(best), **{f"IC {g}": v for g, v in sweep.items()}})
        out["lowvol"] = -te["vol60"].values
        preds.append(out)
        print(f"  fold {k + 1}/{len(F)} {a.date()}~{b.date()} n_train={len(tr)} "
              f"rf={info[-2]['best']} mlp={info[-1]['best']} ({time.time() - t0:.0f}s)", flush=True)
    new = pd.concat(preds, ignore_index=True).melt(id_vars=["date", "stock_id"], var_name="model", value_name="score")
    new.to_parquet(CACHE2 / f"{'dry_' if DRY else ''}32_preds.parquet", index=False)
    pd.DataFrame(info).to_csv(CACHE2 / f"{'dry_' if DRY else ''}32_grid.csv", index=False, encoding="utf-8-sig")

    pv = pd.read_parquet(DATA / "preds_val.parquet")
    end = F[-1][1]
    pv = pv[pv.date <= end]
    allp = pd.concat([pv, new], ignore_index=True)
    lab = panel[["date", "stock_id", "fwd20", "vol60"]]
    ics, ic = {}, {}
    for m in NAMES:
        x = allp[allp.model == m].merge(lab, on=["date", "stock_id"])
        ic[m] = daily_ic(x, "score")
        ics[NAMES[m]] = ic_summary(ic[m], F)
    tic = pd.DataFrame(ics).T
    for m in ("rf", "mlp", "lowvol", "ridge", "ensemble"):
        dl = nw_mean((ic[m] - ic["lgbm"]).dropna())
        tic.loc[NAMES[m], ["ΔIC vs lgbm", "Δ lo", "Δ hi"]] = [dl["mean"], dl["lo"], dl["hi"]]
    x = allp[allp.model == "lgbm"].merge(lab.assign(nv=-lab.vol60), on=["date", "stock_id"])
    rho = daily_ic(x, "score", label="nv").mean()
    save2(tic.reset_index(names="模型"), "32_model_ic", floatfmt=".4f")

    rows, phase_avg = [], {}
    for m in NAMES:
        s = score_matrix(allp[allp.model == m], d)
        sh = [perf(simulate(d, s, Spec(phase=p), VAL_START, end)["equity"])["Sharpe"] for p in PHASES]
        r = simulate(d, s, Spec(), VAL_START, end)
        g = simulate(d, s, Spec(cost_mult=0), VAL_START, end)
        phase_avg[m] = float(np.mean(sh))
        rows.append({"模型": NAMES[m], **perf(r["equity"]), "毛 Sharpe": perf(g["equity"])["Sharpe"],
                     "Sharpe（4 相位平均）": phase_avg[m], "相位最差": min(sh), "相位最好": max(sh),
                     "年換手(雙向)": r["turnover_2way"], "平均持有天數": r["avg_hold_days"]})
        idx = r["equity"].index
    bench = benchmarks(d, idx)
    for bname in ("0050", "可投資池等權"):
        rows.append({"模型": bname, **perf(bench[bname])})
    bt = pd.DataFrame(rows)
    save2(bt, "32_model_backtest")

    better = {m: bool(tic.loc[NAMES[m], "Δ lo"] > 0) for m in ("rf", "mlp", "lowvol")}
    mostly_lowvol = phase_avg["lowvol"] >= 0.8 * phase_avg["lgbm"]
    verdict = (f"better_than_lgbm: {[m for m, v in better.items() if v] or 'none'}; "
               f"mostly_lowvol: {mostly_lowvol} (lowvol {phase_avg['lowvol']:.3f} vs 0.8×lgbm {0.8 * phase_avg['lgbm']:.3f}); "
               f"corr(lgbm, −vol60) {rho:.3f}")
    rid = log_run2("32_models", {"new_models": ["rf", "mlp", "lowvol"], "folds": len(F), "rf_grid": RF_GRID,
                                 "mlp_grid": [str(g) for g in MLP_GRID]},
                   {m: round(phase_avg[m], 4) for m in NAMES}, verdict, "model comparison")
    for m in ("rf", "mlp", "lowvol"):
        r = tic.loc[NAMES[m]]
        ledger2("v2 model comparison", m, rid, "model on midterm features (post-hoc)", "daily IC (NW)", r.IC,
                ("better than lgbm" if better[m] else "not better than lgbm")
                + ("; mostly_lowvol" if m == "lowvol" and mostly_lowvol else ""),
                notes=f"ΔIC vs lgbm {r['ΔIC vs lgbm']:.4f} [{r['Δ lo']:.4f}, {r['Δ hi']:.4f}]; "
                      f"phase-avg net Sharpe {phase_avg[m]:.3f} (lgbm {phase_avg['lgbm']:.3f})")
    print(tic[["IC", "lo", "hi", "ΔIC vs lgbm", "Δ lo", "Δ hi"]].round(4).to_string())
    print(bt.round(3).to_string())
    print("判定：", verdict)


if __name__ == "__main__":
    main()
