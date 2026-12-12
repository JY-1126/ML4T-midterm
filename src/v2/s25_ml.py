"""v2 ML 版本（對照）：v1 部署特徵 + 族群特徵，沿用 v1 的 LightGBM walk-forward（驗證期 25 folds）。

族群特徵（kmeans30）：clu_ret20、clu_ret60、clu_breadth20、gap20、in_clu_rank20、fit，皆為每日可投資池內百分位。
比較
  v2_lgbm_market  模型分數直接全市場選 20 檔（看族群特徵能否改善 v1 模型）
  v2_lgbm_2stage  與規則版相同的兩階段（前 5 強族群、每群最多 5 檔），第二階段改用模型分數
  v1_lgbm         期中部署模型
用法：python -m src.v2.s25_ml
"""
import json
import pickle
import warnings

import numpy as np
import pandas as pd

from src.config import DATA, OUT, VAL_END, VAL_START
from src.engine import Spec, score_matrix, simulate
from src.models import walk_forward
from src.panel import load
from src.stats import daily_ic, folds, ic_summary, nw_mean, perf
from src.v2.clusters import signals, two_stage_scores
from src.v2.common import CACHE2, ledger2, log_run2, save2
from src.v2.s21_groups import get_clusters

warnings.simplefilter("ignore")
CLU_FEATS = ["clu_ret20", "clu_ret60", "clu_breadth20", "gap20", "in_clu_rank20", "fit"]
PHASES = (0, 5, 10, 15)


def cluster_panel(d, S: dict) -> pd.DataFrame:
    U = d.univ
    cols = {}
    for k in CLU_FEATS:
        w = pd.DataFrame(S[k], index=d.dates, columns=d.stocks).where(U)
        cols[k] = w.rank(axis=1, pct=True).stack()
    p = pd.DataFrame(cols)
    p.index.names = ["date", "stock_id"]
    return p.reset_index().astype({k: "float32" for k in CLU_FEATS})


def main():
    d = load(VAL_END)
    S = signals(d, get_clusters(d, "kmeans30"))
    v1 = json.loads((OUT / "04_deployed.json").read_text(encoding="utf-8"))["features"]
    panel = pd.read_parquet(DATA / "panel_dev.parquet", columns=list(dict.fromkeys(["date", "stock_id", "fwd20", "y", "peer_ret20"] + v1)))
    panel = panel.merge(cluster_panel(d, S), on=["date", "stock_id"], how="left")
    feats = v1 + CLU_FEATS
    dates = pd.DatetimeIndex(sorted(panel.date.unique()))
    F = folds(dates, VAL_START, VAL_END)
    preds, info = walk_forward(panel, dates, feats, F)
    p2 = preds[preds.model == "lgbm"].reset_index(drop=True)
    p2.to_parquet(CACHE2 / "25_preds_v2_lgbm.parquet", index=False)

    pv = pd.read_parquet(DATA / "preds_val.parquet")
    p1 = pv[pv.model == "lgbm"]
    lab = panel[["date", "stock_id", "fwd20"]]
    ic2 = daily_ic(p2.merge(lab, on=["date", "stock_id"]), "score")
    ic1 = daily_ic(p1.merge(lab, on=["date", "stock_id"]), "score")
    ics = pd.DataFrame({"v2 LightGBM（+族群特徵）": ic_summary(ic2, F), "v1 LightGBM": ic_summary(ic1, F)}).T
    dl = nw_mean((ic2 - ic1).dropna())
    ics.loc["差（v2 − v1）", ["IC", "lo", "hi", "p"]] = [dl["mean"], dl["lo"], dl["hi"], dl["p"]]
    save2(ics.reset_index(names="模型"), "25_ml_ic", floatfmt=".4f")

    c = d.close
    r60 = (c / c.shift(60) - 1).values
    M2 = score_matrix(p2, d)
    Sc = {"v2_lgbm_market": M2, "v2_lgbm_2stage": two_stage_scores(d, S, M2, r60), "v1_lgbm": score_matrix(p1, d)}
    rows = []
    for k, s in Sc.items():
        sh = [perf(simulate(d, s, Spec(phase=p), VAL_START, VAL_END)["equity"])["Sharpe"] for p in PHASES]
        r = simulate(d, s, Spec(), VAL_START, VAL_END)
        rows.append({"策略": k, **perf(r["equity"]), "Sharpe（4 相位平均）": np.mean(sh),
                     "年換手(雙向)": r["turnover_2way"], "平均持有天數": r["avg_hold_days"]})
    bt = pd.DataFrame(rows)
    save2(bt, "25_ml_backtest")
    imp = pd.DataFrame({f: [i["lgbm_model"].feature_importances_[j] for i in info] for j, f in enumerate(feats)}).mean()
    save2((imp / imp.sum()).sort_values(ascending=False).rename("split 比例").rename_axis("特徵").reset_index(), "25_ml_importance")

    rid = log_run2("25_ml", {"features": feats, "folds": len(F)},
                   {"ic": ics.IC.to_dict(), "sharpe": bt.set_index("策略").Sharpe.to_dict()},
                   f"ΔIC={dl['mean']:.4f} [{dl['lo']:.4f}, {dl['hi']:.4f}]", "paired ΔIC NW CI")
    ledger2("v2 ML", "lgbm + cluster features (IC)", rid, "feature set", "daily IC", ics.iloc[0].IC,
            "improves v1" if dl["lo"] > 0 else "no significant improvement", "paired ΔIC CI lower > 0",
            f"ΔIC={dl['mean']:.4f} [{dl['lo']:.4f}, {dl['hi']:.4f}]")
    for r in rows:
        ledger2("v2 ML", r["策略"], rid, "selection rule", "net Sharpe (phase 0)", r["Sharpe"], "comparison",
                notes=f"phase-avg {r['Sharpe（4 相位平均）']:.3f}")
    print(ics.round(4).to_string()); print(bt.round(3).to_string())


if __name__ == "__main__":
    main()
