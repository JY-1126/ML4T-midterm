"""v2 第 4 層：隨機族群安慰劑（200 次；驗證期 2012-01 ~ 2024-10）。

每次：每個重分日在有族群成員之間打亂群標籤（群大小不變、無族群股票不動），其餘步驟完全相同，
得到 L3 的 A − B、L2 族群 IC、FM 交互項、規則策略淨 Sharpe（相位 0）。真族群需高於安慰劑第 95 百分位。
用法：python -m src.v2.s24_placebo
"""
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import VAL_END, VAL_START
from src.engine import Spec, simulate
from src.panel import load
from src.stats import perf
from src.v2.clusters import forward20, shuffle_labels, signals, two_stage_scores
from src.v2.common import CACHE2, FIG2, ledger2, log_run2, save2
from src.v2.s21_groups import get_clusters
from src.v2.s22_evidence import evidence

warnings.simplefilter("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
N_DRAWS, WORKERS = 200, 6
_G = {}


def _stats(d, CL, fwd, r20, r60) -> dict:
    S = signals(d, CL)
    ev = evidence(d, S, fwd, r20)
    c = ev["cells"]
    eq = simulate(d, two_stage_scores(d, S, S["gap20"], r60), Spec(), VAL_START, VAL_END)["equity"]
    return {"A − B": (c.iloc[:, 0] - c.iloc[:, 1]).mean(), "L2 族群 IC": ev["ic"].mean(),
            "FM b_own×clu": ev["fm"]["b_own×clu"].mean(), "規則淨 Sharpe": perf(eq)["Sharpe"]}


def _init():
    warnings.simplefilter("ignore")
    d = load(VAL_END)
    c = d.close
    _G.update(d=d, CL=get_clusters(d, "kmeans30"), fwd=forward20(d),
              r20=(c / c.shift(20) - 1).values, r60=(c / c.shift(60) - 1).values)


def _draw(seed: int) -> dict:
    g = _G
    CL = shuffle_labels(g["CL"], np.random.default_rng(1000 + seed))
    return {"seed": seed, **_stats(g["d"], CL, g["fwd"], g["r20"], g["r60"])}


def main():
    _init()
    g = _G
    real = _stats(g["d"], g["CL"], g["fwd"], g["r20"], g["r60"])
    with ProcessPoolExecutor(WORKERS, initializer=_init) as ex:
        draws = pd.DataFrame(list(ex.map(_draw, range(N_DRAWS))))
    (CACHE2 / "24_placebo.pkl").write_bytes(pickle.dumps({"real": real, "draws": draws}))
    # setup_v2 事先寫定的關卡只有 A − B 與規則淨 Sharpe（需 > 第 95 百分位）；
    # FM 交互項依 setup 的預測方向（< 0）比第 5 百分位，L2 IC 只描述——這兩項是補充，不是關卡
    rule = {"A − B": ("gate", ">"), "規則淨 Sharpe": ("gate", ">"), "FM b_own×clu": ("補充", "<"),
            "L2 族群 IC": ("描述", "")}
    rows = []
    for k, v in real.items():
        x = draws[k]
        kind, sgn = rule[k]
        ok = v > x.quantile(0.95) if sgn == ">" else (v < x.quantile(0.05) if sgn == "<" else None)
        verdict = "—" if ok is None else ("PASS" if ok else "FAIL")
        rows.append({"統計量": k, "角色": "事先關卡" if kind == "gate" else kind, "預測方向": sgn or "無",
                     "真族群": v, "安慰劑平均": x.mean(), "安慰劑 5 百分位": x.quantile(0.05),
                     "安慰劑 95 百分位": x.quantile(0.95), "安慰劑中小於真值的比例": (x < v).mean(), "判定": verdict})
    tbl = pd.DataFrame(rows)
    save2(tbl, "24_placebo", floatfmt=".4f")

    fig, ax = plt.subplots(1, 4, figsize=(12, 2.8))
    for a, (k, v) in zip(ax, real.items()):
        a.hist(draws[k], bins=25, color="#adb5bd")
        a.axvline(v, color="#e03131", lw=2, label="真族群")
        a.axvline(draws[k].quantile(0.95), color="gray", ls="--", lw=1, label="安慰劑 95%")
        a.set_title(k, fontsize=9)
    ax[0].legend(fontsize=7)
    fig.suptitle("隨機族群安慰劑（200 次）", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG2 / "24_placebo.png", dpi=150); plt.close(fig)

    rid = log_run2("24_placebo", {"draws": N_DRAWS, "seed_base": 1000}, tbl.to_dict("records"),
                   "; ".join(f"{r['統計量']}={r['判定']}" for r in rows), "real > placebo 95th pct")
    for r in rows:
        ledger2("v2 L4 placebo", r["統計量"], rid, "real vs shuffled clusters", "percentile of real among placebo",
                r["安慰劑中小於真值的比例"], r["判定"], "gates: A−B, Sharpe > p95; FM < p5 (supplementary)",
                f"real={r['真族群']:.4f}; placebo mean={r['安慰劑平均']:.4f}; p95={r['安慰劑 95 百分位']:.4f}")
    print(tbl.round(4).to_string())


if __name__ == "__main__":
    main()
