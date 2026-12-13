"""beta 目標（setup_v2.yaml beta_target；執行前已寫定並提交）。

BT1_score_neutral  LightGBM 分數排名對 β 排名做每日橫斷面 OLS，取殘差選股（選股層級去掉低 beta 傾向）
BT2_overlay_0050   核心 0050 + 衛星策略，每 20 日依事前 β 把投組 beta 調到 1（不使用槓桿）
基準：期中 LightGBM。驗證期 2012-01 ~ 2024-10，不讀 holdout。用法：python -m src.v2.s35_beta_target
"""
import warnings

import numpy as np
import pandas as pd

from src.config import DATA, VAL_END, VAL_START
from src.engine import Spec, benchmarks, score_matrix, simulate
from src.panel import load
from src.stats import daily_ic, folds, ic_summary, nw_mean, perf
from src.v2.common import ledger2, log_run2, save2
from src.v2.s34_beta_label import BLUME, BMIN, BWIN, port_beta

warnings.simplefilter("ignore")
PHASES = (0, 5, 10, 15)
REVIEW, SWITCH_COST = 20, 0.006
NAMES = {"bt1": "BT1 分數對 beta 中性化（選股層級）", "bt2": "BT2 核心 0050 + 衛星策略，beta 目標 1",
         "v1": "LightGBM（期中）"}


def beta_wide(d) -> np.ndarray:
    r = d.close.pct_change(fill_method=None)
    m = d.bench.tri.pct_change()
    rm = r.mul(m, axis=0).rolling(BWIN, min_periods=BMIN).mean()
    cov = rm - r.rolling(BWIN, min_periods=BMIN).mean().mul(m.rolling(BWIN, min_periods=BMIN).mean(), axis=0)
    b = cov.div(m.rolling(BWIN, min_periods=BMIN).var(ddof=0), axis=0)
    return (BLUME[0] * b + BLUME[1]).where(d.univ).values


def neutralize(S0: np.ndarray, B: np.ndarray) -> np.ndarray:
    out = np.full_like(S0, np.nan)
    for t in range(S0.shape[0]):
        ok = np.isfinite(S0[t]) & np.isfinite(B[t])
        if ok.sum() < 30:
            continue
        x = pd.Series(S0[t, ok]).rank(pct=True).values
        b = pd.Series(B[t, ok]).rank(pct=True).values
        c = np.polyfit(b, x, 1)
        out[t, ok] = x - np.polyval(c, b)
    return out


def overlay(d, S0, B, eq_s: pd.Series, e0050: pd.Series, phase: int) -> tuple[pd.Series, pd.Series]:
    """回傳（投組淨值, 0050 權重序列）。"""
    tri = d.bench.tri
    re_full = d.bench.etf0050.pct_change()
    m = tri.pct_change()
    be = (re_full.rolling(BWIN, min_periods=BMIN).cov(m) / m.rolling(BWIN, min_periods=BMIN).var())
    idx = eq_s.index
    rs, re = eq_s.pct_change().fillna(0), e0050.reindex(idx).pct_change().fillna(0)
    pos = d.dates.get_indexer(idx)
    w, wser, port = 0.0, [], [1.0]
    pending = None
    for k in range(len(idx)):
        if k > 0:
            if pending is not None:            # 檢視日決定、次日生效
                cost = SWITCH_COST * abs(pending - w)
                w = pending
                pending = None
            else:
                cost = 0.0
            port.append(port[-1] * (1 + w * re.iloc[k] + (1 - w) * rs.iloc[k] - cost))
        wser.append(w)
        if k - phase >= 0 and (k - phase) % REVIEW == 0:
            t = pos[k]
            s = S0[t]
            ok = np.flatnonzero(np.isfinite(s))
            top = ok[np.argsort(-s[ok], kind="stable")[:20]]
            bs, bet = np.nanmean(B[t, top]), be.iloc[t]
            if np.isfinite(bs) and np.isfinite(bet) and bet > bs:
                pending = float(np.clip((1 - bs) / (bet - bs), 0, 1))
            elif np.isfinite(bs):
                pending = 0.0 if bs >= 1 else 1.0
    return pd.Series(port, index=idx), pd.Series(wser, index=idx)


def regime(d, eq_new, eq_v1, bench) -> pd.DataFrame:
    tri = d.bench.tri
    mon = lambda e: e.resample("ME").last().pct_change()
    M = pd.DataFrame({"new": mon(eq_new), "v1": mon(eq_v1), "e0050": mon(bench["0050"]),
                      "pool": mon(bench["可投資池等權"])}).dropna()
    bull = (tri / tri.rolling(200, min_periods=150).mean() - 1 > 0).resample("ME").last().shift(1).reindex(M.index)
    lead = bull.fillna(False).astype(bool) & (M.e0050 > M.pool)
    rows = []
    for name, mask in (("權值股領漲多頭月", lead), ("其他月份", ~lead), ("全部月份", lead | ~lead)):
        sub = M[mask]
        dd = nw_mean((sub.new - sub.v1).values, lags=2)
        rows.append({"月份": name, "月數": len(sub), "設計 − 0050（月均）": (sub.new - sub.e0050).mean(),
                     "期中 − 0050（月均）": (sub.v1 - sub.e0050).mean(), "設計 − 期中（月均）": dd["mean"],
                     "lo": dd["lo"], "hi": dd["hi"], "t": dd["t"]})
    return pd.DataFrame(rows)


def main():
    d = load(VAL_END)
    pv = pd.read_parquet(DATA / "preds_val.parquet")
    p1 = pv[pv.model == "lgbm"]
    S0 = score_matrix(p1, d)
    B = beta_wide(d)
    S1 = neutralize(S0, B)

    lab = pd.read_parquet(DATA / "panel_dev.parquet", columns=["date", "stock_id", "fwd20"])
    dates = pd.DatetimeIndex(sorted(lab.date.unique()))
    F = folds(dates, VAL_START, VAL_END)
    long1 = pd.DataFrame(S1, index=d.dates, columns=d.stocks).stack().rename("score").reset_index()
    long1.columns = ["date", "stock_id", "score"]
    ic1 = daily_ic(long1.merge(lab, on=["date", "stock_id"]), "score")
    ic0 = daily_ic(p1.merge(lab, on=["date", "stock_id"]), "score")
    s_ic1, s_ic0 = ic_summary(ic1, F), ic_summary(ic0, F)
    dl = nw_mean((ic1 - ic0).dropna())

    tri = d.bench.tri
    eq, pa, w_avg = {}, {"v1": [], "bt1": [], "bt2": []}, []
    for p in PHASES:
        r0 = simulate(d, S0, Spec(phase=p), VAL_START, VAL_END)["equity"]
        r1 = simulate(d, S1, Spec(phase=p), VAL_START, VAL_END)["equity"]
        bench = benchmarks(d, r0.index)
        r2, wser = overlay(d, S0, B, r0, bench["0050"], p)
        pa["v1"].append(perf(r0)["Sharpe"]); pa["bt1"].append(perf(r1)["Sharpe"]); pa["bt2"].append(perf(r2)["Sharpe"])
        if p == 0:
            eq = {"v1": r0, "bt1": r1, "bt2": r2}
            w_avg = float(wser.mean())
            b0 = bench
    g0 = simulate(d, S0, Spec(cost_mult=0), VAL_START, VAL_END)
    g1 = simulate(d, S1, Spec(cost_mult=0), VAL_START, VAL_END)
    r1full = simulate(d, S1, Spec(), VAL_START, VAL_END)
    r0full = simulate(d, S0, Spec(), VAL_START, VAL_END)
    r0050 = b0["0050"].pct_change()
    rows = []
    for k in ("bt1", "bt2", "v1"):
        e = eq[k]
        te = float((e.pct_change() - r0050).std() * np.sqrt(252))
        row = {"設計": NAMES[k], **perf(e), "Sharpe（4 相位平均）": float(np.mean(pa[k])), "相位最差": min(pa[k]),
               "相位最好": max(pa[k]), "投組 beta（對 tri）": port_beta(e, tri.reindex(e.index)), "相對 0050 追蹤誤差": te}
        if k == "bt1":
            row.update({"毛 Sharpe": perf(g1["equity"])["Sharpe"], "年換手(雙向)": r1full["turnover_2way"]})
        if k == "v1":
            row.update({"毛 Sharpe": perf(g0["equity"])["Sharpe"], "年換手(雙向)": r0full["turnover_2way"]})
        if k == "bt2":
            row["0050 平均權重"] = w_avg
        rows.append(row)
    for bname in ("0050", "可投資池等權"):
        rows.append({"設計": bname, **perf(b0[bname]), "投組 beta（對 tri）": port_beta(b0[bname], tri.reindex(b0.index))})
    bt = pd.DataFrame(rows)
    save2(bt, "35_beta_target")
    ict = pd.DataFrame({NAMES["bt1"]: {"IC": s_ic1["IC"], "lo": s_ic1["lo"], "hi": s_ic1["hi"]},
                        NAMES["v1"]: {"IC": s_ic0["IC"], "lo": s_ic0["lo"], "hi": s_ic0["hi"]}}).T
    ict.loc[NAMES["bt1"], ["ΔIC", "Δ lo", "Δ hi"]] = [dl["mean"], dl["lo"], dl["hi"]]
    save2(ict.reset_index(names="模型"), "35_beta_target_ic", floatfmt=".4f")

    regs, verdicts = [], {}
    for k in ("bt1", "bt2"):
        rg = regime(d, eq[k], eq["v1"], b0).assign(設計=NAMES[k])
        regs.append(rg)
        r0 = rg.iloc[0]
        primary = bool(r0["設計 − 期中（月均）"] > 0 and r0.t > 1.645)
        g_sh = bool(np.mean(pa[k]) >= np.mean(pa["v1"]) - 0.10)
        g_ic = bool(s_ic1["lo"] > 0) if k == "bt1" else True
        adopt = primary and g_sh and g_ic
        verdicts[k] = (f"primary {'PASS' if primary else 'FAIL'} (t {r0.t:.2f}, {r0['設計 − 期中（月均）'] * 100:.2f}%/mo); "
                       f"Sharpe guardrail {'PASS' if g_sh else 'FAIL'} ({np.mean(pa[k]):.3f} vs {np.mean(pa['v1']):.3f})"
                       + (f"; IC guardrail {'PASS' if g_ic else 'FAIL'}" if k == "bt1" else "") + f"; adopt={adopt}")
    reg = pd.concat(regs, ignore_index=True)
    save2(reg[["設計"] + [c for c in reg.columns if c != "設計"]], "35_beta_target_regime", floatfmt=".4f")
    rid = log_run2("35_beta_target", {"designs": list(NAMES)[:2], "review": REVIEW, "switch_cost": SWITCH_COST},
                   {k: round(float(np.mean(v)), 4) for k, v in pa.items()}, " | ".join(f"{k}: {v}" for k, v in verdicts.items()),
                   "beta target")
    for k in ("bt1", "bt2"):
        ledger2("v2 beta target", k, rid, "portfolio beta control (post-hoc)", "bull-month excess vs v1 t",
                float(reg[(reg.設計 == NAMES[k])].iloc[0].t), "ADOPT" if "adopt=True" in verdicts[k] else "NOT ADOPTED",
                notes=verdicts[k])
    print(ict.round(4).to_string())
    print(bt.round(3).to_string())
    print(reg.round(4).to_string())
    for k, v in verdicts.items():
        print("判定", k, v)


if __name__ == "__main__":
    main()
