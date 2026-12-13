"""期末總結：用全部試驗數重算 Deflated Sharpe、整理期中之後的改變、產生期末總表與改變對照圖。

不訓練任何模型、不讀 holdout 價格、不寫研究帳本（不是新試驗）：
- holdout 的報酬序列來自期中唯一一次 holdout 執行（2026-11-07）存下的快取 results/cache/07_ho_backtest.pkl；
- 這裡只把 DSR 的試驗數 N 從期中的 42 改成「期中 + v2 全部試驗」，其他數字直接讀期中與 v2 已存的結果表。
輸出：results/v2/36_trials、36_inference、36_headline、36_changes（csv / md）與 figures/36_changes.png。
用法：python -m src.v2.s36_final
"""
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CACHE, ROOT
from src.stats import deflated_sharpe, min_track_record, sharpe_inference
from src.v2.common import FIG2, OUT2, log_run2, save2

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
R1 = ROOT / "results"
N_PRIOR = 270  # 期中之前的同主題探索（約略數，只做敏感度；與 s07 相同）


def trials():
    L = pd.read_csv(ROOT / "research_ledger.csv", dtype=str)
    L = L[~L.notes.fillna("").str.contains("SMOKE")]
    mid = L[(L.strategy != "tw-cluster-extension") & (L.trial_family != "confirmatory test")]
    mid = mid.drop_duplicates(["trial_family", "trial"])  # 期中重現執行會重複寫入，同一試驗只算一次（同 s07）
    v2 = L[L.strategy == "tw-cluster-extension"]  # v2 每一列都是一次試驗（含敏感度與對照，保守地全算）
    both = pd.concat([mid, v2])
    shp = lambda x: pd.to_numeric(x[x.metric.str.contains("Sharpe", na=False)].value, errors="coerce").dropna()
    sr, sr_mid = shp(both), shp(mid)
    t = pd.DataFrame([("期中 tw-peer-diffusion（holdout 之前）", len(mid)),
                      ("期中之後 tw-cluster-extension（v2，全部在驗證期）", len(v2)),
                      ("合計 = 期末 DSR 的 N", len(mid) + len(v2)),
                      ("敏感度：再加期中之前的事前探索（約）", len(mid) + len(v2) + N_PRIOR)], columns=["範圍", "試驗數"])
    # 期中的 DSR 用期中試驗的 Sharpe 變異數（重現期中 0.95／0.55）；期末用全部試驗的 Sharpe 變異數
    return t, len(mid), len(mid) + len(v2), float(sr_mid.var()), float(sr.var()), len(sr)


def inference(n_mid, n_all, var_mid, var_sr):
    btv = pickle.load(open(CACHE / "05_val_backtest.pkl", "rb"))
    bth = pickle.load(open(CACHE / "07_ho_backtest.pkl", "rb"))
    rows = []
    for lab, b in (("驗證", btv), ("holdout", bth)):
        r = b["res"]["lgbm"]["equity"].pct_change().dropna()
        si = sharpe_inference(r)
        d_mid, d_all = deflated_sharpe(r, n_mid, var_mid), deflated_sharpe(r, n_all, var_sr)
        d_pri = deflated_sharpe(r, n_all + N_PRIOR, var_sr)
        rows.append({"期間": lab, "淨 Sharpe": si["SR"], "lo": si["lo"], "hi": si["hi"],
                     f"SR0（N={n_mid}）": d_mid["SR0"], f"DSR（N={n_mid}，期中）": d_mid["DSR"],
                     f"SR0（N={n_all}）": d_all["SR0"], f"DSR（N={n_all}，期末）": d_all["DSR"],
                     f"DSR（N={n_all + N_PRIOR}，含事前探索）": d_pri["DSR"],
                     "最短紀錄（年）": min_track_record(si["SR"]), "日數": si["n_days"]})
    return pd.DataFrame(rows)


def headline(inf, n_all):
    ic = pd.read_csv(R1 / "07_ic.csv", encoding="utf-8-sig").set_index("模型｜期間")
    vm = pd.read_csv(R1 / "05_val_main.csv", encoding="utf-8-sig").set_index("策略")
    hm = pd.read_csv(R1 / "07_ho_main.csv", encoding="utf-8-sig").set_index("策略")
    i7 = pd.read_csv(R1 / "07_inference.csv", encoding="utf-8-sig")
    kv = lambda n: pd.read_csv(R1 / f"{n}.csv", encoding="utf-8-sig", index_col=0)["值"]
    vbe, hbe = kv("05_val_breakeven"), kv("07_ho_breakeven")
    vov = pd.read_csv(R1 / "05_val_overlay.csv", encoding="utf-8-sig")
    hov = pd.read_csv(R1 / "07_ho_overlay.csv", encoding="utf-8-sig")
    iv, ih = inf.iloc[0], inf.iloc[1]
    dcol = f"DSR（N={n_all}，期末）"

    def icc(k):
        x = ic.loc[k]
        return f"{x.IC:.3f} [{x.lo:.3f}, {x.hi:.3f}]；正 fold {x['正 IC fold 比例']:.0%}"

    def port(m, i):
        g = m.loc["lgbm（毛）"]; n = m.loc["lgbm（淨）"]
        return (f"毛 {g.Sharpe:.2f} [{i['毛 lo']:.2f}, {i['毛 hi']:.2f}]；淨 {n.Sharpe:.2f} [{i['lo']:.2f}, {i['hi']:.2f}]；"
                f"MDD {n.MDD:.0%}；換手 {n['年換手(雙向)']:.1f}×")

    def ov(t):
        r = t[t.iloc[:, 0].astype(str).str.contains("波動目標")].iloc[0]
        return f"波動目標：淨 {r.Sharpe:.2f}，MDD {r.MDD:.0%}"

    rows = [
        ("訊號", "部署 LightGBM 每日 IC [NW 95% CI]", icc("lgbm｜驗證"), icc("lgbm｜holdout"),
         f"非 ML 規則：驗證 {ic.loc['rule｜驗證'].IC:.3f}、holdout {ic.loc['rule｜holdout'].IC:.3f} [{ic.loc['rule｜holdout'].lo:.3f}, {ic.loc['rule｜holdout'].hi:.3f}]"),
        ("投組", "Sharpe [CI]、MDD、年換手（雙向）", port(vm, i7.iloc[0]), port(hm, i7.iloc[1]),
         f"0050：驗證 {vm.loc['0050'].Sharpe:.2f}（MDD {vm.loc['0050'].MDD:.0%}）、holdout {hm.loc['0050'].Sharpe:.2f}（MDD {hm.loc['0050'].MDD:.0%}）；"
         f"池等權：{vm.loc['可投資池等權'].Sharpe:.2f}／{hm.loc['可投資池等權'].Sharpe:.2f}；"
         f"非 ML 規則（淨）：{vm.loc['rule（淨）'].Sharpe:.2f}／{hm.loc['rule（淨）'].Sharpe:.2f}"),
        ("成本", "假設成本下淨 Sharpe；兩平成本 bp／邊（對零／對 0050）",
         f"{vm.loc['lgbm（淨）'].Sharpe:.2f}；{float(vbe['兩平成本_bp_對零']):.0f}／{float(vbe['兩平成本_bp_對0050']):.0f}",
         f"{hm.loc['lgbm（淨）'].Sharpe:.2f}；{float(hbe['兩平成本_bp_對零']):.0f}／{float(hbe['兩平成本_bp_對0050']):.0f}（負值：毛報酬已輸 0050）",
         "假設成本 39.25 bp／邊（手續費 14.25 + 半價差 10，賣出加稅 30）"),
        ("風險覆蓋", "有覆蓋時淨 Sharpe 與 MDD", ov(vov), ov(hov), "—"),
        ("推論", f"Deflated Sharpe（N = {n_all}）、最短紀錄（年）", f"{iv[dcol]:.2f}；{iv['最短紀錄（年）']:.1f}",
         f"{ih[dcol]:.2f}；{ih['最短紀錄（年）']:.1f}", "通過門檻 0.95"),
    ]
    return pd.DataFrame(rows, columns=["階段", "指標", "驗證（2012-01 ~ 2024-10）", "holdout（2024-11 ~ 2026-10，期中執行一次）", "基準"])


def changes():
    rd = lambda n: pd.read_csv(OUT2 / f"{n}.csv", encoding="utf-8-sig")
    bt, ea, eb = rd("23_backtest").set_index("策略"), rd("26_explore_A").set_index("策略"), rd("26_explore_B").set_index("策略")
    cc, mb = rd("27_cluster_cap").set_index("策略"), rd("32_model_backtest").set_index("模型")
    eb2, bb, bt2 = rd("33_ensemble_backtest").set_index("模型"), rd("34_beta_backtest").set_index("模型"), rd("35_beta_target").set_index("設計")
    mic, eic = rd("32_model_ic").set_index(rd("32_model_ic").columns[0]), rd("33_ensemble_ic").set_index(rd("33_ensemble_ic").columns[0])
    pa = "Sharpe（4 相位平均）"
    g = lambda s, k: s[k] if k in s and pd.notna(s[k]) else np.nan
    R = [
        ("族群", "v2 主規則：強勢族群 × 落後股", bt.loc["rule_kmeans30"], "L1–L4 四層關卡", "FAIL（族群動能不存在）"),
        ("族群", "A：20 日族群動能", ea.loc["A_cluster_momentum"], "探索性", "不採用"),
        ("族群", "B：120 日族群動能、60 日調整", eb.loc["B_long_cluster_momentum"], "探索性", "不採用"),
        ("族群", "C：LightGBM＋每群最多 3 檔", cc.loc["C_cap3（主設定）"], "相位平均 Sharpe 不降 > 0.05 且波動、回撤較低", "FAIL（波動未降）"),
        ("模型", "隨機森林", mb.loc["隨機森林（新）"], "ΔIC vs LightGBM 的 CI 下界 > 0", "FAIL（+0.001，不顯著）"),
        ("模型", "神經網路 MLP", mb.loc["神經網路 MLP（新）"], "同上", "FAIL"),
        ("模型", "單一低波動因子 −vol60", mb.loc["單一低波動因子 −vol60（新）"], "對照：是否只有低波動", "LightGBM 的 72%（< 80%）"),
        ("模型", "集成 LightGBM＋RF＋MLP", eb2.loc["集成：LightGBM＋隨機森林＋MLP（主設定）"], "同上", "IC PASS（+0.005），回測不一致"),
        ("標籤", "beta 調整標籤 ex20", bb.loc["LightGBM＋beta 調整標籤（新）"], "權值股多頭月少落後 0050（t > 1.96）", "FAIL（t −0.13）"),
        ("投組", "BT1 分數對 beta 中性化", bt2.loc["BT1 分數對 beta 中性化（選股層級）"], "同上", "FAIL（t −1.19）"),
        ("投組", "BT2 核心 0050＋衛星", bt2.loc["BT2 核心 0050 + 衛星策略，beta 目標 1"], "同上＋Sharpe 護欄", "主檢定 PASS、護欄 FAIL"),
    ]
    out = pd.DataFrame([{"類別": c, "嘗試": n, "淨 Sharpe": s["Sharpe"], "淨 Sharpe（4 相位平均）": g(s, pa),
                         "毛 Sharpe": g(s, "毛 Sharpe"), "MDD": s["MDD"], "事先標準": crit, "判定": dec} for c, n, s, crit, dec in R])
    ref = mb.loc["LightGBM（期中部署）"]
    out = pd.concat([pd.DataFrame([{"類別": "期中", "嘗試": "期中部署 LightGBM（凍結）", "淨 Sharpe": ref.Sharpe, "淨 Sharpe（4 相位平均）": ref[pa],
                                    "毛 Sharpe": ref["毛 Sharpe"], "MDD": ref.MDD, "事先標準": "—", "判定": "維持部署"}]), out], ignore_index=True)
    return out, float(mb.loc["0050"].Sharpe), float(mb.loc["可投資池等權"].Sharpe)


def figure(ch, z, ew):
    d = ch.iloc[::-1].reset_index(drop=True)
    col = {"期中": "#1c7ed6", "族群": "#adb5bd", "模型": "#74c0fc", "標籤": "#ffa94d", "投組": "#b197fc"}
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    y = np.arange(len(d))
    ax.barh(y + 0.18, d["毛 Sharpe"].fillna(0), 0.34, color="#e9ecef", edgecolor="#ced4da", label="成本前（毛）")
    ax.barh(y - 0.18, d["淨 Sharpe"], 0.34, color=[col[c] for c in d["類別"]], label="扣成本（淨，相位 0）")
    for i, r in d.iterrows():
        ax.text(max(r["淨 Sharpe"], 0) + 0.02, i - 0.18, f"{r['淨 Sharpe']:.2f}", va="center", fontsize=7.5)
    ax.axvline(z, color="#e03131", ls="--", lw=1); ax.text(z + 0.01, -1.0, f"0050 {z:.2f}", color="#e03131", fontsize=8, ha="left")
    ax.axvline(ew, color="#868e96", ls=":", lw=1); ax.text(ew - 0.01, -1.0, f"池等權 {ew:.2f}", color="#495057", fontsize=8, ha="right")
    ax.set_yticks(y); ax.set_yticklabels([f"[{c}] {n}".replace("−", "-") for c, n in zip(d["類別"], d["嘗試"])], fontsize=8)
    ax.set_xlabel("驗證期 Sharpe（2012-01 ~ 2024-10）"); ax.set_ylim(-1.4, len(d) - 0.4)
    ax.set_title("期中之後 11 項嘗試：只有集成的 IC 小幅顯著提升，沒有一項被採用", fontsize=10.5)
    ax.legend(fontsize=8, loc="lower right", framealpha=1); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG2 / "36_changes.png", dpi=170); plt.close(fig)


def main():
    t, n_mid, n_all, var_mid, var_sr, n_sr = trials()
    inf = inference(n_mid, n_all, var_mid, var_sr)
    head = headline(inf, n_all)
    ch, z, ew = changes()
    save2(t, "36_trials"); save2(inf, "36_inference"); save2(head, "36_headline"); save2(ch, "36_changes")
    figure(ch, z, ew)
    ih = inf.iloc[1]
    log_run2("36_final", {"N_mid": n_mid, "N_all": n_all, "var_SR_mid": var_mid, "var_SR_all": var_sr, "n_sharpe_rows": n_sr, "source": "cached 07_ho_backtest.pkl"},
             {"holdout_DSR_Nall": ih[f"DSR（N={n_all}，期末）"], "val_DSR_Nall": inf.iloc[0][f"DSR（N={n_all}，期末）"]},
             decision="reporting only (no new trial, no holdout read)", window="2012-01-02~2026-10-30 (cached returns)")
    print(f"var_SR mid {var_mid:.4f}  all {var_sr:.4f}  (n={n_sr})"); print(t.to_string(index=False)); print(inf.round(3).to_string(index=False)); print(ch.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
