"""v2 第 1 層：分出來的是不是真的族群（驗證期 2012-01 ~ 2024-10）。

主版本 kmeans k=30；敏感度 kmeans k=20、k=50、louvain。分群結果快取到 results/cache/v2/clusters_*.pkl。
指標：群內 vs 群間平均相關、相鄰重分的 ARI（共同成員）、群大小、無族群比例、
      代碼前兩碼粗略產業的純度（與隨機打亂群標籤的純度比較；只用來描述，不進模型）。
用法：python -m src.v2.s21_groups
"""
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from src.config import DATA, VAL_END, VAL_START
from src.panel import load
from src.v2.clusters import FIT_MIN, K_MAIN, MIN_SIZE, _window, cluster_all, residual_returns
from src.v2.common import CACHE2, ledger2, log_run2, save2

warnings.simplefilter("ignore")
VARIANTS = {"kmeans30": ("kmeans", K_MAIN), "kmeans20": ("kmeans", 20), "kmeans50": ("kmeans", 50),
            "louvain": ("louvain", 0)}
ELEC = {f"{x}" for x in [23, 24, 30, 31, 32, 33, 34, 35, 36, 37, 49, 52, 53, 54, 61, 62, 64, 66, 80, 81, 82]}
SECTOR = {"11": "水泥", "12": "食品", "13": "塑膠", "14": "紡織", "44": "紡織", "15": "電機機械", "45": "電機機械",
          "16": "電器電纜", "17": "化學生技", "47": "化學", "18": "玻璃陶瓷", "19": "造紙", "20": "鋼鐵", "21": "橡膠",
          "22": "汽車", "25": "營建", "55": "營建", "26": "航運", "56": "航運", "27": "觀光", "57": "觀光",
          "28": "金融", "58": "金融", "60": "金融", "29": "貿易百貨", "59": "貿易百貨", "41": "生技醫療",
          "65": "生技醫療"}


def sector(code: str) -> str:
    p = str(code)[:2]
    return "電子" if p in ELEC else SECTOR.get(p, "其他")


def stock_names() -> pd.Series:
    m = pd.read_csv(DATA / "meta.csv", dtype={"stock_id": str}).set_index("stock_id").name
    dl = pd.read_csv(DATA / "raw" / "delisted_list.csv", dtype={"stock_id": str}).drop_duplicates("stock_id", keep="last")
    m = m.fillna(dl.set_index("stock_id").stock_name)
    return m.where(m.notna(), m.index.to_series())


def get_clusters(d, name: str) -> dict:
    f = CACHE2 / f"clusters_{name}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    m, k = VARIANTS[name]
    CL = cluster_all(d, m, k)
    f.write_bytes(pickle.dumps(CL))
    return CL


def purity(lab: np.ndarray, sec: np.ndarray) -> float:
    s = pd.crosstab(lab, sec)
    return float(s.max(1).sum() / s.values.sum())


def layer1(d, CL: dict, names: pd.Series, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    E = residual_returns(d).values
    U = d.univ.values
    ups = [u for u in sorted(CL) if VAL_START <= d.dates[u] <= VAL_END]
    sec_all = np.array([sector(s) for s in d.stocks])
    rows, prev = [], None
    for u in ups:
        cand, lab, fit = CL[u]
        c2, X = _window(E, U, u)
        assert np.array_equal(c2[np.isin(c2, cand)], cand)
        X = X[:, np.isin(c2, cand)]
        mem = fit >= FIT_MIN
        sizes = np.bincount(lab[mem])
        ok = mem & (sizes[lab] >= MIN_SIZE)
        Xm, lm = X[:, ok], lab[ok]
        Cm = Xm.T @ Xm
        same = lm[:, None] == lm[None, :]
        np.fill_diagonal(same, False)
        off = ~np.eye(len(lm), dtype=bool)
        w, b = Cm[same].mean(), Cm[off & ~same].mean()
        sec = sec_all[cand[ok]]
        pur = purity(lm, sec)
        pur_rand = np.mean([purity(rng.permutation(lm), sec) for _ in range(20)])
        ari = np.nan
        if prev is not None:
            pc, pl = prev
            common, ia, ib = np.intersect1d(pc, cand[ok], return_indices=True)
            if len(common) > 50:
                ari = adjusted_rand_score(pl[ia], lm[ib])
        prev = (cand[ok], lm)
        rows.append({"date": d.dates[u].date(), "股票數": len(cand), "有族群比例": mem.mean(),
                     "可用群數": int((sizes >= MIN_SIZE).sum()), "群大小中位數": float(np.median(sizes[sizes >= MIN_SIZE])),
                     "群內平均相關": w, "群間平均相關": b, "群內/群間": w / b if b > 0 else np.inf,
                     "ARI(前次)": ari, "產業純度": pur, "產業純度(隨機)": pur_rand})
    per = pd.DataFrame(rows)
    return per, per.drop(columns="date").median().to_frame("中位數").T


def examples(d, CL: dict, names: pd.Series, when: str) -> pd.DataFrame:
    """某個重分日每群的大小、粗略產業組成、成交金額最大的 6 檔。"""
    ups = np.array(sorted(CL))
    u = ups[np.searchsorted(d.dates[ups], pd.Timestamp(when), side="right") - 1]
    cand, lab, fit = CL[u]
    mem = fit >= FIT_MIN
    adv = d.adv20.iloc[u].values
    rows = []
    for g in np.unique(lab[mem]):
        j = cand[mem & (lab == g)]
        if len(j) < MIN_SIZE:
            continue
        sec = pd.Series([sector(s) for s in d.stocks[j]]).value_counts()
        top = j[np.argsort(-np.nan_to_num(adv[j]))][:6]
        rows.append({"重分日": d.dates[u].date(), "群": int(g), "檔數": len(j),
                     "主要產業(代碼粗分)": f"{sec.index[0]} {sec.iloc[0] / len(j):.0%}",
                     "成交金額前 6 檔": "、".join(names.get(s, s) for s in d.stocks[top])})
    return pd.DataFrame(rows).sort_values("檔數", ascending=False)


def main():
    d = load(VAL_END)
    names = stock_names()
    rng = np.random.default_rng(42)
    summ = []
    for name in VARIANTS:
        CL = get_clusters(d, name)
        per, med = layer1(d, CL, names, rng)
        save2(per, f"21_L1_{name}_by_date")
        med.insert(0, "版本", name)
        summ.append(med)
        print(name, med.round(3).to_string(index=False))
    summ = pd.concat(summ, ignore_index=True)
    save2(summ, "21_L1_summary")
    CL = get_clusters(d, "kmeans30")
    ex = pd.concat([examples(d, CL, names, w) for w in ("2016-06-30", "2021-06-30", "2024-10-31")])
    save2(ex, "21_cluster_examples")

    m = summ.set_index("版本").loc["kmeans30"]
    ok = (m["群內/群間"] >= 2) and (m["ARI(前次)"] >= 0.30)
    run = log_run2("21_groups", {"variants": VARIANTS}, summ.set_index("版本").to_dict("index"),
                   "PASS" if ok else "FAIL", "L1: within/between >= 2 and median ARI >= 0.30")
    for v, r in summ.set_index("版本").iterrows():
        ledger2("v2 L1 groups", v, run, "clustering method / k", "within/between corr ratio (median)",
                r["群內/群間"], ("PASS" if ok else "FAIL") if v == "kmeans30" else "sensitivity",
                "within/between>=2 & ARI>=0.30", f"ARI={r['ARI(前次)']:.3f}; purity={r['產業純度']:.3f} vs random {r['產業純度(隨機)']:.3f}")
    print("L1", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
