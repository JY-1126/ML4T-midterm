"""v2 族群：分群、族群訊號、兩階段選股分數（定義見 setup_v2.yaml，這裡不做任何依結果的調整）。

分群（每 20 個交易日、只用當天以前 120 日）
  kmeans   去市場化日報酬 → 每檔標準化 → PCA 10 維 → 單位長度 → K-means（k 預設 30）
  louvain  v1 的 10 檔同伴連成無向圖 → Louvain 社群（敏感度分析用）
  成員品質 fit = 與同群其他成員等權平均的 120 日相關；fit < 0.20 為「無族群」；有族群成員 < 5 檔的群當天不用
族群訊號（t 日收盤前資訊；成員用最近一次重分）
  clu_ret20 / clu_ret60 / clu_breadth20：同群成員（排除本股）的等權平均
  gap20 = clu_ret20 − ret20；in_clu_rank20 = 本股 ret20 在同群成員中的百分位；cmean20 = 群平均（不排除本股）
"""
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from src.features import peers
from src.panel import Data


WIN, EVERY, NPC, SEED = 120, 20, 10, 42
FIT_MIN, MIN_SIZE = 0.20, 5
K_MAIN = 30
N_STRONG, CAP = 5, 5


def residual_returns(d: Data) -> pd.DataFrame:
    r = d.close.pct_change(fill_method=None)
    return r.sub(d.bench.tri.pct_change(), axis=0)


def _window(E: np.ndarray, U: np.ndarray, u: int):
    W = E[u - WIN + 1:u + 1]
    ok = np.isfinite(W).sum(0) >= int(WIN * 0.8)
    cand = np.flatnonzero(U[u] & ok)
    X = W[:, cand]
    X = np.nan_to_num(X - np.nanmean(X, 0))
    X /= np.linalg.norm(X, axis=0) + 1e-12
    return cand, X


def fit_scores(X: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """每檔與同群其他成員等權平均的相關係數（X 的欄已去平均、單位長度）。"""
    fit = np.full(len(lab), np.nan)
    for g in np.unique(lab):
        idx = np.flatnonzero(lab == g)
        if len(idx) < 2:
            continue
        loo = X[:, idx].sum(1, keepdims=True) - X[:, idx]
        fit[idx] = (X[:, idx] * loo).sum(0) / (np.linalg.norm(loo, axis=0) + 1e-12)
    return fit


def cluster_all(d: Data, method: str = "kmeans", k: int = K_MAIN) -> dict:
    """回傳 {重分列 u: (cand 欄索引, 群標籤, fit)}。"""
    E = residual_returns(d).values
    U = d.univ.values
    P = peers(d, residual_returns(d)) if method == "louvain" else None
    out = {}
    for u in range(WIN, len(d.dates), EVERY):
        cand, X = _window(E, U, u)
        if len(cand) < 3 * k:
            continue
        if method == "kmeans":
            Z = PCA(n_components=NPC, random_state=SEED).fit_transform(X.T)
            Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
            lab = KMeans(k, n_init=10, random_state=SEED).fit_predict(Z)
        elif method == "louvain":
            if u not in P:
                continue
            pc, pidx, _ = P[u]
            G = nx.Graph()
            G.add_nodes_from(pc)
            G.add_edges_from((a, b) for a, row in zip(pc, pidx) for b in row)
            comm = nx.community.louvain_communities(G, resolution=1.0, seed=SEED)
            m = {s: g for g, cs in enumerate(comm) for s in cs}
            keep = np.array([s in m for s in cand])
            cand, X = cand[keep], X[:, keep]
            lab = np.array([m[s] for s in cand])
        else:
            raise ValueError(method)
        out[u] = (cand, lab.astype(int), fit_scores(X, lab))
    return out


def shuffle_labels(CL: dict, rng: np.random.Generator) -> dict:
    """安慰劑：每個重分日在有族群成員之間打亂群標籤（群大小不變）；無族群股票不動。"""
    out = {}
    for u, (cand, lab, fit) in CL.items():
        lab = lab.copy()
        mem = np.flatnonzero(fit >= FIT_MIN)
        lab[mem] = rng.permutation(lab[mem])
        out[u] = (cand, lab, fit)
    return out


def signals(d: Data, CL: dict, ret: dict | None = None) -> dict:
    """族群訊號的 T×N 陣列。ret = {5/20/60: 報酬寬表}（可傳入以重複使用）。"""
    c = d.close
    if ret is None:
        ret = {h: (c / c.shift(h) - 1).values for h in (20, 60)}
    R20, R60 = ret[20], ret[60]
    UNIV = d.univ.values
    T, N = c.shape
    keys = ("clu_id", "member", "fit", "valid", "cmean20", "clu_ret20", "clu_ret60", "clu_breadth20", "gap20",
            "in_clu_rank20")
    S = {k: np.full((T, N), np.nan) for k in keys}
    ups = sorted(CL)
    for a, u in enumerate(ups):
        cand, lab, fit = CL[u]
        K = lab.max() + 1
        mem0 = fit >= FIT_MIN
        for t in range(u, ups[a + 1] if a + 1 < len(ups) else T):
            el = UNIV[t, cand]
            r20, r60 = R20[t, cand], R60[t, cand]
            m = mem0 & el & np.isfinite(r20)
            cnt = np.bincount(lab[m], minlength=K).astype(float)
            s20 = np.bincount(lab[m], r20[m], minlength=K)
            m60 = m & np.isfinite(r60)
            c60 = np.bincount(lab[m60], minlength=K).astype(float)
            s60 = np.bincount(lab[m60], r60[m60], minlength=K)
            up = np.bincount(lab[m], (r20[m] > 0).astype(float), minlength=K)
            g = lab
            own = m.astype(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                loo20 = (s20[g] - np.where(m, r20, 0)) / (cnt[g] - own)
                loo60 = (s60[g] - np.where(m60, r60, 0)) / (c60[g] - m60)
                br = (up[g] - np.where(m, (r20 > 0), 0)) / (cnt[g] - own)
                cmean = s20[g] / cnt[g]
            valid = cnt[g] >= MIN_SIZE
            row = {"clu_id": g, "member": m, "fit": fit, "valid": valid, "cmean20": cmean,
                   "clu_ret20": loo20, "clu_ret60": loo60, "clu_breadth20": br, "gap20": loo20 - r20}
            for k, v in row.items():
                vv = np.asarray(v, dtype=float)
                if k not in ("clu_id", "fit"):
                    vv = np.where(el, vv, np.nan)
                if k in ("cmean20", "clu_ret20", "clu_ret60", "clu_breadth20", "gap20"):
                    vv = np.where(valid & el, vv, np.nan)
                S[k][t, cand] = vv
            # 群內排名（只在有族群成員之間）
            idx = np.flatnonzero(m & valid)
            if len(idx):
                rk = pd.Series(r20[idx]).groupby(lab[idx]).rank(pct=True).values
                S["in_clu_rank20"][t, cand[idx]] = rk
    return S


def two_stage_scores(d: Data, S: dict, order: np.ndarray, ret60: np.ndarray,
                     n_strong: int = N_STRONG, cap: int = CAP) -> np.ndarray:
    """兩階段分數（setup_v2 score_encoding）：order 是第二階段的排序變數（規則版 = gap20，ML 版 = 模型分數）。"""
    UNIV = d.univ.values
    T, N = UNIV.shape
    out = np.full((T, N), np.nan)
    with np.errstate(invalid="ignore"):
        r60_rank = pd.DataFrame(np.where(UNIV, ret60, np.nan)).rank(axis=1, pct=True).values
        o_rank = pd.DataFrame(np.where(UNIV, order, np.nan)).rank(axis=1, pct=True).values
    for t in range(T):
        el = UNIV[t]
        if not el.any():
            continue
        sc = np.where(el, np.nan_to_num(o_rank[t], nan=-1.0) - 2, np.nan)
        cid, cm = S["clu_id"][t], S["cmean20"][t]
        ok = el & np.isfinite(cm) & (S["valid"][t] == 1)
        if ok.any():
            cl = pd.Series(cm[ok], index=cid[ok].astype(int)).groupby(level=0).first()
            strong = cl.sort_values(ascending=False, kind="stable").index[:n_strong]
            cand = ok & (S["member"][t] == 1) & np.isin(cid, strong) & (r60_rank[t] >= 0.10) & np.isfinite(o_rank[t])
            j = np.flatnonzero(cand)
            if len(j):
                top = pd.Series(o_rank[t, j]).groupby(cid[j].astype(int)).rank(ascending=False, method="first").values <= cap
                sc[j] = o_rank[t, j] + np.where(top, 2.0, 1.0)
        out[t] = sc
    return out


def forward20(d: Data) -> np.ndarray:
    from src.panel import exit_open
    eo = exit_open(d)
    return (eo.shift(-21) / eo.shift(-1) - 1).values
