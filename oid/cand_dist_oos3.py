"""H12 延伸：讓先盤（HD 恰好 = 1，測試只有這種）的候選人專屬配對分布，折外對數概似。
oppid.npz 的 typ 把讓 2–9 子也算進去，這裡用訓練檔的 HD 分開（存 work/oid_r8/hd_rows.npy 給之後用）。
基準 0b：該盤型自己的段位對段位表 + μ_p 平移（μ_p 用不讓子 T=2 ≥0.9 的盤估，跟現行管線一樣）。

    python oid/cand_dist_oos3.py   → work/oid_r8/cand_dist_oos3.txt
"""
import glob
import os

import numpy as np
import pandas as pd

OUT = "work/oid_r8"
log = open(f"{OUT}/cand_dist_oos3.txt", "w", encoding="utf-8")


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + "\n")


if os.path.exists(f"{OUT}/hd_rows.npy"):
    hd = np.load(f"{OUT}/hd_rows.npy")
else:
    parts = []
    for f in sorted(glob.glob("data/training/train_*.csv")):
        d = pd.read_csv(f, usecols=["sgf_content"], dtype=str)
        parts.append(d["sgf_content"].str.slice(0, 40).str.extract(r"HD\[(\d+)\]")[0].fillna("0").astype(np.int8).to_numpy())
    hd = np.concatenate(parts)
    np.save(f"{OUT}/hd_rows.npy", hd)
z = np.load("results/oidnn/oppid.npz")
pm, typ = z["pmax"], z["typ"]
assert len(hd) == len(typ) and ((hd > 0) == (typ > 0)).all(), "HD 跟 oppid 的 typ 對不上"
P("訓練棋 HD 分布：", {int(k): int(v) for k, v in zip(*np.unique(hd, return_counts=True))})
top1, own = z["top1"].astype(np.int64), z["owner"].astype(np.int64)
ro, rc = z["owner_rank"].astype(np.int64), z["cand_rank"].astype(np.int64)
NP = int(max(top1.max(), own.max())) + 1
rng = np.random.default_rng(0)
half = rng.integers(0, 2, NP)[own]
mu_mask = (pm[:, 1] >= 0.9) & (typ == 0)


def run(c, est_mask, ev_mask, tag):
    out = {}
    for a in (0, 1):
        tr_mu = mu_mask & (half == a)
        tr_t = ev_mask & (half == a)             # 段位對段位表：該盤型、T=2 ≥0.9
        tr_h = est_mask & (half == a)
        te = ev_mask & (half != a)
        T = np.full((10, 10), 0.5)
        np.add.at(T, (rc[tr_t], ro[tr_t]), 1)
        P0 = T / T.sum(1, keepdims=True)
        d = (ro[tr_mu] - rc[tr_mu]).astype(float)
        popm = np.array([d[rc[tr_mu] == r].mean() if (rc[tr_mu] == r).any() else 0 for r in range(10)])
        Sp = np.bincount(top1[tr_mu], d - popm[rc[tr_mu]], NP)
        Np_ = np.bincount(top1[tr_mu], minlength=NP).astype(float)
        lab = np.zeros(NP, int)
        lab[top1] = rc
        e = np.clip(lab + Sp / (Np_ + 5), 0, 9)
        lo = np.floor(e).astype(int)
        hi = np.minimum(lo + 1, 9)
        fr = (e - lo)[:, None]
        P0b = (1 - fr) * P0[lo] + fr * P0[hi]
        C = np.zeros((NP, 10))
        np.add.at(C, (top1[tr_h], ro[tr_h]), 1)
        base = np.log(P0b[top1[te], ro[te]])
        out.setdefault("表（不平移）", []).append(np.log(P0[rc[te], ro[te]]) - base)
        for kap in (5, 10, 20, 50, 100):
            P1 = (C + kap * P0b) / (C.sum(1, keepdims=True) + kap)
            out.setdefault(f"κ={kap}", []).append(np.log(P1[top1[te], ro[te]]) - base)
        out.setdefault("own", []).append(own[te])
    o = np.concatenate(out.pop("own"))
    u, inv = np.unique(o, return_inverse=True)
    P(f"{tag}（估計盤 {est_mask.sum():,}、評估 {len(o):,} 盤）")
    for kap, v in out.items():
        v = np.concatenate(v)
        s, cn = np.bincount(inv, v), np.bincount(inv)
        bs = [(lambda i: s[i].sum() / cn[i].sum())(rng.integers(0, len(u), len(u))) for _ in range(400)]
        P(f"   {kap:8s} 比 0b {v.mean():+.4f}  90% [{np.percentile(bs, 5):+.4f}, {np.percentile(bs, 95):+.4f}]")


for c, cn in ((1, "讓先（HD=1）本人黑"), (2, "讓先（HD=1）本人白")):
    P(f"\n== {cn} ==")
    ev = (pm[:, 1] >= 0.9) & (typ == c) & (hd == 1)
    run(c, ev, ev, "直方圖用 T=2 ≥0.9")
    run(c, (pm[:, 0] >= 0.9) & (typ == c) & (hd == 1), ev, "直方圖用 T=1 ≥0.9")
    # 混用不讓子的盤當直方圖（平移到該盤型的平均）不做；只看該盤型自己的資料夠不夠
log.close()
