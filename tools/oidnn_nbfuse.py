"""OIDNN + naive Bayes（oid3 的習慣統計）合併認人：S = log_softmax(NN) + w · S_NB，用留出盤挑 w。

NB 跟 oid3 同一套（open=1、opp=2、own=2、pat=1、copen=1、hd=1、len=1，Jelinek-Mercer λ=0.8），
但 token 用 oidnn_prep 的 hash 桶（2^21，碰撞很少），統計表只用訓練列（不含留出盤、不含驗證題盤）。
NN 從存好的 checkpoint 重算 logits。輸出格式同 oidnn_train.py（名單 100 / 70 / 50 / 25%）。

    python oidnn_nbfuse.py --prep prepf --ckpt out/bag.pth --mode bag --db 192 --tag bagnb
"""
import argparse
import os
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from oidnn_train2 import NB, TEMPS, Data, Net, evaluate, logits_of

W = np.array([1, 2, 2, 1, 1, 1, 1, 0, 0, 0], float)   # oid2.FAMS 順序：open opp own pat copen hd len line patph rel2
LAM = 0.8


def nb_table(ptr, idx, fam, rows, y, P):
    st, ln = ptr[rows], ptr[rows + 1] - ptr[rows]
    g = np.repeat(st - np.r_[0, np.cumsum(ln)[:-1]], ln) + np.arange(ln.sum())
    pl = np.repeat(y, ln).astype(np.int64)
    b = idx[g].astype(np.int64)
    f = fam[g].astype(np.int64)
    bf = np.zeros(NB, np.int64)
    bf[b] = f
    key, c = np.unique((pl << 21) | b, return_counts=True)
    pl, b = key >> 21, key & (NB - 1)
    c = c.astype(np.float64)
    tot = np.bincount(b, weights=c, minlength=NB)
    totf = np.bincount(bf, weights=tot, minlength=10)
    pg = tot / np.maximum(totf[bf], 1)
    Njf = np.bincount(pl * 10 + bf[b], weights=c, minlength=P * 10).reshape(P, 10)
    val = W[bf[b]] * np.log1p(LAM * c / ((1 - LAM) * Njf[pl, bf[b]] * pg[b]))
    return sp.csr_matrix((val, (b, pl)), shape=(NB, P))


def nb_scores(ptr, idx, rows, L, bs=4000):
    out = []
    for s in range(0, len(rows), bs):
        r = rows[s:s + bs]
        st, ln = ptr[r], ptr[r + 1] - ptr[r]
        g = np.repeat(st - np.r_[0, np.cumsum(ln)[:-1]], ln) + np.arange(ln.sum())
        Q = sp.csr_matrix((np.ones(len(g)), (np.repeat(np.arange(len(r)), ln), idx[g])), shape=(len(r), NB))
        out.append((Q @ L).toarray().astype(np.float32))
    return np.concatenate(out)


def write_feats(Lq, meta, tag, out, prank, t0):
    P = len(prank)
    qkeys, qown, qsrc = meta["qkeys"], meta["qown"], meta["qsrc"]
    onehot = np.eye(10, dtype=np.float32)[prank]
    v = qown >= 0
    Lq[np.flatnonzero(v), qown[v]] = -np.inf
    for frac in (1.0, 0.7, 0.5, 0.25):
        keep = np.random.default_rng(7).random(P) < frac if frac < 1 else np.ones(P, bool)
        S = Lq.copy()
        S[:, ~keep] = -np.inf
        S -= S.max(1, keepdims=True)
        srt = np.partition(S, -2, 1)[:, -2:]
        marg = (srt.max(1) - srt.min(1)).astype(np.float32)
        post = np.zeros((len(S), len(TEMPS), 10), np.float32)
        pmax = np.zeros((len(S), len(TEMPS)), np.float32)
        for ti, T in enumerate(TEMPS):
            pp = np.exp(S / T)
            z = pp.sum(1, keepdims=True)
            post[:, ti] = (pp @ onehot) / z
            pmax[:, ti] = pp.max(1) / z[:, 0]
        for src in np.unique(qsrc):
            m = qsrc == src
            nm = os.path.join(out, f"oidnn_{tag}_{src.replace('_features', '')}_k{int(frac * 100)}.npz")
            np.savez_compressed(nm, keys=qkeys[m], post=post[m], pmax=pmax[m], margin=marg[m], temps=np.array(TEMPS))
        print(f"  輸出名單 {frac:.0%}（{time.time() - t0:.0f} 秒）", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="prepf")
    ap.add_argument("--ckpt", default="out/bag.pth")
    ap.add_argument("--mode", default="bag")
    ap.add_argument("--db", type=int, default=192)
    ap.add_argument("--tag", default="bagnb")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda")
    meta = np.load(os.path.join(a.prep, "meta.npz"))
    prank, label, split = meta["prank"], meta["label"], meta["split"]
    P = len(prank)
    tz = np.load(os.path.join(a.prep, "train.npz"))
    use = tz["rows"]
    y_all = label[use]
    sp_ = split[use]
    tr_rows, ho_rows = np.flatnonzero(sp_ == 0), np.flatnonzero(sp_ == 1)
    L = nb_table(tz["ptr"], tz["idx"], tz["fam"], tr_rows, y_all[tr_rows], P)
    print(f"NB 統計表完成（{time.time() - t0:.0f} 秒）", flush=True)
    Snb_h = nb_scores(tz["ptr"], tz["idx"], ho_rows, L)
    model = Net(P, a.mode, db=a.db).to(dev)
    model.load_state_dict(torch.load(a.ckpt, map_location=dev))
    data = Data(os.path.join(a.prep, "train.npz"), dev, a.mode)
    Lh = F.log_softmax(logits_of(model, data, ho_rows), 1).numpy()
    yh = torch.from_numpy(y_all[ho_rows])
    best, bw = -1, 0.0
    for w in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, None):
        S = Snb_h if w is None else Lh + w * Snb_h
        r = evaluate(torch.from_numpy(S), yh)
        nm = "只用 NB" if w is None else f"w={w}"
        print(f"[留出] {nm}：第一名 {r['top1']:.3f}、前 10 {r['top10']:.3f}；90% 涵蓋 pmax {r['cov90_pmax']:.3f} / margin {r['cov90_margin']:.3f}；"
              f"95% 涵蓋 pmax {r['cov95_pmax']:.3f}", flush=True)
        if w is not None and r["cov90_pmax"] > best:
            best, bw = r["cov90_pmax"], w
    print(f"選 w = {bw}（90% 涵蓋 {best:.3f}）", flush=True)
    del data
    torch.cuda.empty_cache()
    qz = np.load(os.path.join(a.prep, "query.npz"))
    qd = Data(os.path.join(a.prep, "query.npz"), dev, a.mode)
    Lq = F.log_softmax(logits_of(model, qd, np.arange(qd.n)), 1).numpy()
    Lq += bw * nb_scores(qz["ptr"], qz["idx"], np.arange(qd.n), L)
    write_feats(Lq, meta, a.tag, a.out, prank, t0)
    print(f"完成 →（{(time.time() - t0) / 60:.0f} 分）", flush=True)


if __name__ == "__main__":
    main()
