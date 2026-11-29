"""第五輪（審查 2）：用存好的認人模型，輸出每個查詢盤的前 K 名候選人與分數，讓本機改「候選人 → 段位」的對應
（名單玩家的連續配對段位 μ_p，tools/oidnn_remap.py），不用重訓。

分數跟原本輸出的 oidnn_*.npz 同一套：S = log_softmax(NN) + w·NB，遮掉 owner 本人（qown）；u70L 另遮掉名單外 30%。
存 S 前 K 名（減掉每列最大值後）＋ 每個溫度的 logsumexp(S / T)，本機就能精確重算每個溫度的段位後驗。

    python oidnn_topk.py --prep prepl --which bagnbL     # 完整名單（測試盤、估 K）；bagL.pth、w = 0.1
    python oidnn_topk.py --prep prepl --which u70L       # 陌生玩家模擬（驗證盤）；u70L.pth 裡存 w、keep
輸出 out/topk_{which}.npz：qkeys, qsrc, qown, cand[n, K], s[n, K], lse[n, 5]
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from oidnn_nbfuse import nb_scores, nb_table
from oidnn_train2 import TEMPS, Data, Net, logits_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="prepl")
    ap.add_argument("--which", required=True, choices=["bagnbL", "u70L"])
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda")
    meta = np.load(os.path.join(a.prep, "meta.npz"))
    prank, label, split = meta["prank"], meta["label"], meta["split"]
    P = len(prank)
    tz = np.load(os.path.join(a.prep, "train.npz"))
    use = tz["rows"]
    y = label[use]
    sp_ = split[use]
    if a.which == "bagnbL":
        ck = torch.load(os.path.join(a.out, "bagL.pth"), map_location=dev)
        state, w, keep = ck, 0.1, np.ones(P, bool)
        tr_rows = np.flatnonzero(sp_ == 0)
    else:
        ck = torch.load(os.path.join(a.out, "u70L.pth"), map_location=dev)
        state, w, keep = ck["model"], ck["w"], ck["keep"]
        tr_rows = np.flatnonzero((sp_ == 0) & keep[y])
    print(f"{a.which}：w = {w}、名單 {keep.sum():,} 位、NB 訓練列 {len(tr_rows):,}", flush=True)
    model = Net(P, "bag", db=192).to(dev)
    model.load_state_dict(state)
    L = nb_table(tz["ptr"], tz["idx"], tz["fam"], tr_rows, y[tr_rows], P)
    print(f"NB 統計表完成（{time.time() - t0:.0f} 秒）", flush=True)
    qz = np.load(os.path.join(a.prep, "query.npz"))
    qd = Data(os.path.join(a.prep, "query.npz"), dev, "bag")
    n = qd.n
    qown = meta["qown"]
    cand = np.zeros((n, a.k), np.int32)
    sc = np.zeros((n, a.k), np.float32)
    lse = np.zeros((n, len(TEMPS)), np.float32)
    bs = 20000
    for s in range(0, n, bs):
        rows = np.arange(s, min(n, s + bs))
        S = F.log_softmax(logits_of(model, qd, rows), 1).numpy()
        S += w * nb_scores(qz["ptr"], qz["idx"], rows, L)
        v = qown[rows] >= 0
        S[np.flatnonzero(v), qown[rows][v]] = -np.inf
        S[:, ~keep] = -np.inf
        S -= S.max(1, keepdims=True)
        top = np.argpartition(-S, a.k, 1)[:, :a.k]
        ts = np.take_along_axis(S, top, 1)
        o = np.argsort(-ts, 1)
        cand[rows] = np.take_along_axis(top, o, 1)
        sc[rows] = np.take_along_axis(ts, o, 1)
        St = torch.from_numpy(S)
        for ti, T in enumerate(TEMPS):
            lse[rows, ti] = torch.logsumexp(St / T, 1).numpy()
        print(f"  {rows[-1] + 1:,} / {n:,}（{time.time() - t0:.0f} 秒）", flush=True)
    np.savez_compressed(os.path.join(a.out, f"topk_{a.which}.npz"), qkeys=meta["qkeys"], qsrc=meta["qsrc"], qown=qown,
                        cand=cand, s=sc, lse=lse, prank=prank, temps=np.array(TEMPS))
    print(f"完成 →（{(time.time() - t0) / 60:.0f} 分）", flush=True)


if __name__ == "__main__":
    main()
