"""第四輪討論（審查 B1 / b）：認出 100 萬盤訓練棋「對手那一方」是哪位名單玩家。

用 bagL + w·NB（prepo，跟 bagnbL 同一套；他自己 = 本盤 owner 不能當候選），每盤存第一名、pmax（T=1 / 2）、margin、
owner、owner 段位、讓子盤型（0 不讓子 / 1 讓子 owner 執黑 / 2 讓子 owner 執白）、split（0 訓練 1 留出 2 驗證題盤）。
→ out/oppid.npz，之後在本機估「每位名單玩家實際的對手段位分布」M(r | p)。

    python oidnn_oppid.py --prep prepo --ckpt out/bagL.pth --w 0.1
"""
import argparse
import glob
import os
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from oidnn_nbfuse import nb_scores, nb_table
from oidnn_train2 import Data, Net

HD = re.compile(r"HD\[(\d+)\]")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="prepo")
    ap.add_argument("--ckpt", default="out/bagL.pth")
    ap.add_argument("--w", type=float, default=0.1)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out/oppid.npz")
    ap.add_argument("--bs", type=int, default=4000)
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda")
    meta = np.load(os.path.join(a.prep, "meta.npz"))
    prank = meta["prank"]
    P = len(prank)
    tz = np.load(os.path.join(a.prep, "train.npz"))
    y = meta["label"][tz["rows"]]
    tr_rows = np.flatnonzero(meta["split"][tz["rows"]] == 0)
    L = nb_table(tz["ptr"], tz["idx"], tz["fam"], tr_rows, y[tr_rows], P)
    del tz
    print(f"NB 表（{time.time() - t0:.0f} 秒）", flush=True)
    oz = np.load(os.path.join(a.prep, "trainopp.npz"))
    owner, split, optr, oidx = oz["owner"], oz["split"], oz["ptr"], oz["idx"]
    n = len(owner)
    tr = pd.concat([pd.read_csv(f, usecols=["color", "sgf_content"], dtype=str)
                    for f in sorted(glob.glob(os.path.join(a.data, "train_*.csv.gz")))], ignore_index=True)
    assert len(tr) == n
    hd = tr["sgf_content"].str.slice(0, 40).str.extract(HD)[0].fillna("0").astype(int).to_numpy()
    typ = np.where(hd > 0, np.where(tr["color"].to_numpy() == "B", 1, 2), 0).astype(np.int8)
    del tr
    model = Net(P, "bag", db=192).to(dev)
    model.load_state_dict(torch.load(a.ckpt, map_location=dev))
    model.eval()
    data = Data(os.path.join(a.prep, "trainopp.npz"), dev, "bag")
    top1 = np.zeros(n, np.int32)
    top2 = np.zeros(n, np.int32)
    pmax = np.zeros((n, 2), np.float32)
    marg = np.zeros(n, np.float32)
    for s in range(0, n, a.bs):
        r = np.arange(s, min(s + a.bs, n))
        S = F.log_softmax(model(**data.batch(r)).float(), 1)
        S = S + a.w * torch.from_numpy(nb_scores(optr, oidx, r, L)).to(dev)
        S[torch.arange(len(r)), torch.from_numpy(owner[r]).long().to(dev)] = -1e9   # owner 自己不是對手
        v, i = S.topk(2, 1)
        top1[r], top2[r] = i[:, 0].cpu().numpy(), i[:, 1].cpu().numpy()
        marg[r] = (v[:, 0] - v[:, 1]).cpu().numpy()
        for k, T in enumerate((1.0, 2.0)):
            pmax[r, k] = F.softmax(S / T, 1).max(1).values.cpu().numpy()
        if (s // a.bs) % 25 == 0:
            print(f"  {s:,}/{n:,}（{time.time() - t0:.0f} 秒）", flush=True)
    np.savez_compressed(a.out, top1=top1, top2=top2, pmax=pmax, margin=marg, owner=owner,
                        owner_rank=prank[owner].astype(np.int8), cand_rank=prank[top1].astype(np.int8),
                        typ=typ, split=split)
    for th in (0.5, 0.8, 0.9):
        m = pmax[:, 0] >= th
        d = prank[top1[m]].astype(int) - prank[owner[m]].astype(int)
        print(f"pmax ≥ {th}：{m.mean():.3f} 的盤；候選段位 − owner 段位：同 {np.mean(d == 0):.2f}、≤1 {np.mean(np.abs(d) <= 1):.2f}", flush=True)
    print(f"完成 →（{(time.time() - t0) / 60:.0f} 分）", flush=True)


if __name__ == "__main__":
    main()
