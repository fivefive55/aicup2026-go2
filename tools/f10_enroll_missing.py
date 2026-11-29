"""11/20：補 F10 原型。賽道一的 k3_bg 沒有涵蓋的 993 位名單玩家（佔原本認人第一名 24%），
從訓練棋抽每人最多 25 盤「本人那一方」→ work/f10q/q_enroll.csv（kata_dump3 的欄位：player_id, sgf_content, color）。
F10 嵌入後 owner = player_id，f10_oid.py 會跟 work/f10/enroll/*.npz 一起讀（檔名 mvF10_bgmiss.npz）。

    python tools/f10_enroll_missing.py
"""
import glob

import numpy as np
import pandas as pd

m = np.load("pack_5080/oidx/prepl/meta.npz", allow_pickle=True)
pids = m["pids"].astype(str)
cov = set()
for f in glob.glob("work/f10/enroll/mvF10_bg*.npz"):
    cov |= set(np.load(f, allow_pickle=True)["owner"].astype(str))
miss = set(pids) - cov
print(f"沒有原型：{len(miss):,} 位")
rng = np.random.default_rng(20)
out = []
for f in sorted(glob.glob("data/training/train_*.csv")):
    d = pd.read_csv(f, usecols=["player_id", "sgf_content", "color"], dtype=str)
    d = d[d["player_id"].isin(miss)]
    for _, g in d.groupby("player_id"):
        out.append(g.iloc[rng.permutation(len(g))[:25]])
q = pd.concat(out)
q.to_csv("work/f10q/q_enroll.csv", index=False)
print(f"{len(q):,} 盤、{q['player_id'].nunique():,} 位 → work/f10q/q_enroll.csv")
