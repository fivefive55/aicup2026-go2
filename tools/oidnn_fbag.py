"""分種類池化的習慣袋子（11/16 討論）：7 類習慣（open、opp、own、pat、copen、hd、len）各自平均再串起來，
取代「全部 token 一起平均」（每盤上百個 pat / opp / own 會把十幾個開局 token 淹沒）。

跟 oidnn_train2 的 bag 共用 hash 桶、同一個 EmbeddingBag 表；需要 prepf（有 fam）。
oidnn_unseen.py --mode fbag 會 import 這裡的 FNet / FData。
"""
import numpy as np
import torch
import torch.nn as nn

from oidnn_train2 import NB

NF = 7


class FNet(nn.Module):
    def __init__(self, n_cls, db=128):
        super().__init__()
        self.bag = nn.EmbeddingBag(NB, db, mode="mean", sparse=True)
        nn.init.normal_(self.bag.weight, 0, 0.05)
        self.fam_norm = nn.LayerNorm(db)
        self.head = nn.Sequential(nn.Linear(NF * db, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, n_cls))
        self.db = db

    def forward(self, bag_idx, bag_off, n):
        e = self.fam_norm(self.bag(bag_idx, bag_off))          # [n * 7, db]（空的種類 = 0 → LayerNorm 後是常數）
        return self.head(e.view(n, NF * self.db))


class FData:
    """prepf 的 CSR + fam；oid2.tok_ids 依 FAMS 順序輸出 → 每盤內 token 已依種類排好。"""

    def __init__(self, path, device):
        z = np.load(path)
        self.ptr, self.idx, self.fam = z["ptr"], z["idx"], z["fam"]
        self.n = len(self.ptr) - 1
        self.device = device

    def batch(self, rows, *_):
        st, ln = self.ptr[rows], self.ptr[rows + 1] - self.ptr[rows]
        g = np.repeat(st - np.r_[0, np.cumsum(ln)[:-1]], ln) + np.arange(ln.sum())
        f = self.fam[g].astype(np.int64)
        f = np.minimum(f, NF - 1)
        r = np.repeat(np.arange(len(rows)), ln)
        key = r * NF + f
        o = np.argsort(key, kind="stable")               # 保險：依 (盤, 種類) 排
        g, key = g[o], key[o]
        cnt = np.bincount(key, minlength=len(rows) * NF)
        off = np.r_[0, np.cumsum(cnt)[:-1]]
        return {"bag_idx": torch.from_numpy(self.idx[g].astype(np.int64)).to(self.device, non_blocking=True),
                "bag_off": torch.from_numpy(off).to(self.device), "n": len(rows)}
