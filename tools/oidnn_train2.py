"""OIDNN：8,007 類「這一方是誰下的」分類器（Linux GPU 伺服器 GPU），輸入來自 oidnn_prep.py。

模型（--mode）：
  bag ：習慣 token 袋子 EmbeddingBag（像 fastText，判別式訓練；oid2 是同一批 token 的 naive Bayes）
  seq ：前 200 手的序列 Transformer（每手 = 座標 × 是不是目標那一方 + 落子前 3×3 棋形 + 第幾手）
  both：兩個串起來
每個 epoch 量留出 10,000 盤（本人那一方）：第一名、前 10、「認對率 ≥90% / 95% 能涵蓋多少盤」（依 pmax 與 margin 排序）。
停損（事先定好）：第一名 < 0.40 且 90% 精準度的涵蓋 < 20% → 不值得進合併器。
最後對查詢列（E1 / E1MORE 每盤的對手那一方）推論，輸出跟 oid2 一樣格式的 npz（keys、post[g, 溫度, 10]、pmax、margin、temps），
名單模擬 100 / 70 / 50 / 25%（跟 oid2 --keep-seed 7 同一套抽法），驗證盤本人那一類遮掉。

    python oidnn_train.py --mode bag --epochs 3 --tag bag
"""
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NB = 1 << 21
MAXLEN = 200
TEMPS = (1.0, 1.5, 2.0, 3.0, 4.0)


class Net(nn.Module):
    def __init__(self, n_cls, mode, db=192, d=256, layers=4, heads=8, target_only=False):
        super().__init__()
        self.mode = mode
        self.target_only = target_only   # 序列只看目標那一方（11/16 審查：另一方在驗證盤是名單內的人 → 洩漏）
        feat = 0
        if mode in ("bag", "both"):
            self.bag = nn.EmbeddingBag(NB, db, mode="mean", sparse=True)
            nn.init.normal_(self.bag.weight, 0, 0.05)
            self.bag_norm = nn.LayerNorm(db)
            feat += db
        if mode in ("seq", "both"):
            self.tok = nn.Embedding(2 * 362 + 2, d, padding_idx=0)
            self.shp = nn.Embedding(4 ** 8 + 1, d, padding_idx=0)   # id_habits._shape：8 格 × 4 種（空 / 己 / 敵 / 盤外），對稱取最小
            self.pos = nn.Embedding(MAXLEN, d)
            layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=3 * d, dropout=0.1, activation="gelu",
                                               batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            feat += 2 * d
        self.head = nn.Sequential(nn.Linear(feat, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, n_cls))

    def forward(self, bag_idx=None, bag_off=None, seq=None, shp=None):
        parts = []
        if self.mode in ("bag", "both"):
            parts.append(self.bag_norm(self.bag(bag_idx, bag_off)))
        if self.mode in ("seq", "both"):
            if self.target_only:
                t = (seq % 2 == 0) & (seq > 0)     # 目標那一方的 token 是偶數
                seq, shp = seq * t, shp * t
            mask = seq > 0
            pos = torch.arange(seq.shape[1], device=seq.device)
            h = self.tok(seq) + self.shp(shp) + self.pos(pos)[None]
            h = self.norm(self.enc(h, src_key_padding_mask=~mask))
            m = mask.unsqueeze(-1).float()
            mine = (mask & (seq % 2 == 0)).unsqueeze(-1).float()   # 目標那一方：tok = 座標*2 + 1 + 1 → 偶數
            parts.append((h * m).sum(1) / m.sum(1).clamp(min=1))
            parts.append((h * mine).sum(1) / mine.sum(1).clamp(min=1))
        return self.head(torch.cat(parts, 1))


class Data:
    def __init__(self, path, device, mode):
        z = np.load(path)
        self.ptr, self.idx = z["ptr"], z["idx"]
        self.n = len(self.ptr) - 1
        self.mode = mode
        if mode in ("seq", "both"):
            self.seq = torch.from_numpy(z["seq"].astype(np.int16)).to(device)
            self.shp = torch.from_numpy(z["shp"].astype(np.int32)).to(device)   # 棋形編碼可到 65,535，int16 會溢位
        self.device = device

    def batch(self, rows, tokdrop=0.0, rng=None):
        out = {}
        if self.mode in ("bag", "both"):
            st, ln = self.ptr[rows], self.ptr[rows + 1] - self.ptr[rows]
            ln = np.maximum(ln, 0)
            g = np.repeat(st - np.r_[0, np.cumsum(ln)[:-1]], ln) + np.arange(ln.sum())
            if tokdrop > 0:   # 訓練時隨機丟掉部分 token（防止背整盤），每盤至少留 1 個
                own = np.repeat(np.arange(len(rows)), ln)
                keep = rng.random(len(g)) >= tokdrop
                first = np.r_[0, np.cumsum(ln)[:-1]][ln > 0]
                keep[first] = True
                g, own = g[keep], own[keep]
                ln = np.bincount(own, minlength=len(rows))
            off = np.zeros(len(rows), np.int64)
            off[1:] = np.cumsum(ln)[:-1]
            out["bag_idx"] = torch.from_numpy(self.idx[g].astype(np.int64)).to(self.device, non_blocking=True)
            out["bag_off"] = torch.from_numpy(off).to(self.device)
        if self.mode in ("seq", "both"):
            r = torch.from_numpy(rows).to(self.device)
            out["seq"] = self.seq[r].long()
            out["shp"] = self.shp[r].long()
        return out


@torch.no_grad()
def logits_of(model, data, rows, bs=1024):
    model.eval()
    out = []
    for s in range(0, len(rows), bs):
        out.append(model(**data.batch(rows[s:s + bs])).float().cpu())
    model.train()
    return torch.cat(out)


def evaluate(L, y):
    p = F.softmax(L, 1)
    top = L.topk(10, 1).indices
    hit1 = (top[:, 0] == y).numpy()
    res = {"top1": hit1.mean(), "top10": (top == y[:, None]).any(1).float().mean().item()}
    pm = p.max(1).values.numpy()
    t2 = L.topk(2, 1).values
    mg = (t2[:, 0] - t2[:, 1]).numpy()
    for nm, s in (("pmax", pm), ("margin", mg)):
        o = np.argsort(-s)
        prec = np.cumsum(hit1[o]) / np.arange(1, len(o) + 1)
        for q in (0.9, 0.95):
            ok = np.flatnonzero(prec >= q)
            res[f"cov{int(q * 100)}_{nm}"] = (ok.max() + 1) / len(o) if len(ok) else 0.0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="prep")
    ap.add_argument("--mode", default="bag", choices=["bag", "seq", "both"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bag-lr", type=float, default=3e-3)
    ap.add_argument("--tag", default="bag")
    ap.add_argument("--db", type=int, default=192, help="習慣袋子的向量維度")
    ap.add_argument("--tokdrop", type=float, default=0.0, help="訓練時每個 token 被丟掉的機率")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(0)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    meta = np.load(os.path.join(a.prep, "meta.npz"))
    pids, prank, label, split = meta["pids"], meta["prank"], meta["label"], meta["split"]
    P = len(pids)
    tz = np.load(os.path.join(a.prep, "train.npz"))
    use = tz["rows"]
    y_all = label[use]
    sp_ = split[use]
    tr_rows = np.flatnonzero(sp_ == 0)
    ho_rows = np.flatnonzero(sp_ == 1)
    data = Data(os.path.join(a.prep, "train.npz"), dev, a.mode)
    print(f"訓練 {len(tr_rows):,}、留出 {len(ho_rows):,}、類別 {P:,}（{time.time() - t0:.0f} 秒）", flush=True)
    model = Net(P, a.mode, db=a.db).to(dev)
    dense = [p for n, p in model.named_parameters() if not n.startswith("bag.")]
    opt = torch.optim.AdamW(dense, lr=a.lr, weight_decay=0.01)
    opt_s = torch.optim.SparseAdam(list(model.bag.parameters()), lr=a.bag_lr) if a.mode in ("bag", "both") else None
    steps = a.epochs * (len(tr_rows) // a.bs)
    warm = 1000
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    yt = torch.from_numpy(y_all).to(dev)
    rng = np.random.default_rng(0)
    step = 0
    for ep in range(a.epochs):
        perm = rng.permutation(tr_rows)
        run, n, t1 = 0.0, 0, time.time()
        for s in range(0, len(perm) - a.bs + 1, a.bs):
            rows = perm[s:s + a.bs]
            L = model(**data.batch(rows, a.tokdrop, rng))
            loss = F.cross_entropy(L, yt[torch.from_numpy(rows).to(dev)])
            opt.zero_grad(set_to_none=True)
            if opt_s:
                opt_s.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dense, 1.0)
            opt.step()
            if opt_s:
                for g in opt_s.param_groups:
                    g["lr"] = a.bag_lr * sched.get_last_lr()[0] / a.lr
                opt_s.step()
            sched.step()
            step += 1
            run += loss.item()
            n += 1
            if step % 200 == 0:
                done = (s + a.bs) / len(perm)
                eta = (time.time() - t1) / done * (1 - done) / 60 + (a.epochs - ep - 1) * (time.time() - t1) / done / 60
                print(f"  ep {ep + 1} {done:.0%}  loss {run / n:.3f}  {(time.time() - t0) / 60:.1f} 分  預估還要 {eta:.0f} 分"
                      f"  GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
                run, n = 0.0, 0
        Lh = logits_of(model, data, ho_rows)
        r = evaluate(Lh, torch.from_numpy(y_all[ho_rows]))
        print(f"[留出] ep {ep + 1}：第一名 {r['top1']:.3f}、前 10 {r['top10']:.3f}；認對率 90% 涵蓋 pmax {r['cov90_pmax']:.3f} / margin {r['cov90_margin']:.3f}；"
              f"95% 涵蓋 pmax {r['cov95_pmax']:.3f} / margin {r['cov95_margin']:.3f}（oid3：第一名 0.263、90% 涵蓋 0.056）", flush=True)
        torch.save(model.state_dict(), os.path.join(a.out, f"{a.tag}.pth"))
    ok = r["top1"] >= 0.40 or r["cov90_margin"] >= 0.20 or r["cov90_pmax"] >= 0.20
    print(f"停損判斷：{'過' if ok else '沒過'}（第一名 ≥ 0.40 或 90% 涵蓋 ≥ 0.20）", flush=True)

    # 查詢列推論
    del data
    torch.cuda.empty_cache()
    qd = Data(os.path.join(a.prep, "query.npz"), dev, a.mode)
    Lq = logits_of(model, qd, np.arange(qd.n)).numpy()
    qkeys, qown, qsrc = meta["qkeys"], meta["qown"], meta["qsrc"]
    onehot = np.eye(10, dtype=np.float32)[prank]
    v = qown >= 0
    Lq[np.flatnonzero(v), qown[v]] = -np.inf   # 驗證盤本人不當候選
    top = np.argsort(-Lq, 1)[:, :5]
    np.savez_compressed(os.path.join(a.out, f"{a.tag}_top5.npz"), keys=qkeys, top=top,
                        logp=np.take_along_axis(Lq - np.log(np.exp(Lq - Lq.max(1, keepdims=True)).sum(1, keepdims=True)) - Lq.max(1, keepdims=True), top, 1))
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
            nm = os.path.join(a.out, f"oidnn_{a.tag}_{src.replace('_features', '')}_k{int(frac * 100)}.npz")
            np.savez_compressed(nm, keys=qkeys[m], post=post[m], pmax=pmax[m], margin=marg[m], temps=np.array(TEMPS))
        print(f"  輸出名單 {frac:.0%}（{time.time() - t0:.0f} 秒）", flush=True)
    print(f"完成 →（{(time.time() - t0) / 60:.0f} 分）", flush=True)


if __name__ == "__main__":
    main()
