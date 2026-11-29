"""陌生玩家模擬（11/16 討論）：名單 70% 的那 30% 玩家「完全不進訓練」，不是推論時才遮掉。

跟 oidnn_train.py --mode bag + oidnn_nbfuse.py 同一套，只是：
  - 習慣袋子與 NB 統計表只用名單內玩家（keep = rng(7).random(P) < 0.7，跟 oid2 / oidnn 的名單 70% 同一批）的訓練列
  - 留出盤分兩組量：名單內（封閉集認人）、名單外（沒見過的人被錯認成高把握的比例）
  - 只輸出名單 70% 的查詢特徵（驗證盤用；測試盤仍用完整模型 bagnb 的 k100）

    python oidnn_unseen.py --prep prepf --tag u70
"""
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from oidnn_fbag import FData, FNet
from oidnn_nbfuse import nb_scores, nb_table
from oidnn_train2 import TEMPS, Data, Net, logits_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="prepf")
    ap.add_argument("--keep-frac", type=float, default=0.7)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bag-lr", type=float, default=3e-3)
    ap.add_argument("--tag", default="u70")
    ap.add_argument("--out", default="out")
    ap.add_argument("--mode", default="bag", choices=["bag", "fbag", "both"],
                    help="fbag = 分種類池化（oidnn_fbag.py）；both = 袋子 + 只看目標方的序列 Transformer")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    mk_data = (lambda p: FData(p, dev)) if a.mode == "fbag" else (lambda p: Data(p, dev, "both" if a.mode == "both" else "bag"))
    t0 = time.time()
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    meta = np.load(os.path.join(a.prep, "meta.npz"))
    prank, label, split = meta["prank"], meta["label"], meta["split"]
    P = len(prank)
    keep = np.random.default_rng(7).random(P) < a.keep_frac
    tz = np.load(os.path.join(a.prep, "train.npz"))
    use = tz["rows"]
    y = label[use]
    sp_ = split[use]
    tr_rows = np.flatnonzero((sp_ == 0) & keep[y])
    ho_in = np.flatnonzero((sp_ == 1) & keep[y])
    ho_out = np.flatnonzero((sp_ == 1) & ~keep[y])
    print(f"名單內 {keep.sum():,} 位；訓練 {len(tr_rows):,} 盤；留出 名單內 {len(ho_in):,} / 名單外 {len(ho_out):,}", flush=True)
    data = mk_data(os.path.join(a.prep, "train.npz"))
    model = (FNet(P) if a.mode == "fbag" else Net(P, a.mode, target_only=a.mode == "both")).to(dev)
    dense = [p for n, p in model.named_parameters() if not n.startswith("bag.")]
    opt = torch.optim.AdamW(dense, lr=a.lr, weight_decay=0.01)
    opt_s = torch.optim.SparseAdam(list(model.bag.parameters()), lr=a.bag_lr)
    steps = a.epochs * (len(tr_rows) // a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 1000) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    yt = torch.from_numpy(y).to(dev)
    rng = np.random.default_rng(a.seed)
    for ep in range(a.epochs):
        perm = rng.permutation(tr_rows)
        for s in range(0, len(perm) - a.bs + 1, a.bs):
            rows = perm[s:s + a.bs]
            loss = F.cross_entropy(model(**data.batch(rows)), yt[torch.from_numpy(rows).to(dev)])
            opt.zero_grad(set_to_none=True)
            opt_s.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dense, 1.0)
            opt.step()
            for g in opt_s.param_groups:
                g["lr"] = a.bag_lr * sched.get_last_lr()[0] / a.lr
            opt_s.step()
            sched.step()
            if a.mode == "both" and (s // a.bs) % 500 == 0:
                print(f"  ep {ep + 1} {s / len(perm):.0%}  loss {loss.item():.3f}（{(time.time() - t0) / 60:.1f} 分）", flush=True)
        print(f"  ep {ep + 1} 完成（{(time.time() - t0) / 60:.1f} 分）", flush=True)
    L = nb_table(tz["ptr"], tz["idx"], tz["fam"], tr_rows, y[tr_rows], P)
    mask = torch.from_numpy(~keep)

    def fused(rows, w):
        S = F.log_softmax(logits_of(model, data, rows).masked_fill(mask[None], -1e9), 1).numpy()
        nb = nb_scores(tz["ptr"], tz["idx"], rows, L)
        nb[:, ~keep] = -1e9
        return S, nb

    Sin, NBin = fused(ho_in, 0)
    Sout, NBout = fused(ho_out, 0) if len(ho_out) else (np.zeros((1, P), np.float32), np.zeros((1, P), np.float32))
    best, bw = -1, 0.2
    for w in (0.1, 0.2, 0.3):
        for T in (1.0, 2.0):
            zi = torch.from_numpy((Sin + w * NBin) / T)
            zo = torch.from_numpy((Sout + w * NBout) / T)
            pi_, po = F.softmax(zi, 1), F.softmax(zo, 1)
            hit = (zi.argmax(1).numpy() == y[ho_in])
            pmi, pmo = pi_.max(1).values.numpy(), po.max(1).values.numpy()
            if not len(ho_out):
                pmo = np.zeros(1)
            # 70 / 30 混合下：pmax ≥ th 的盤裡，認對的比例（名單外一定認錯）
            msg = []
            for th in (0.5, 0.8, 0.9):
                ci, co = pmi >= th, pmo >= th
                n_in, n_out = ci.mean() * 0.7, co.mean() * 0.3
                prec = (hit[ci].mean() * n_in) / max(n_in + n_out, 1e-9)
                msg.append(f"≥{th}: 名單內 {ci.mean():.3f}（認對 {hit[ci].mean():.2f}）名單外 {co.mean():.3f} → 混合精準 {prec:.2f}")
            print(f"[留出] w={w} T={T}：名單內第一名 {hit.mean():.3f}；" + "；".join(msg), flush=True)
            if T == 1.0 and hit.mean() > best:
                best, bw = hit.mean(), w
    print(f"選 w = {bw}", flush=True)
    torch.save({"model": model.state_dict(), "w": bw, "keep": keep}, os.path.join(a.out, f"{a.tag}.pth"))
    del data
    torch.cuda.empty_cache()
    qz = np.load(os.path.join(a.prep, "query.npz"))
    qd = mk_data(os.path.join(a.prep, "query.npz"))
    Lq = F.log_softmax(logits_of(model, qd, np.arange(qd.n)).masked_fill(mask[None], -1e9), 1).numpy()
    nb = nb_scores(qz["ptr"], qz["idx"], np.arange(qd.n), L)
    Lq = Lq + bw * nb
    qkeys, qown, qsrc = meta["qkeys"], meta["qown"], meta["qsrc"]
    v = qown >= 0
    Lq[np.flatnonzero(v), qown[v]] = -np.inf
    Lq[:, ~keep] = -np.inf
    Lq -= Lq.max(1, keepdims=True)
    srt = np.partition(Lq, -2, 1)[:, -2:]
    marg = (srt.max(1) - srt.min(1)).astype(np.float32)
    onehot = np.eye(10, dtype=np.float32)[prank]
    post = np.zeros((len(Lq), len(TEMPS), 10), np.float32)
    pmax = np.zeros((len(Lq), len(TEMPS)), np.float32)
    for ti, T in enumerate(TEMPS):
        pp = np.exp(Lq / T)
        z = pp.sum(1, keepdims=True)
        post[:, ti] = (pp @ onehot) / z
        pmax[:, ti] = pp.max(1) / z[:, 0]
    for src in np.unique(qsrc):
        m = qsrc == src
        nm = os.path.join(a.out, f"oidnn_{a.tag}_{src.replace('_features', '')}_k{int(a.keep_frac * 100)}.npz")
        np.savez_compressed(nm, keys=qkeys[m], post=post[m], pmax=pmax[m], margin=marg[m], temps=np.array(TEMPS))
    print(f"完成 →（{(time.time() - t0) / 60:.0f} 分）", flush=True)


if __name__ == "__main__":
    main()
