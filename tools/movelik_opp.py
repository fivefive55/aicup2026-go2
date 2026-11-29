"""11/21：借賽道一的個人化落子模型（movelik：CNN + 每位玩家一個個人碼，logits = base + P·z）認我們題目棋「對手那一方」。
網路與個人碼都凍結（賽道一訓練好的 final.pt），只讀；movelik.py 從賽道一複製一份放在同資料夾（encode_game / build_model / planes / features）。

子指令（在 GPU 機器的 <你的資料夾>/movelik/ 執行）：
  prep  --csv q/q_a.csv,q/q_b.csv --per-game 64 --out work/q.npz
        CSV 欄位 player_id（= 我們的查詢鍵）, sgf_content, color（= 要看的那一方）；每盤隨機抽 --per-game 個局面（固定種子）。
  score --work <賽道一 movelik 的 work 資料夾> --q work/q.npz --codes codes.npz --cand cand.npz --out out/ml_scores.npz
        codes.npz：pids（我們的 8,007 位名單玩家，順序同 meta.npz）、code_row（在 final.pt 的 codes 列號，−1 = 沒有碼）
        cand.npz：keys（查詢鍵）、cand（[N, K] 名單序號，要回報分數的候選人）、own（[N] 要遮掉的本人序號，−1 = 沒有）
        輸出：keys、cand、mlp（[N, K] 平均 log p；沒有碼的候選人 = nan）、lse（[N, len(TAUS)]：在所有有碼、非本人候選人上
        logsumexp(τ · 平均 log p)）、npos（每盤局面數）、taus
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import movelik as ML  # noqa: E402

TAUS = np.array([1.0, 4.0, 16.0, 64.0])


def cmd_prep(a):
    import pandas as pd
    S, C, O = [], [], []
    for f in a.csv.split(","):
        d = pd.read_csv(f, dtype=str)
        S += list(d.sgf_content)
        C += list(d.color)
        O += list(d.player_id)
    print(f"{len(S):,} 盤", flush=True)
    jobs = [(s, c, a.per_game, i) for i, (s, c) in enumerate(zip(S, C))]
    d = ML.merge(ML.run_pool(ML.chunks(jobs, 200), "前處理"))
    d["g_owner"] = np.array(O)
    d["g_start"] = np.concatenate([[0], np.cumsum(d["count"])[:-1]]).astype(np.int64)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez(a.out + ".tmp.npz", **d)
    os.replace(a.out + ".tmp.npz", a.out)
    print(f"完成：{len(d['tgt']):,} 個局面 → {a.out}", flush=True)


def cmd_score(a):
    import json

    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s = torch.load(os.path.join(a.work, "final.pt"), map_location=dev, weights_only=False)
    cfg = s["cfg"]
    meta = json.load(open(os.path.join(a.work, "meta.json")))
    model = ML.build_model(meta["n_players"], cfg["ch"], cfg["blocks"], cfg["kdim"]).to(dev)
    model.load_state_dict(s["model"])
    model.eval()
    cd = np.load(a.codes, allow_pickle=True)
    row = cd["code_row"].astype(np.int64)
    has = row >= 0
    W = model.codes.weight.detach().float()
    Z = torch.zeros(len(row), W.shape[1], device=dev)
    Z[torch.from_numpy(np.flatnonzero(has)).to(dev)] = W[torch.from_numpy(row[has]).to(dev)]
    hasg = torch.from_numpy(has).to(dev)
    q = ML.load_arr(a.q)
    cz = np.load(a.cand, allow_pickle=True)
    qkey = q["g_owner"].astype(str)
    ci = {k: i for i, k in enumerate(cz["keys"].astype(str))}
    take = np.array([ci[k] for k in qkey])
    cand, own = cz["cand"][take].astype(np.int64), cz["own"][take].astype(np.int64)
    N, K = cand.shape
    if a.limit:   # 冒煙測試：只算前幾盤
        N = a.limit
        cand, own, qkey = cand[:N], own[:N], qkey[:N]
    mlp = np.full((N, K), np.nan, np.float32)
    lse = np.zeros((N, 2, len(TAUS)), np.float32)    # [:, 0] 完整名單、[:, 1] 名單 70%（codes.npz 的 keep）
    keepg = torch.from_numpy(cd["keep"].astype(bool)).to(dev)
    npos = q["count"].astype(np.int32)[:N]
    gr = ML.game_rows(q)
    taus = torch.tensor(TAUS, device=dev, dtype=torch.float32)
    out = a.out
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    start = 0
    if os.path.exists(out + ".part.npz"):   # 續跑
        p = np.load(out + ".part.npz")
        start = int(p["done"])
        mlp[:start], lse[:start] = p["mlp"][:start], p["lse"][:start]
        print(f"從第 {start:,} 盤接著跑", flush=True)
    import time
    t0, last = time.time(), time.time()
    G = a.games
    keepn = cd["keep"].astype(bool)
    if a.sub:   # 11/23 加速：只算這批的候選人 + 固定抽樣的 a.sub 位有碼玩家；lse 用抽樣估（× 有效人數 / 抽樣有效人數）
        subc = np.sort(np.random.default_rng(123).choice(np.flatnonzero(has), a.sub, replace=False))
    for g0 in range(start, N, G):
        gs = list(range(g0, min(N, g0 + G)))
        rows = np.concatenate([gr[g] for g in gs])
        seg = torch.from_numpy(np.concatenate([np.full(len(gr[g]), j) for j, g in enumerate(gs)])).to(dev)
        b, P, legal, tgt = ML.features(model, q, rows, dev)
        if a.sub:
            cols = np.unique(np.concatenate([cand[gs].ravel(), subc]))
            cols = cols[has[cols]]
            Zc = Z[torch.from_numpy(cols).to(dev)]
            acc = torch.zeros(len(gs), len(cols), device=dev)
            for i in range(0, len(tgt), a.pos_bs):
                sl = slice(i, i + a.pos_bs)
                lg = b[sl].float()[:, :, None] + torch.einsum("npk,ck->npc", P[sl].float(), Zc)
                lg = lg.masked_fill(~legal[sl][:, :, None], -1e4)
                lp = lg.gather(1, tgt[sl][:, None, None].expand(-1, 1, Zc.shape[0])).squeeze(1) - torch.logsumexp(lg, 1)
                acc.index_add_(0, seg[sl], lp)
                del lg
            cnt = torch.bincount(seg, minlength=len(gs)).clamp(min=1).float()[:, None]
            mean = (acc / cnt).cpu().numpy().astype(np.float64)            # [g, len(cols)]
            og = own[gs]
            issub = np.isin(cols, subc)
            notown = cols[None, :] != og[:, None]
            for mi, km in enumerate((np.ones(len(row), bool), keepn)):
                msk = issub[None, :] & notown & km[cols][None, :]
                nfull = (has & km).sum() - ((og >= 0) & has[np.maximum(og, 0)] & km[np.maximum(og, 0)])
                nsub = msk.sum(1)
                for ti in range(len(TAUS)):
                    x = np.where(msk, mean * TAUS[ti], -np.inf)
                    mx = x.max(1, keepdims=True)
                    lse[gs, mi, ti] = (np.log(np.exp(x - mx).sum(1)) + mx[:, 0] + np.log(nfull / nsub)).astype(np.float32)
            pos = np.searchsorted(cols, cand[gs])
            ok = has[cand[gs]]
            mlp[gs] = np.where(ok, np.take_along_axis(mean, np.minimum(pos, len(cols) - 1), 1), np.nan).astype(np.float32)
            ML.kit.progress(gs[-1] + 1, N, "movelik 計分（抽樣）")
            if time.time() - last > 600:
                np.savez(out + ".part.tmp.npz", mlp=mlp, lse=lse, done=gs[-1] + 1)
                os.replace(out + ".part.tmp.npz", out + ".part.npz")
                last = time.time()
                el = time.time() - t0
                print(f"{gs[-1] + 1:,} / {N:,} 盤（{el / 60:.0f} 分，預估剩 {el / (gs[-1] + 1 - start) * (N - gs[-1] - 1) / 60:.0f} 分）", flush=True)
            continue
        acc = torch.zeros(len(gs), len(row), device=dev)
        for i in range(0, len(tgt), a.pos_bs):
            sl = slice(i, i + a.pos_bs)
            lg = b[sl].float()[:, :, None] + torch.einsum("npk,ck->npc", P[sl].float(), Z)       # [n, 361, C]
            lg = lg.masked_fill(~legal[sl][:, :, None], -1e4)
            lp = lg.gather(1, tgt[sl][:, None, None].expand(-1, 1, Z.shape[0])).squeeze(1) - torch.logsumexp(lg, 1)
            acc.index_add_(0, seg[sl], lp)
            del lg
        cnt = torch.bincount(seg, minlength=len(gs)).clamp(min=1).float()[:, None]
        mean = acc / cnt                                                                          # [g, C]
        mean = mean.masked_fill(~hasg[None, :], float("nan"))
        ow = torch.from_numpy(own[gs]).to(dev)
        v = ow >= 0
        m2 = mean.clone()
        m2[torch.nonzero(v).squeeze(1), ow[v]] = float("nan")
        fin = torch.isfinite(m2)
        for mi, msk in enumerate((fin, fin & keepg[None, :])):
            for ti in range(len(TAUS)):
                x = torch.where(msk, m2 * taus[ti], torch.full_like(m2, -1e30))
                lse[gs, mi, ti] = torch.logsumexp(x, 1).cpu().numpy()
        cg = torch.from_numpy(cand[gs]).to(dev)
        mlp[gs] = torch.gather(mean, 1, cg).cpu().numpy()
        ML.kit.progress(gs[-1] + 1, N, "movelik 計分")
        if time.time() - last > 600:
            np.savez(out + ".part.tmp.npz", mlp=mlp, lse=lse, done=gs[-1] + 1)
            os.replace(out + ".part.tmp.npz", out + ".part.npz")
            last = time.time()
            el = time.time() - t0
            print(f"{gs[-1] + 1:,} / {N:,} 盤（{el / 60:.0f} 分，預估剩 {el / (gs[-1] + 1 - start) * (N - gs[-1] - 1) / 60:.0f} 分）", flush=True)
    np.savez_compressed(out, keys=qkey, cand=cand, mlp=mlp, lse=lse, npos=npos, taus=TAUS)
    print(f"完成 → {out}（{(time.time() - t0) / 60:.0f} 分）", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prep", "score"])
    ap.add_argument("--csv", default="q/q_a.csv,q/q_b.csv")
    ap.add_argument("--per-game", type=int, default=64)
    ap.add_argument("--out", default="work/q.npz")
    ap.add_argument("--work", default="")
    ap.add_argument("--q", default="work/q.npz")
    ap.add_argument("--codes", default="codes.npz")
    ap.add_argument("--cand", default="cand.npz")
    ap.add_argument("--games", type=int, default=16)
    ap.add_argument("--pos-bs", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sub", type=int, default=0, help="抽樣人數（0 = 全部 8,007 位都算）")
    a = ap.parse_args()
    cmd_prep(a) if a.mode == "prep" else cmd_score(a)


if __name__ == "__main__":
    main()
