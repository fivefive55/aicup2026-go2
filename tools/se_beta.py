"""SE 棋力分數 β（Linux GPU 伺服器 上跑）：用現成的 Strength Estimator 圍棋模型，算每一手的 β。

模型與方法：Chen, Shih, Wu, "Strength Estimation and Human-Like Strength Adjustment in Games"（ICLR 2025，arXiv 2502.17109）；
程式 github.com/rlglab/strength-estimator（GPL-3，建在 minizero 上），模型 go.tar.gz 裡的 se_go.pt（TorchScript，20 block × 256）。
這裡只載入它的 TorchScript 模型做推論，不修改、不散布它的程式。

輸入（照 minizero GoEnv::getFeatures）：18 平面 = 最近 8 個盤面 ×（輪到的一方的子、另一方的子）+ 輪黑下 + 輪白下。
β 的位置（照 strength-estimator 的 evaluator / data loader）：第 t 手的 β 是「下完第 t 手之後」那個盤面的 score 輸出，
所以盤面上「輪到的一方」是第 t 手的對手，第 t 手的人放在奇數平面。訓練時有隨機 8 種對稱，所以座標方向不影響。

每盤的每個位置（--who all：雙方每一手；target：只有目標玩家的手）存：
  score（β）、weight、value（若是單一數值）、mover（0 黑 1 白）、move_no（第幾手，1 起算）、
  next_logp（這個盤面下，SE 策略頭給「下一手實際落點」的 log p；最後一手為 NaN）。
輸出：<out>/chunk_XXXXX.npz，每 --chunk 盤一個（斷掉重跑會跳過已完成的）。

    CUDA_VISIBLE_DEVICES=0 venv/bin/python se_beta.py --games games_se.csv.gz --model models/.../se_go.pt \
        --out out/e1 --set e1 --shard 0/2 --workers 12
"""
import argparse
import glob
import os
import re
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

MOVE = re.compile(r";([BW])\[([a-s]{2})\]")
N = 19
NB = []
for _p in range(N * N):
    _r, _c = divmod(_p, N)
    NB.append([q for q, ok in ((_p - N, _r > 0), (_p + N, _r < N - 1), (_p - 1, _c > 0), (_p + 1, _c < N - 1)) if ok])


def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def remove_if_dead(board, p):
    """p 所在的棋串沒有氣就提掉，回傳提掉的子數。"""
    col = board[p]
    stack, seen = [p], {p}
    while stack:
        q = stack.pop()
        for n in NB[q]:
            v = board[n]
            if v == 0:
                return 0
            if v == col and n not in seen:
                seen.add(n)
                stack.append(n)
    for q in seen:
        board[q] = 0
    return len(seen)


def game_planes(sgf, color, who):
    """重播一盤；回傳 planes[K,18,19,19] uint8、mover[K]、move_no[K]、next_act[K]（下一手的落點，-1 = 沒有）。"""
    moves = MOVE.findall(sgf)
    board = [0] * (N * N)
    hist = []  # 每手之後的盤面：(黑, 白) 各一個 361 的 uint8
    out, mover, mno, nxt = [], [], [], []
    for t, (c, m) in enumerate(moves):
        me = 1 if c == "B" else 2
        p = (ord(m[1]) - 97) * N + (ord(m[0]) - 97)
        if board[p] != 0:  # 不合法（理論上不會）：到此為止
            break
        board[p] = me
        for n in NB[p]:
            if board[n] == 3 - me:
                remove_if_dead(board, n)
        remove_if_dead(board, p)  # 自殺手（理論上不會）
        b = np.frombuffer(bytes(board), dtype=np.uint8)
        hist.append(((b == 1).astype(np.uint8), (b == 2).astype(np.uint8)))
        if who == "all" or c == color:
            f = np.zeros((18, N * N), dtype=np.uint8)
            turn = 3 - me  # 下完之後輪到對手
            for k in range(8):
                j = len(hist) - 1 - k
                if j < 0:
                    break
                bk, wk = hist[j]
                own, opp = (bk, wk) if turn == 1 else (wk, bk)
                f[2 * k], f[2 * k + 1] = own, opp
            f[16 if turn == 1 else 17] = 1
            out.append(f)
            mover.append(0 if me == 1 else 1)
            mno.append(t + 1)
            if t + 1 < len(moves):
                c2, m2 = moves[t + 1]
                nxt.append((ord(m2[1]) - 97) * N + (ord(m2[0]) - 97))
            else:
                nxt.append(-1)
    if not out:
        return None
    return (np.stack(out).reshape(-1, 18, N, N), np.array(mover, np.int8), np.array(mno, np.int16), np.array(nxt, np.int16))


def job(a):
    return game_planes(*a)


def run_model(model, planes, batch, torch):
    sc, wt, va, lp = [], [], [], []
    with torch.no_grad():
        for s in range(0, len(planes), batch):
            x = torch.from_numpy(planes[s:s + batch]).cuda(non_blocking=True).float()
            o = model(x)
            sc.append(o["score"].reshape(-1).float().cpu())
            wt.append(o["weight"].reshape(-1).float().cpu())
            v = o["value"]
            va.append(v.reshape(-1).float().cpu() if v.numel() == len(x) else torch.full((len(x),), float("nan")))
            lp.append(torch.log_softmax(o["policy_logit"].float(), dim=1).cpu())
    return torch.cat(sc).numpy(), torch.cat(wt).numpy(), torch.cat(va).numpy(), torch.cat(lp).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", default="e1")
    ap.add_argument("--rows", default="", help="只算這些列（逗號分隔的 i；試跑用）")
    ap.add_argument("--who", default="target", choices=["target", "all"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--batch", type=int, default=512)
    a = ap.parse_args()

    import torch
    torch.backends.cudnn.benchmark = True
    model = torch.jit.load(a.model, map_location="cuda").eval()
    log(f"模型 {a.model}；GPU {torch.cuda.get_device_name(0)}；CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")

    g = pd.read_csv(a.games, dtype={"key": str, "color": str, "sgf": str})
    g = g[g["set"] == a.set].sort_values("i").reset_index(drop=True)
    if a.rows:
        g = g[g["i"].isin([int(x) for x in a.rows.split(",")])].reset_index(drop=True)
    k, m = map(int, a.shard.split("/"))
    chunks = [c for c in range(0, len(g), a.chunk) if (c // a.chunk) % m == k]
    os.makedirs(a.out, exist_ok=True)
    log(f"{a.set}：{len(g)} 盤，這個分片 {len(chunks)} 塊（每塊 {a.chunk} 盤），who={a.who}")
    t0, done_pos = time.time(), 0
    with Pool(a.workers) as pool:
        for ci, c in enumerate(chunks):
            path = os.path.join(a.out, f"chunk_{c // a.chunk:05d}.npz")
            if os.path.exists(path):
                continue
            sub = g.iloc[c:c + a.chunk]
            res = pool.map(job, [(s, col, a.who) for s, col in zip(sub["sgf"], sub["color"])], chunksize=4)
            ok = [r is not None for r in res]
            planes = np.concatenate([r[0] for r in res if r is not None])
            sc, wt, va, lp = run_model(model, planes, a.batch, torch)
            lens = np.array([len(r[1]) if r is not None else 0 for r in res])
            nxt = np.concatenate([r[3] for r in res if r is not None]).astype(np.int64)
            nlp = np.where(nxt >= 0, lp[np.arange(len(nxt)), np.maximum(nxt, 0)], np.nan).astype(np.float32)
            tmp = path + ".tmp.npz"
            np.savez(tmp, i=sub["i"].to_numpy(), key=sub["key"].to_numpy().astype(str), ok=np.array(ok),
                     lens=lens, score=sc.astype(np.float32), weight=wt.astype(np.float32), value=va.astype(np.float32),
                     mover=np.concatenate([r[1] for r in res if r is not None]),
                     move_no=np.concatenate([r[2] for r in res if r is not None]), next_logp=nlp)
            os.replace(tmp, path)
            done_pos += len(planes)
            el = time.time() - t0
            left = len(chunks) - ci - 1
            log(f"塊 {ci + 1}/{len(chunks)}：{len(planes)} 個盤面；累計 {done_pos / el:.0f} 盤面/秒；"
                f"β 平均 {sc.mean():.3f}；預估剩 {left * el / (ci + 1) / 60:.0f} 分")
    log("完成")


if __name__ == "__main__":
    main()
