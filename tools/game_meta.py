"""每盤的對局資訊特徵（0 GPU）：勝負代理 + 讓先 × 執色。棋譜沒有 RE（勝負），只能用代理。

    python tools/game_meta.py --games work/se/games_se.csv.gz --out-e1 results/meta_e1.npz --out-e1more results/meta_e1more.npz

每盤（目標玩家的角度）：
  hd、is_black、hd×is_black（讓先時執黑 = 較弱的一方）、log 手數、最後一手是目標玩家下的（≈ 對手認輸或超時）、
  目標玩家提子數 / 被提子數（各除以手數）、終局盤上子數差（目標 − 對手，除以 361）
"""
import argparse
import math
import os
import re
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safe_npz  # noqa: E402
from se_beta import MOVE, NB, N, remove_if_dead  # noqa: E402

HDRE = re.compile(r"HD\[(\d+)\]")
NAMES = ["hd", "is_black", "hd_x_black", "log_moves", "last_by_target", "cap_by_target", "cap_by_opp", "stone_diff"]


def one(a):
    sgf, color = a
    h = HDRE.search(sgf)
    hd = int(h.group(1)) if h else 0
    me_t = 1 if color == "B" else 2
    board = [0] * (N * N)
    cap = {1: 0, 2: 0}
    moves = MOVE.findall(sgf)
    last = None
    for c, m in moves:
        me = 1 if c == "B" else 2
        p = (ord(m[1]) - 97) * N + (ord(m[0]) - 97)
        if board[p] != 0:
            break
        board[p] = me
        for n in NB[p]:
            if board[n] == 3 - me:
                cap[me] += remove_if_dead(board, n)
        cap[3 - me] += remove_if_dead(board, p)
        last = me
    nm = max(len(moves), 1)
    bt = board.count(me_t)
    bo = board.count(3 - me_t)
    isb = float(me_t == 1)
    return [min(hd, 1), isb, min(hd, 1) * isb, math.log(nm), float(last == me_t),
            cap[me_t] / nm, cap[3 - me_t] / nm, (bt - bo) / 361]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="work/se/games_se.csv.gz")
    ap.add_argument("--out-e1", default="results/meta_e1.npz")
    ap.add_argument("--out-e1more", default="results/meta_e1more.npz")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    g = pd.read_csv(a.games)
    with Pool(a.workers) as pool:
        F = np.array(pool.map(one, list(zip(g["sgf"], g["color"])), chunksize=200), dtype=np.float32)
    for name, ref, out in (("e1", "results/e1_features.npz", a.out_e1), ("e1more", "results/e1more_features.npz", a.out_e1more)):
        m = (g["set"] == name).to_numpy()
        sub = g[m].sort_values("i")
        r = safe_npz.load(ref)
        assert (sub["key"].to_numpy() == r["keys"]).all()
        np.savez(out, keys=r["keys"], feats=F[m][np.argsort(g[m]["i"].to_numpy())], names=np.array(NAMES))
        print(name, len(sub), "→", out)
    d = pd.DataFrame(F, columns=NAMES)
    print(d.describe().T[["mean", "std"]].round(3))


if __name__ == "__main__":
    main()
