"""OIDNN 前處理（Linux GPU 伺服器 CPU）：100 萬盤訓練棋 + E1 / E1MORE / 測試的查詢盤 → 神經網路對手分類器的輸入。

每盤（某一方 = 目標）：
  bag：oid2 的習慣 token（open、opp、own、pat、copen、hd、len；目標那一方）→ 乘法 hash 到 2^NB_BITS 個桶（CSR）
  seq：前 MAXLEN 手，每手 = 座標×2 + 是不是目標那一方 + 1（0 = 補位）、落子前 3×3 棋形（從落子方看，對稱取最小）+ 1
訓練列：全部訓練棋本人那一方，標籤 = 玩家編號（8,007 類）。
  排除：E1 / E1MORE 的驗證題盤（查詢時要問它們的對手 → 跟正式測試一樣「沒看過這盤」）；
  另外留出 10,000 盤（隨機，玩家 ≥10 盤）量單盤認人。
查詢列：E1 / E1MORE 每一列的「對手那一方」（驗證盤從訓練棋取 sgf、測試盤從測試檔）。

    python oidnn_prep.py --data data --out prep --nproc 40
"""
import argparse
import glob
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "data")
import id_habits as IH  # noqa: E402
import oid2  # noqa: E402
import safe_npz  # noqa: E402

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
ON = ["open", "opp", "own", "pat", "copen", "hd", "len"]
NB_BITS = 21
MAXLEN = 200
GOLD = np.uint64(11400714819323198485)


def encode(args):
    colors, sgfs = args
    bags, seqs, shps, fams = [], [], [], []
    for c, s in zip(colors, sgfs):
        t = oid2.tok_ids(s, c).astype(np.uint64)
        bags.append(((t * GOLD) >> np.uint64(64 - NB_BITS)).astype(np.int32))
        fams.append((t >> np.uint64(32)).astype(np.int8))   # 習慣種類（oid2.FAMS 的順序；NB 依種類正規化用）
        me = "W" if str(c).upper().startswith("W") else "B"
        board = {}
        get = lambda a, b: board.get((a, b), 0)  # noqa: E731
        sq = np.zeros(MAXLEN, np.uint16)
        sh = np.zeros(MAXLEN, np.uint16)
        n = 0
        for col, m in IH.MOVE.findall(s):
            if n >= MAXLEN:
                break
            side = 1 if col == me else 0
            if len(m) != 2:
                sq[n] = 361 * 2 + side + 1
                n += 1
                continue
            p = (IH.COORD[m[0]], IH.COORD[m[1]])
            sq[n] = (p[1] * 19 + p[0]) * 2 + side + 1
            sh[n] = IH._shape(get, p[0], p[1], col == "W") + 1
            board[p] = 1 if col == "B" else 2
            n += 1
        seqs.append(sq)
        shps.append(sh)
    return bags, np.stack(seqs), np.stack(shps), fams


def run(pool, colors, sgfs, tag, t0):
    B = 2000
    parts = pool.imap(encode, [(colors[s:s + B], sgfs[s:s + B]) for s in range(0, len(sgfs), B)])
    bags, seqs, shps, fams = [], [], [], []
    for i, (b, q, h, f) in enumerate(parts):
        bags += b
        fams += f
        seqs.append(q)
        shps.append(h)
        if i % 50 == 0:
            print(f"  {tag} {min(len(sgfs), (i + 1) * B):,}/{len(sgfs):,}（{time.time() - t0:.0f} 秒）", flush=True)
    ptr = np.zeros(len(bags) + 1, np.int64)
    ptr[1:] = np.cumsum([len(b) for b in bags])
    return ptr, np.concatenate(bags), np.concatenate(seqs), np.concatenate(shps), np.concatenate(fams)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="prep")
    ap.add_argument("--nproc", type=int, default=40)
    ap.add_argument("--held", type=int, default=10000)
    ap.add_argument("--qsrc", default="e1_features,e1more_features",
                    help="查詢列來源（data/<名>_keys.npz）；低活躍玩家加 lowact_features（他們的盤也從訓練排除）")
    ap.add_argument("--opp", action="store_true", help="另外輸出 trainopp.npz：每盤訓練棋對手那一方的 token（列 = 全部 100 萬盤）")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    oid2.init_worker(ON)
    tr = pd.concat([pd.read_csv(f, usecols=["player_id", "game_id", "rank", "color", "sgf_content"], dtype=str)
                    for f in sorted(glob.glob(os.path.join(a.data, "train_*.csv.gz")))], ignore_index=True)
    pids = np.array(sorted(tr["player_id"].unique()))
    pidx = {p: i for i, p in enumerate(pids)}
    prank = np.array([RANKS.index(r) for r in tr.groupby("player_id")["rank"].first().reindex(pids)])
    tr["p"] = tr["player_id"].map(pidx).astype(np.int64)
    tr["key"] = tr["rank"] + ":" + tr["game_id"]
    print(f"訓練棋 {len(tr):,} 盤、玩家 {len(pids):,}（{time.time() - t0:.0f} 秒）", flush=True)

    # 查詢列（E1 + E1MORE）
    sgf_of = dict(zip(tr["key"], tr["sgf_content"]))
    for split in ("public", "private"):
        t = pd.read_csv(os.path.join(a.data, f"rank_prediction_test_{split}.csv.gz"), dtype=str, keep_default_na=False)
        for _, r in t.iterrows():
            for i in range(1, int(r["num_games"]) + 1):
                sgf_of[f"{r['question_id']}#{i}"] = r[f"sgf_{i}"]
    qk, qc, qown, qsrc = [], [], [], []
    qkeys_val = set()
    for src in a.qsrc.split(","):
        z = np.load(os.path.join(a.data, src + "_keys.npz"))   # 本機轉好的純字串版（Linux GPU 伺服器 的 numpy 讀不了 numpy 2 的物件陣列）
        keys, kind, player, color = (np.asarray(z[c]) for c in ("keys", "kind", "player", "color"))
        for k, kd, pl, c in zip(keys, kind, player, color):
            qk.append(k)
            qc.append("W" if c == "B" else "B")
            qown.append(pidx.get(pl, -1) if kd != "test" else -1)
            qsrc.append(src)
            if kd != "test":
                qkeys_val.add(k)
    excl = tr["key"].isin(qkeys_val).to_numpy()
    print(f"查詢 {len(qk):,} 列；訓練排除驗證題盤 {excl.sum():,} 盤", flush=True)
    rng = np.random.default_rng(0)
    cnt = tr.groupby("p").size()
    ok = np.flatnonzero((~excl) & (cnt.reindex(tr["p"]).to_numpy() >= 10))
    held = np.zeros(len(tr), bool)
    held[rng.choice(ok, a.held, replace=False)] = True
    split = np.where(excl, 2, np.where(held, 1, 0)).astype(np.int8)   # 0 訓練、1 留出、2 驗證題盤（不用）
    np.savez(os.path.join(a.out, "meta.npz"), pids=pids, prank=prank, label=tr["p"].to_numpy(), split=split,
             qkeys=np.array(qk), qown=np.array(qown), qsrc=np.array(qsrc))
    use = np.flatnonzero(split < 2)
    with Pool(a.nproc, initializer=oid2.init_worker, initargs=(ON,)) as pool:
        ptr, idx, seq, shp, fam = run(pool, tr["color"].to_numpy()[use], tr["sgf_content"].to_numpy()[use], "訓練棋", t0)
        np.savez(os.path.join(a.out, "train.npz"), rows=use, ptr=ptr, idx=idx, seq=seq, shp=shp, fam=fam)
        ptr, idx, seq, shp, fam = run(pool, np.array(qc), [sgf_of[k] for k in qk], "查詢", t0)
        np.savez(os.path.join(a.out, "query.npz"), ptr=ptr, idx=idx, seq=seq, shp=shp, fam=fam)
        if a.opp:   # 100 萬盤訓練棋的「對手那一方」（匿名、沒標籤）：給匿名對手庫 / 個人配對分布用（11/16 第四輪討論）
            oc = np.where(tr["color"].to_numpy() == "B", "W", "B")
            ptr, idx, seq, shp, fam = run(pool, oc, tr["sgf_content"].to_numpy(), "對手那一方", t0)
            np.savez(os.path.join(a.out, "trainopp.npz"), ptr=ptr, idx=idx, seq=seq, shp=shp, fam=fam,
                     owner=tr["p"].to_numpy(), split=split)
    print(f"完成 →（{time.time() - t0:.0f} 秒）", flush=True)


if __name__ == "__main__":
    main()
