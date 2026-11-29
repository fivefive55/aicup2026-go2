"""OID v2：用比賽一的多種習慣（tools/id_habits.py）認出每盤棋的對手 → 對手段位分布。

v1（opp_rank.py）只用開局前 6 手，單盤本人排第一 14%。v2 用比賽一 Public 1.0 的習慣：
  open（前 5 手 + 相同手順之後下哪）、opp / own（相對對手 / 自己上一手的位移）、pat（3×3 棋形）、copen（角部對齊開局）、hd、len。
每位玩家：全部訓練棋本人那一方的 token 計數；分數 = Σ_family w_f Σ_t q_t · log(1 + λ c_jt / ((1−λ) N_jf p_g(t)))
（Jelinek-Mercer 平滑的 log 似然比，沒出現的 token 對每位玩家是同一個常數，可省略）→ 稀疏矩陣一次算完全部候選人。

另外先留 3,000 盤（1,000 位玩家各 3 盤）不進統計表，量單盤認人準確率（跟 v1 的 14% 比）。
輸出 results/oid2_e1_features.npz：keys、post[g, 溫度, 10]、temps（格式同 opp_rank.py，e1_eval.py --oid 直接吃）。

    python tools/oid2.py --out results/oid2_e1_features.npz --nproc 6
"""
import argparse
import glob
import os
import sys
import time
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(__file__))
import id_habits as IH  # noqa: E402

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
BASE_FAMS = ("open", "opp", "own", "pat", "copen", "hd", "len")
EXTRA_FAMS = ("line", "patph", "rel2")   # 11/15 新增：整盤落子習慣（比賽一沒有）
FAMS = BASE_FAMS + EXTRA_FAMS
TEMPS = (1.0, 2.0, 4.0, 8.0, 16.0)
_ON = set(FAMS)   # 權重 > 0 的習慣（worker 用 initializer 設定）


def init_worker(on):
    global _ON
    _ON = set(on)


def extra_tokens(sgf, color, names):
    """line：自己落點離邊幾線 × 階段；patph：3×3 棋形 × 階段；rel2：（相對對手上一手, 相對自己上一手）的位移組合。"""
    me = "W" if str(color).upper().startswith("W") else "B"
    out = {n: [] for n in names}
    board = {}
    get = lambda a, b: board.get((a, b), 0)  # noqa: E731
    last_opp = last_own = None
    for n, (c, m) in enumerate(IH.MOVE.findall(sgf)):
        if len(m) != 2:
            continue
        p = (IH.COORD[m[0]], IH.COORD[m[1]])
        if c == me:
            ph = 0 if n < 50 else (1 if n < 150 else 2)
            if "line" in out:
                out["line"].append(f"{ph}:{min(p[0], p[1], 18 - p[0], 18 - p[1], 6)}")
            if "patph" in out:
                out["patph"].append(f"{ph}:{IH._shape(get, p[0], p[1], me == 'W')}")
            if "rel2" in out and last_opp is not None and last_own is not None:
                out["rel2"].append(f"{IH.rel(last_opp, p)}|{IH.rel(last_own, p)}")
            last_own = p
        else:
            last_opp = p
        board[p] = 1 if c == "B" else 2
    return out


def tok_ids(sgf, color):
    base = [f for f in BASE_FAMS if f in _ON]
    f = IH.feats(sgf, base, color)
    ex = [n for n in EXTRA_FAMS if n in _ON]
    if ex:
        f.update(extra_tokens(sgf, color, ex))
    out = []
    for fi, name in enumerate(FAMS):
        for t in f.get(name, ()):
            out.append((fi << 32) | zlib.crc32(f"{name}|{t}".encode()))
    return np.array(out, dtype=np.int64)


def job_index(args):
    """一批（玩家編號, 執色, sgf）→ (key = 玩家 << 40 | token, 次數)。--reverse 時傳進來的執色已經換成對手的。"""
    ps, cs, ss = args
    keys = [(np.int64(p) << 40) | tok_ids(s, c) for p, c, s in zip(ps, cs, ss)]
    k, n = np.unique(np.concatenate(keys), return_counts=True)
    return k, n


def job_query(args):
    cs, ss = args
    return [tok_ids(s, c) for c, s in zip(cs, ss)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/training")
    ap.add_argument("--tests", default="data/tests")
    ap.add_argument("--e1", default="results/e1_features.npz")
    ap.add_argument("--out", default="results/oid2_e1_features.npz")
    ap.add_argument("--weights", default="open=1,opp=1,own=1,pat=0.3,copen=1,hd=1,len=1")
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--nproc", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true", help="只量留出盤的單盤認人（調權重用）")
    ap.add_argument("--keep-frac", type=float, default=1.0,
                    help="模擬正式測試：候選名單隨機只留這個比例的玩家（其餘當作「不在名單裡的對手」）；1 = 全部")
    ap.add_argument("--keep-seed", type=int, default=7)
    ap.add_argument("--reverse", action="store_true",
                    help="反查：每位訓練玩家 B 的統計表改用「B 的棋裡對手那一方」；查詢改用題目本人那一方 → 誰常跟這位玩家對下")
    a = ap.parse_args()
    import safe_npz
    W = {k: float(v) for k, v in (x.split("=") for x in a.weights.split(","))}
    on = [f for f in FAMS if W.get(f, 0) > 0]
    init_worker(on)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    tr = pd.concat([pd.read_csv(f, usecols=["player_id", "game_id", "rank", "color", "sgf_content"], dtype=str)
                    for f in sorted(glob.glob(os.path.join(a.train, "train_*.csv")))], ignore_index=True)
    pids = np.array(sorted(tr["player_id"].unique()))
    pidx = {p: i for i, p in enumerate(pids)}
    P = len(pids)
    prank = np.array([RANKS.index(r) for r in tr.groupby("player_id")["rank"].first().reindex(pids)])
    onehot = np.eye(10)[prank]
    tr["p"] = tr["player_id"].map(pidx).astype(np.int64)
    tr["key"] = tr["rank"] + ":" + tr["game_id"]
    # 留出 3,000 盤量單盤認人準確率
    big = tr.groupby("p").size()
    big = big[big >= 40].index.to_numpy()
    held = np.concatenate([rng.choice(tr.index[tr["p"] == p], 3, replace=False) for p in rng.choice(big, 1000, replace=False)])
    idx_mask = np.ones(len(tr), bool)
    idx_mask[held] = False
    print(f"讀入 {len(tr):,} 盤（{time.time() - t0:.0f} 秒）；統計表用 {idx_mask.sum():,} 盤、留出 {len(held):,} 盤", flush=True)

    ix = tr[idx_mask]
    B = 20000
    icol = ix["color"].to_numpy()
    if a.reverse:
        icol = np.where(icol == "B", "W", "B")
    batches = [(ix["p"].to_numpy()[s:s + B], icol[s:s + B], ix["sgf_content"].to_numpy()[s:s + B])
               for s in range(0, len(ix), B)]
    ks, ns = [], []
    with Pool(a.nproc, initializer=init_worker, initargs=(on,)) as pool:
        for i, (k, n) in enumerate(pool.imap_unordered(job_index, batches)):
            ks.append(k)
            ns.append(n)
            if i % 10 == 0:
                print(f"  統計表 {i + 1}/{len(batches)} 批（{time.time() - t0:.0f} 秒）", flush=True)
    k = np.concatenate(ks)
    n = np.concatenate(ns)
    del ks, ns
    order = np.argsort(k, kind="stable")
    k, n = k[order], n[order]
    uk, start = np.unique(k, return_index=True)
    cnt = np.add.reduceat(n, start).astype(np.float64)
    del k, n
    pl = (uk >> 40).astype(np.int64)
    tok = uk & ((1 << 40) - 1)
    fam = (tok >> 32).astype(np.int64)
    vocab, col = np.unique(tok, return_inverse=True)
    V = len(vocab)
    # 全體分布 p_g（每個 family 內）與每位玩家每個 family 的總數 N_jf
    tot_t = np.bincount(col, weights=cnt, minlength=V)
    vfam = (vocab >> 32).astype(np.int64)
    tot_f = np.bincount(vfam, weights=tot_t, minlength=len(FAMS))
    pg = tot_t / tot_f[vfam]
    Njf = np.zeros((P, len(FAMS)))
    np.add.at(Njf, (pl, fam), cnt)
    w = np.array([W.get(f, 0.0) for f in FAMS])
    val = w[fam] * np.log1p(a.lam * cnt / ((1 - a.lam) * Njf[pl, fam] * pg[col]))
    L = sp.csr_matrix((val, (pl, col)), shape=(P, V)).T.tocsr()   # [V, P]
    print(f"統計表完成：{len(uk):,} 個（玩家, token）、詞彙 {V:,}（{time.time() - t0:.0f} 秒）", flush=True)
    vpos = pd.Series(np.arange(V), index=vocab)

    def score(tok_lists):
        rows, cols, vals = [], [], []
        for i, t in enumerate(tok_lists):
            c = vpos.reindex(t).to_numpy()
            c = c[~np.isnan(c)].astype(np.int64)
            if len(c):
                cc, nn = np.unique(c, return_counts=True)
                rows.append(np.full(len(cc), i))
                cols.append(cc)
                vals.append(nn.astype(np.float64))
        Q = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(tok_lists), V))
        return (Q @ L).toarray()

    def query_tokens(colors, sgfs, pool):
        B2 = 2000
        parts = pool.map(job_query, [(colors[s:s + B2], sgfs[s:s + B2]) for s in range(0, len(sgfs), B2)])
        return [t for p in parts for t in p]

    with Pool(a.nproc, initializer=init_worker, initargs=(on,)) as pool:
        # 1. 留出盤：本人那一方 → 認人準確率
        h = tr.loc[held]
        S = np.concatenate([score(query_tokens(h["color"].to_numpy()[s:s + 3000], h["sgf_content"].to_numpy()[s:s + 3000], pool))
                            for s in range(0, len(h), 3000)])
        true = h["p"].to_numpy()
        rk = (S > S[np.arange(len(S)), true][:, None]).sum(1)
        print(f"單盤認人（留出 {len(h):,} 盤，本人那一方）：第一名 {np.mean(rk == 0):.3f}、前 10 {np.mean(rk < 10):.3f}、"
              f"前 100 {np.mean(rk < 100):.3f}（v1 開局 token：第一名 0.141）", flush=True)
        for T in TEMPS:
            pp = np.exp((S - S.max(1, keepdims=True)) / T)
            er = (pp @ onehot) / pp.sum(1, keepdims=True) @ np.arange(10)
            print(f"  T={T}：本人那一方「期望段位」跟本人段位相關 {np.corrcoef(er, prank[true])[0, 1]:.3f}")

        if a.eval_only:
            print(f"只量認人（{a.weights}，λ {a.lam}）；{time.time() - t0:.0f} 秒")
            return
        # 2. E1 的盤：對手那一方 → 對手段位分布
        z = safe_npz.load(a.e1)
        keys, kind, player, color = (np.asarray(z[c]) for c in ("keys", "kind", "player", "color"))
        sgf_of = dict(zip(tr["key"], tr["sgf_content"]))
        for split in ("public", "private"):
            t = pd.read_csv(os.path.join(a.tests, f"rank_prediction_test_{split}.csv"), dtype=str, keep_default_na=False)
            for _, r in t.iterrows():
                for i in range(1, int(r["num_games"]) + 1):
                    sgf_of[f"{r['question_id']}#{i}"] = r[f"sgf_{i}"]
        opp_col = color if a.reverse else np.where(color == "B", "W", "B")   # 反查：查詢用本人那一方
        keep = np.random.default_rng(a.keep_seed).random(P) < a.keep_frac
        if a.keep_frac < 1:
            print(f"  模擬名單：只留 {keep.sum():,}/{P:,} 位候選（{a.keep_frac:.0%}）", flush=True)
        post = np.zeros((len(keys), len(TEMPS), 10), np.float32)
        pmax = np.zeros((len(keys), len(TEMPS)), np.float32)   # 認人信心：第一名玩家的後驗機率
        marg = np.zeros(len(keys), np.float32)
        own = np.array([pidx.get(p, -1) if k == "val" else -1 for p, k in zip(player, kind)])
        for s in range(0, len(keys), 3000):
            e = min(len(keys), s + 3000)
            S = score(query_tokens(opp_col[s:e], [sgf_of[k] for k in keys[s:e]], pool))
            o = own[s:e]
            S[np.flatnonzero(o >= 0), o[o >= 0]] = -np.inf   # 驗證玩家本人不當候選
            if a.keep_frac < 1:
                S[:, ~keep] = -np.inf                         # 模擬：不在名單裡的玩家不能當候選
            S -= S.max(1, keepdims=True)
            srt = np.sort(S, 1)
            marg[s:e] = srt[:, -1] - srt[:, -2]          # 第一名減第二名（S 已減掉最大值，第一名 = 0）
            for ti, T in enumerate(TEMPS):
                pp = np.exp(S / T)
                post[s:e, ti] = (pp @ onehot) / pp.sum(1, keepdims=True)
                pmax[s:e, ti] = pp.max(1) / pp.sum(1)
            print(f"  E1 對手 {e:,}/{len(keys):,}（{time.time() - t0:.0f} 秒）", flush=True)
    np.savez_compressed(a.out, keys=keys, post=post, pmax=pmax, margin=marg, temps=np.array(TEMPS))
    v = kind == "val"
    y = np.array([RANKS.index(r) for r in np.asarray(z["rank"])[v]])
    for ti, T in enumerate(TEMPS):
        print(f"  T={T}：單盤「對手期望段位」跟本人段位相關 {np.corrcoef(post[v, ti] @ np.arange(10), y)[0, 1]:.3f}（v1 0.423）")
    print(f"完成 → {a.out}（{time.time() - t0:.0f} 秒）")


if __name__ == "__main__":
    main()
