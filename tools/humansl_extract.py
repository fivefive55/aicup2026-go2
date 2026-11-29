"""E1 主程式（Windows GPU 機上跑）：KataGo Human SL 在各棋力 profile 下，目標玩家每一手的 log p。

步驟（每一步做完都存檔，當機後再跑一次會從斷掉的地方接著做）：
  1. 選棋：正式測試 800 題的全部棋局；驗證用的訓練玩家：每個等級最多 --per-rank 位玩家，
     每人取同一執色、HD 0/1 的 20 盤（跟正式測試一樣單一執色）。→ work/e1/games.csv
  2. 選「對局來源」中繼資料：前 --sweep-games 盤用 fox / ogs / kgs 各算一次，
     平均 log p 最高（= 模型覺得最像）的那個用在全部。→ work/e1/source.txt
  3. 主計算：每 --chunk 盤一個檔 work/e1/chunks/*.npz；CPU 進程重播棋局抽盤面，GPU 算 12 個 profile。
     每批開始前（最多每 5 分鐘一次）檢查有沒有別的資料夾的 Python 插進來，有就等（tools/waitturn.py）。
  4. 合併 → results/e1_features.npz（要傳回的檔）

    python tools/humansl_extract.py --train data/training --tests data/tests --ckpt models/b18c384nbt-humanv0.ckpt

E1MORE（多算一批玩家，只給合併器當訓練資料）：
    python tools/humansl_extract.py ... --work work/e1more --out results/e1more_features.npz \
        --no-tests --exclude work/e1/games.csv --source ogs --per-rank 250 --seed 1
"""
import argparse
import glob
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import humansl as H
import waitturn
from parallel import ResilientPool

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
NFOLD = 5


def fold_of(pid):  # 跟 rank_habits.py 同一個切法
    return int(hashlib.md5(pid.encode()).hexdigest(), 16) % NFOLD


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------- 1. 選棋 ----------
def select_games(train, tests, per_rank, games_per_player, seed, exclude=frozenset(), with_tests=True, min_games=0):
    """exclude：這些玩家不選（E1MORE：排除第一次 E1 已經算過的 2,000 位驗證玩家）。
    min_games：同一執色至少幾盤（預設 = games_per_player）；低活躍玩家（lowact_pick.py）用 5，每人取 min(盤數, games_per_player)。"""
    min_games = min_games or games_per_player
    rows = []
    for split in (("public", "private") if with_tests else ()):
        t = pd.read_csv(os.path.join(tests, f"rank_prediction_test_{split}.csv"), dtype=str, keep_default_na=False)
        for _, r in t.iterrows():
            for i in range(1, int(r["num_games"]) + 1):
                rows.append(dict(kind="test", key=f"{r['question_id']}#{i}", qid=r["question_id"], player="", rank="",
                                 fold=-1, color=r[f"color_{i}"], src="test", row=i))
    rng = np.random.default_rng(seed)
    for r in RANKS:
        d = pd.read_csv(os.path.join(train, f"train_{r}.csv"), usecols=["player_id", "game_id", "color", "sgf_content"], dtype=str)
        d["row"] = np.arange(len(d))
        hd = d["sgf_content"].str.extract(r"HD\[(\d+)\]")[0].fillna("0").astype(int)
        d = d[hd <= 1]
        cnt = d.groupby(["player_id", "color"]).size().reset_index(name="n")
        cnt = cnt[(cnt["n"] >= min_games) & ~cnt["player_id"].isin(exclude)]
        cnt = cnt.sort_values("n", ascending=False).drop_duplicates("player_id")
        cnt = cnt.sort_values("player_id")
        pick = cnt.iloc[rng.permutation(len(cnt))[:per_rank]]
        for pid, col in zip(pick["player_id"], pick["color"]):
            g = d[(d["player_id"] == pid) & (d["color"] == col)]
            g = g.iloc[rng.permutation(len(g))[:games_per_player]]
            for gid, row in zip(g["game_id"], g["row"]):
                rows.append(dict(kind="val", key=f"{r}:{gid}", qid="", player=pid, rank=r, fold=fold_of(pid),
                                 color=col, src=f"train_{r}.csv", row=int(row)))
        log(f"  {r}：{len(pick)} 位玩家（同一執色 ≥ {games_per_player} 盤{'、排除已算過的' if exclude else ''}有 {len(cnt)} 位）")
    games = pd.DataFrame(rows)
    # 順序：先正式測試（保證一定交得出檔），再驗證玩家依等級輪流（中途停下來時各等級都有）
    val = games[games["kind"] == "val"].copy()
    prio = {p: i for i, p in enumerate(rng.permutation(val["player"].unique()))}
    val["prio"] = val["player"].map(prio)
    val = val.sort_values(["prio", "key"]).drop(columns="prio")
    return pd.concat([games[games["kind"] == "test"], val], ignore_index=True)


def load_sgfs(games, train, tests):
    """games 的每一列 → sgf 字串（依 src 分組讀檔）。"""
    sgf = pd.Series(index=games.index, dtype=object)
    for src, g in games.groupby("src"):
        if src == "test":
            for split in ("public", "private"):
                t = pd.read_csv(os.path.join(tests, f"rank_prediction_test_{split}.csv"), dtype=str, keep_default_na=False)
                t = t.set_index("question_id")
                m = g[g["qid"].str.startswith("pub_" if split == "public" else "priv_")]
                sgf[m.index] = [t.at[q, f"sgf_{i}"] for q, i in zip(m["qid"], m["row"])]
        else:
            d = pd.read_csv(os.path.join(train, src), usecols=["sgf_content"], dtype=str)
            sgf[g.index] = d["sgf_content"].to_numpy()[g["row"].to_numpy()]
    return sgf


# ---------- 排隊（執行中）：別的資料夾的 Python 插進來就暫停；最多每 5 分鐘查一次 ----------
_last_check = [0.0]


def wait_others(no_wait=False):
    if no_wait or time.time() - _last_check[0] < 300:
        return
    if waitturn.other_pythons(mode="mid"):
        waitturn.wait_turn(check_gpu=False, log=log, mode="mid")
    _last_check[0] = time.time()


# ---------- 3. 主計算 ----------
def positions_job(args):
    """worker：一盤棋 → 盤面特徵（不碰 GPU）。"""
    sgf, color, cfg = args
    from features import Features
    feats = Features(cfg, 19)
    return H.game_positions(sgf, color, feats)


def prepare(pool, cfg, sgfs, colors):
    """CPU：重播棋局、抽盤面（KataGo 的 Python 盤面編碼，整盤平均每手約 12 ms，所以要多進程）。"""
    return pool.map(positions_job, [(s, c, cfg) for s, c in zip(sgfs, colors)], chunksize=2)


def run_chunk(model, cfg, pool, sgfs, colors, profiles, metas, batch, dtype):
    return evaluate(model, prepare(pool, cfg, sgfs, colors), profiles, metas, batch, dtype)


def evaluate(model, res, profiles, metas, batch, dtype):
    """GPU：每個盤面 × 每個 profile 的 log p，彙整成每盤的 sums / cnts / top1。"""
    import torch
    P = len(profiles)
    n = len(res)
    sums = np.zeros((n, P, len(H.PHASES) + 1), dtype=np.float32)
    cnts = np.zeros((n, len(H.PHASES) + 1), dtype=np.int32)
    top1 = np.zeros((n, P), dtype=np.int32)
    gidx, bins, globs, mpos, plas, mno = [], [], [], [], [], []
    for gi, r in enumerate(res):
        if r is None:
            continue
        b, g, mp, ist, pl, mn = r
        gidx.append(np.full(len(b), gi)); bins.append(b); globs.append(g); mpos.append(mp); plas.append(pl); mno.append(mn)
    if not bins:
        return sums, cnts, top1
    gidx = np.concatenate(gidx); bins = np.concatenate(bins); globs = np.concatenate(globs)
    mpos = np.concatenate(mpos); plas = np.concatenate(plas); ph = H.phase_of(np.concatenate(mno))
    np.add.at(cnts, (gidx, ph), 1)
    per = max(1, batch // P)
    with torch.no_grad():
        for s in range(0, len(bins), per):
            e = min(s + per, len(bins))
            k = e - s
            b = torch.as_tensor(bins[s:e], device=model.device).float().repeat_interleave(P, 0)
            g = torch.as_tensor(globs[s:e], device=model.device).repeat_interleave(P, 0)
            m = torch.as_tensor(metas[np.tile(np.arange(P), k), np.repeat(plas[s:e], P)], device=model.device)
            with torch.autocast("cuda", dtype=dtype, enabled=(model.device.type == "cuda" and dtype != torch.float32)):
                logits = model.postprocess_output(model(b, g, input_meta=m))[0][0][:, 0, :]
            lp = torch.log_softmax(logits.float(), dim=1).view(k, P, -1)
            mp = torch.as_tensor(mpos[s:e], device=model.device)
            chosen = lp.gather(2, mp.view(k, 1, 1).expand(k, P, 1)).squeeze(2).cpu().numpy()  # [k, P]
            best = (lp.argmax(dim=2) == mp.view(k, 1)).cpu().numpy()
            for j in range(P):
                np.add.at(sums[:, j, :], (gidx[s:e], ph[s:e]), chosen[:, j])
                np.add.at(top1[:, j], gidx[s:e], best[:, j].astype(np.int32))
    return sums, cnts, top1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/training")
    ap.add_argument("--tests", default="data/tests")
    ap.add_argument("--ckpt", default="models/b18c384nbt-humanv0.ckpt")
    ap.add_argument("--work", default="work/e1")
    ap.add_argument("--out", default="results/e1_features.npz")
    ap.add_argument("--profiles", default=",".join(H.DEFAULT_PROFILES))
    ap.add_argument("--per-rank", type=int, default=200)
    ap.add_argument("--games-per-player", type=int, default=20)
    ap.add_argument("--min-games", type=int, default=0, help="同一執色至少幾盤（預設 = --games-per-player）；低活躍玩家用 5")
    ap.add_argument("--shard", default="", help="i/n：只做第 i 份（0 起算，共 n 份；兩張 GPU 分開跑，各自的 --work）")
    ap.add_argument("--chunk", type=int, default=60)
    ap.add_argument("--sweep-games", type=int, default=120)
    ap.add_argument("--batch", type=int, default=768, help="一次送進 GPU 的（盤面 × profile）數")
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="測試用：只做前幾盤")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-wait", action="store_true", help="執行中不檢查別人的程式")
    ap.add_argument("--exclude", help="games.csv（上一次的選棋結果）：裡面的驗證玩家這次不選")
    ap.add_argument("--no-tests", action="store_true", help="不算正式測試的棋（E1MORE：測試已經算過）")
    ap.add_argument("--source", help="直接指定對局來源（fox / ogs / kgs），不重跑步驟 2")
    args = ap.parse_args()
    import torch
    profiles = args.profiles.split(",")
    os.makedirs(os.path.join(args.work, "chunks"), exist_ok=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    gpath = os.path.join(args.work, "games.csv")
    if not os.path.exists(gpath):
        log("1. 選棋")
        exclude = frozenset()
        if args.exclude:
            old = pd.read_csv(args.exclude, dtype=str, keep_default_na=False)
            exclude = frozenset(old.loc[old["kind"] == "val", "player"])
            log(f"  排除 {args.exclude} 裡的 {len(exclude):,} 位玩家")
            if not exclude:
                raise SystemExit(f"{args.exclude} 裡沒有驗證玩家，檔案不對")
        select_games(args.train, args.tests, args.per_rank, args.games_per_player, args.seed, exclude,
                     not args.no_tests, args.min_games).to_csv(gpath, index=False)
    games = pd.read_csv(gpath, dtype={"qid": str, "player": str, "rank": str, "key": str}, keep_default_na=False)
    if args.shard:
        si, sn = map(int, args.shard.split("/"))
        games = games.iloc[si::sn]
    if args.limit:
        games = games.iloc[:args.limit]
    log(f"1. 共 {len(games):,} 盤：正式測試 {int((games['kind'] == 'test').sum()):,}、驗證 {int((games['kind'] == 'val').sum()):,}")
    games["sgf"] = load_sgfs(games, args.train, args.tests)

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.precision]
    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    if device != args.device:
        log("[警告] 沒有 CUDA，改用 CPU（會非常慢）")
    model = H.load(args.ckpt, device)
    cfg = model.config
    log(f"模型載入完成：{device}，精度 {args.precision}")

    with ResilientPool(args.nproc) as pool:
        # 精度檢查：同一批在 fp32 與指定精度下的 log p 差多少
        if device.startswith("cuda") and dtype != torch.float32:
            sub = games.iloc[:4]
            M = H.meta_rows(profiles, "fox")
            a = run_chunk(model, cfg, pool, sub["sgf"], sub["color"], profiles, M, args.batch, torch.float32)[0]
            b = run_chunk(model, cfg, pool, sub["sgf"], sub["color"], profiles, M, args.batch, dtype)[0]
            c = np.maximum(np.abs(a.sum(axis=2)), 1e-9)   # log p 總和是負的：舊版沒取絕對值，印出的 2.49e+08 是算式錯，不是精度問題
            log(f"精度檢查（4 盤）：每盤 log p 總和的相對差 最大 {np.abs((b.sum(axis=2) - a.sum(axis=2)) / c).max():.2e}")

        # 2. 對局來源
        spath = os.path.join(args.work, "source.txt")
        if args.source and not os.path.exists(spath):
            if args.source not in H.SOURCES:
                raise SystemExit(f"--source 要是 {list(H.SOURCES)} 之一")
            with open(spath, "w") as f:
                f.write(args.source)
            log(f"2. 對局來源直接用 {args.source}（跟第一次 E1 一樣）")
        if not os.path.exists(spath):
            sub = games[games["kind"] == "val"].iloc[:args.sweep_games]
            res = {}
            for src in ("fox", "ogs", "kgs"):
                t0 = time.time()
                s, c, _ = run_chunk(model, cfg, pool, sub["sgf"], sub["color"], profiles, H.meta_rows(profiles, src), args.batch, dtype)
                # 每盤取「最像的 profile」的平均 log p，再平均
                per_game = (s.sum(axis=2) / np.maximum(c.sum(axis=1, keepdims=True), 1)).max(axis=1)
                res[src] = float(per_game.mean())
                log(f"2. 來源 {src}：平均 log p {res[src]:.4f}（{len(sub)} 盤、{c.sum():,} 手、{time.time() - t0:.0f} 秒）")
            best = max(res, key=res.get)
            with open(spath, "w") as f:
                f.write(best)
            log(f"2. 選用來源：{best}")
        src = open(spath).read().strip()
        M = H.meta_rows(profiles, src)

        # 3. 主計算
        nchunk = (len(games) + args.chunk - 1) // args.chunk
        todo = [ci for ci in range(nchunk) if not os.path.exists(os.path.join(args.work, "chunks", f"{ci:05d}.npz"))]
        log(f"3. 主計算：{nchunk} 批，已完成 {nchunk - len(todo)}，這次要做 {len(todo)}（來源 {src}、{len(profiles)} 個 profile）")
        t0 = time.time()
        done_pos = 0
        t_gpu = 0.0
        chunk_of = lambda ci: games.iloc[ci * args.chunk:(ci + 1) * args.chunk]  # noqa: E731
        # CPU 抽下一批的盤面，同時 GPU 算這一批（兩邊重疊，總時間 ≈ 比較慢的那一邊）
        with ThreadPoolExecutor(1) as th:
            fut = th.submit(prepare, pool, cfg, chunk_of(todo[0])["sgf"], chunk_of(todo[0])["color"]) if todo else None
            for k, ci in enumerate(todo, start=1):
                path = os.path.join(args.work, "chunks", f"{ci:05d}.npz")
                sub = chunk_of(ci)
                res = fut.result()
                if k < len(todo):
                    nxt = chunk_of(todo[k])
                    fut = th.submit(prepare, pool, cfg, nxt["sgf"], nxt["color"])
                wait_others(args.no_wait)
                t1 = time.time()
                s, c, t = evaluate(model, res, profiles, M, args.batch, dtype)
                t_gpu += time.time() - t1
                np.savez(path + ".tmp.npz", keys=sub["key"].to_numpy(), sums=s, cnts=c, top1=t)
                os.replace(path + ".tmp.npz", path)
                done_pos += int(c.sum())
                el = time.time() - t0
                if k % 5 == 0 or k == len(todo):
                    log(f"3. 第 {ci + 1}/{nchunk} 批  {done_pos / el:.0f} 手/秒（每手 {len(profiles)} 個 profile；"
                        f"GPU 忙 {100 * t_gpu / el:.0f}% 的時間）  這次已 {el / 60:.0f} 分、預估還要 {(len(todo) - k) * el / k / 60:.0f} 分")

    # 4. 合併
    parts = [np.load(p, allow_pickle=True) for p in sorted(glob.glob(os.path.join(args.work, "chunks", "*.npz")))]
    keys = np.concatenate([p["keys"] for p in parts])
    out = dict(keys=keys, sums=np.concatenate([p["sums"] for p in parts]), cnts=np.concatenate([p["cnts"] for p in parts]),
               top1=np.concatenate([p["top1"] for p in parts]), profiles=np.array(profiles), source=np.array(src),
               phases=np.array(H.PHASES))
    meta = games.drop(columns="sgf").set_index("key").loc[keys].reset_index()
    for col in ("kind", "qid", "player", "rank", "fold", "color"):
        out[col] = meta[col].to_numpy()
    np.savez_compressed(args.out, **out)
    log(f"4. 完成：{len(keys):,} / {len(games):,} 盤 → {args.out}")


if __name__ == "__main__":
    main()
