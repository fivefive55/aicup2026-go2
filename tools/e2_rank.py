"""E2：用本比賽的標籤微調 KataGo Human SL → 每一手「是幾級的人下的」（Windows GPU 機上跑）。

為什麼（README「E1 診斷」）：E1 的合併器只用到 2,000 位玩家的標籤，學習曲線還在往上；
而且 KataGo 的段位尺度跟這份資料不一樣。E2 讓網路直接從約 6,000 位玩家的標籤學「這份資料的段位標準」。

模型：Human SL b18c384nbt 的 trunk（前 --frozen 個 block 凍結、後面微調）+ 段位頭：
  [實際下的那一點的 trunk 特徵, 全盤平均, 這手在原本策略頭的 log p, 策略熵] → MLP → 10 級
  中繼資料：雙方棋力「未知」、來源 OGS（不給網路任何棋力提示）。

步驟（每一步存檔，當機後再跑一次從斷掉的地方接著做）：
  1. select  選訓練棋：排除 E1 的 2,000 位驗證玩家（work/e1/games.csv），HD 0/1，雙方執色都用；
             每位玩家最多 --per-player 盤、每級最多 --per-rank 盤；md5(玩家) % 20 == 0 的玩家只拿來監看。
  2. encode  每盤隨機取 --k 手目標玩家的手，CPU 多進程編碼盤面 → work/e2/enc/*.npz（盤面 bit 壓縮）
  3. train   GPU 訓練；每個 chunk 存一次 last.pt（可續跑）；定期印監看玩家的每手 / 每盤準確率
  4. infer   對 E1 的 50,000 盤（正式測試 + 驗證玩家）每一手目標玩家的手 → results/e2_features.npz
             （每盤每段的 log 機率加總 [盤, 3 段, 10 級] 與手數，鍵跟 e1_features.npz 一樣）

    python tools/e2_rank.py all --train data/training --tests data/tests --ckpt models/b18c384nbt-humanv0.ckpt
"""
import argparse
import glob
import hashlib
import math
import os
import time

import numpy as np
import pandas as pd

import humansl as H
import waitturn
from parallel import ResilientPool

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
NBITS = 22 * 361


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


_last_check = [0.0]


def wait_others(no_wait):
    """執行中：別的資料夾的 Python 插進來就暫停（最多每 5 分鐘查一次）。"""
    if no_wait or time.time() - _last_check[0] < 300:
        return
    if waitturn.other_pythons(mode="mid"):
        waitturn.wait_turn(check_gpu=False, log=log, mode="mid")
    _last_check[0] = time.time()


def is_monitor(pid):
    return int(hashlib.md5(("e2:" + pid).encode()).hexdigest(), 16) % 20 == 0


# ---------- 1. 選棋 ----------
def select(args):
    old = pd.read_csv(args.exclude, dtype=str, keep_default_na=False)
    excl = set(old.loc[old["kind"] == "val", "player"])
    if not excl:
        raise SystemExit(f"{args.exclude} 裡沒有驗證玩家")
    rng = np.random.default_rng(args.seed)
    rows = []
    for ri, r in enumerate(RANKS):
        d = pd.read_csv(os.path.join(args.train, f"train_{r}.csv"), usecols=["player_id", "game_id", "color", "sgf_content"],
                        dtype=str)
        d["row"] = np.arange(len(d))
        hd = d["sgf_content"].str.extract(r"HD\[(\d+)\]")[0].fillna("0").astype(int)
        d = d[(hd <= 1) & ~d["player_id"].isin(excl)].drop(columns="sgf_content")
        d = d.iloc[rng.permutation(len(d))]
        d = d.groupby("player_id", sort=False).head(args.per_player)
        d["monitor"] = d["player_id"].map(is_monitor)
        mon = d[d["monitor"]].head(args.monitor_per_rank)
        tr = d[~d["monitor"]].head(args.per_rank)
        for part in (tr, mon):
            rows.append(pd.DataFrame({"rank": r, "label": ri, "player": part["player_id"], "game": part["game_id"],
                                      "color": part["color"], "row": part["row"], "monitor": part["monitor"]}))
        log(f"  {r}：訓練 {len(tr):,} 盤（{tr['player_id'].nunique()} 人）、監看 {len(mon):,} 盤（{mon['player_id'].nunique()} 人）")
    g = pd.concat(rows, ignore_index=True)
    # 打散：訓練 chunk 裡各級混在一起；監看的放最後面
    g = pd.concat([g[~g["monitor"]].sample(frac=1, random_state=args.seed), g[g["monitor"]]], ignore_index=True)
    return g


# ---------- 2. 編碼 ----------
def sample_positions(sgf, target, features, k, seed, include_opp=False):
    """重播一盤棋，只在選到的手編碼（編碼一次約 10–30 ms，重播一手 < 0.1 ms）。k = 0 → 全部目標玩家的手。
    回傳 bins[N, 22*361 bit 壓縮]、globs[N,19]、mpos[N]、pla[N]、mno[N]、is_target[N]；沒有手 → None。"""
    from board import Board
    from gamestate import GameState
    moves = H.MOVE.findall(sgf)
    h = H.HDRE.search(sgf)
    tc = "B" if target == "B" else "W"
    cand = [n for n, (c, m) in enumerate(moves, start=1) if len(m) == 2 and (c == tc or include_opp)]
    if not cand:
        return None
    if k and len(cand) > k:
        cand = sorted(np.random.default_rng(seed).choice(cand, size=k, replace=False).tolist())
    want = set(cand)
    gs = GameState(19, H.rules_for(int(h.group(1)) if h else 0))
    bins, globs, mpos, plas, mno, ist = [], [], [], [], [], []
    for n, (c, m) in enumerate(moves, start=1):
        if n > cand[-1]:
            break
        pla = Board.BLACK if c == "B" else Board.WHITE
        loc = gs.board.loc(ord(m[0]) - 97, ord(m[1]) - 97) if len(m) == 2 else Board.PASS_LOC
        if gs.board.pla != pla:
            gs.board.set_pla(pla)
        if n in want:
            b, g = gs.get_input_features(features)
            bins.append(np.packbits(b[0].astype(np.uint8).reshape(-1)))
            globs.append(g[0])
            mpos.append(features.loc_to_tensor_pos(loc, gs.board))
            plas.append(0 if pla == Board.BLACK else 1)
            mno.append(n)
            ist.append(c == tc)
        try:
            gs.play(pla, loc)
        except Exception:
            break
    if not bins:
        return None
    return (np.stack(bins), np.stack(globs).astype(np.float16), np.array(mpos, np.int16), np.array(plas, np.int8),
            np.array(mno, np.int16), np.array(ist, bool))


def encode_job(a):
    sgf, color, cfg, k, seed, opp = a
    from features import Features
    return sample_positions(sgf, color, Features(cfg, 19), k, seed, opp)


def load_train_sgfs(train, games):
    sgf = pd.Series(index=games.index, dtype=object)
    for r, g in games.groupby("rank"):
        d = pd.read_csv(os.path.join(train, f"train_{r}.csv"), usecols=["sgf_content"], dtype=str)
        sgf[g.index] = d["sgf_content"].to_numpy()[g["row"].to_numpy()]
    return sgf


def pack_chunk(res, labels, gids):
    keep = [i for i, r in enumerate(res) if r is not None]
    cat = lambda j: np.concatenate([res[i][j] for i in keep])  # noqa: E731
    n = [len(res[i][0]) for i in keep]
    return dict(bins=cat(0), globs=cat(1), mpos=cat(2), pla=cat(3), mno=cat(4),
                label=np.repeat(np.asarray(labels)[keep], n).astype(np.int8),
                game=np.repeat(np.asarray(gids)[keep], n).astype(np.int32))


def encode(args, cfg, pool):
    games = pd.read_csv(os.path.join(args.work, "train_games.csv"), dtype={"player": str, "game": str})
    os.makedirs(os.path.join(args.work, "enc"), exist_ok=True)
    nchunk = math.ceil(len(games) / args.chunk)
    todo = [c for c in range(nchunk) if not os.path.exists(os.path.join(args.work, "enc", f"{c:05d}.npz"))]
    log(f"2. 編碼：{len(games):,} 盤、每盤 {args.k} 手 → {nchunk} 批，已完成 {nchunk - len(todo)}")
    if not todo:
        return
    sgf_all = load_train_sgfs(args.train, games.iloc[[i for c in todo for i in range(c * args.chunk, min((c + 1) * args.chunk, len(games)))]])
    log(f"   讀入 {len(sgf_all):,} 盤棋譜")
    t0 = time.time()
    done = 0
    for j, c in enumerate(todo, start=1):
        wait_others(args.no_wait)
        sub = games.iloc[c * args.chunk:(c + 1) * args.chunk]
        sgf = sgf_all.loc[sub.index]
        res = pool.map(encode_job, [(s, col, cfg, args.k, args.seed * 1_000_003 + int(i), False)
                                    for s, col, i in zip(sgf, sub["color"], sub.index)], chunksize=4)
        out = pack_chunk(res, sub["label"].to_numpy(), sub.index.to_numpy())
        out["monitor"] = np.repeat(sub["monitor"].to_numpy()[[i for i, r in enumerate(res) if r is not None]],
                                   [len(r[0]) for r in res if r is not None])
        path = os.path.join(args.work, "enc", f"{c:05d}.npz")
        np.savez(path + ".tmp.npz", **out)
        os.replace(path + ".tmp.npz", path)
        done += len(out["label"])
        el = time.time() - t0
        if j % 5 == 0 or j == len(todo):
            log(f"2. 第 {c + 1}/{nchunk} 批  {done / el:.0f} 手/秒  已 {el / 60:.0f} 分、預估還要 {(len(todo) - j) * el / j / 60:.0f} 分")


# ---------- 模型 ----------
def build_model(kg, frozen, hidden=256):
    import torch
    import torch.nn.functional as F

    class RankModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.kg = kg
            self.split = frozen
            C = kg.c_trunk
            self.head = torch.nn.Sequential(torch.nn.Linear(2 * C + 2, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, 10))
            for p in kg.parameters():
                p.requires_grad_(False)
            for b in kg.blocks[frozen:]:
                for p in b.parameters():
                    p.requires_grad_(True)
            for p in kg.norm_trunkfinal.parameters():
                p.requires_grad_(True)

        def train(self, mode=True):  # KataGo 的層一律用 eval 模式（不更新統計值），只有頭在訓練
            super().train(mode)
            self.kg.eval()
            return self

        def forward(self, bins, globs, meta, mpos):
            kg = self.kg
            mask = bins[:, 0:1].contiguous()
            msh = mask.sum(dim=(2, 3), keepdim=True)
            ms = mask.sum()
            with torch.no_grad():
                out = kg.conv_spatial(bins) + kg.linear_global(globs).unsqueeze(-1).unsqueeze(-1)
                if kg.metadata_encoder is not None:
                    out = out + kg.metadata_encoder(meta, None).unsqueeze(-1).unsqueeze(-1)
                for b in kg.blocks[:self.split]:
                    out = b(out, mask=mask, mask_sum_hw=msh, mask_sum=ms, extra_outputs=None)
            for b in kg.blocks[self.split:]:
                out = b(out, mask=mask, mask_sum_hw=msh, mask_sum=ms, extra_outputs=None)
            out = kg.act_trunkfinal(kg.norm_trunkfinal(out, mask=mask, mask_sum=ms))
            with torch.no_grad():
                pol = kg.policy_head(out.detach(), mask=mask, mask_sum_hw=msh, mask_sum=ms, extra_outputs=None)[:, 0, :]
                lp = F.log_softmax(pol.float(), dim=1)
                chosen = lp.gather(1, mpos.view(-1, 1))
                ent = -(lp.exp() * lp).sum(1, keepdim=True)
            Cn = out.shape[1]
            at = out.flatten(2).gather(2, mpos.view(-1, 1, 1).expand(-1, Cn, 1)).squeeze(2)
            pooled = (out * mask).sum(dim=(2, 3)) / msh.view(-1, 1)
            x = torch.cat([at.float(), pooled.float(), chosen / 5.0, ent / 5.0], dim=1)
            return self.head(x)

    return RankModel()


def meta_unknown(source):
    """雙方棋力未知的中繼資料 → [2(黑/白輪到), 192]。"""
    from board import Board
    from sgfmetadata import SGFMetadata
    m = SGFMetadata(inverseBRank=10, inverseWRank=10, bIsHuman=True, wIsHuman=True, bRankIsUnknown=True, wRankIsUnknown=True,
                    gameIsUnrated=False, gameRatednessIsUnknown=False, tcIsUnknown=True,
                    gameDate=H.SOURCE_DATE[source], source=H.SOURCES[source])
    return np.stack([m.get_metadata_row(nextPlayer=p, boardArea=361) for p in (Board.BLACK, Board.WHITE)]).astype(np.float32)


def to_tensors(d, idx, meta, device):
    import torch
    bits = np.unpackbits(d["bins"][idx], axis=1, count=NBITS).reshape(-1, 22, 19, 19)
    b = torch.as_tensor(bits, device=device).float()
    g = torch.as_tensor(d["globs"][idx].astype(np.float32), device=device)
    m = torch.as_tensor(meta[d["pla"][idx].astype(np.int64)], device=device)
    mp = torch.as_tensor(d["mpos"][idx].astype(np.int64), device=device)
    return b, g, m, mp


def soft_targets(y, smooth):
    """真實等級 1 − smooth，相鄰兩級平分 smooth（配合計分：差 1 級也有分）；兩端只有一個鄰居。"""
    import torch
    d = (torch.arange(10, device=y.device).view(1, -1) - y.view(-1, 1)).abs()   # 全部在 y 的裝置上（GPU 時不能混 CPU 索引）
    t = torch.where(d == 0, 1.0 - smooth, torch.where(d == 1, smooth / 2, 0.0))
    return t / t.sum(1, keepdim=True)


# ---------- 3. 訓練 ----------
def load_chunks(paths):
    out = []
    for p in paths:
        with np.load(p) as z:
            out.append({k: z[k] for k in z.files})
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def player_weights(games, cap):
    """E2B：每盤的權重 = min(該玩家盤數, cap) / 該玩家盤數 → 盤數 ≥ cap 的玩家總權重一樣、少於 cap 的照盤數；
    每盤權重 ≤ 1（不放大盤數少的玩家的雜訊）。games = train_games.csv（列號 = 編碼檔裡的 game）。只算訓練的盤（不含監看）。"""
    tr = ~games["monitor"].to_numpy(bool)
    n = games.loc[tr].groupby("player").size()
    w = np.zeros(len(games))
    w[tr] = (n.clip(upper=cap) / n).reindex(games.loc[tr, "player"]).to_numpy()
    return w


def monitor_eval(model, mon, meta, device, dtype, batch, mon_player=None):
    import torch
    model.eval()
    L = []
    with torch.no_grad():
        for s in range(0, len(mon["label"]), batch):
            idx = np.arange(s, min(s + batch, len(mon["label"])))
            with torch.autocast(device.split(":")[0], dtype=dtype, enabled=device.startswith("cuda")):
                lo = model(*to_tensors(mon, idx, meta, device))
            L.append(torch.log_softmax(lo.float(), 1).cpu().numpy())
    model.train()
    L = np.concatenate(L)
    y = mon["label"].astype(int)
    acc = float((L.argmax(1) == y).mean())
    df = pd.DataFrame(L)
    df["game"] = mon["game"]
    G = df.groupby("game").sum()
    gy = pd.Series(y, index=mon["game"]).groupby(level=0).first().loc[G.index].to_numpy()
    gp = G.to_numpy().argmax(1)
    gd = np.abs(gp - gy)
    sc = np.where(gd == 0, 1, np.where(gd == 1, 1 / math.e, 0))
    out = (acc, float((gd == 0).mean()), float(sc.mean()))
    if mon_player is not None:   # 每位監看玩家等權的每盤分數（mon_player：game → player）
        pl = pd.Series(mon_player).reindex(G.index).to_numpy()
        out += (float(pd.Series(sc).groupby(pl).mean().mean()),)
    return out


def train(args, kg, device, dtype):
    import torch
    enc_dir = args.enc_dir or os.path.join(args.work, "enc")
    paths = sorted(glob.glob(os.path.join(enc_dir, "*.npz")))
    if not paths:
        raise SystemExit(f"沒有編碼好的資料（步驟 2）：{enc_dir}")
    final = os.path.join(args.work, "model_final.pt")
    if os.path.exists(final):
        log("3. 已經訓練完成（model_final.pt），跳過")
        return
    games = pd.read_csv(args.games_csv or os.path.join(args.work, "train_games.csv"), dtype={"player": str, "game": str})
    pw = player_weights(games, args.player_cap) if args.player_cap else np.ones(len(games))
    # 編碼檔的 game = train_games.csv 的列號：逐檔核對標籤 / 監看旗標，對不上就停（避免權重對錯盤）
    for p in paths:
        with np.load(p) as z:
            gi_, lab_, mon_ = z["game"], z["label"], z["monitor"]
        if gi_.max() >= len(games) or (games["label"].to_numpy()[gi_] != lab_).any() or \
                (games["monitor"].to_numpy(bool)[gi_] != mon_).any():
            raise SystemExit(f"{p} 跟 train_games.csv 對不上（game 列號 / 標籤 / 監看）")
    if args.player_cap:
        tr = ~games["monitor"].to_numpy(bool)
        n = games.loc[tr].groupby("player").size()
        big = games.loc[tr, "player"].map(n).to_numpy() >= 100
        log(f"   玩家權重（每人最多算 {args.player_cap} 盤）：{n.size:,} 位玩家；每盤權重 {pw[tr].min():.3f}–{pw[tr].max():.3f}；"
            f"100 盤玩家佔 盤數 {big.mean():.0%} → 權重 {pw[tr][big].sum() / pw[tr].sum():.0%}；"
            f"有效盤數 {pw[tr].sum() ** 2 / (pw[tr] ** 2).sum():,.0f} / {tr.sum():,}")
    # 監看資料：每個 chunk 裡 monitor = True 的手（選棋時放在最後面，所以集中在最後幾個 chunk）
    mon_parts = []
    train_paths = []
    for p in paths:
        with np.load(p) as z:
            m = z["monitor"]
            if m.any():
                mon_parts.append({k: z[k][m] for k in z.files})
            if (~m).any():
                train_paths.append(p)
    mon = {k: np.concatenate([o[k] for o in mon_parts]) for k in mon_parts[0]} if mon_parts else None
    meta = meta_unknown(args.source)
    model = build_model(kg, args.frozen).to(device)
    trunk_params = [p for p in model.kg.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": trunk_params, "lr": args.lr_trunk}, {"params": model.head.parameters(), "lr": args.lr_head}],
                            weight_decay=0.01)
    rng = np.random.default_rng(args.seed)
    order = []
    for ep in range(args.epochs):
        order += [train_paths[i] for i in rng.permutation(len(train_paths))]
    # 每 --group 個 chunk 讀進來一起打散
    groups = [order[i:i + args.group] for i in range(0, len(order), args.group)]
    n_samples = 0
    for grp in groups:
        with np.load(grp[0]) as z:
            n_samples += int((~z["monitor"]).sum()) * len(grp)
    total_steps = max(1, n_samples // args.batch)
    warm = min(500, total_steps // 10 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps)))))
    start = 0
    last = os.path.join(args.work, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=True)
        model.head.load_state_dict(ck["head"])
        model.kg.load_state_dict(ck["kg"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start = int(ck["group"]) + 1
        log(f"3. 從 last.pt 接著訓練：第 {start + 1}/{len(groups)} 組")
    log(f"3. 訓練：{len(groups)} 組 chunk、約 {total_steps:,} 步（batch {args.batch}）、凍結前 {args.frozen} 個 block、"
        f"監看 {0 if mon is None else len(mon['label']):,} 手")
    # 各級權重（訓練資料各級手數不同，例如 1D 玩家少）→ 讓每級對損失的貢獻一樣（有玩家權重時用加權後的手數）
    cnt = np.zeros(10)
    raw = np.zeros(10)
    for p in train_paths:
        with np.load(p) as z:
            k = ~z["monitor"]
            cnt += np.bincount(z["label"][k], weights=pw[z["game"][k]], minlength=10)
            raw += np.bincount(z["label"][k], minlength=10)
    scale = raw.sum() / cnt.sum()          # 玩家權重整體平均調成 1（學習率尺度跟 E2 一樣）
    pw_t = pw * scale
    w = torch.as_tensor(cnt.sum() / np.maximum(cnt, 1e-9) / 10, dtype=torch.float32, device=device)
    log("   各級手數：" + "、".join(f"{r} {int(c):,}" for r, c in zip(RANKS, raw)))
    if args.player_cap:
        log("   各級加權手數：" + "、".join(f"{r} {c * scale:,.0f}" for r, c in zip(RANKS, cnt)))
    mon_player = None
    if mon is not None:
        mon_player = games["player"].to_numpy()[np.unique(mon["game"])]
        mon_player = pd.Series(mon_player, index=np.unique(mon["game"]))
    if mon is not None and args.compare_with and os.path.exists(args.compare_with) and start == 0:
        # 同一批監看資料上先量原本的 E2（成對比較；E2 當時沒印「玩家等權」）
        ck = torch.load(args.compare_with, map_location=device, weights_only=True)
        ref = build_model(H.load(args.ckpt, device), int(ck["frozen"])).to(device)
        ref.head.load_state_dict(ck["head"])
        ref.kg.load_state_dict(ck["kg"])
        a, ga, gs, gp_ = monitor_eval(ref, mon, meta, device, dtype, args.batch * 2, mon_player)
        log(f"   對照（{args.compare_with}）監看：每手準確率 {a:.3f}、每盤完全正確 {ga:.3f}、分數 {gs:.3f}（玩家等權 {gp_:.3f}）")
        del ref, ck
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    model.train()
    t0 = time.time()
    seen = 0
    step = sched.last_epoch
    for gi in range(start, len(groups)):
        wait_others(args.no_wait)
        d = load_chunks(groups[gi])
        keep = ~d["monitor"]
        d = {k: v[keep] for k, v in d.items()}
        perm = np.random.default_rng(args.seed + gi).permutation(len(d["label"]))
        run_loss = []
        for s in range(0, len(perm) - args.batch + 1, args.batch):
            idx = perm[s:s + args.batch]
            b, g, m, mp = to_tensors(d, idx, meta, device)
            y = torch.as_tensor(d["label"][idx].astype(np.int64), device=device)
            with torch.autocast(device.split(":")[0], dtype=dtype, enabled=device.startswith("cuda")):
                lo = model(b, g, m, mp)
            lp = torch.log_softmax(lo.float(), 1)
            sw = torch.as_tensor(pw_t[d["game"][idx]], dtype=torch.float32, device=device)
            loss = -((soft_targets(y, args.smooth) * lp).sum(1) * w[y] * sw).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            step += 1
            seen += len(idx)
            run_loss.append(loss.item())
            if args.max_steps and step >= args.max_steps:
                break
        el = time.time() - t0
        msg = f"3. 第 {gi + 1}/{len(groups)} 組  步 {step:,}/{total_steps:,}  loss {np.mean(run_loss) if run_loss else float('nan'):.4f}  " \
              f"{seen / el:.0f} 手/秒  已 {el / 60:.0f} 分、預估還要 {(len(groups) - gi - 1) * el / (gi - start + 1) / 60:.0f} 分"
        if mon is not None and ((gi + 1) % args.eval_every == 0 or gi == len(groups) - 1):
            a, ga, gs, gp_ = monitor_eval(model, mon, meta, device, dtype, args.batch * 2, mon_player)
            msg += f"  | 監看：每手準確率 {a:.3f}、每盤（{args.k} 手）完全正確 {ga:.3f}、分數 {gs:.3f}（玩家等權 {gp_:.3f}）"
        log(msg)
        torch.save({"head": model.head.state_dict(), "kg": model.kg.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "group": gi}, last + ".tmp")
        os.replace(last + ".tmp", last)
        if args.max_steps and step >= args.max_steps:
            break
    torch.save({"head": model.head.state_dict(), "kg": model.kg.state_dict(), "frozen": args.frozen}, final)
    log(f"3. 訓練完成 → {final}")


# ---------- 4. 推論 ----------
def infer(args, kg, cfg, pool, device, dtype):
    import torch
    from humansl_extract import load_sgfs
    gpath = os.path.join(args.e1_work, "games.csv")
    games = pd.read_csv(gpath, dtype={"qid": str, "player": str, "rank": str, "key": str}, keep_default_na=False)
    if args.limit:
        games = games.iloc[:args.limit]
    games["sgf"] = load_sgfs(games, args.train, args.tests)
    ck = torch.load(os.path.join(args.work, "model_final.pt"), map_location=device, weights_only=True)
    model = build_model(kg, int(ck["frozen"])).to(device)
    model.head.load_state_dict(ck["head"])
    model.kg.load_state_dict(ck["kg"])
    model.eval()
    meta = meta_unknown(args.source)
    tag = "infer_opp" if args.opp else "infer"
    os.makedirs(os.path.join(args.work, tag), exist_ok=True)
    nchunk = math.ceil(len(games) / args.infer_chunk)
    todo = [c for c in range(nchunk) if not os.path.exists(os.path.join(args.work, tag, f"{c:05d}.npz"))]
    log(f"4. 推論：{len(games):,} 盤 → {nchunk} 批，已完成 {nchunk - len(todo)}（{'含對手的手' if args.opp else '目標玩家的手'}）")
    t0 = time.time()
    done = 0
    from concurrent.futures import ThreadPoolExecutor
    chunk_of = lambda c: games.iloc[c * args.infer_chunk:(c + 1) * args.infer_chunk]  # noqa: E731
    prep = lambda c: pool.map(encode_job, [(s, col, cfg, 0, 0, args.opp) for s, col in  # noqa: E731
                                           zip(chunk_of(c)["sgf"], chunk_of(c)["color"])], chunksize=2)
    with ThreadPoolExecutor(1) as th:
        fut = th.submit(prep, todo[0]) if todo else None
        for j, c in enumerate(todo, start=1):
            res = fut.result()
            if j < len(todo):
                fut = th.submit(prep, todo[j])
            wait_others(args.no_wait)
            sub = chunk_of(c)
            n = len(sub)
            sums = np.zeros((n, 2, 3, 10), np.float32)   # [盤, 目標/對手, 段, 級]
            cnts = np.zeros((n, 2, 3), np.int32)
            keep = [i for i, r in enumerate(res) if r is not None]
            if keep:
                d = pack_chunk(res, np.zeros(n), np.arange(n))
                d["ist"] = np.concatenate([res[i][5] for i in keep])
                ph = H.phase_of(d["mno"].astype(int))
                who = np.where(d["ist"], 0, 1)
                L = []
                with torch.no_grad():
                    for s in range(0, len(d["label"]), args.infer_batch):
                        idx = np.arange(s, min(s + args.infer_batch, len(d["label"])))
                        with torch.autocast(device.split(":")[0], dtype=dtype, enabled=device.startswith("cuda")):
                            lo = model(*to_tensors(d, idx, meta, device))
                        L.append(torch.log_softmax(lo.float(), 1).cpu().numpy())
                L = np.concatenate(L)
                np.add.at(sums, (d["game"], who, ph), L)
                np.add.at(cnts, (d["game"], who, ph), 1)
                done += len(L)
            path = os.path.join(args.work, tag, f"{c:05d}.npz")
            np.savez(path + ".tmp.npz", keys=sub["key"].to_numpy(), sums=sums, cnts=cnts)
            os.replace(path + ".tmp.npz", path)
            el = time.time() - t0
            if j % 5 == 0 or j == len(todo):
                log(f"4. 第 {c + 1}/{nchunk} 批  {done / el:.0f} 手/秒  已 {el / 60:.0f} 分、預估還要 {(len(todo) - j) * el / j / 60:.0f} 分")
    parts = [np.load(p, allow_pickle=True) for p in sorted(glob.glob(os.path.join(args.work, tag, "*.npz")))]
    keys = np.concatenate([p["keys"] for p in parts])
    out = dict(keys=keys, sums=np.concatenate([p["sums"] for p in parts]), cnts=np.concatenate([p["cnts"] for p in parts]),
               ranks=np.array(RANKS), phases=np.array(H.PHASES), source=np.array(args.source))
    meta_df = games.drop(columns="sgf").set_index("key").loc[keys].reset_index()
    for col in ("kind", "qid", "player", "rank", "fold", "color"):
        out[col] = meta_df[col].to_numpy()
    outp = args.out if not args.opp else args.out.replace(".npz", "_opp.npz")
    np.savez_compressed(outp, **out)
    log(f"4. 完成：{len(keys):,} 盤 → {outp}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["select", "encode", "train", "infer", "all"])
    ap.add_argument("--train", default="data/training")
    ap.add_argument("--tests", default="data/tests")
    ap.add_argument("--ckpt", default="models/b18c384nbt-humanv0.ckpt")
    ap.add_argument("--work", default="work/e2")
    ap.add_argument("--e1-work", default="work/e1", help="E1 的選棋結果（games.csv）：排除這些驗證玩家、推論也算這些盤")
    ap.add_argument("--out", default="results/e2_features.npz")
    ap.add_argument("--source", default="ogs")
    ap.add_argument("--per-player", type=int, default=100)
    ap.add_argument("--per-rank", type=int, default=25000)
    ap.add_argument("--monitor-per-rank", type=int, default=300)
    ap.add_argument("--k", type=int, default=12, help="每盤取幾手訓練")
    ap.add_argument("--chunk", type=int, default=2000, help="編碼：每批幾盤")
    ap.add_argument("--infer-chunk", type=int, default=100, help="推論：每批幾盤")
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--frozen", type=int, default=12, help="凍結前幾個 block（共 18 個）")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--infer-batch", type=int, default=1024)
    ap.add_argument("--lr-trunk", type=float, default=3e-5)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--smooth", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--group", type=int, default=4, help="每次讀幾個 chunk 一起打散")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=0, help="測試用")
    ap.add_argument("--limit", type=int, default=0, help="推論測試用：只做前幾盤")
    ap.add_argument("--opp", action="store_true", help="推論時對手的手也算（另存 _opp.npz）")
    ap.add_argument("--enc-dir", default="", help="E2B：沿用別的資料夾編碼好的局面（例如 work/e2/enc）")
    ap.add_argument("--games-csv", default="", help="E2B：編碼時的 train_games.csv（例如 work/e2/train_games.csv）")
    ap.add_argument("--player-cap", type=int, default=0, help="E2B：每位玩家最多算幾盤的權重（0 = 不加玩家權重，等於 E2）")
    ap.add_argument("--compare-with", default="", help="訓練前在同一批監看資料上量這個模型（例如 work/e2/model_final.pt）")
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-wait", action="store_true")
    args = ap.parse_args()
    args.exclude = os.path.join(args.e1_work, "games.csv")
    os.makedirs(args.work, exist_ok=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    steps = ["select", "encode", "train", "infer"] if args.step == "all" else [args.step]

    if "select" in steps:
        p = os.path.join(args.work, "train_games.csv")
        if os.path.exists(p):
            log("1. 選棋：已完成，跳過")
        else:
            log("1. 選棋")
            select(args).to_csv(p, index=False)
    if not set(steps) & {"encode", "train", "infer"}:
        return
    import torch
    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    if device != args.device:
        log("[警告] 沒有 CUDA，改用 CPU（會非常慢）")
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    kg = H.load(args.ckpt, device)
    cfg = kg.config
    with ResilientPool(args.nproc) as pool:
        if "encode" in steps:
            encode(args, cfg, pool)
        if "train" in steps:
            train(args, kg, device, dtype)
        if "infer" in steps:
            kg = H.load(args.ckpt, device)  # 重新載入：train 會改到 kg 的權重（推論從 model_final.pt 載入）
            infer(args, kg, cfg, pool, device, dtype)


if __name__ == "__main__":
    main()
