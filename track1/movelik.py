"""個人化落子模型（11/19，第九輪討論共識的方向 A）。
想法：用候選人自己的 10 盤，學「他在這種局面會下哪一手」；題目棋用「像不像他會下的手」（平均對數似然）計分。
  - 網路：小型殘差 CNN 看棋盤（目標玩家的角度），輸出 361 點的基準 logits，以及每一點 kdim 維的特徵 P。
  - 個人化：logits = base + P·z，z 是玩家的 kdim 維個人碼。訓練時每位訓練玩家一個 z（embedding），跟網路一起學。
  - 測試：網路凍結，每位候選人只用自己的參考盤估 z（MAP，先驗 N(0, σ²)，σ² 取自訓練玩家的 z），題目棋只拿來計分，
    不參與估計。分數 = 題目棋所有目標手的平均 log p。
  - 不做 8 方向擴增：絕對方位本身是認人的訊號（實驗 80／81）。
子指令：
  python movelik.py prep  [--data data] [--out work] [--per-game 24] [--nval 200]
  python movelik.py train [--work work] [--hours 5]
  python movelik.py score [--work work] [--out results]
"""
import argparse
import glob
import hashlib
import json
import math
import os
import re
import sys
import time

import numpy as np

try:
    import kit
except ImportError:  # 本機測試
    class kit:  # noqa: N801
        @staticmethod
        def progress(d, t, m=""):
            if d == t or d % 200 == 0:
                print(f"[progress] {d}/{t} {m}", flush=True)

        @staticmethod
        def say(m):
            print(f"[say] {m}", flush=True)

        @staticmethod
        def nproc():
            return int(os.environ.get("KIT_NPROC", "4"))

        @staticmethod
        def setup_gpu(fraction=0.9):
            import torch
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------- 棋盤
MOVE = re.compile(r";([BW])\[([a-s]{0,2})\]")
HDRE = re.compile(r"HD\[(\d+)\]")
COORD = {ch: i for i, ch in enumerate("abcdefghijklmnopqrs")}
NB4 = [[(x + dx) * 19 + y + dy for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)) if 0 <= x + dx < 19 and 0 <= y + dy < 19]
       for x in range(19) for y in range(19)]


def parse(sgf):
    """→ [(色 1 黑／2 白, idx 或 -1 停一手)]，idx = x*19+y（跟 tools/habits.py 一樣）。"""
    out = []
    for c, s in MOVE.findall(sgf):
        out.append((1 if c == "B" else 2, COORD[s[0]] * 19 + COORD[s[1]] if len(s) == 2 else -1))
    return out


def play(board, idx, c):
    board[idx] = c
    o = 3 - c
    for n in NB4[idx]:
        if board[n] != o:
            continue
        group, stack, alive = {n}, [n], False
        while stack and not alive:
            for m in NB4[stack.pop()]:
                if board[m] == 0:
                    alive = True
                    break
                if board[m] == o and m not in group:
                    group.add(m)
                    stack.append(m)
        if not alive:
            for m in group:
                board[m] = 0


def liberties(board):
    """每顆子所在棋塊的氣數（上限 3），空點 0。"""
    out = [0] * 361
    seen = [False] * 361
    for i in range(361):
        if board[i] == 0 or seen[i]:
            continue
        c = board[i]
        group, stack, libs = [i], [i], set()
        seen[i] = True
        while stack:
            for m in NB4[stack.pop()]:
                v = board[m]
                if v == 0:
                    libs.add(m)
                elif v == c and not seen[m]:
                    seen[m] = True
                    group.append(m)
                    stack.append(m)
        L = min(len(libs), 3)
        for g in group:
            out[g] = L
    return out


def encode_game(sgf, color, sample=0, seed=0):
    """目標玩家（color 'B'/'W'）每一手落子前的局面。sample > 0 時隨機只留這麼多手。
    回傳 dict：board（0 空 1 自己 2 對方）、libs、last（前三手落點，-1 沒有／停一手）、mno（手數）、tgt（目標落點）、hd。"""
    mv = parse(sgf)
    hd = 1 if (m := HDRE.search(sgf)) and int(m.group(1)) > 0 else 0
    ct = 1 if str(color).upper().startswith("B") else 2
    cand = [k for k, (c, i) in enumerate(mv) if c == ct and i >= 0]
    if sample and len(cand) > sample:
        rng = np.random.default_rng(seed)
        cand = sorted(rng.choice(cand, sample, replace=False).tolist())
    want = set(cand)
    board = [0] * 361
    B, Lb, LA, MN, TG = [], [], [], [], []
    for k, (c, i) in enumerate(mv):
        if k in want and board[i] == 0:
            rel = [0 if v == 0 else (1 if v == ct else 2) for v in board]
            B.append(rel)
            Lb.append(liberties(board))
            LA.append([mv[k - j][1] if k - j >= 0 else -1 for j in (1, 2, 3)])
            MN.append(k)
            TG.append(i)
        if i >= 0 and board[i] == 0:
            play(board, i, c)
    n = len(TG)
    return dict(board=np.array(B, np.int8).reshape(n, 361), libs=np.array(Lb, np.int8).reshape(n, 361),
                last=np.array(LA, np.int16).reshape(n, 3), mno=np.array(MN, np.int16), tgt=np.array(TG, np.int16),
                hd=np.full(n, hd, np.int8), black=np.full(n, ct == 1, np.int8))


FIELDS = ("board", "libs", "last", "mno", "tgt", "hd", "black")


def _enc_chunk(job):
    """多進程的工作單位：[(sgf, color, sample, seed)] → 合併的陣列＋每盤的局面數。"""
    parts, counts = [], []
    for sgf, color, sample, seed in job:
        d = encode_game(sgf, color, sample, seed)
        parts.append(d)
        counts.append(len(d["tgt"]))
    out = {f: np.concatenate([p[f] for p in parts]) if parts else np.zeros(0) for f in FIELDS}
    out["count"] = np.array(counts, np.int32)
    return out


def run_pool(jobs, label):
    """可承受工作進程當掉：BrokenProcessPool 就重開，同一批連續失敗 10 次才放棄。"""
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool
    res = [None] * len(jobs)
    fails = 0
    while any(r is None for r in res):
        todo = [i for i, r in enumerate(res) if r is None]
        try:
            with ProcessPoolExecutor(kit.nproc()) as ex:
                futs = {ex.submit(_enc_chunk, jobs[i]): i for i in todo}
                for f in futs:
                    res[futs[f]] = f.result()
                    done = sum(r is not None for r in res)
                    kit.progress(done, len(jobs), label)
                    fails = 0
        except BrokenProcessPool:
            fails += 1
            print(f"[{label}] 工作進程當掉，重開（連續第 {fails} 次）", flush=True)
            if fails >= 10:
                raise
    return res


def merge(res):
    out = {f: np.concatenate([r[f] for r in res]) for f in FIELDS}
    out["count"] = np.concatenate([r["count"] for r in res])
    return out


def chunks(lst, n):
    return [lst[i:i + n] for i in range(0, len(lst), n)]


def cmd_prep(a):
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    # ---- 訓練玩家
    import pandas as pd
    files = sorted(glob.glob(os.path.join(a.data, "train_bg*.csv")))
    df = pd.concat([pd.read_csv(f, dtype=str) for f in files], ignore_index=True)
    df["h"] = [hashlib.md5((p + s).encode()).hexdigest() for p, s in zip(df.player_id, df.sgf_content)]
    df = df.drop_duplicates("h").reset_index(drop=True)
    players = sorted(df.player_id.unique())
    cnt = df.player_id.value_counts()
    rng = np.random.default_rng(1119)
    elig = sorted(p for p in players if cnt[p] >= 12 and not str(p).startswith("fox_"))  # 內部驗證只用比賽本身的玩家（11/19 A3 加了野狐玩家）
    val = set(rng.choice(elig, min(a.nval, len(elig)), replace=False).tolist())
    trp = [p for p in players if p not in val]
    pid = {p: i for i, p in enumerate(trp)}
    print(f"訓練檔 {len(files)} 個，{len(df):,} 盤（去重後），{len(players):,} 人；訓練 {len(trp):,} 人、內部驗證 {len(val)} 人", flush=True)
    tr = df[df.player_id.isin(pid)].reset_index(drop=True)
    jobs = [(s, c, a.per_game, i) for i, (s, c) in enumerate(zip(tr.sgf_content, tr.color))]
    d = merge(run_pool(chunks(jobs, 200), "前處理：訓練盤"))
    d["pid"] = np.repeat(tr.player_id.map(pid).to_numpy().astype(np.int32), d["count"])
    np.savez(os.path.join(a.out, "train.npz"), **{k: v for k, v in d.items() if k != "count"})
    print(f"訓練局面 {len(d['tgt']):,}（{time.time() - t0:.0f}s）", flush=True)
    # ---- 內部驗證玩家：每人最多 12 盤，全部手
    vd = df[df.player_id.isin(val)].groupby("player_id").head(12).reset_index(drop=True)
    save_eval(os.path.join(a.out, "val.npz"), list(vd.sgf_content), list(vd.color), list(vd.player_id),
              list(vd.groupby("player_id").cumcount()), ["cand"] * len(vd), "前處理：內部驗證")
    # ---- v3、test2
    for name, cand_csv, q_csv in (("v3", "v3/player_identification_candidates_val.csv", "v3/player_identification_test_val.csv"),
                                  ("pub2", "test2/player_identification_candidates2_public.csv", "test2/player_identification_test2_public.csv"),
                                  ("priv2", "test2/player_identification_candidates2_private.csv", "test2/player_identification_test2_private.csv")):
        c = pd.read_csv(os.path.join(a.data, cand_csv), dtype=str)
        q = pd.read_csv(os.path.join(a.data, q_csv), dtype=str)
        S, C, O, SL, K = list(c.sgf_content), list(c.color), list(c.player_id), list(c.groupby("player_id").cumcount()), ["cand"] * len(c)
        for _, r in q.iterrows():
            for k in range(1, int(r.num_games) + 1):
                S.append(r[f"sgf_{k}"])
                C.append(r[f"color_{k}"])
                O.append(r.question_id)
                SL.append(k - 1)
                K.append("query")
        save_eval(os.path.join(a.out, f"{name}.npz"), S, C, O, SL, K, f"前處理：{name}")
    json.dump({"n_players": len(trp), "val_players": sorted(val)}, open(os.path.join(a.out, "meta.json"), "w"))
    print(f"前處理完成 {time.time() - t0:.0f}s", flush=True)


def save_eval(path, S, C, O, SL, K, label):
    jobs = [(s, c, 0, 0) for s, c in zip(S, C)]
    d = merge(run_pool(chunks(jobs, 100), label))
    d["g_owner"] = np.array(O)
    d["g_slot"] = np.array(SL, np.int32)
    d["g_kind"] = np.array(K)
    d["g_start"] = np.concatenate([[0], np.cumsum(d["count"])[:-1]]).astype(np.int64)
    np.savez(path, **d)
    print(f"{os.path.basename(path)}：{len(S):,} 盤、{len(d['tgt']):,} 個局面", flush=True)


# ---------------------------------------------------------------- 網路
def build_model(n_players, ch, blocks, kdim):
    import torch.nn as nn

    class Res(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1, self.b1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch)
            self.c2, self.b2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch)

        def forward(self, x):
            h = nn.functional.relu(self.b1(self.c1(x)))
            return nn.functional.relu(x + self.b2(self.c2(h)))

    class MoveNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(NPLANES, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU())
            self.body = nn.Sequential(*[Res() for _ in range(blocks)])
            self.base = nn.Conv2d(ch, 1, 1)
            self.proj = nn.Conv2d(ch, kdim, 1)
            self.codes = nn.Embedding(max(n_players, 1), kdim)
            nn.init.normal_(self.codes.weight, std=0.01)

        def feats(self, x):
            h = self.body(self.stem(x))
            return self.base(h).flatten(1), self.proj(h).flatten(2).transpose(1, 2)  # (B,361), (B,361,k)

        def forward(self, x, pid):
            b, P = self.feats(x)
            z = self.codes(pid)
            return b + (P @ z.unsqueeze(-1)).squeeze(-1)

    return MoveNet()


NPLANES = 16


def amp_dtype():
    import torch
    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16


def planes(arr, idx, dev):
    """arr：前處理的 dict（numpy），idx：要的局面編號 → (B,16,19,19) float、合法遮罩 (B,361) bool、目標 (B,)。"""
    import torch
    bd = torch.from_numpy(np.ascontiguousarray(arr["board"][idx])).to(dev).long()
    lb = torch.from_numpy(np.ascontiguousarray(arr["libs"][idx])).to(dev).long()
    la = torch.from_numpy(np.ascontiguousarray(arr["last"][idx])).to(dev).long()
    B = bd.shape[0]
    own, opp, emp = bd == 1, bd == 2, bd == 0
    pl = [own, opp, emp]
    for side in (own, opp):
        for L in (1, 2, 3):
            pl.append(side & (lb == L) if L < 3 else side & (lb >= 3))
    for j in range(3):
        oh = torch.zeros(B, 362, device=dev, dtype=torch.bool)
        oh[torch.arange(B, device=dev), la[:, j].clamp(min=-1) % 362] = True  # -1 → 361（丟掉）
        pl.append(oh[:, :361])
    x = torch.stack(pl, 1).float()
    const = torch.stack([torch.ones(B, device=dev),
                         torch.from_numpy(arr["hd"][idx].astype(np.float32)).to(dev),
                         torch.from_numpy(arr["black"][idx].astype(np.float32)).to(dev),
                         torch.from_numpy(arr["mno"][idx].astype(np.float32) / 400).to(dev)], 1)
    x = torch.cat([x, const[:, :, None].expand(B, 4, 361)], 1).view(B, NPLANES, 19, 19)
    tgt = torch.from_numpy(arr["tgt"][idx].astype(np.int64)).to(dev)
    return x, emp, tgt


def masked(logits, legal):
    return logits.float().masked_fill(~legal, -1e4)


# ---------------------------------------------------------------- 估個人碼、計分
def features(model, arr, rows, dev, bs=1024):
    """rows 局面的 (base, P, legal, tgt)，放在 GPU（base/P 用 fp16 省記憶體）。"""
    import torch
    outs = []
    dt = torch.half if dev.type == "cuda" else torch.float
    with torch.no_grad(), torch.autocast(dev.type, dtype=amp_dtype(), enabled=dev.type == "cuda"):
        for i in range(0, len(rows), bs):
            x, legal, tgt = planes(arr, rows[i:i + bs], dev)
            b, P = model.feats(x)
            outs.append((b.to(dt), P.to(dt), legal, tgt))
    return tuple(torch.cat([o[j] for o in outs]) for j in range(4))


def fit_codes(b, P, legal, tgt, seg, use, ncode, sigma2, steps=120, lr=0.05):
    """MAP 估 ncode 個個人碼：seg = 每個局面屬於哪個碼，use = 這個局面算不算（拿掉的題目盤 False）。"""
    import torch
    k = P.shape[-1]
    z = torch.zeros(ncode, k, device=P.device, requires_grad=True)
    opt = torch.optim.Adam([z], lr=lr)
    w = use.float()
    npos = torch.zeros(ncode, device=P.device).index_add_(0, seg, w).clamp(min=1)
    for _ in range(steps):
        lg = b.float() + (P @ z[seg].to(P.dtype).unsqueeze(-1)).squeeze(-1).float()
        ce = torch.nn.functional.cross_entropy(masked(lg, legal), tgt, reduction="none")
        loss = (torch.zeros(ncode, device=P.device).index_add_(0, seg, ce * w) / npos).sum() + ((z ** 2).sum(1) / (2 * sigma2 * npos)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return z.detach()


def loglik(b, P, legal, tgt, Z, bs=256):
    """每個局面在每個個人碼下的 log p(目標) → (N, C)。"""
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(tgt), bs):
            lg = b[i:i + bs].float()[:, :, None] + torch.einsum("npk,ck->npc", P[i:i + bs].float(), Z)
            lg = lg.masked_fill(~legal[i:i + bs][:, :, None], -1e4)
            lp = torch.log_softmax(lg, 1)
            out.append(lp.gather(1, tgt[i:i + bs][:, None, None].expand(-1, 1, Z.shape[0])).squeeze(1))
    return torch.cat(out)


def game_rows(arr):
    """每盤的局面編號清單。"""
    return [np.arange(s, s + c) for s, c in zip(arr["g_start"], arr["count"])]


CHUNK = 24


def pool_codes(model, arr, dev, sigma2, hold=None, chunk=None, steps=120):
    """候選人（g_kind == cand）的個人碼。hold：要拿掉的 g_slot 集合（公平版自測：每位候选人都拿掉同樣位置的盤）。
    回傳 (候選人 id 清單, Z (C,k))。"""
    import torch
    gr = game_rows(arr)
    isc = arr["g_kind"] == "cand"
    cids = sorted(set(arr["g_owner"][isc]))
    chunk = chunk or CHUNK
    Z = []
    for i in range(0, len(cids), chunk):
        sub = cids[i:i + chunk]
        rows, seg, use = [], [], []
        for j, c in enumerate(sub):
            for g in np.where(isc & (arr["g_owner"] == c))[0]:
                rows.append(gr[g])
                seg.append(np.full(len(gr[g]), j))
                use.append(np.full(len(gr[g]), not (hold is not None and arr["g_slot"][g] in hold)))
        rows = np.concatenate(rows)
        b, P, legal, tgt = features(model, arr, rows, dev)
        Z.append(fit_codes(b, P, legal, tgt, torch.from_numpy(np.concatenate(seg)).to(dev),
                           torch.from_numpy(np.concatenate(use)).to(dev), len(sub), sigma2, steps=steps))
        del b, P
    return cids, torch.cat(Z)


def score_groups(model, arr, dev, groups, Z, bs_games=64):
    """groups：[(名稱, [盤編號...])] → (len(groups), C) 的平均 log p。"""
    import torch
    gr = game_rows(arr)
    out = np.zeros((len(groups), Z.shape[0]), np.float32)
    for i in range(0, len(groups), bs_games):
        part = groups[i:i + bs_games]
        rows = np.concatenate([np.concatenate([gr[g] for g in gs]) for _, gs in part])
        seg = np.concatenate([np.full(sum(len(gr[g]) for g in gs), j) for j, (_, gs) in enumerate(part)])
        b, P, legal, tgt = features(model, arr, rows, dev)
        lp = loglik(b, P, legal, tgt, Z).cpu().numpy()
        for j in range(len(part)):
            out[i + j] = lp[seg == j].mean(0)
    return out


# ---------------------------------------------------------------- 訓練
def load_arr(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def val_top1(model, val, dev, sigma2):
    """內部驗證（沒進訓練的玩家）：前 10 盤估碼，第 11、12 盤各自當 1 盤題 → 在這些人裡排第一的比例。
    11/20 修正：結束時回到呼叫前的模式（以前無條件 model.train()，讓 cmd_score 之後的計分都在訓練模式、BatchNorm 用批次統計）。"""
    was_training = model.training
    model.eval()
    sl = val["g_slot"]
    ref = dict(val)
    ref["g_kind"] = np.where(sl < 10, "cand", "x")
    cids, Z = pool_codes(model, ref, dev, sigma2)
    qs = [(o, [g]) for g, (o, s) in enumerate(zip(val["g_owner"], sl)) if s >= 10]
    S = score_groups(model, val, dev, qs, Z)
    gold = np.array([cids.index(o) for o, _ in qs])
    model.train(was_training)
    return float(np.mean(S.argmax(1) == gold)), len(qs), len(cids)


def cmd_train(a):
    import torch
    dev = kit.setup_gpu()
    meta = json.load(open(os.path.join(a.work, "meta.json")))
    tr = load_arr(os.path.join(a.work, "train.npz"))
    val = load_arr(os.path.join(a.work, "val.npz"))
    N = len(tr["tgt"])
    print(f"訓練局面 {N:,}、玩家 {meta['n_players']:,}；裝置 {dev}", flush=True)
    model = build_model(meta["n_players"], a.ch, a.blocks, a.kdim).to(dev)
    net_p = [p for n, p in model.named_parameters() if not n.startswith("codes")]
    opt = torch.optim.AdamW([{"params": net_p, "weight_decay": 1e-4}, {"params": model.codes.parameters(), "weight_decay": 0.0}], lr=a.lr)
    ck = os.path.join(a.work, "last.pt")
    step, plan, t_used = 0, None, 0.0
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        step, plan, t_used = s["step"], s["plan"], s["t_used"]
        print(f"從第 {step} 步接著跑（計畫 {plan} 步）", flush=True)
    if a.steps and plan is None:
        plan = a.steps
    rng = np.random.default_rng(step + 7)
    model.train()
    t0, last_save, last_val = time.time(), time.time(), time.time()
    while plan is None or step < plan:
        idx = np.sort(rng.integers(0, N, a.bs))
        x, legal, tgt = planes(tr, idx, dev)
        pid = torch.from_numpy(tr["pid"][idx].astype(np.int64)).to(dev)
        lr = a.lr * (min(1, (step + 1) / 500) * (0.5 * (1 + math.cos(math.pi * step / plan)) if plan else 1))
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast(dev.type, dtype=amp_dtype(), enabled=dev.type == "cuda"):
            lg = model(x, pid)
        loss = torch.nn.functional.cross_entropy(masked(lg, legal), tgt) + a.code_l2 * (model.codes(pid).float() ** 2).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        step += 1
        el = t_used + time.time() - t0
        if plan is None and step == 300:  # 量速度，訂總步數讓訓練在 --hours 內跑完
            plan = max(1000, int(a.hours * 3600 / (el / step)))
            print(f"每步 {el / step:.3f}s → 計畫 {plan} 步（{a.hours} 小時）", flush=True)
        if plan:
            kit.progress(step, plan, f"訓練 loss {loss.item():.3f}")
        if step % 200 == 0:
            acc = (masked(lg, legal).argmax(1) == tgt).float().mean().item()
            print(f"[{el:6.0f}s] 第 {step} 步 loss {loss.item():.4f} 準確 {acc:.3f} lr {lr:.2e}", flush=True)
        done = plan is not None and step >= plan
        if time.time() - last_save > 900 or done:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "plan": plan,
                        "t_used": t_used + time.time() - t0, "cfg": vars(a)}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            last_save = time.time()
        if time.time() - last_val > a.val_every * 60 or done:
            s2 = float(model.codes.weight.detach().float().var().item())
            top1, nq, nc = val_top1(model, val, dev, s2)
            kit.say(f"第 {step} 步：內部驗證 1 盤題 top1 {top1:.3f}（{nq} 題、{nc} 人）")
            print(f"[驗證] 第 {step} 步 1 盤題 top1 {top1:.3f}（{nq} 題、{nc} 人，σ² {s2:.4f}）", flush=True)
            last_val = time.time()
    torch.save({"model": model.state_dict(), "cfg": vars(a)}, os.path.join(a.work, "final.pt"))
    print("訓練完成", flush=True)


# ---------------------------------------------------------------- 計分
def cmd_score(a):
    import torch
    dev = kit.setup_gpu()
    s = torch.load(os.path.join(a.work, "final.pt"), map_location=dev, weights_only=False)
    cfg = s["cfg"]
    meta = json.load(open(os.path.join(a.work, "meta.json")))
    model = build_model(meta["n_players"], cfg["ch"], cfg["blocks"], cfg["kdim"]).to(dev)
    model.load_state_dict(s["model"])
    model.eval()
    sigma2 = float(model.codes.weight.detach().float().var().item())
    os.makedirs(a.out, exist_ok=True)
    print(f"σ² = {sigma2:.5f}", flush=True)
    top1, nq, nc = val_top1(model, load_arr(os.path.join(a.work, "val.npz")), dev, sigma2)
    kit.say(f"最終內部驗證 1 盤題 top1 {top1:.3f}（{nq} 題、{nc} 人）")
    names = [n for n in ("v3", "pub2", "priv2") if os.path.exists(os.path.join(a.work, f"{n}.npz"))]
    total = len(names) * 16
    done = 0
    for name in names:
        arr = load_arr(os.path.join(a.work, f"{name}.npz"))
        isq = arr["g_kind"] == "query"
        qids = sorted(set(arr["g_owner"][isq]))
        res = {}
        # 1) 真題：候選人用全部 10 盤估碼
        cids, Z = pool_codes(model, arr, dev, sigma2)
        groups = [(q, list(np.where(isq & (arr["g_owner"] == q))[0])) for q in qids]
        res["S"] = score_groups(model, arr, dev, groups, Z)
        done += 1
        kit.progress(done, total, f"計分 {name}")
        # 2) 公平版自測：每位候選人都拿掉同樣位置的盤（1 盤：第 j 盤；2 盤：第 2m、2m+1 盤），拿掉的盤當題目
        isc = arr["g_kind"] == "cand"
        own = {c: {int(arr["g_slot"][g]): g for g in np.where(isc & (arr["g_owner"] == c))[0]} for c in cids}
        for tag, folds in (("lno1", [(j,) for j in range(10)]), ("lno2", [(2 * m, 2 * m + 1) for m in range(5)])):
            mats = []
            for hold in folds:
                _, Zh = pool_codes(model, arr, dev, sigma2, hold=set(hold))
                grp = [(c, [own[c][h] for h in hold if h in own[c]]) for c in cids]
                ok = [i for i, (_, gs) in enumerate(grp) if len(gs) == len(hold)]
                M = np.full((len(cids), len(cids)), np.nan, np.float32)
                M[ok] = score_groups(model, arr, dev, [grp[i] for i in ok], Zh)
                mats.append(M)
                done += 1
                kit.progress(done, total, f"計分 {name} 自測")
            res[tag] = np.stack(mats)
        np.savez_compressed(os.path.join(a.out, f"movelik_{name}.npz"), question_ids=np.array(qids), candidate_ids=np.array(cids), **res)
        g = np.array([cids.index(c) for c in cids])
        l1 = res["lno1"]
        acc = np.nanmean([np.mean(np.nanargmax(np.nan_to_num(l1[j], nan=-1e9), 1) == g) for j in range(l1.shape[0])])
        kit.say(f"{name}：自測 1 盤題 top1 {acc:.3f}（{len(cids)} 位候選人）")
        print(f"[{name}] 題目 {len(qids)}、候選人 {len(cids)}；自測 1 盤題 top1 {acc:.3f}", flush=True)
    json.dump({"sigma2": sigma2, "val_top1": top1, "cfg": cfg}, open(os.path.join(a.out, "movelik_info.json"), "w"), ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prep", "train", "score"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=None)
    ap.add_argument("--work", default="work")
    ap.add_argument("--per-game", type=int, default=24)
    ap.add_argument("--nval", type=int, default=200)
    ap.add_argument("--hours", type=float, default=5.0)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--ch", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--kdim", type=int, default=32)
    ap.add_argument("--code-l2", type=float, default=1e-4)
    ap.add_argument("--val-every", type=float, default=60.0, help="每幾分鐘做一次內部驗證")
    ap.add_argument("--steps", type=int, default=0, help="固定總步數（測試用；0 = 依 --hours 量速度後決定）")
    ap.add_argument("--chunk", type=int, default=24, help="估個人碼時一次處理幾位候選人（記憶體不夠就調小）")
    ap.add_argument("--rev", default="1")
    a = ap.parse_args()
    global CHUNK
    CHUNK = a.chunk
    if a.mode == "prep":
        a.out = a.out or a.work
        cmd_prep(a)
    elif a.mode == "train":
        cmd_train(a)
    else:
        a.out = a.out or "results"
        cmd_score(a)


if __name__ == "__main__":
    main()
