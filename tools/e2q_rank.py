"""E2Q：E2 的「整題」版（Windows GPU 機上跑）——一題（同一位玩家同一執色的 5/10/15/20 盤）的所有手一起判斷段位。

為什麼（2026/11/12 審查的共識）：E2 是「每一手各自判斷再加總」，每盤雜訊 SD 1.99（E1 1.40）；
改成「整題所有手的向量先平均、再判斷」，讓模型學「平均之後才看得出來的棋力」。

做法（骨幹凍結，只訓練聚合器；不用重新編碼，也不用重新微調 KataGo）：
  1. feat_train  對 E2 編碼好的訓練局面（work/e2/enc，每盤 12 手）算每手特徵 x（770 維 = 落點的 trunk 特徵 384
                 + 全盤平均 384 + 策略 log p + 熵，跟 E2 的頭吃的一樣），兩個骨幹各算一次：
                   e2 = E2 微調後的骨幹（work/e2/model_final.pt；E2 看過這些局面一次）
                   h  = 原本的 Human SL 骨幹（沒看過任何標籤，當備案）
  2. feat_e1     E1 的 50,000 盤（正式測試 + 驗證玩家），每盤隨機取本人最多 --k-e1 手，同樣算兩個骨幹的 x
  3. agg         每個骨幹訓練一個聚合器：每手 φ（770 → 256 → 128；e2 的第一層從 E2 的頭接著訓練）→
                 題目向量 [h 平均, h 標準差, log n] → ρ（2 層 MLP）→ 10 級；損失 = E2 同樣的相鄰段位平滑交叉熵。
                 題目：段位均勻 → 盤數均勻 → 該段位有 ≥ n 盤的（玩家, 執色）均勻；monitor 玩家只拿來挑步數（看 NLL）。
                 匯出 results/e2q_<骨幹>_features.npz：每盤的 Σh、Σh²、手數 + ρ 的權重 → 本機 e1_eval.py 用 numpy 重組任意題目。
每一步都分批存檔，當機後再跑一次會從斷掉的地方接著做。

    python tools/e2q_rank.py all --work work/e2q --enc-dir work/e2/enc --games-csv work/e2/train_games.csv \
        --e2-model work/e2/model_final.pt --e1-work work/e1 --train data/training --tests data/tests
"""
import argparse
import glob
import math
import os
import re
import time

import numpy as np
import pandas as pd

import e2_rank as E2
import humansl as H
from e2_rank import log, wait_others
from parallel import ResilientPool

NS = (5, 10, 15, 20)
R = 10
HD = 128
VARIANTS = ("e2", "h")


def chunk_files(d):
    return sorted(f for f in glob.glob(os.path.join(d, "*.npz")) if re.fullmatch(r"\d{5}\.npz", os.path.basename(f)))


# ---------- 骨幹 ----------
def trunk_models(args, device):
    """回傳 {變體: 輸出 770 維 x 的模型}、E2 的頭（state_dict）。"""
    import torch
    out = {}
    m = E2.build_model(H.load(args.ckpt, device), 18).to(device)
    m.head = torch.nn.Identity()
    out["h"] = m.eval()
    ck = torch.load(args.e2_model, map_location=device, weights_only=True)
    m2 = E2.build_model(H.load(args.ckpt, device), int(ck["frozen"])).to(device)
    m2.kg.load_state_dict(ck["kg"])
    m2.head = torch.nn.Identity()
    out["e2"] = m2.eval()
    return out, ck["head"]


def run_trunks(models, d, meta, device, dtype, batch):
    import torch
    X = {v: [] for v in VARIANTS}
    with torch.no_grad():
        for s in range(0, len(d["mpos"]), batch):
            idx = np.arange(s, min(s + batch, len(d["mpos"])))
            t = E2.to_tensors(d, idx, meta, device)
            with torch.autocast(device.split(":")[0], dtype=dtype, enabled=device.startswith("cuda")):
                for v in VARIANTS:
                    X[v].append(models[v](*t).float().cpu().numpy().astype(np.float16))
    return {f"x_{v}": np.concatenate(X[v]) for v in VARIANTS}


# ---------- 1. 訓練局面的特徵 ----------
def feat_train(args, models, meta, device, dtype):
    paths = chunk_files(args.enc_dir)
    if not paths:
        raise SystemExit(f"沒有 E2 編碼好的局面：{args.enc_dir}")
    od = os.path.join(args.work, "feat_train")
    os.makedirs(od, exist_ok=True)
    todo = [p for p in paths if not os.path.exists(os.path.join(od, os.path.basename(p)))]
    log(f"1. 訓練局面特徵：{len(paths)} 批，已完成 {len(paths) - len(todo)}")
    t0, done = time.time(), 0
    for j, p in enumerate(todo, start=1):
        wait_others(args.no_wait)
        with np.load(p) as z:
            d = {k: z[k] for k in z.files}
        out = run_trunks(models, d, meta, device, dtype, args.infer_batch)
        path = os.path.join(od, os.path.basename(p))
        np.savez(path + ".tmp.npz", game=d["game"], label=d["label"], monitor=d["monitor"], **out)
        os.replace(path + ".tmp.npz", path)
        done += len(d["mpos"])
        el = time.time() - t0
        if j % 5 == 0 or j == len(todo):
            log(f"1. 第 {j}/{len(todo)} 批  {done / el:.0f} 手/秒  已 {el / 60:.0f} 分、預估還要 {(len(todo) - j) * el / j / 60:.0f} 分")


# ---------- 2. E1 盤的特徵 ----------
def read_games(work_dir, limit=0):
    g = pd.read_csv(os.path.join(work_dir, "games.csv"), dtype={"qid": str, "player": str, "rank": str, "key": str},
                    keep_default_na=False)
    return g.iloc[:limit] if limit else g


def feat_e1(args, models, cfg, pool, meta, device, dtype, games_dir=None, od_name="feat_e1", tag="2. E1", train_dir=None):
    """games_dir 的 games.csv 每盤取本人最多 --k-e1 手算 x（E1 主檔 → feat_e1；E1MORE → feat_more；低活躍 → feat_low）。
    train_dir：games.csv 的 src / row 指向的訓練 csv 資料夾（低活躍用子集 data\\lowact_train）。"""
    from concurrent.futures import ThreadPoolExecutor

    from humansl_extract import load_sgfs
    games = read_games(games_dir or args.e1_work, args.limit)
    od = os.path.join(args.work, od_name)
    os.makedirs(od, exist_ok=True)
    nchunk = math.ceil(len(games) / args.infer_chunk)
    todo = [c for c in range(nchunk) if not os.path.exists(os.path.join(od, f"{c:05d}.npz"))]
    log(f"{tag} 盤特徵：{len(games):,} 盤（每盤本人最多 {args.k_e1} 手）→ {nchunk} 批，已完成 {nchunk - len(todo)}")
    if not todo:
        return
    games["sgf"] = load_sgfs(games, train_dir or args.train, args.tests)
    chunk_of = lambda c: games.iloc[c * args.infer_chunk:(c + 1) * args.infer_chunk]  # noqa: E731
    prep = lambda c: pool.map(E2.encode_job, [(s, col, cfg, args.k_e1, 7919 * int(i) + 1, False) for s, col, i in  # noqa: E731
                                              zip(chunk_of(c)["sgf"], chunk_of(c)["color"], chunk_of(c).index)], chunksize=2)
    t0, done = time.time(), 0
    with ThreadPoolExecutor(1) as th:
        fut = th.submit(prep, todo[0])
        for j, c in enumerate(todo, start=1):
            res = fut.result()
            if j < len(todo):
                fut = th.submit(prep, todo[j])
            wait_others(args.no_wait)
            sub = chunk_of(c)
            path = os.path.join(od, f"{c:05d}.npz")
            if any(r is not None for r in res):
                d = E2.pack_chunk(res, np.zeros(len(sub)), sub.index.to_numpy())   # game = games.csv 的列號
                out = run_trunks(models, d, meta, device, dtype, args.infer_batch)
                np.savez(path + ".tmp.npz", game=d["game"], mno=d["mno"], **out)
                done += len(d["mpos"])
            else:
                np.savez(path + ".tmp.npz", game=np.zeros(0, np.int32), mno=np.zeros(0, np.int16),
                         **{f"x_{v}": np.zeros((0, 770), np.float16) for v in VARIANTS})
            os.replace(path + ".tmp.npz", path)
            el = time.time() - t0
            if j % 5 == 0 or j == len(todo):
                log(f"{tag} 第 {j}/{len(todo)} 批  {done / el:.0f} 手/秒  已 {el / 60:.0f} 分、預估還要 {(len(todo) - j) * el / j / 60:.0f} 分")


def xfold(pid):
    """v2 交叉擬合的分半（依玩家）：0 / 1。"""
    import hashlib
    return int(hashlib.md5(("e2q:" + str(pid)).encode()).hexdigest(), 16) % 2


# ---------- 3. 聚合器 ----------
def build_agg(din, mu, sd, e2head=None):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Agg(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32))
            self.register_buffer("sd", torch.as_tensor(sd, dtype=torch.float32))
            self.phi1 = nn.Linear(din, 256)
            self.phi2 = nn.Linear(256, HD)
            self.rho1 = nn.Linear(2 * HD + 1, 256)
            self.rho2 = nn.Linear(256, R)
            self.drop = nn.Dropout(0.1)
            if e2head is not None:   # 從 E2 的頭接著訓練（E2 頭 = Linear(770, 256) → GELU → Linear(256, 10)）
                with torch.no_grad():
                    self.phi1.weight.copy_(e2head["0.weight"])
                    self.phi1.bias.copy_(e2head["0.bias"])

        def tokens(self, x):
            return F.gelu(self.phi2(F.gelu(self.phi1((x.float() - self.mu) / self.sd))))

        def head(self, z):
            return self.rho2(self.drop(F.gelu(self.rho1(z))))

    return Agg()


def pool_q(h, qid, nq, ngames):
    """題目向量：[h 平均, h 標準差, log n]（平均 / 標準差可以拆成每盤的 Σh、Σh²、手數）。"""
    import torch
    seg = lambda x: torch.zeros(nq, x.shape[1], device=h.device).index_add_(0, qid, x)  # noqa: E731
    c = torch.zeros(nq, device=h.device).index_add_(0, qid, torch.ones(len(qid), device=h.device)).clamp_min(1).unsqueeze(1)
    m = seg(h) / c
    v = (seg(h * h) / c - m * m).clamp_min(0)
    return torch.cat([m, torch.sqrt(v + 1e-6), torch.log(ngames.float()).unsqueeze(1)], 1)


def question_vec(s, q, c, n):
    """numpy 版 pool_q（e1_eval.py 用同一套算式）。"""
    cc = max(c.sum(), 1)
    m = s.sum(0) / cc
    v = np.maximum(q.sum(0) / cc - m * m, 0)
    return np.concatenate([m, np.sqrt(v + 1e-6), [math.log(n)]])


def head_np(z, w1, b1, w2, b2):
    from math import sqrt
    erf = np.vectorize(math.erf)   # 不依賴 scipy（Windows GPU 機 的 .venv 沒裝）
    x = w1 @ z + b1
    x = 0.5 * x * (1 + erf(x / sqrt(2)))
    lg = w2 @ x + b2
    return lg - lg.max() - np.log(np.exp(lg - lg.max()).sum())


def expected_choice(p):
    r = np.arange(R)
    d = np.abs(r[:, None] - r[None, :])
    return (p @ np.where(d == 0, 1.0, np.where(d == 1, 1 / math.e, 0.0))).argmax(1)


def load_feats(d, var):
    fs = chunk_files(d)
    G, L, M, X = [], [], [], []
    for f in fs:
        with np.load(f) as z:
            G.append(z["game"])
            X.append(z[f"x_{var}"])
            if "label" in z.files:
                L.append(z["label"])
                M.append(z["monitor"])
    out = {"game": np.concatenate(G), "x": np.concatenate(X)}
    if L:
        out["label"], out["monitor"] = np.concatenate(L), np.concatenate(M)
    return out


_CTX = {}


def train_ctx(args, var):
    """訓練資料（同一個骨幹只讀一次）：每盤的手、(玩家, 執色) 分組、監看玩家。"""
    if var in _CTX:
        return _CTX[var]
    f = load_feats(os.path.join(args.work, "feat_train"), var)
    games = pd.read_csv(args.games_csv, dtype={"player": str, "game": str})
    gid = f["game"]
    if gid.max() >= len(games) or (games["label"].to_numpy()[gid] != f["label"]).any():
        raise SystemExit("特徵檔的 game 列號 / 標籤跟 train_games.csv 對不上")
    order = np.argsort(gid, kind="stable")
    ug, st, ln = np.unique(gid[order], return_index=True, return_counts=True)
    pos_of = {int(g): order[s:s + n] for g, s, n in zip(ug, st, ln)}
    groups_tr, groups_mo = [], []
    for (pid, col), grp in games.loc[ug].groupby(["player", "color"]):
        if len(grp) < NS[0]:
            continue
        item = (int(grp["label"].iloc[0]), grp.index.to_numpy(), pid)
        (groups_mo if bool(grp["monitor"].iloc[0]) else groups_tr).append(item)
    _CTX.clear()   # 只留一個骨幹在記憶體
    _CTX[var] = dict(X=f["x"], pos_of=pos_of, groups_tr=groups_tr, groups_mo=groups_mo, n_moves=len(f["x"]), n_games=len(ug))
    return _CTX[var]


def train_agg(args, var, e2head, device, name=None, hold=None, v2=False):
    """name：輸出資料夾（預設 agg_<骨幹>）；hold = k：交叉擬合，不用 xfold(玩家) == k 的玩家（這個模型給他們用）；
    v2：正則化版（較低學習率、較大 weight decay、訓練時隨機丟掉 --tok-drop 的手、監看每 --agg-eval 步、監看題每組每盤數抽 3 次）。"""
    import torch
    import torch.nn.functional as F
    name = name or f"agg_{var}"
    od = os.path.join(args.work, name)
    os.makedirs(od, exist_ok=True)
    best_path = os.path.join(od, "best.pt")
    if os.path.exists(os.path.join(od, "done")):
        log(f"3. 聚合器 {name}：已完成，跳過訓練")
        return
    c = train_ctx(args, var)
    X, pos_of = c["X"], c["pos_of"]
    groups_tr = [[] for _ in range(R)]
    for lab, gs, pid in c["groups_tr"]:
        if hold is None or xfold(pid) != hold:
            groups_tr[lab].append((lab, gs))
    groups_mo = [(lab, gs) for lab, gs, _ in c["groups_mo"]]
    steps = args.agg2_steps if v2 else args.agg_steps
    lr = args.agg2_lr if v2 else args.agg_lr
    wd = args.agg2_wd if v2 else 0.01
    ev = args.agg2_eval if v2 else args.agg_eval
    tok_drop = args.tok_drop if v2 else 0.0
    draws = 3 if v2 else 1
    log(f"3. 聚合器 {name}：{c['n_moves']:,} 手、{c['n_games']:,} 盤；訓練（玩家, 執色）各段位 {[len(g) for g in groups_tr]}；"
        f"監看 {len(groups_mo)} 組；{steps} 步、lr {lr}、wd {wd}、丟手 {tok_drop}")
    tr_rows = np.concatenate([pos_of[int(g)] for grp in groups_tr for _, gs in grp for g in gs[:3]])
    samp = np.random.default_rng(0).choice(tr_rows, min(len(tr_rows), 300000), replace=False)
    xs = X[samp].astype(np.float32)
    mu, sd = (np.zeros(xs.shape[1]), np.ones(xs.shape[1])) if var == "e2" else (xs.mean(0), xs.std(0) + 1e-3)
    rng_m = np.random.default_rng(123)
    mon = [(lab, rng_m.choice(gs, n, replace=False)) for lab, gs in groups_mo for n in NS if n <= len(gs) for _ in range(draws)]
    log(f"   監看題 {len(mon):,} 題（各段位 {np.bincount([m[0] for m in mon], minlength=R).tolist()}）")
    rng = np.random.default_rng(args.seed + 1 + (0 if hold is None else 10 + hold))

    def batch(qs, drop=0.0):
        idx, qid, ng = [], [], []
        for k, (lab, gs) in enumerate(qs):
            ii = np.concatenate([pos_of[int(g)] for g in gs])
            if drop > 0:
                keep = rng.random(len(ii)) >= drop
                ii = ii[keep] if keep.any() else ii[:1]
            idx.append(ii)
            qid.append(np.full(len(ii), k))
            ng.append(len(gs))
        idx = np.concatenate(idx)
        return (torch.from_numpy(X[idx]).to(device), torch.from_numpy(np.concatenate(qid)).to(device),
                torch.tensor(ng, device=device), torch.tensor([q[0] for q in qs], device=device))

    model = build_agg(X.shape[1], mu, sd, e2head if var == "e2" else None).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)

    def evaluate():
        model.eval()
        P, Y = [], []
        with torch.no_grad():
            for s in range(0, len(mon), 128):
                x, qid, ng, y = batch(mon[s:s + 128])
                lg = model.head(pool_q(model.tokens(x), qid, len(ng), ng))
                P.append(F.softmax(lg.float(), 1).cpu().numpy())
                Y.append(y.cpu().numpy())
        model.train()
        P, Y = np.concatenate(P), np.concatenate(Y)
        d = np.abs(expected_choice(P) - Y)
        return float(np.where(d == 0, 1, np.where(d == 1, 1 / math.e, 0)).mean()), float(-np.log(P[np.arange(len(Y)), Y] + 1e-9).mean())

    sc, nll = evaluate()
    log(f"   [監看] 第 0 步：分數 {sc:.4f}  NLL {nll:.3f}")
    best, run, t0 = 1e9, [], time.time()
    ranks = [r for r in range(R) if groups_tr[r]]
    if len(ranks) < R:
        log(f"   [注意] 只有 {len(ranks)} 個段位有訓練玩家")
    for step in range(1, steps + 1):
        qs = []
        for _ in range(args.agg_batch):
            r = ranks[int(rng.integers(len(ranks)))]
            n = NS[int(rng.integers(len(NS)))]
            cand = [g for g in groups_tr[r] if len(g[1]) >= n] or groups_tr[r]
            lab, gs = cand[int(rng.integers(len(cand)))]
            qs.append((lab, rng.choice(gs, min(n, len(gs)), replace=False)))
        x, qid, ng, y = batch(qs, tok_drop)
        lg = model.head(pool_q(model.tokens(x), qid, len(ng), ng))
        loss = -(E2.soft_targets(y, args.smooth) * F.log_softmax(lg.float(), 1)).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run.append(loss.item())
        if step % ev == 0 or step == steps:
            sc, nll = evaluate()
            tag = ""
            if nll < best:
                best = nll
                torch.save({"agg": model.state_dict(), "din": X.shape[1], "step": step, "score": sc, "nll": nll}, best_path)
                tag = "  ← 最好"
            el = time.time() - t0
            log(f"   [監看] 第 {step}/{steps} 步：訓練損失 {np.mean(run):.3f}  監看分數 {sc:.4f}  NLL {nll:.3f}  "
                f"已 {el / 60:.0f} 分、預估還要 {(steps - step) * el / step / 60:.0f} 分{tag}")
            run = []
    open(os.path.join(od, "done"), "w").close()


def export_agg(args, var, device, name=None, sources=None, out=None):
    """name：聚合器資料夾；sources：[(games.csv 所在資料夾, 特徵資料夾名)]，依序接起來；out：輸出檔。"""
    import torch
    import torch.nn.functional as F
    name = name or f"agg_{var}"
    sources = sources or [(args.e1_work, "feat_e1")]
    out = out or args.out_prefix + f"{var}_features.npz"
    ck = torch.load(os.path.join(args.work, name, "best.pt"), map_location=device, weights_only=True)
    model = build_agg(int(ck["din"]), np.zeros(int(ck["din"])), np.ones(int(ck["din"])))
    model.load_state_dict(ck["agg"])
    model = model.to(device).eval()
    games = pd.concat([read_games(gd, args.limit) for gd, _ in sources], ignore_index=True)
    n = len(games)
    S, Q, C = np.zeros((n, HD)), np.zeros((n, HD)), np.zeros(n, np.int64)
    first, off = None, 0
    for gd, fd in sources:
        for p in chunk_files(os.path.join(args.work, fd)):
            with np.load(p) as z:
                g, x = z["game"].astype(np.int64) + off, z[f"x_{var}"]
            if not len(g):
                continue
            with torch.no_grad():
                h = model.tokens(torch.from_numpy(x).to(device)).double().cpu().numpy()
            np.add.at(S, g, h)
            np.add.at(Q, g, h * h)
            np.add.at(C, g, 1)
            if first is None:
                first = (g, x)
        off += len(read_games(gd, args.limit))
    sd = {k: v.cpu().numpy() for k, v in model.state_dict().items() if k.startswith("rho")}
    # 檢查：第一批前 5 盤當一題，每盤和重組 + numpy 頭 vs torch 前向
    g0, x0 = first
    gs = np.unique(g0)[:5]
    keep = np.isin(g0, gs)
    with torch.no_grad():
        h = model.tokens(torch.from_numpy(x0[keep]).to(device))
        qid = torch.zeros(len(h), dtype=torch.long, device=device)
        ref = F.log_softmax(model.head(pool_q(h, qid, 1, torch.tensor([len(gs)], device=device))).float(), 1).cpu().numpy()[0]
    mine = head_np(question_vec(S[gs], Q[gs], C[gs], len(gs)), sd["rho1.weight"], sd["rho1.bias"], sd["rho2.weight"], sd["rho2.bias"])
    err = float(np.abs(ref - mine).max())
    log(f"3. 匯出 {name}：檢查 每盤和重組 vs torch 前向 log p 最大差 {err:.2e}")
    if err > 1e-3:
        raise SystemExit("重組檢查沒過")
    np.savez_compressed(out, keys=games["key"].to_numpy().astype(str), s_own=S.astype(np.float32), q_own=Q.astype(np.float32),
                        c_own=C.astype(np.int32), rho1_w=sd["rho1.weight"], rho1_b=sd["rho1.bias"], rho2_w=sd["rho2.weight"],
                        rho2_b=sd["rho2.bias"], step=int(ck["step"]), mon_score=float(ck["score"]), mon_nll=float(ck["nll"]),
                        kind=games["kind"].to_numpy().astype(str), player=games["player"].to_numpy().astype(str),
                        color=games["color"].to_numpy().astype(str))
    log(f"3. 匯出 {name}：{n:,} 盤（本人手數 0 的 {int((C == 0).sum())} 盤；第 {int(ck['step'])} 步、監看分數 {float(ck['score']):.4f}、"
        f"NLL {float(ck['nll']):.3f}）→ {out}")


def run_v2(args, e2head, device):
    """v2：正則化的整題聚合器（e2、h 骨幹各一個，給 E1 盤）+ h 骨幹的兩半交叉擬合（給 E1 + E1MORE 盤）。"""
    e1 = [(args.e1_work, "feat_e1")]
    both = e1 + [(args.more_work, "feat_more")]
    for v in ("e2", "h"):
        train_agg(args, v, e2head, device, name=f"agg2_{v}", v2=True)
        export_agg(args, v, device, name=f"agg2_{v}", sources=e1, out=args.out_prefix + f"v2_{v}_features.npz")
    for k in (0, 1):
        train_agg(args, "h", e2head, device, name=f"aggx_h_k{k}", hold=k, v2=True)
        export_agg(args, "h", device, name=f"aggx_h_k{k}", sources=both, out=args.out_prefix + f"x_h_k{k}_features.npz")


def run_x3(args, e2head, device):
    """11/19 E2Q3：只做 h 骨幹的兩半交叉擬合，匯出 E1 + E1MORE + 低活躍盤（給合併器 B 版用 --e2qx）。"""
    srcs = [(args.e1_work, "feat_e1"), (args.more_work, "feat_more"), (args.low_work, "feat_low")]
    for k in (0, 1):
        train_agg(args, "h", e2head, device, name=f"aggx_h_k{k}", hold=k, v2=True)
        export_agg(args, "h", device, name=f"aggx_h_k{k}", sources=srcs, out=args.out_prefix + f"x3_h_k{k}_features.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["feat_train", "feat_e1", "agg", "all", "feat_more", "v2", "all2", "feat_low", "x3", "all3"],
                    help="all = v1（feat_train → feat_e1 → agg）；all2 = v2（feat_more → v2，沿用 v1 算好的 feat_train / feat_e1）；"
                         "all3 = feat_more → feat_low → x3（只做 h 交叉擬合，含低活躍盤）")
    ap.add_argument("--more-work", default="work/e1more", help="E1MORE 的選棋結果（games.csv）")
    ap.add_argument("--low-work", default="work/lowact_all", help="低活躍的選棋結果（games.csv，src/row 指向 --low-train）")
    ap.add_argument("--low-train", default="data/lowact_train", help="低活躍子集的訓練 csv 資料夾")
    ap.add_argument("--agg2-steps", type=int, default=8000)
    ap.add_argument("--agg2-lr", type=float, default=3e-4)
    ap.add_argument("--agg2-wd", type=float, default=0.05)
    ap.add_argument("--agg2-eval", type=int, default=250)
    ap.add_argument("--tok-drop", type=float, default=0.2, help="v2 訓練時每題隨機丟掉的手的比例")
    ap.add_argument("--work", default="work/e2q")
    ap.add_argument("--enc-dir", default="work/e2/enc")
    ap.add_argument("--games-csv", default="work/e2/train_games.csv")
    ap.add_argument("--e2-model", default="work/e2/model_final.pt")
    ap.add_argument("--e1-work", default="work/e1")
    ap.add_argument("--train", default="data/training")
    ap.add_argument("--tests", default="data/tests")
    ap.add_argument("--ckpt", default="models/b18c384nbt-humanv0.ckpt")
    ap.add_argument("--source", default="ogs")
    ap.add_argument("--out-prefix", default="results/e2q_")
    ap.add_argument("--k-e1", type=int, default=48, help="E1 盤每盤取本人幾手")
    ap.add_argument("--infer-chunk", type=int, default=100)
    ap.add_argument("--infer-batch", type=int, default=512)
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--agg-steps", type=int, default=20000)
    ap.add_argument("--agg-batch", type=int, default=64, help="每步幾題")
    ap.add_argument("--agg-eval", type=int, default=1000)
    ap.add_argument("--agg-lr", type=float, default=1e-3)
    ap.add_argument("--smooth", type=float, default=0.2)
    ap.add_argument("--variants", default="e2,h")
    ap.add_argument("--limit", type=int, default=0, help="測試用：E1 只做前幾盤")
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-wait", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.work, exist_ok=True)
    os.makedirs(os.path.dirname(args.out_prefix) or ".", exist_ok=True)
    steps = {"all": ["feat_train", "feat_e1", "agg"], "all2": ["feat_more", "v2"],
             "all3": ["feat_more", "feat_low", "x3"]}.get(args.step, [args.step])
    variants = [v for v in args.variants.split(",") if v]

    import torch
    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    if device != args.device:
        log("[警告] 沒有 CUDA，改用 CPU（會非常慢）")
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    meta = E2.meta_unknown(args.source)
    e2head = torch.load(args.e2_model, map_location="cpu", weights_only=True)["head"]
    if {"feat_train", "feat_e1", "feat_more", "feat_low"} & set(steps):
        models, _ = trunk_models(args, device)
        cfg = models["h"].kg.config
        if "feat_train" in steps:
            feat_train(args, models, meta, device, dtype)
        if {"feat_e1", "feat_more", "feat_low"} & set(steps):
            with ResilientPool(args.nproc) as pool:
                if "feat_e1" in steps:
                    feat_e1(args, models, cfg, pool, meta, device, dtype)
                if "feat_more" in steps:
                    feat_e1(args, models, cfg, pool, meta, device, dtype, games_dir=args.more_work, od_name="feat_more",
                            tag="2b. E1MORE")
                if "feat_low" in steps:
                    feat_e1(args, models, cfg, pool, meta, device, dtype, games_dir=args.low_work, od_name="feat_low",
                            tag="2c. 低活躍", train_dir=args.low_train)
        del models
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    if "agg" in steps:
        for v in variants:
            train_agg(args, v, e2head, device)
            export_agg(args, v, device)
    if "v2" in steps:
        run_v2(args, e2head, device)
    if "x3" in steps:
        run_x3(args, e2head, device)
    log("完成")


if __name__ == "__main__":
    main()
