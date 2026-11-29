"""第八輪 H12：tools/oid_bayes.py 的複本 + 「候選人專屬配對分布」修正（原檔不動）。

原本：每盤 x(r) = Σ_r' post(r') / π(r') · K_c[r' | r]，候選人只透過「標籤 r'（+ μ_p 平移）」進來。
修正（--cand-kappa κ > 0，只改不讓子的盤）：前 20 名候選人 k（機率 p_k，T 同 --t）各自乘上
    ratio_k(r) = (cnt_k(r) + κ·P0b_k(r)) / ((N_k + κ)·P0b_k(r))
  cnt_k(r)  = 100 萬盤訓練棋裡（oppid.npz，不讓子、T=2 第一名機率 ≥ 0.9）認出 k 的那些盤的 owner 段位直方圖，
              查詢盤自己的 owner 那些盤扣掉（跟 oidnn_remap.py 的 μ_p 一樣的防洩漏）
  P0b_k(r)  = 「標籤 + μ_p 平移 → 段位對段位表」預測的 owner 段位分布（= 現行做法在同一份資料上的對應物）
  x_new(r)  = x(r) + Σ_k p_k · x_cur,k(r) · (ratio_k(r) − 1)，x_cur,k = 候選人 k 現在貢獻的那一項
κ → ∞ 或 --cand-kappa 0 時等於原本（正對照：要能重現 results/oidnn/nnb_u70LM5t2pikf20_*.npz）。
--cand-shuffle：直方圖在同標籤的候選人之間打亂（負對照）。

    python oid/oid_bayes_r8.py --tag u70LM5 --t 2 --kfull 20 --ktag bagnbLM5 --ks 70 --lowact               （重現檢查）
    python oid/oid_bayes_r8.py --tag u70LM5 --t 2 --kfull 20 --ktag bagnbLM5 --ks 70 --lowact --cand-kappa 50
輸出 work/oid_r8/oidnn/nnb_{tag}t2pikf20[C50[S]]_{mix70_e1,k70_e1more,k70_lowact}.npz
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import safe_npz  # noqa: E402

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
RHOS = (0.0, 0.25, 0.5, 0.75, 0.9)
HD = re.compile(r"HD\[(\d+)\]")


def game_types(keys, colors, sgf_of):
    t = np.zeros(len(keys), np.int64)
    for i, (k, c) in enumerate(zip(keys, colors)):
        m = HD.search(sgf_of[k][:200])
        if m and int(m.group(1)) > 0:
            t[i] = 1 if c == "B" else 2
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="u70LM5")
    ap.add_argument("--dir", default="results/oidnn")
    ap.add_argument("--outdir", default="work/oid_r8/oidnn")
    ap.add_argument("--thr", type=float, default=0.9)
    ap.add_argument("--t", type=int, default=2)
    ap.add_argument("--ktag", default="bagnbLM5")
    ap.add_argument("--ks", default="70")
    ap.add_argument("--kfull", type=float, default=20)
    ap.add_argument("--lowact", action="store_true")
    ap.add_argument("--cand-kappa", type=float, default=0)
    ap.add_argument("--gate", action="store_true", help="11/18：每盤門控（見下方）；ρ 仍在溫度軸，e1_eval --oidb-t 選")
    ap.add_argument("--cand-shuffle", action="store_true")
    ap.add_argument("--k-oppid", type=float, default=0, help=">0：K 改用 oppid（往原本的 K 收縮的虛擬盤數）")
    ap.add_argument("--cand-hd", action="store_true", help="讓先盤（HD=1）也用候選人專屬直方圖（要先有 work/oid_r8/hd_rows.npy：cand_dist_oos3.py 會產生）")
    ap.add_argument("--mu-kappa", type=float, default=5, help="μ_p 的 κ（要跟 oidnn_remap.py --kappa 一樣）")
    ap.add_argument("--gamma", type=float, default=0, help="11/18 討論 N2：前 20 名候選人機率乘 N_k^-γ（N_k = 訓練盤數），前 20 名總質量不變；要 --cand-kappa")
    ap.add_argument("--split-kd", action="store_true", help="11/19 審查建議：K 的平移基底 D 級位組 / 段位組分開")
    ap.add_argument("--mu-hd", action="store_true", help="11/19：修正項的 μ_p 也用讓先盤（配 --tag u70LM5H）")
    ap.add_argument("--topk", default="u70L,bagnbL", help="11/19：修正項用的 topk 模型名（名單 70% 版,完整名單版）")
    ap.add_argument("--val-mix", type=float, default=0, help="11/23：只對驗證盤（非測試）把每盤認人機率改成 (1−w)·T[t] + w·T[t+1]，讓驗證的把握分布對齊測試")
    ap.add_argument("--val-qm", action="store_true", help="11/23 v23：驗證盤每盤各自的混合權重 w_g，讓驗證 T[t] 第一名機率的整條分布（分位數）對齊測試；w_g 夾在 [0, 1]")
    ap.add_argument("--oppid", default="", help="11/20：換成 tools/f10_oppid.py 的 oppid_f10.npz（K / H7 用）")
    a = ap.parse_args()
    assert not a.gamma or a.cand_kappa
    os.makedirs(a.outdir, exist_ok=True)
    srcs = ("e1", "e1more") + (("lowact",) if a.lowact else ())
    sfx = (f"t{a.t}" if a.t else "") + "pi" + (f"kf{int(a.kfull)}" if a.kfull else "") + \
        (f"C{int(a.cand_kappa)}" if a.cand_kappa else "") + ("H" if a.cand_hd else "") + ("S" if a.cand_shuffle else "") + ("G" if a.gate else "") + (f"K{int(a.k_oppid)}" if a.k_oppid else "") + (f"g{int(round(a.gamma * 100))}" if a.gamma else "") + ("kd" if a.split_kd else "") + (f"V{int(round(a.val_mix * 100))}" if a.val_mix else "") + ("Q" if a.val_qm else "")
    assert not (a.val_mix and a.val_qm)
    tr =pd.concat([pd.read_csv(f, usecols=["player_id", "game_id", "rank", "sgf_content"], dtype=str)
                    for f in sorted(glob.glob("data/training/train_*.csv"))], ignore_index=True)
    sgf_of = dict(zip(tr["rank"] + ":" + tr["game_id"], tr["sgf_content"].str.slice(0, 200)))
    pids = np.array(sorted(tr["player_id"].unique()))
    ngame = tr.groupby("player_id").size().reindex(pids).to_numpy().astype(float)
    prk = np.array([RANKS.index(r) for r in tr.groupby("player_id")["rank"].first().reindex(pids)])
    del tr

    def roster_pi(frac):
        keep = np.random.default_rng(7).random(len(pids)) < frac if frac < 1 else np.ones(len(pids), bool)
        p = np.bincount(prk[keep], weights=ngame[keep], minlength=10)
        return p / p.sum()
    for split in ("public", "private"):
        t = pd.read_csv(f"data/tests/rank_prediction_test_{split}.csv", dtype=str, keep_default_na=False)
        for _, r in t.iterrows():
            for i in range(1, int(r["num_games"]) + 1):
                sgf_of[f"{r['question_id']}#{i}"] = r[f"sgf_{i}"][:200]
    meta = {}
    for src in srcs:
        z = safe_npz.load(f"results/{src}_features.npz")
        keys = np.asarray(z["keys"]).astype(str)
        rank = np.array([RANKS.index(r) if r in RANKS else -1 for r in np.asarray(z["rank"]).astype(str)])
        meta[src] = (keys, rank, game_types(keys, np.asarray(z["color"]).astype(str), sgf_of))
    del sgf_of
    # ---- 配對分布 K（跟原檔一樣）----
    f = safe_npz.load(f"{a.dir}/oidnn_{a.ktag or a.tag}_e1more_k100.npz")
    keys, rank, typ = meta["e1more"]
    assert (np.asarray(f["keys"]).astype(str) == keys).all()
    post = np.asarray(f["post"])[:, a.t]
    conf = np.asarray(f["pmax"])[:, a.t] >= a.thr
    grp = lambda r: (1 if r >= 4 else 0) if a.split_kd else 0   # noqa: E731  11/19：級位組（D–A）/ 段位組（1D–6D）各一個平移基底
    D = np.ones((3, 2, 19))
    for c in range(3):
        m = conf & (typ == c)
        for r in range(10):
            mm = m & (rank == r)
            if mm.any():
                D[c, grp(r), 9 - r:19 - r] += post[mm].sum(0)
        D[c] /= D[c].sum(-1, keepdims=True)
    K = np.zeros((3, 10, 10))                     # K[c, r', r]
    for c in range(3):
        for r in range(10):
            col = D[c, grp(r), 9 - r:19 - r]
            K[c, :, r] = col / col.sum()
    if a.kfull:
        for c in range(3):
            for r in range(10):
                mm = conf & (typ == c) & (rank == r)
                cnt = post[mm].sum(0) if mm.any() else np.zeros(10)
                K[c, :, r] = (cnt + a.kfull * K[c, :, r]) / (cnt.sum() + a.kfull)

    if a.k_oppid:   # 第八輪審查 N3：用 100 萬盤訓練棋對手那一方的高把握認人（oppid）重估 K；排除所有評估玩家（E1 / E1MORE / 低活躍）當 owner 的盤
        o = np.load(a.oppid or f"{a.dir}/oppid.npz")
        hdr = np.load("work/oid_r8/hd_rows.npy")
        ev = set()
        for src in ("e1", "lowact"):   # 會被評分的玩家；E1MORE 只當訓練（原本的 K 也是用他們估的）
            ev |= set(np.asarray(safe_npz.load(f"results/{src}_features.npz")["player"]).astype(str))
        evm = np.isin(pids, np.array(sorted(ev)))
        mo = (o["pmax"][:, 1] >= a.thr) & (hdr <= 1) & ~evm[o["owner"].astype(np.int64)]
        cnt = np.zeros((3, 10, 10))
        np.add.at(cnt, (o["typ"][mo].astype(np.int64), o["cand_rank"][mo].astype(np.int64), o["owner_rank"][mo].astype(np.int64)), 1.0)
        print(f"K 改用 oppid：{mo.sum():,} 盤（排除評估玩家 {evm.sum():,} 位）；每盤型 {cnt.sum((1, 2)).astype(int).tolist()}")
        Kold = K.copy()
        for c in range(3):
            for r in range(10):
                K[c, :, r] = (cnt[c, :, r] + a.k_oppid * Kold[c, :, r]) / (cnt[c, :, r].sum() + a.k_oppid)
        print("  不讓子：對手平均 − 本人（新 / 舊）", np.round(K[0].T @ np.arange(10) - np.arange(10), 2).tolist(),
              np.round(Kold[0].T @ np.arange(10) - np.arange(10), 2).tolist())
    # ---- 候選人專屬直方圖（oppid：不讓子、T=2 pmax ≥ 0.9）----
    if a.cand_kappa:
        o = np.load(a.oppid or f"{a.dir}/oppid.npz")
        mo = (o["pmax"][:, 1] >= 0.9) & (o["typ"] == 0)
        mmu = mo
        if a.mu_hd:   # 11/19：μ_p 也用讓先一子的盤（跟 oidnn_remap.py --hd 同算法）
            mmu = (o["pmax"][:, 1] >= 0.9) & ((o["typ"] == 0) | (np.load("work/oid_r8/hd_rows.npy") == 1))
        cp, co = o["top1"][mmu].astype(np.int64), o["owner"][mmu].astype(np.int64)
        r_o, r_c = o["owner_rank"][mmu].astype(np.int64), o["cand_rank"][mmu].astype(np.int64)
        tmu = o["typ"][mmu].astype(np.int64)
        TKU, TKF = a.topk.split(",")
        tk0 = np.load(f"{a.dir}/topk_{TKF}.npz", allow_pickle=False)
        prank = tk0["prank"].astype(np.int64)
        NPL = len(prank)
        assert (prank[cp] == r_c).all() and (prank[co] == r_o).all()
        if a.gamma:
            assert NPL == len(pids) and (prank == prk).all()
            wN = np.maximum(ngame, 1.0) ** (-a.gamma)
        d = (r_o - r_c).astype(np.float64)
        pop2 = np.array([[d[(r_c == r) & (tmu == c)].mean() if ((r_c == r) & (tmu == c)).any() else 0.0 for r in range(10)] for c in range(3)])
        dev = d - pop2[tmu, r_c]
        Sp, Np_ = np.bincount(cp, dev, NPL), np.bincount(cp, minlength=NPL).astype(np.float64)
        key = cp * NPL + co
        uk, inv = np.unique(key, return_inverse=True)
        Spo, Npo = np.bincount(inv, dev), np.bincount(inv).astype(np.float64)
        perm = np.arange(NPL)
        if a.cand_shuffle:
            rs = np.random.default_rng(11)
            for r in range(10):
                ids = np.flatnonzero(prank == r)
                perm[ids] = rs.permutation(ids)
        # 每種盤型各一份：直方圖 C、段位對段位表 P0、（候選人, owner）→ 盤數（防洩漏用）
        hist = {}
        types = [(0, mo)]
        if a.cand_hd:   # 讓先（HD 恰好 = 1；測試只有這種）：本人黑 = 1、本人白 = 2
            hdr = np.load("work/oid_r8/hd_rows.npy")
            for c in (1, 2):
                types.append((c, (o["pmax"][:, 1] >= 0.9) & (o["typ"] == c) & (hdr == 1)))
        for c, mc in types:
            p_, o_ = o["top1"][mc].astype(np.int64), o["owner"][mc].astype(np.int64)
            ro_, rc_ = o["owner_rank"][mc].astype(np.int64), o["cand_rank"][mc].astype(np.int64)
            T = np.full((10, 10), 0.5)
            np.add.at(T, (rc_, ro_), 1)
            Cc = np.zeros((NPL, 10))
            np.add.at(Cc, (p_, ro_), 1)
            ukc, invc = np.unique(p_ * NPL + o_, return_inverse=True)
            hist[c] = (Cc[perm], T / T.sum(1, keepdims=True), ukc, np.bincount(invc).astype(np.float64))
            print(f"候選人直方圖（盤型 {c}）：高把握盤 {mc.sum():,}；N ≥ 30 的候選人 {(Cc.sum(1) >= 30).sum()} 位；κ = {a.cand_kappa}"
                  f"{'（同標籤內打亂 = 負對照）' if a.cand_shuffle else ''}")
        topk = {"u70L": np.load(f"{a.dir}/topk_{TKU}.npz", allow_pickle=False),
                "bagnbL": np.load(f"{a.dir}/topk_{TKF}.npz", allow_pickle=False)}   # 鍵沿用舊名（下面迴圈用），檔案依 --topk

    def correction(src, rows, which, typ_rows, pi, wrow=None):
        """rows：這個 src 裡要算的盤（布林）；回傳 [rows.sum(), 10] 的 Σ_k p_k·x_cur,k·(ratio_k − 1)（沒有直方圖的盤型 = 0）。"""
        t = topk[which]
        sel_all = np.flatnonzero(t["qsrc"].astype(str) == f"{src}_features")[rows]
        assert (t["qkeys"][sel_all].astype(str) == meta[src][0][rows]).all()
        T_ = float(t["temps"][a.t])
        out = np.zeros((len(sel_all), 10))
        for c, (Cc, P0, ukc, Npoc) in hist.items():
            rc_rows = np.flatnonzero(typ_rows == c)
            if not len(rc_rows):
                continue
            sel = sel_all[rc_rows]
            cand = t["cand"][sel].astype(np.int64)                     # [g, 20]
            pk = np.exp(t["s"][sel].astype(np.float64) / T_ - t["lse"][sel, a.t].astype(np.float64)[:, None])
            if a.val_mix and which == "u70L":   # 驗證盤：跟下面每盤機率同樣的溫度混合
                T2 = float(t["temps"][a.t + 1])
                pk2 = np.exp(t["s"][sel].astype(np.float64) / T2 - t["lse"][sel, a.t + 1].astype(np.float64)[:, None])
                pk = (1 - a.val_mix) * pk + a.val_mix * pk2
            if wrow is not None and which == "u70L":   # v23：每盤自己的 w_g
                T2 = float(t["temps"][a.t + 1])
                pk2 = np.exp(t["s"][sel].astype(np.float64) / T2 - t["lse"][sel, a.t + 1].astype(np.float64)[:, None])
                wr = wrow[rc_rows][:, None]
                pk = (1 - wr) * pk + wr * pk2
            own = t["qown"][sel].astype(np.int64)
            s, nn = Sp[cand], Np_[cand]
            cnt = Cc[cand].copy()                                       # [g, 20, 10]
            has = own >= 0
            if has.any():
                kk = cand[has] * NPL + own[has, None]
                j = np.clip(np.searchsorted(uk, kk), 0, len(uk) - 1)   # μ_p：不讓子的（候選人, owner）
                hit = uk[j] == kk
                s[has] -= np.where(hit, Spo[j], 0.0)
                nn[has] -= np.where(hit, Npo[j], 0.0)
                if not a.cand_shuffle:
                    j2 = np.clip(np.searchsorted(ukc, kk), 0, len(ukc) - 1)
                    sub = np.where(ukc[j2] == kk, Npoc[j2], 0.0)       # owner 自己的盤：全部落在 owner 段位那一格
                    gi, ki = np.nonzero(sub)
                    hrows = np.flatnonzero(has)
                    cnt[hrows[gi], ki, prank[own[has]][gi]] -= sub[gi, ki]
            cnt = np.clip(cnt, 0, None)
            e = np.clip(prank[cand] + s / (nn + a.mu_kappa), 0, 9)
            lo = np.floor(e).astype(np.int64)
            hi = np.minimum(lo + 1, 9)
            fr = (e - lo)[..., None]
            P0b = (1 - fr) * P0[lo] + fr * P0[hi]                       # [g, 20, 10]
            N = cnt.sum(-1, keepdims=True)
            ratio = (cnt + a.cand_kappa * P0b) / ((N + a.cand_kappa) * P0b)
            Kc = K[c] / pi[:, None]                                     # [r', r]
            xcur = (1 - fr) * Kc[lo] + fr * Kc[hi]                      # [g, 20, 10]
            out[rc_rows] = np.einsum("gk,gkr->gr", pk, xcur * (ratio - 1))
            if a.gamma:   # 重新分配前 20 名的機率（總質量不變）：x 再加 Σ_k (p'_k − p_k)·x_cur,k·ratio_k
                pn = pk * wN[cand]
                pn *= pk.sum(1, keepdims=True) / np.maximum(pn.sum(1, keepdims=True), 1e-300)
                out[rc_rows] += np.einsum("gk,gkr->gr", pn - pk, xcur * ratio)
        return out

    for k in (int(x) for x in a.ks.split(",")):
        todo = [("e1", f"nn{a.tag}_mix{k}_e1"), ("e1more", f"oidnn_{a.tag}_e1more_k{k}")]
        if a.val_qm:   # 分位數對應 g：驗證 pmax → 測試 pmax（都用 e1 混合檔的 T[t]；測試列 = 完整名單、驗證列 = 名單 k%）
            fq = safe_npz.load(f"{a.dir}/nn{a.tag}_mix{k}_e1.npz")
            pq = np.asarray(fq["pmax"])[:, a.t].astype(np.float64)
            tq = np.char.find(np.asarray(fq["keys"]).astype(str), "#") >= 0
            qv, qt = np.sort(pq[~tq]), np.sort(pq[tq])
            lv = (np.arange(len(qv)) + 0.5) / len(qv)
            gmap = lambda x: np.quantile(qt, np.interp(x, qv, lv))   # noqa: E731
            print(f"  分位數對齊：驗證 {len(qv):,} 盤 → 測試 {len(qt):,} 盤；pmax 平均 驗證 {qv.mean():.3f} 測試 {qt.mean():.3f}")
            del fq
        if a.lowact:
            todo.append(("lowact", f"oidnn_{a.tag}_lowact_k{k}"))
        for src, nm in todo:
            f = safe_npz.load(f"{a.dir}/{nm}.npz")
            keys, rank, typ = meta[src]
            assert (np.asarray(f["keys"]).astype(str) == keys).all()
            p = np.asarray(f["post"])[:, a.t].astype(np.float64)
            test = np.char.find(keys, "#") >= 0
            if a.val_mix:
                p2 = np.asarray(f["post"])[:, a.t + 1].astype(np.float64)
                p[~test] = (1 - a.val_mix) * p[~test] + a.val_mix * p2[~test]
            wg = None
            if a.val_qm:
                p2 = np.asarray(f["post"])[:, a.t + 1].astype(np.float64)
                v_ = np.flatnonzero(~test)
                pmx = np.asarray(f["pmax"]).astype(np.float64)   # 認人（玩家層級）第一名機率；post 是 10 格對手段位，不能拿來對齊
                a2, a3 = pmx[v_, a.t], pmx[v_, a.t + 1]
                d = a2 - a3
                wv = np.where(d > 1e-9, np.clip((a2 - gmap(a2)) / np.where(d > 1e-9, d, 1), 0, 1), 0.0)
                wg = np.zeros(len(keys))
                wg[v_] = wv
                p[v_] = (1 - wv[:, None]) * p[v_] + wv[:, None] * p2[v_]
                print(f"  {src} 驗證 w_g：平均 {wv.mean():.3f}、中位數 {np.median(wv):.3f}、=0 {np.mean(wv == 0):.3f}、=1 {np.mean(wv == 1):.3f}；"
                      f"認人 pmax 平均 {a2.mean():.3f} → 約 {((1 - wv) * a2 + wv * a3).mean():.3f}")
            ll =np.zeros((len(keys), len(RHOS), 10), np.float32)
            for m, frac, which in ((test, 1.0, "bagnbL"), (~test, k / 100, "u70L")):
                if not m.any():
                    continue
                pi = roster_pi(frac)
                x = np.einsum("gp,gpr->gr", p[m] / pi, K[typ[m]])
                if a.cand_kappa:
                    dx = correction(src, m, which, typ[m], pi, None if wg is None else wg[m])
                    print(f"  {src} {'測試' if frac == 1.0 else '驗證'}：修正量 |Δx|/x 平均 {np.mean(np.abs(dx) / np.maximum(x, 1e-9)):.4f}、"
                          f"最大格改變 > 20% 的盤 {np.mean((np.abs(dx) / np.maximum(x, 1e-9)).max(1) > 0.2):.3f}")
                    x = np.clip(x + dx, 1e-9, None)
                if a.gate:   # 11/18 重測舊的每盤門控：α = T=2 第一名機率；認對用目前的 x、認錯用 T=4（不修正）+ ρ
                    alpha = np.asarray(f["pmax"])[m, 2].astype(np.float64)[:, None]
                    p4 = np.asarray(f["post"])[m, 4].astype(np.float64)
                    soft = np.einsum("gp,gpr->gr", p4 / pi, K[typ[m]])
                    ll[m] = np.stack([np.log(alpha * x + (1 - alpha) * (rho + (1 - rho) * soft)) for rho in RHOS], 1).astype(np.float32)
                else:
                    ll[m] = np.stack([np.log((1 - rho) * x + rho) for rho in RHOS], 1).astype(np.float32)
            out = f"{a.outdir}/nnb_{a.tag}{sfx}_{'mix' if src == 'e1' else 'k'}{k}_{src}.npz"
            np.savez_compressed(out, keys=keys, post=ll, temps=np.array(RHOS))
            v = ~test & (rank >= 0)
            msg = f"  {out}：單盤 argmax 段位 = 本人 {np.mean(ll[v, 0].argmax(1) == rank[v]):.4f}；單盤 ρ=0.25 的平均對數概似（本人段位那格，softmax 後）"
            l1 = ll[v, 1].astype(np.float64)
            lp = l1 - np.logaddexp.reduce(l1, axis=1, keepdims=True)
            msg += f" {lp[np.arange(v.sum()), rank[v]].mean():.4f}"
            ref = f"{a.dir}/nnb_{a.tag}{sfx}_{'mix' if src == 'e1' else 'k'}{k}_{src}.npz"
            if not a.cand_kappa and os.path.exists(ref):
                r0 = np.asarray(safe_npz.load(ref)["post"])
                msg += f"；跟 {ref} 最大差 {np.abs(r0 - ll).max():.2e}"
            print(msg, flush=True)


if __name__ == "__main__":
    main()
