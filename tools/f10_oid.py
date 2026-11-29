"""11/19：用賽道一的 F10 玩家嵌入（KataGo Human SL 逐手特徵 → 可學習池化，GE2E + AAM）當第二條認人線索。

候選人原型：賽道一已抽好的訓練棋（Linux GPU 伺服器 <你的資料夾>/aicup_player/out/k3_bg*.npz，約 40 萬盤，全部是「本人那一方」）
  → F10 每盤 256 維 → 每位玩家平均再正規化（work/f10/enroll/mvF10_bg*.npz）。
查詢：我們每盤題目「對手那一方」（E1 / E1MORE / 低活躍，12.9 萬盤）→ F10（work/f10/q/mvF10_q_{a,b}.npz）。
100 萬盤訓練棋沒有任何重複棋譜（11/19 查過）→ 查詢那一方從沒當過 F10 的訓練輸入，驗證條件跟正式測試一樣。

融合（每個查詢盤）：
  L_F(c) = log_softmax(30 · cos(q, proto_c))（只在允許的候選人上；30 = F10 訓練時 AAM 的尺度）
  S(c)   = 原本認人分數（topk_{u70L,bagnbL}：log_softmax(NN) + w·NB 的前 20 名；不在前 20 名的用 第 20 名 − 1 當下限）
  fused(c) = S(c) + λ · L_F(c)，候選人 = S 的前 20 名 ∪ L_F 的前 20 名
遮掉：本人（qown）一律遮掉；名單 70% 版另外遮掉 rng(7) 抽到的 30%（跟 oidnn_unseen.py 同一批）。
輸出（格式同原本，給 oidnn_remap.py / oid_mix.py / oid_bayes_r8.py）：
  results/oidnn/topk_{u70L,bagnbL}F{λ×10}.npz、results/oidnn/oidnn_u70LF{λ}_{src}_k70.npz、oidnn_bagnbLF{λ}_{src}_k100.npz

    python tools/f10_oid.py --lam 1.0
"""
import argparse
import glob

import numpy as np

D = "results/oidnn"
TEMPS = np.array([1.0, 1.5, 2.0, 3.0, 4.0])


def lse(x, axis=-1):
    m = x.max(axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis, keepdims=True))).squeeze(axis)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--scale", type=float, default=30.0)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--meta", default="pack_5080/oidx/prepl/meta.npz")
    ap.add_argument("--fix", action="store_true",
                    help="11/20 修正（審查指出）：沒有原型的候選人改給「依原分數 softmax 加權的平均 L_F」，"
                         "並把前 20 名以外的機率質量（原 topk 的全體 lse）補回每個溫度的分母")
    a = ap.parse_args()
    tag = f"F{int(round(a.lam * 10))}" + ("x" if a.fix else "")
    m = np.load(a.meta, allow_pickle=True)
    pids, prank = m["pids"].astype(str), m["prank"].astype(np.int64)
    qkeys, qown, qsrc = m["qkeys"].astype(str), m["qown"].astype(np.int64), m["qsrc"].astype(str)
    P, NQ = len(pids), len(qkeys)
    pidx = {p: i for i, p in enumerate(pids)}

    # 候選人原型
    S_ = np.zeros((P, 256))
    N_ = np.zeros(P)
    for f in sorted(glob.glob("work/f10/enroll/mvF10_bg*.npz")):
        z = np.load(f, allow_pickle=True)
        e = z["emb"].astype(np.float64)
        n = np.linalg.norm(e, axis=1)
        ok = n > 0
        own = np.array([pidx.get(o, -1) for o in z["owner"].astype(str)])
        ok &= own >= 0
        np.add.at(S_, own[ok], e[ok] / n[ok, None])
        np.add.at(N_, own[ok], 1)
    has = N_ > 0
    proto = S_ / np.maximum(np.linalg.norm(S_, axis=1, keepdims=True), 1e-9)
    print(f"原型：{has.sum():,} / {P:,} 位玩家有棋（每人中位數 {np.median(N_[has]):.0f} 盤）")

    # 查詢
    Q = np.zeros((NQ, 256))
    got = np.zeros(NQ, bool)
    qi = {k: i for i, k in enumerate(qkeys)}
    for f in sorted(glob.glob("work/f10/q/mvF10_q_*.npz")):
        z = np.load(f, allow_pickle=True)
        idx = np.array([qi[k] for k in z["owner"].astype(str)])
        e = z["emb"].astype(np.float64)
        n = np.linalg.norm(e, axis=1)
        Q[idx] = e / np.maximum(n[:, None], 1e-9)
        got[idx] = n > 0
    print(f"查詢：{got.sum():,} / {NQ:,} 盤有 F10 向量")

    keep70 = np.random.default_rng(7).random(P) < 0.7
    for which, kk, keep in (("u70L", 70, keep70), ("bagnbL", 100, np.ones(P, bool))):
        t = np.load(f"{D}/topk_{which}.npz")
        assert (t["qkeys"].astype(str) == qkeys).all()
        cand0, s0 = t["cand"].astype(np.int64), t["s"].astype(np.float64)
        if a.fix:   # 原本完整的段位後驗（含前 20 名以外），用來還原尾端的段位分布
            post0 = np.zeros((NQ, len(TEMPS), 10))
            for src in np.unique(qsrc):
                zz = np.load(f"{D}/oidnn_{which}_{src.replace('_features', '')}_k{kk}.npz", allow_pickle=True)
                ii = np.array([qi[k] for k in zz["keys"].astype(str)])
                post0[ii] = zz["post"]
        allow = keep              # 沒有原型的玩家（12%）不能遮掉，否則會被踢出原本的候選；下面給中性分數
        K2 = 2 * a.k
        cand = np.zeros((NQ, a.k), np.int32)
        sc = np.zeros((NQ, a.k), np.float32)
        lse_out = np.zeros((NQ, len(TEMPS)), np.float32)
        post = np.zeros((NQ, len(TEMPS), 10), np.float32)
        pmax = np.zeros((NQ, len(TEMPS)), np.float32)
        marg = np.zeros(NQ, np.float32)
        for st in range(0, NQ, 4000):
            r = np.arange(st, min(NQ, st + 4000))
            cos = Q[r] @ proto.T                                  # [b, P]
            lg = a.scale * cos
            lg[:, ~has] = lg[:, has & keep].mean(1, keepdims=True)   # 沒有原型 → 該盤平均（中性）
            lg[:, ~allow] = -np.inf
            v = qown[r] >= 0
            lg[np.flatnonzero(v), qown[r][v]] = -np.inf
            LF = lg - lse(np.where(np.isfinite(lg), lg, -1e30))[:, None]
            # 沒有向量的盤：cos = 0 → 允許的候選人 LF 都一樣（常數，不影響排序），遮掉的仍是 −inf
            topF = np.argpartition(-np.where(np.isfinite(LF), LF, -1e30), a.k, 1)[:, :a.k]
            U = np.concatenate([cand0[r], topF], 1)               # [b, 40]（可能重複，下面去重）
            floor = s0[r, -1:] - 1.0
            # S(c)：在原本前 20 名就用原分數，否則用下限
            Smat = np.where(cand0[r][:, :, None] == U[:, None, :], s0[r][:, :, None], -np.inf).max(1)
            Smat = np.where(np.isfinite(Smat), Smat, floor)
            Fu = np.take_along_axis(LF, U, 1)
            if a.fix:
                # 沒有原型的候選人：用「原分數 softmax 加權、有原型的前 20 名」的平均 L_F（不獎不罰）
                c0 = cand0[r]
                w0 = np.exp(s0[r] - s0[r].max(1, keepdims=True)) * has[c0]
                F0 = np.take_along_axis(LF, c0, 1)
                ref = (w0 * np.where(np.isfinite(F0), F0, 0)).sum(1) / np.maximum(w0.sum(1), 1e-12)
                nohave = ~has[U]
                Fu = np.where(nohave & np.isfinite(Fu), ref[:, None], Fu)
            fused = Smat + a.lam * np.where(np.isfinite(Fu), Fu, -1e9)
            # 去重：同一候選人只留第一次出現
            srt = np.sort(U, 1)
            dupmask = np.zeros_like(U, bool)
            for j in range(1, K2):
                dupmask[:, j] = (U[:, :j] == U[:, j:j + 1]).any(1)
            fused[dupmask] = -np.inf
            del srt
            shift = fused.max(1, keepdims=True)
            fused -= shift
            o = np.argsort(-fused, 1)
            Us, Fs = np.take_along_axis(U, o, 1), np.take_along_axis(fused, o, 1)
            cand[r] = Us[:, :a.k]
            sc[r] = Fs[:, :a.k]
            marg[r] = (Fs[:, 0] - Fs[:, 1]).astype(np.float32)
            oh = np.eye(10)[prank[Us]]                             # [b, 40, 10]
            for ti, T in enumerate(TEMPS):
                w = np.exp(np.where(np.isfinite(Fs), Fs / T, -np.inf))
                z = w.sum(1, keepdims=True)
                if a.fix:
                    # 前 20 名以外：原分數的尾端質量 × 「隨機候選人的 F10 權重平均」，換到 fused 的位移
                    tail = np.maximum(np.exp(t["lse"][r, ti].astype(np.float64)) - np.exp(s0[r] / T).sum(1), 0)
                    fin = np.isfinite(LF)
                    nall = fin.sum(1)
                    ef = np.exp(np.where(fin, a.lam * np.where(fin, LF, 0) / T, -np.inf)).sum(1) / np.maximum(nall, 1)
                    k = (ef * np.exp(-shift[:, 0] / T))[:, None]
                    z = z + tail[:, None] * k
                    # 尾端的段位分布：原後驗 × 原分母 − 原前 20 名
                    Z0 = np.exp(t["lse"][r, ti].astype(np.float64))[:, None]
                    oh0 = np.eye(10)[prank[cand0[r]]]
                    trank = post0[r, ti] * Z0 - np.einsum("bk,bkr->br", np.exp(s0[r] / T), oh0)
                    # U 裡不在原前 20 名的候選人已經另外算進 w（用下限分數），從尾端扣掉，避免重複計算
                    newc = ~dupmask & ~(U[:, :, None] == cand0[r][:, None, :]).any(2)
                    ex = np.where(newc, np.exp(floor / T), 0)                   # 原位移下的分數
                    tail = np.maximum(tail - ex.sum(1), 0)
                    trank = np.maximum(trank - np.einsum("bk,bkr->br", ex, np.eye(10)[prank[U]]), 0)
                    z = w.sum(1, keepdims=True) + tail[:, None] * k
                    lse_out[r, ti] = np.log(z[:, 0])
                    post[r, ti] = ((np.einsum("bk,bkr->br", w, oh) + trank * k) / z).astype(np.float32)
                else:
                    lse_out[r, ti] = np.log(z[:, 0])
                    post[r, ti] = (np.einsum("bk,bkr->br", w, oh) / z).astype(np.float32)
                pmax[r, ti] = (w[:, 0] / z[:, 0]).astype(np.float32)
        nm = f"{which}{tag}"
        np.savez_compressed(f"{D}/topk_{nm}.npz", qkeys=qkeys, qsrc=qsrc, qown=qown, cand=cand, s=sc, lse=lse_out,
                            prank=prank, temps=TEMPS)
        for src in np.unique(qsrc):
            mm = qsrc == src
            np.savez_compressed(f"{D}/oidnn_{nm}_{src.replace('_features', '')}_k{kk}.npz", keys=qkeys[mm], post=post[mm],
                                pmax=pmax[mm], margin=marg[mm], temps=TEMPS)
        ch = (cand[:, 0] != cand0[:, 0]).mean()
        print(f"{nm}：第一名候選人跟原本不同的盤 {ch:.1%}；T=2 pmax 平均 {pmax[:, 2].mean():.3f}（原本 {np.exp(-t['lse'][:, 2]).mean():.3f}）")


if __name__ == "__main__":
    main()
