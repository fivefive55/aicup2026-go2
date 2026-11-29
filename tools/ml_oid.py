"""11/21：把賽道一 movelik（個人化落子模型）的分數加進 v20 的認人（topk_{u70LI,bagnbLI}，F10 修正版）。
movelik 分數（work/movelik/ml_scores.npz，tools/movelik_opp.py score）：每盤對 40 位候選人（前 20 = u70LI 的候選、後 20 = bagnbLI）
的平均落子 log p（mlp），以及在所有有碼候選人上的 lse(τ·mlp)（[:, 0] 完整名單、[:, 1] 名單 70%）。
  L_M(c) = τ·mlp(c) − lse_τ        （τ = --tau，只試 16 與 64）
  沒有個人碼的候選人（1,193 位）：用「依原分數 softmax 加權」的平均 L_M（不獎不罰）
  s_new = s_LI + λ·(L_M − ref)；前 20 名以外的質量：原尾端 × exp(λ·(−log N_c − ref)/T)（隨機候選人的平均 L_M = −log N_c）
輸出 results/oidnn/topk_{u70,bagnb}<name>.npz、oidnn_{...}_{src}_k{70,100}.npz（格式同原本）

    python tools/ml_oid.py --tau 16 --name LM1
"""
import argparse

import numpy as np

D = "results/oidnn"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=16)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--name", default="LM1")
    ap.add_argument("--base", default="LI")
    ap.add_argument("--scores", default="work/movelik/ml_scores.npz")
    a = ap.parse_args()
    ml = np.load(a.scores, allow_pickle=True)
    taus = ml["taus"]
    ti_ = int(np.flatnonzero(np.isclose(taus, a.tau))[0])
    for half, (which, kk, mi) in enumerate((("u70", 70, 1), ("bagnb", 100, 0))):
        t = np.load(f"{D}/topk_{which}{a.base}.npz")
        qkeys, qsrc = t["qkeys"].astype(str), t["qsrc"].astype(str)
        assert (ml["keys"].astype(str) == qkeys).all()
        cand, s0 = t["cand"].astype(np.int64), t["s"].astype(np.float64)
        assert (ml["cand"][:, half * 20:(half + 1) * 20] == cand).all()
        prank, TEMPS = t["prank"].astype(np.int64), t["temps"]
        m = ml["mlp"][:, half * 20:(half + 1) * 20].astype(np.float64)
        LM = a.tau * m - ml["lse"][:, mi, ti_][:, None]
        ok = np.isfinite(LM)
        w0 = np.exp(s0 - s0.max(1, keepdims=True)) * ok
        ref = (w0 * np.where(ok, LM, 0)).sum(1) / np.maximum(w0.sum(1), 1e-12)
        ref = np.where(w0.sum(1) > 0, ref, 0)
        add = a.lam * np.where(ok, LM - ref[:, None], 0)
        snew = s0 + add
        shift = snew.max(1, keepdims=True)
        snew -= shift
        o = np.argsort(-snew, 1)
        cand2, s2 = np.take_along_axis(cand, o, 1), np.take_along_axis(snew, o, 1)
        nc = np.isfinite(ml["mlp"][:, :]).any(0).sum()   # 只是提示
        logNc = np.log(6814.0)
        post0 = np.zeros((len(qkeys), len(TEMPS), 10))
        qi = {k: i for i, k in enumerate(qkeys)}
        for src in np.unique(qsrc):
            zz = np.load(f"{D}/oidnn_{which}{a.base}_{src.replace('_features', '')}_k{kk}.npz", allow_pickle=True)
            post0[np.array([qi[k] for k in zz["keys"].astype(str)])] = zz["post"]
        lse_out = np.zeros((len(qkeys), len(TEMPS)), np.float32)
        post = np.zeros((len(qkeys), len(TEMPS), 10), np.float32)
        pmax = np.zeros((len(qkeys), len(TEMPS)), np.float32)
        oh0, oh2 = np.eye(10)[prank[cand]], np.eye(10)[prank[cand2]]
        for ti, T in enumerate(TEMPS):
            Z0 = np.exp(t["lse"][:, ti].astype(np.float64))
            top0 = np.exp(s0 / T)
            tail = np.maximum(Z0 - top0.sum(1), 0)
            trank = np.maximum(post0[:, ti] * Z0[:, None] - np.einsum("bk,bkr->br", top0, oh0), 0)
            tf = np.minimum(np.exp(a.lam * (-logNc - ref) / T), 1.0) * np.exp(-shift[:, 0] / T)
            w = np.exp(s2 / T)
            z = w.sum(1) + tail * tf
            lse_out[:, ti] = np.log(z)
            post[:, ti] = (np.einsum("bk,bkr->br", w, oh2) + trank * tf[:, None]) / z[:, None]
            pmax[:, ti] = w[:, 0] / z
        nm = f"{which}{a.name}"
        np.savez_compressed(f"{D}/topk_{nm}.npz", qkeys=qkeys, qsrc=qsrc, qown=t["qown"], cand=cand2.astype(np.int32),
                            s=s2.astype(np.float32), lse=lse_out, prank=prank, temps=TEMPS)
        marg = (s2[:, 0] - s2[:, 1]).astype(np.float32)
        for src in np.unique(qsrc):
            mm = qsrc == src
            np.savez_compressed(f"{D}/oidnn_{nm}_{src.replace('_features', '')}_k{kk}.npz", keys=qkeys[mm], post=post[mm],
                                pmax=pmax[mm], margin=marg[mm], temps=TEMPS)
        ch = (cand2[:, 0] != cand[:, 0]).mean()
        print(f"{nm}：τ={a.tau} λ={a.lam}；第一名換人 {ch:.1%}；有分數的候選人 {ok.mean():.1%}；"
              f"T=2 pmax {pmax[:, 2].mean():.3f}（原 {np.exp(s0[:, 0] / 2 - t['lse'][:, 2]).mean():.3f}）；post 加總 {post.sum(2).mean():.4f}")


if __name__ == "__main__":
    main()
