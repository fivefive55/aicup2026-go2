"""第五輪（審查 2）：名單玩家的連續配對段位 μ_p —— 認出候選人 p 時，不把機率放在 p 的標籤段位，
而是放在「p 實際常配到的 owner 段位」（從 100 萬盤訓練棋的對手那一方認人 results/oidnn/oppid.npz 估）。

  dev_p = Σ(owner 段位 − p 的標籤 − 該標籤的平均差) / (盤數 + κ)   （只用不讓子、T=2 第一名機率 ≥ 0.9 的盤）
  有效段位 e_p = 標籤 + dev_p，機率在 floor / ceil 兩格線性分配（截在 0–9）
  洩漏：題目 owner 自己的盤不能拿來估 —— 每個查詢盤用「扣掉該 owner 那些盤」的 dev_p^(−owner)（測試盤沒有 owner → 用全部）

新後驗 = 舊後驗 + Σ_{前 K 名} p_k(T) · (M[cand_k] − onehot(標籤_k))，p_k(T) = exp(s_k / T − lse_T)（tools 在 Linux GPU 伺服器 的 oidnn_topk.py）。
前 K 名以外的機率維持原本的對應（很小）。

    python tools/oidnn_remap.py --kappa 5 --suffix M5
輸出 results/oidnn/oidnn_{u70L,bagnbL}{suffix}_{e1,e1more,lowact}_k{70,100}.npz（格式同原本）
"""
import argparse

import numpy as np

D = "results/oidnn"
SRCS = ("e1", "e1more", "lowact")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kappa", type=float, default=5)
    ap.add_argument("--thr", type=float, default=0.9)
    ap.add_argument("--suffix", default="M5")
    ap.add_argument("--scale", type=float, default=1.0, help="dev 再乘這個係數（1 = 照估計）")
    ap.add_argument("--hd", action="store_true", help="11/19：讓先一子（HD=1）的盤也進 dev，平均差依（盤型, 標籤）分開扣")
    ap.add_argument("--names", default="u70L,bagnbL", help="11/19：名單 70% 版,完整名單版 的模型名（topk_{名}.npz、oidnn_{名}_{src}_k70/k100）")
    ap.add_argument("--oppid", default=f"{D}/oppid.npz", help="11/20：可換成 tools/f10_oppid.py 的 oppid_f10.npz")
    a = ap.parse_args()
    z = np.load(a.oppid)
    top1, own, orank, crank, typ = z["top1"], z["owner"], z["owner_rank"], z["cand_rank"], z["typ"]
    m = (z["pmax"][:, 1] >= a.thr) & (typ == 0)
    if a.hd:
        hdr = np.load("work/oid_r8/hd_rows.npy")
        m = (z["pmax"][:, 1] >= a.thr) & ((typ == 0) | (hdr == 1))
    p, o = top1[m].astype(np.int64), own[m].astype(np.int64)
    d = orank[m].astype(np.float64) - crank[m]
    tm = typ[m].astype(np.int64)
    popm = np.array([d[crank[m] == r].mean() for r in range(10)])
    pop2 = np.array([[d[(crank[m] == r) & (tm == c)].mean() if ((crank[m] == r) & (tm == c)).any() else 0.0 for r in range(10)] for c in range(3)])
    dev = d - pop2[tm, crank[m]]
    if a.hd:
        print("平均差（盤型 × 標籤）", np.round(pop2, 2).tolist(), "；各盤型盤數", np.bincount(tm, minlength=3).tolist())
    nu, nf = a.names.split(",")
    t = np.load(f"{D}/topk_{nf}.npz", allow_pickle=False)
    prank = t["prank"].astype(np.int64)
    P = len(prank)
    assert (crank[m] == prank[p]).all(), "oppid 的候選人序號跟 topk 的名單順序不同"
    assert (orank[m] == prank[o]).all(), "oppid 的 owner 序號跟名單順序不同"
    Sp = np.bincount(p, dev, P)
    Np = np.bincount(p, minlength=P).astype(np.float64)
    key = p * P + o
    uk, inv = np.unique(key, return_inverse=True)
    Spo = np.bincount(inv, dev)
    Npo = np.bincount(inv).astype(np.float64)
    print(f"高把握不讓子盤 {m.sum():,}；有估計的候選人 {(Np > 0).sum():,}；平均差（依標籤）{np.round(popm, 2).tolist()}")
    dv = a.scale * Sp / (Np + a.kappa)
    print(f"dev_p（κ={a.kappa}）：盤數 ≥ 5 的候選人 SD {dv[Np >= 5].std():.3f}、|dev| > 0.3 的 {np.mean(np.abs(dv[Np >= 5]) > 0.3):.1%}")

    def rows_M(cands, owners):
        """[n, K] 候選人、[n] owner（−1 = 沒有）→ [n, K, 10] 對應段位分布減掉原本的 onehot。"""
        s, nn = Sp[cands], Np[cands]
        has = owners >= 0
        if has.any():
            k = cands[has] * P + owners[has, None]
            j = np.searchsorted(uk, k)
            j = np.clip(j, 0, len(uk) - 1)
            hit = uk[j] == k
            s[has] -= np.where(hit, Spo[j], 0.0)
            nn[has] -= np.where(hit, Npo[j], 0.0)
        e = np.clip(prank[cands] + a.scale * s / (nn + a.kappa), 0, 9)
        lo = np.floor(e).astype(np.int64)
        hi = np.minimum(lo + 1, 9)
        fr = e - lo
        out = np.zeros(cands.shape + (10,))
        np.put_along_axis(out, lo[..., None], (1 - fr)[..., None], -1)
        add = np.zeros_like(out)
        np.put_along_axis(add, hi[..., None], fr[..., None], -1)
        out += add
        np.put_along_axis(out, prank[cands][..., None], np.take_along_axis(out, prank[cands][..., None], -1) - 1, -1)
        return out

    for which, k in ((nu, 70), (nf, 100)):
        t = np.load(f"{D}/topk_{which}.npz", allow_pickle=False)
        qkeys, qsrc, qown = t["qkeys"].astype(str), t["qsrc"].astype(str), t["qown"].astype(np.int64)
        cand, sc, lse, temps = t["cand"].astype(np.int64), t["s"].astype(np.float64), t["lse"].astype(np.float64), t["temps"]
        delta = rows_M(cand, qown)                                    # [n, K, 10]
        for src in SRCS:
            sel = qsrc == f"{src}_features"
            f = np.load(f"{D}/oidnn_{which}_{src}_k{k}.npz", allow_pickle=False)
            assert (f["keys"].astype(str) == qkeys[sel]).all(), f"{which} {src} 的盤順序對不上"
            post = f["post"].astype(np.float64).copy()
            for ti, T in enumerate(temps):
                pk = np.exp(sc[sel] / T - lse[sel, ti][:, None])         # [n, K]
                post[:, ti] += np.einsum("nk,nkr->nr", pk, delta[sel])
            post = np.clip(post, 0, None)
            post /= post.sum(-1, keepdims=True)
            out = f"{D}/oidnn_{which}{a.suffix}_{src}_k{k}.npz"
            np.savez_compressed(out, keys=f["keys"], post=post.astype(np.float32), pmax=f["pmax"], margin=f["margin"], temps=f["temps"])
            ch = np.abs(post - f["post"]).sum(-1)[:, 2]
            print(f"  {out}：{sel.sum():,} 盤；T=2 後驗改變量（L1）平均 {ch.mean():.3f}、> 0.2 的盤 {np.mean(ch > 0.2):.1%}")


if __name__ == "__main__":
    main()
