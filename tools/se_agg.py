"""SE β：把 Linux GPU 伺服器 算出的每手 β（tools/se_beta.py 的 chunk_*.npz）彙整成每盤的特徵，對齊 E1 特徵檔的列。

    python tools/se_agg.py --chunks work/se/out_e1_se_go --ref results/e1_features.npz --out results/se_e1_features.npz

每盤（目標玩家的手 = 該盤的 color；對手的手只有 --who all 時才有）：
  sums[g, 4, 3]、cnts[g, 3]：第 1–50 / 51–150 / 151 以後 三段，各段的 [β, β², next_logp, weight] 加總與手數
  qs[g, 5]：目標玩家 β 的 10/25/50/75/90 分位
  opp_sums[g, 2]、opp_cnt[g]：對手的 [β, β²] 加總與手數
  sums[:, 2] 的 next_logp 在「本人的手之後」的盤面上 → 其實是**對手下一手**的策略吻合度（2026/11/12 審查指出）。
  own_lp[g, 3]、own_lp_cnt[g, 3]：本人每手的策略 log p（取自對手手之後的盤面，只有 --who all 才有），依本人那手的手數分三段
  own_lp_q[g, 4]：本人策略 log p 的 5/10/25/50 分位（惡手尾端）
keys 跟 --ref 一樣的順序；沒算到的盤 cnts = 0。
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safe_npz  # noqa: E402

PHASES = (50, 150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--ref", default="results/e1_features.npz")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ref = safe_npz.load(a.ref)
    n = len(ref["keys"])
    color = ref["color"]
    sums = np.zeros((n, 4, 3), np.float64)
    cnts = np.zeros((n, 3), np.int32)
    qs = np.full((n, 5), np.nan, np.float32)
    opp_sums = np.zeros((n, 2), np.float64)
    opp_cnt = np.zeros(n, np.int32)
    own_lp = np.zeros((n, 3), np.float64)
    own_lp_cnt = np.zeros((n, 3), np.int32)
    own_lp_q = np.full((n, 4), np.nan, np.float32)
    files = sorted(f for f in glob.glob(os.path.join(a.chunks, "chunk_*.npz"))
                   if re.fullmatch(r"chunk_\d{5}\.npz", os.path.basename(f)))
    for f in files:
        z = np.load(f, allow_pickle=False)
        off = np.concatenate([[0], np.cumsum(z["lens"])])
        for j, gi in enumerate(z["i"]):
            assert z["key"][j] == ref["keys"][gi], (f, j)
            s = slice(off[j], off[j + 1])
            if off[j] == off[j + 1]:
                continue
            sc, mv, mn = z["score"][s], z["mover"][s], z["move_no"][s]
            nl, wt = z["next_logp"][s], z["weight"][s]
            tgt = mv == (0 if color[gi] == "B" else 1)
            ph = np.searchsorted(np.array(PHASES), mn, side="left")
            for p in range(3):
                m = tgt & (ph == p)
                cnts[gi, p] = m.sum()
                sums[gi, 0, p] = sc[m].sum()
                sums[gi, 1, p] = (sc[m] ** 2).sum()
                sums[gi, 2, p] = np.nansum(nl[m])
                sums[gi, 3, p] = wt[m].sum()
            qs[gi] = np.percentile(sc[tgt], [10, 25, 50, 75, 90])
            o = ~tgt
            opp_cnt[gi] = o.sum()
            opp_sums[gi] = sc[o].sum(), (sc[o] ** 2).sum()
            # 本人的策略吻合度：對手第 t 手之後的盤面輪到本人，next_logp = SE 策略頭給「本人第 t+1 手」的 log p
            ol = o & ~np.isnan(nl)
            if ol.any():
                lp = nl[ol]
                php = np.searchsorted(np.array(PHASES), mn[ol] + 1, side="left")
                for p in range(3):
                    own_lp[gi, p] = lp[php == p].sum()
                    own_lp_cnt[gi, p] = (php == p).sum()
                own_lp_q[gi] = np.percentile(lp, [5, 10, 25, 50])
    print(f"{len(files)} 塊；算到 {(cnts.sum(1) > 0).sum()} / {n} 盤")
    np.savez(a.out, keys=ref["keys"], sums=sums.astype(np.float32), cnts=cnts, qs=qs,
             opp_sums=opp_sums.astype(np.float32), opp_cnt=opp_cnt, phases=np.array(PHASES),
             own_lp=own_lp.astype(np.float32), own_lp_cnt=own_lp_cnt, own_lp_q=own_lp_q)


if __name__ == "__main__":
    main()
