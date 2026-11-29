"""第六輪：A / B 機率融合（w）後用「中段四捨五入」決策出提交檔。
期望段位四捨五入後的答案跟期望得分的答案都在 C–5D（1..8）時，用四捨五入；否則（兩端）用期望得分。
5 折輪替：μ_p κ5 + 中段四捨五入 比 v11 +0.0098（90% [+0.0052, +0.0147]，4/5 折）。

    python tools/fuse_mid.py submissions/v12_A_proba.npz submissions/v12_B_proba.npz --out submissions/v12_fused.csv
"""
import argparse

import numpy as np
import pandas as pd

from fuse_preds import fuse
from rank_eval import expected_choice

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]


def mid_round(p, lo=1, hi=8, max_jump=None):
    e = expected_choice(p)
    r = np.clip(np.rint(p @ np.arange(10)), 0, 9).astype(int)
    use = (e >= lo) & (e <= hi) & (r >= lo) & (r <= hi)
    if max_jump is not None:   # 11/24 審查：雙峰題四捨五入會落在谷底 → 跟期望得分差超過 max_jump 級就改用期望得分
        use &= np.abs(r - e) <= max_jump
    return np.where(use, r, e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--w", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    x = ap.parse_args()
    A, B = np.load(x.a), np.load(x.b)
    assert (A["question_ids"] == B["question_ids"]).all()
    P = fuse(A["proba"], B["proba"], x.w)
    pred = mid_round(P)
    e = expected_choice(P)
    sub = pd.DataFrame({"question_id": A["question_ids"], "pred_rank": [RANKS[i] for i in pred]})
    sub.to_csv(x.out, index=False, lineterminator="\n")
    print(f"{x.out}：{len(sub)} 列；跟期望得分不同 {np.mean(pred != e):.1%}")
    print("預測分布：", sub["pred_rank"].value_counts().reindex(RANKS, fill_value=0).to_dict())


if __name__ == "__main__":
    main()
