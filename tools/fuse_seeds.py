"""多種子版提交檔：A、B 各自把幾個種子的測試機率取平均 → 0.5 融合 → 中段四捨五入（同 fuse_mid.py）。

    python tools/fuse_seeds.py --dir submissions/v14 --tag v14 --seeds 0,1,2,3,4,5 --out submissions/版本/v14_h7_6seeds.csv --cmp submissions/版本/v13_metaA.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fuse_mid import RANKS, mid_round  # noqa: E402
from fuse_preds import fuse  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", default="0,1,2,3,4,5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cmp", default="")
    ap.add_argument("--sharpen", default="", help="例如 5:1.2,10:1.2,15:1.0,20:0.8")
    ap.add_argument("--max-jump", type=int, default=None, help="11/24：mid_round 四捨五入跟期望得分差超過這麼多級就用期望得分")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    P, qid = {}, None
    for v in ("A", "B"):
        ps = []
        for s in seeds:
            z = np.load(f"{a.dir}/{a.tag}_{v}_s{s}_proba.npz", allow_pickle=True)
            q = np.asarray(z["question_ids"]).astype(str)
            if qid is None:
                qid = q
            assert (q == qid).all()
            ps.append(z["proba"].astype(np.float64))
        P[v] = np.mean(ps, 0)
        print(f"{v}：{len(seeds)} 個種子；單一種子 mid_round 答案跟平均版不同的比例 "
              + " ".join(f"{np.mean(mid_round(p) != mid_round(P[v])):.1%}" for p in ps))
    F = fuse(P["A"], P["B"], 0.5)
    if a.sharpen:   # 11/19 tools/decision_probe.py：依盤數把融合機率取 t 次方再 mid_round
        T = {int(x.split(":")[0]): float(x.split(":")[1]) for x in a.sharpen.split(",")}
        ng = {}
        for sp in ("public", "private"):
            t = pd.read_csv(f"data/tests/rank_prediction_test_{sp}.csv", usecols=["question_id", "num_games"], dtype=str)
            ng.update(zip(t["question_id"], t["num_games"].astype(int)))
        tt = np.array([T[ng[q]] for q in qid])
        Q = np.clip(F, 1e-12, None) ** tt[:, None]
        F2 = Q / Q.sum(1, keepdims=True)
        print(f"銳化 {T}：答案改變 {np.sum(mid_round(F2) != mid_round(F))} 題")
        F = F2
    pred = mid_round(F, max_jump=a.max_jump)
    if a.max_jump is not None:
        print(f"護欄 max_jump={a.max_jump}：答案改變 {np.sum(pred != mid_round(F))} 題")
    sub = pd.DataFrame({"question_id": qid, "pred_rank": [RANKS[i] for i in pred]})
    sub.to_csv(a.out, index=False, lineterminator="\n")
    print(f"{a.out}：{len(sub)} 列")
    print("預測分布：", sub["pred_rank"].value_counts().reindex(RANKS, fill_value=0).to_dict())
    if a.cmp:
        c = pd.read_csv(a.cmp).set_index("question_id").loc[qid, "pred_rank"].to_numpy()
        diff = c != sub["pred_rank"].to_numpy()
        far = np.abs(np.array([RANKS.index(x) for x in c]) - pred)[diff]
        pub = np.char.startswith(qid, "pub")
        print(f"跟 {a.cmp} 不同 {diff.sum()} 題（Public {(diff & pub).sum()}、Private {(diff & ~pub).sum()}）；差一級 {(far == 1).sum()}、差更多 {(far > 1).sum()}")


if __name__ == "__main__":
    main()
