"""晚期融合兩個合併器的機率：log P = w·log P_A + (1−w)·log P_B，再用期望得分選答案。

驗證（兩個 e1_eval.py --save 的 csv，同一批題目，要有 p0–p9）：
    python tools/fuse_preds.py eval work3/cv_extra.csv work3/cv_e1e2.csv
  → 各個 w 的分數；w 只在交叉驗證上挑，保留集用挑好的 w 確認：
    python tools/fuse_preds.py eval work3/ho_extra.csv work3/ho_e1e2.csv --w 0.5

出提交檔（兩個 e1_eval.py --predict 存的 *_proba.npz）：
    python tools/fuse_preds.py predict submissions/e1more_lr_proba.npz submissions/e1e2_lr_proba.npz --w 0.5 --out submissions/fused.csv
"""
import argparse
import math

import numpy as np
import pandas as pd

from rank_eval import expected_choice

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
PC = [f"p{k}" for k in range(10)]


def score(p, t):
    d = np.abs(p - t)
    return np.where(d == 0, 1.0, np.where(d == 1, 1 / math.e, 0.0))


def fuse(pa, pb, w):
    lg = w * np.log(np.clip(pa, 1e-9, 1)) + (1 - w) * np.log(np.clip(pb, 1e-9, 1))
    p = np.exp(lg - lg.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def cmd_eval(args):
    a, b = pd.read_csv(args.a), pd.read_csv(args.b)
    key = ["fold", "set", "player", "n", "true"]
    m = a.merge(b, on=key, suffixes=("_a", "_b"))
    assert len(m) == len(a) == len(b), f"題目對不上：{len(a)} / {len(b)} / 合併後 {len(m)}"
    pa, pb = m[[c + "_a" for c in PC]].to_numpy(), m[[c + "_b" for c in PC]].to_numpy()
    y = m["true"].to_numpy()
    sa = score(expected_choice(pa), y)
    ws = [args.w] if args.w is not None else [round(x, 2) for x in np.arange(0, 1.01, 0.1)]
    print(f"A {args.a}：{sa.mean():.4f}    B {args.b}：{score(expected_choice(pb), y).mean():.4f}")
    for w in ws:
        s = score(expected_choice(fuse(pa, pb, w)), y)
        m["sf"], m["sa"] = s, sa
        per = m.groupby(["fold", "set"])[["sa", "sf"]].mean()
        d = per["sf"] - per["sa"]
        bn = "  ".join(f"{n}盤 {g['sf'].mean():.4f}" for n, g in m.groupby("n"))
        print(f"w(A) = {w:.1f}：{s.mean():.4f}（比 A {s.mean() - sa.mean():+.4f}；各份較好 {int((d > 1e-9).sum())} / "
              f"較差 {int((d < -1e-9).sum())}）  {bn}")


def cmd_predict(args):
    a, b = np.load(args.a), np.load(args.b)
    assert (a["question_ids"] == b["question_ids"]).all(), "兩個機率檔的題目順序不同"
    p = fuse(a["proba"], b["proba"], args.w)
    pred = expected_choice(p)
    sub = pd.DataFrame({"question_id": a["question_ids"], "pred_rank": [RANKS[i] for i in pred]})
    sub.to_csv(args.out, index=False, lineterminator="\n")
    np.savez(args.out.rsplit(".", 1)[0] + "_proba.npz", question_ids=a["question_ids"], proba=p)
    print(f"→ {args.out}（{len(sub)} 列，w(A) = {args.w}）")
    for pre in ("pub_", "priv_"):
        mk = sub["question_id"].str.startswith(pre)
        print(f"  {pre} 預測分布：", sub[mk]["pred_rank"].value_counts().reindex(RANKS, fill_value=0).to_dict())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "predict"])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--w", type=float, help="A 的權重；eval 不給就掃 0–1")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.cmd == "predict" and (args.w is None or not args.out):
        raise SystemExit("predict 要給 --w 和 --out")
    (cmd_eval if args.cmd == "eval" else cmd_predict)(args)


if __name__ == "__main__":
    main()
