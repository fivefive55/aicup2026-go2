"""本機驗證：用 rank_habits.py 算好的每盤分數出題、訓練合併器、算官方分數。

出題方式（照正式測試：每題同一位玩家 5 / 10 / 15 / 20 盤各佔 1/4、同一題全部同一執色、只有讓子 HD 0/1 的棋）：
  每位玩家只屬於一折（player_id 的 md5），而且他自己的棋在 rank_habits 裡是用「其他折」的統計算分數。
  訓練合併器：第 0–2 折玩家，每人出 --train-per-player 題（每題隨機取不同的盤）
  dev 驗證集：第 3 折玩家，--dev-sets 份 × 每個等級 40 題（一份 400 題，跟正式測試一樣大）
  保留驗證集：第 4 折玩家，只在加上 --holdout 時才算（最後確認用，平常不要看）

每題的特徵 = 該題各盤「每組 × 每個等級」分數的平均（9 組 × 10 級 = 90 維），
再加上「平均 × log(盤數)」讓模型知道盤數越多越可以有信心；合併器是多類別 logistic regression。

決策：
  argmax   選機率最大的等級
  expected 選期望得分最高的等級：p(r) + (p(r−1) + p(r+1)) / e（配合官方計分）
"""
import argparse
import math
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

E1 = 1 / math.e


def official(pred, true):
    d = np.abs(np.asarray(pred) - np.asarray(true))
    return np.where(d == 0, 1.0, np.where(d == 1, E1, 0.0))


def expected_choice(P):
    K = P.shape[1]
    S = P.copy()
    S[:, 1:] += E1 * P[:, :-1]
    S[:, :-1] += E1 * P[:, 1:]
    return S.argmax(axis=1)


SIZES = (5, 10, 15, 20)  # 正式測試：每種盤數各 1/4，每題的棋全部同一執色


def player_table(z, min_games):
    """每位玩家 → 等級、折、執黑的盤 idxB、執白的盤 idxW（至少一種執色有 min_games 盤）。"""
    df = pd.DataFrame({"player": z["player"], "rank": z["rank"], "fold": z["fold"], "color": z["color"]})
    df["i"] = np.arange(len(df))
    g = df.groupby("player").agg(rank=("rank", "first"), fold=("fold", "first"))
    for c in "BW":
        g["idx" + c] = df[df["color"] == c].groupby("player")["i"].agg(list).reindex(g.index)
        g["idx" + c] = g["idx" + c].map(lambda v: v if isinstance(v, list) else [])
    g = g[g[["idxB", "idxW"]].map(len).max(axis=1) >= min_games]
    return g


def _one(row, n, rng):
    """這位玩家出一題 n 盤、單一執色；兩種執色都不夠就回傳 None。"""
    ok = [c for c in "BW" if len(row["idx" + c]) >= n]
    if not ok:
        return None
    c = ok[rng.integers(len(ok))]
    return rng.choice(np.array(row["idx" + c]), size=n, replace=False)


def make_queries(players, rng, per_rank=None, per_player=None, ranks=None):
    """回傳 [(玩家, 等級編號, 盤的索引陣列)]；盤數照 SIZES 輪流，跟正式測試一樣各佔 1/4。"""
    out = []
    rmap = {r: i for i, r in enumerate(ranks)}
    if per_rank is not None:
        for r in ranks:
            sub = players[players["rank"] == r]
            perm, used = rng.permutation(len(sub)), set()
            for k in range(per_rank):  # 先出 20 盤的題（最挑玩家），同一份裡每位玩家只出一題
                n = SIZES[::-1][k % len(SIZES)]
                for j in perm:
                    if j in used:
                        continue
                    q = _one(sub.iloc[j], n, rng)
                    if q is not None:
                        used.add(j)
                        out.append((sub.index[j], rmap[r], q))
                        break
                else:
                    raise SystemExit(f"{r} 的玩家不夠出 {per_rank} 題")
    else:
        for pid, row in players.iterrows():
            for k in range(per_player):
                q = _one(row, SIZES[(k + int(rng.integers(4))) % len(SIZES)], rng)
                if q is None:
                    q = _one(row, SIZES[0], rng)
                if q is not None:
                    out.append((pid, rmap[row["rank"]], q))
    return out


def featurize(ll, queries, groups_mask):
    X, y, n = [], [], []
    for _, r, idx in queries:
        m = ll[idx][:, groups_mask].mean(axis=0).ravel()
        k = len(idx)
        X.append(np.concatenate([m, m * math.log(k)]))
        y.append(r)
        n.append(k)
    return np.array(X), np.array(y), np.array(n)


def raw_nb(ll, queries, groups_mask):
    """不訓練合併器：各組分數直接加總、選最大（參考用）。"""
    return np.array([ll[idx][:, groups_mask].sum(axis=(0, 1)).argmax() for _, _, idx in queries])


def report(name, pred, y, n):
    s = official(pred, y)
    d = np.abs(pred - y)
    bs = "  ".join(f"{k}盤 {s[n == k].mean():.4f}" for k in SIZES if (n == k).any())
    return f"{name:<22} 分數 {s.mean():.4f}  完全正確 {np.mean(d == 0):.3f}  差1級 {np.mean(d == 1):.3f}  | {bs}"


def fit(ll, queries, mask, C):
    X, y, _ = featurize(ll, queries, mask)
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
    clf.fit(sc.transform(X), y)
    return sc, clf


def predict_tests(args, ll, players, mask, ranks):
    """用全部 5 折玩家的題目訓練合併器，對正式測試出提交檔。"""
    t = np.load(os.path.join(args.work, "test_ll.npz"), allow_pickle=True)
    rng = np.random.default_rng(args.seed)
    sc, clf = fit(ll, make_queries(players, rng, per_player=args.train_per_player, ranks=ranks), mask, args.C)
    qids = list(dict.fromkeys(t["qid"]))  # 保留原本順序：public 再 private
    pos = {q: [] for q in qids}
    for i, q in enumerate(t["qid"]):
        pos[q].append(i)
    tq = [(q, -1, np.array(pos[q])) for q in qids]
    X, _, n = featurize(t["ll"], tq, mask)
    P = clf.predict_proba(sc.transform(X))
    pred = expected_choice(P)
    sub = pd.DataFrame({"question_id": qids, "pred_rank": [ranks[i] for i in pred]})
    sub.to_csv(args.predict, index=False, lineterminator="\n")
    np.savez(os.path.splitext(args.predict)[0] + "_proba.npz", question_ids=np.array(qids), proba=P)
    print(f"提交檔 → {args.predict}（{len(sub)} 列）")
    for pre in ("pub_", "priv_"):
        m = sub["question_id"].str.startswith(pre)
        print(f"  {pre} 預測分布：", sub[m]["pred_rank"].value_counts().reindex(ranks, fill_value=0).to_dict())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    ap.add_argument("--groups", default="all", help="用哪些組，逗號分隔；all = 全部")
    ap.add_argument("--train-per-player", type=int, default=8)
    ap.add_argument("--dev-sets", type=int, default=5)
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", help="把 dev 每題的預測存成 csv（逐題比較用）")
    ap.add_argument("--predict", help="改成對正式測試出提交檔（需要 work/test_ll.npz），例如 submissions/habit.csv")
    args = ap.parse_args()

    z = np.load(os.path.join(args.work, "game_ll.npz"), allow_pickle=True)
    groups = list(z["groups"])
    ranks = list(z["ranks"])
    ll = z["ll"]
    use = groups if args.groups == "all" else args.groups.split(",")
    mask = np.array([g in use for g in groups])
    players = player_table(z, min(SIZES))
    print(f"{len(ll):,} 盤、{len(players):,} 位玩家；使用的組：{','.join(use)}")
    if args.predict:
        predict_tests(args, ll, players, mask, ranks)
        return

    rng = np.random.default_rng(args.seed)
    trq = make_queries(players[players["fold"] <= 2], rng, per_player=args.train_per_player, ranks=ranks)
    sc, clf = fit(ll, trq, mask, args.C)
    print(f"合併器訓練：{len(trq):,} 題（第 0–2 折）")

    sets = [("dev", 3, s) for s in range(args.dev_sets)]
    if args.holdout:
        sets += [("holdout", 4, s) for s in range(2)]
    rows = []
    agg = {}
    for kind, fold, s in sets:
        r2 = np.random.default_rng(1000 * fold + s)
        q = make_queries(players[players["fold"] == fold], r2, per_rank=40, ranks=ranks)
        X, y, n = featurize(ll, q, mask)
        P = clf.predict_proba(sc.transform(X))
        preds = {"NB 直接加總 argmax": raw_nb(ll, q, mask), "合併器 argmax": P.argmax(1),
                 "合併器 期望得分": expected_choice(P)}
        for k, p in preds.items():
            agg.setdefault((kind, k), []).append((p, y, n))
        print(f"[{kind} {s}] " + report("合併器 期望得分", preds["合併器 期望得分"], y, n))
        if args.save:
            for (pid, _, idx), yy, nn, pe, pa in zip(q, y, n, preds["合併器 期望得分"], preds["合併器 argmax"]):
                rows.append(dict(kind=kind, set=s, player=pid, n=nn, true=yy, pred_exp=pe, pred_arg=pa))

    print()
    for (kind, k), lst in agg.items():
        p = np.concatenate([a for a, _, _ in lst]); y = np.concatenate([b for _, b, _ in lst])
        n = np.concatenate([c for _, _, c in lst])
        per = [official(a, b).mean() for a, b, _ in lst]
        print(f"{kind:<8}" + report(k, p, y, n) + f"  | 各份 {min(per):.4f}–{max(per):.4f}")

    lst = agg[("dev", "合併器 期望得分")]
    p = np.concatenate([a for a, _, _ in lst]); y = np.concatenate([b for _, b, _ in lst])
    cm = pd.crosstab(pd.Series([ranks[i] for i in y], name="正解"), pd.Series([ranks[i] for i in p], name="預測"))
    cm = cm.reindex(index=ranks, columns=ranks, fill_value=0)
    print("\ndev 混淆矩陣（合併器 期望得分，列 = 正解）：")
    print(cm.to_string())
    if args.save:
        pd.DataFrame(rows).to_csv(args.save, index=False)
        print(f"逐題預測 → {args.save}")


if __name__ == "__main__":
    main()
