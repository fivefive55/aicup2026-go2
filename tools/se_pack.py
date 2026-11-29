"""SE β 準備：把 E1 / E1MORE 特徵檔裡每盤的棋譜撈出來，存成一個小檔（上傳 Linux GPU 伺服器 用）。

    python tools/se_pack.py --out work/se/games_se.csv.gz

每列：set（e1 / e1more）、i（在該特徵檔裡的列號）、key、color、sgf。
驗證玩家的 key 是「等級:game_id」，同一 game_id 在同一等級檔可能出現兩次（雙方都是該等級的玩家），
所以再用 player_id + color 對齊；對不上或對到多盤就報錯。
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safe_npz  # noqa: E402

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]


def rows_of(path, name):
    z = safe_npz.load(path)
    return pd.DataFrame(dict(set=name, i=range(len(z["keys"])), key=z["keys"], kind=z["kind"], qid=z["qid"],
                             player=z["player"], rank=z["rank"], color=z["color"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/training")
    ap.add_argument("--tests", default="data/tests")
    ap.add_argument("--out", default="work/se/games_se.csv.gz")
    a = ap.parse_args()

    g = pd.concat([rows_of("results/e1_features.npz", "e1"), rows_of("results/e1more_features.npz", "e1more")], ignore_index=True)
    g["sgf"] = None
    # 正式測試
    for split in ("public", "private"):
        t = pd.read_csv(os.path.join(a.tests, f"rank_prediction_test_{split}.csv"), dtype=str, keep_default_na=False).set_index("question_id")
        m = (g["kind"] == "test") & g["qid"].isin(t.index)
        for ix in g.index[m]:
            q, n = g.at[ix, "key"].split("#")
            assert t.at[q, f"color_{n}"] == g.at[ix, "color"], g.at[ix, "key"]
            g.at[ix, "sgf"] = t.at[q, f"sgf_{n}"]
    # 驗證玩家
    for r in RANKS:
        m = (g["kind"] == "val") & (g["rank"] == r)
        if not m.any():
            continue
        d = pd.read_csv(os.path.join(a.train, f"train_{r}.csv"), usecols=["player_id", "game_id", "color", "sgf_content"], dtype=str)
        d["key"] = r + ":" + d["game_id"]
        d = d.set_index(["key", "player_id", "color"]).sort_index()
        assert d.index.is_unique, r
        sub = g[m]
        idx = pd.MultiIndex.from_arrays([sub["key"], sub["player"], sub["color"]])
        g.loc[m, "sgf"] = d["sgf_content"].reindex(idx).to_numpy()
        print(r, m.sum(), flush=True)
    miss = g["sgf"].isna().sum()
    assert miss == 0, f"{miss} 盤找不到棋譜"
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    g[["set", "i", "key", "color", "sgf"]].to_csv(a.out, index=False, compression="gzip")
    print(g.groupby("set").size().to_dict(), "→", a.out, os.path.getsize(a.out) // 2**20, "MB")


if __name__ == "__main__":
    main()
