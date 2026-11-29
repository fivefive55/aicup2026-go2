"""低活躍玩家的 SE β 輸入：照 humansl_extract 的選棋清單（work/lowact/games.csv，從 Linux GPU 伺服器 抓回）順序，
把棋譜從 work/lowact/train_*.csv 撈出來 → work/se/games_se_lowact.csv.gz（格式同 se_pack.py：set、i、key、color、sgf）。
i = 在 games.csv 的列號 = 合併後 results/lowact_features.npz 的列號（lowact_merge.py 照這個順序排）。

    python tools/lowact_se_pack.py
"""
import os

import pandas as pd


def main():
    g = pd.read_csv("work/lowact/games.csv", dtype={"qid": str, "player": str, "rank": str, "key": str}, keep_default_na=False)
    g["sgf"] = None
    for src, sub in g.groupby("src"):
        d = pd.read_csv(os.path.join("work/lowact", src), usecols=["player_id", "game_id", "color", "sgf_content"], dtype=str)
        rows = sub["row"].to_numpy()
        assert (d["player_id"].to_numpy()[rows] == sub["player"].to_numpy()).all(), src
        assert (d["color"].to_numpy()[rows] == sub["color"].to_numpy()).all(), src
        g.loc[sub.index, "sgf"] = d["sgf_content"].to_numpy()[rows]
    assert g["sgf"].notna().all()
    g["set"] = "lowact"
    g["i"] = range(len(g))
    os.makedirs("work/se", exist_ok=True)
    out = "work/se/games_se_lowact.csv.gz"
    g[["set", "i", "key", "color", "sgf"]].to_csv(out, index=False, compression="gzip")
    print(len(g), "盤 →", out, os.path.getsize(out) // 2**20, "MB")


if __name__ == "__main__":
    main()
