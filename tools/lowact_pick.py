"""低活躍玩家（E1 / E1MORE 都沒有、同一執色 HD 0/1 只有 5–19 盤）→ 每人最多 15 盤的小型訓練檔，給 Linux GPU 伺服器 的 humansl_extract.py 算 E1。

輸出 work/lowact/train_{等級}.csv（只含選到的盤；欄位同原檔的 player_id / game_id / color / sgf_content）。
Linux GPU 伺服器 上：python humansl_extract.py --train <這個資料夾> --no-tests --source ogs --per-rank 100000 \
          --games-per-player 15 --min-games 5 --work work/lowact --out results/lowact_features.npz --precision fp32 --no-wait

    python tools/lowact_pick.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import safe_npz  # noqa: E402

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
OUT = "work/lowact"


def main():
    done = set()
    for f in ("results/e1_features.npz", "results/e1more_features.npz"):
        z = safe_npz.load(f)
        done |= {str(p) for p, k in zip(z["player"], z["kind"]) if k == "val"}
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(3)
    tot_p = tot_g = 0
    for r in RANKS:
        d = pd.read_csv(f"data/training/train_{r}.csv", usecols=["player_id", "game_id", "color", "sgf_content"], dtype=str)
        hd = d["sgf_content"].str.extract(r"HD\[(\d+)\]")[0].fillna("0").astype(int)
        d = d[hd <= 1]
        cnt = d.groupby(["player_id", "color"]).size().reset_index(name="n")
        cnt = cnt.sort_values(["n", "color"], ascending=[False, True]).drop_duplicates("player_id")
        cnt = cnt[(cnt["n"] >= 5) & (cnt["n"] < 20) & ~cnt["player_id"].isin(done)]
        keep = []
        for pid, col in zip(cnt["player_id"], cnt["color"]):
            g = d[(d["player_id"] == pid) & (d["color"] == col)]
            keep.append(g.iloc[rng.permutation(len(g))[:15]])
        sub = pd.concat(keep)
        sub.to_csv(os.path.join(OUT, f"train_{r}.csv"), index=False)
        tot_p += len(cnt)
        tot_g += len(sub)
        print(f"{r}：{len(cnt)} 位、{len(sub)} 盤", flush=True)
    print(f"合計 {tot_p} 位、{tot_g} 盤 → {OUT}/")


if __name__ == "__main__":
    main()
