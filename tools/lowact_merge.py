"""把 Linux GPU 伺服器 分 6 份算的低活躍 E1（results/lowact6_s{0..5}.npz）合併，照 work/lowact/games.csv 的順序 → results/lowact_features.npz。
順序要跟 games.csv 一樣：SE 輸入（lowact_se_pack.py）的列號 i 跟 OID 的查詢列（data/lowact_features_keys.npz）都照這個順序。

    python tools/lowact_merge.py --parts work/lowact/parts
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safe_npz  # noqa: E402

PER_GAME = ("keys", "sums", "cnts", "top1", "kind", "qid", "player", "rank", "fold", "color")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="work/lowact/parts")
    ap.add_argument("--out", default="results/lowact_features.npz")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.parts, "lowact6_s*.npz")))
    assert len(files) == 6, files
    parts = [safe_npz.load(f) for f in files]
    ref = safe_npz.load("results/e1more_features.npz")
    for p in parts:
        assert list(p["profiles"]) == list(ref["profiles"]) and str(p["source"]) == str(ref["source"])
    cat = {k: np.concatenate([np.asarray(p[k]) for p in parts]) for k in PER_GAME}
    g = pd.read_csv("work/lowact/games.csv", dtype={"qid": str, "player": str, "rank": str, "key": str}, keep_default_na=False)
    pos = pd.Series(np.arange(len(cat["keys"])), index=cat["keys"].astype(str))
    assert pos.index.is_unique and len(pos) == len(g), (len(pos), len(g))
    order = pos.reindex(g["key"]).to_numpy()
    assert not np.isnan(order).any()
    order = order.astype(int)
    out = {k: v[order] for k, v in cat.items()}
    out["fold"] = out["fold"].astype(int)
    for k in ("profiles", "source", "phases"):
        out[k] = np.asarray(parts[0][k])
    assert (out["cnts"].sum(1) > 0).all(), "有盤沒有算到任何手"
    np.savez_compressed(a.out, **out)
    print(f"{len(order):,} 盤 → {a.out}；各等級 {pd.Series(out['rank']).value_counts().to_dict()}")


if __name__ == "__main__":
    main()
