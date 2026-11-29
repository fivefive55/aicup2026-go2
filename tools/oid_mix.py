"""OID 類特徵的「模擬名單」混合檔：驗證盤用遮掉部分名單的版本、測試盤用完整名單（同 oid3mix 的做法）。

    python tools/oid_mix.py results/oidnn/oidnn_bag_e1_k25.npz results/oidnn/oidnn_bag_e1_k100.npz results/oidnn/nnbag_mix25_e1.npz
"""
import sys

import numpy as np

sys.path.insert(0, "tools")
import safe_npz  # noqa: E402

masked, full, out = sys.argv[1:4]
a, b = safe_npz.load(masked), safe_npz.load(full)
ka, kb = np.asarray(a["keys"]).astype(str), np.asarray(b["keys"]).astype(str)
assert (ka == kb).all()
test = np.char.find(ka, "#") >= 0   # 測試盤的 key 是 "題號#第幾盤"
res = {"keys": ka, "temps": np.asarray(a["temps"])}
for f in ("post", "pmax", "margin"):
    x = np.asarray(a[f]).copy()
    x[test] = np.asarray(b[f])[test]
    res[f] = x
np.savez_compressed(out, **res)
print(f"{out}：驗證 {(~test).sum():,} 盤用 {masked}、測試 {test.sum():,} 盤用 {full}")
