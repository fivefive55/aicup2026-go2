# 在專案根目錄（Linux GPU 伺服器上的工作資料夾）執行；PY 可用環境變數指定 python 路徑
PY=${PY:-python}
date
ls -la work/
$PY movelik_opp.py score --work ml7 --q work/q.npz --codes codes.npz --cand cand.npz --out out/ml_scores.npz --games 16 --pos-bs 32 || exit 1
date
