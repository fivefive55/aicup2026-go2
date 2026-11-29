# 在專案根目錄（Linux GPU 伺服器上的工作資料夾）執行；PY 可用環境變數指定 python 路徑
PY=${PY:-python}
export NPROC=16 BATCH=256
date
$PY kata_dump3.py out/q_enroll.npz q/q_enroll.csv || exit 1
date
$PY train_mvpool.py embed --model models/mvpool_f10.pt --data out/q_enroll.npz --out out/mvF10_bgmiss.npz || exit 1
date
