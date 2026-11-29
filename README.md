# AI CUP 2026 圍棋棋力預測（競賽二）程式碼

最終上傳版 v24：Public 0.7820865、Private 0.7647032（第 12 名）。方法說明見技術報告。

## 我們驗證過什麼

| 部分 | 驗證方式 | 結果 |
|---|---|---|
| 最後決策（融合 → 依盤數銳化 → 中段四捨五入 + 護欄） | 用 repo 附的 12 份機率檔執行下面「5. 最後決策」 | 跟上傳的 v24 逐位元相同（sha256 `166DA4F75909FFE6A2F62E9FB41CAE385E3FB82714332AA9F56590EFD4CB6EC7`） |
| 認對手的貝氏累加 → 合併器 ×12 → 最後決策 | 用這個資料夾的程式，從 Releases 的 `go2_data.zip` 重跑「4. 認對手的段位概似」到「5. 最後決策」 | 認對手的 6 份輸出跟原始檔逐位元相同；12 份機率檔重算後，最後決策的 sha256 跟上傳的 v24 相同 |
| 上游（KataGo 特徵、SE、E2／E2Q、認人網路、F10、個人化落子模型） | 沒有整段重跑（需要數十 GPU 小時） | 包裡的程式就是當時執行的版本；整理公開版時只改了註解、提示訊息和資料夾名稱（見「版本說明」）。GPU 特徵用 bf16／fp32 計算，重跑不會逐位元相同 |

這個 repo 只放產生最終上傳檔需要的程式；開發中做過、最後沒有採用的實驗和分析工具沒有放進來。

## 資料夾

| 位置 | 內容 |
|---|---|
| `tools\` | 所有主要程式：特徵抽取（E1、SE、E2、E2Q、對局資訊）、低活躍玩家、認人網路與認對手、合併器 `e1_eval.py`、最後決策 `fuse_seeds.py` |
| `oid\` | 認對手 → 本人段位概似的貝氏累加 `oid_bayes_r8.py`，以及它要的讓先盤標記 `cand_dist_oos3.py` |
| `track1\movelik.py` | 競賽一的個人化落子模型（`tools\movelik_opp.py` 會 import）。原始版本在競賽一的 repo |
| `run_scripts\` | 當時實際執行的 PowerShell／shell 腳本，只把 Python 路徑和主機路徑改成通用寫法 |
| `submissions\v22\` | 最後決策讀的 12 份機率檔（A、B 兩個合併器 × 種子 0–5） |

`pack_5080`（`tools\f10_oid.py`、`tools\f10_enroll_missing.py` 的預設路徑）是開發時的工作資料夾名稱，沿用未改。

## 程式來源

- `track1\movelik.py`：本隊在競賽一撰寫的程式（https://github.com/fivefive55/aicup2026-go1 ）。
- F10 玩家嵌入的抽取程式（`kata_dump3.py`、`train_mvpool.py`）在競賽一的 repo，這裡不重複放。
- 其他程式由我們撰寫，開發時使用了生成式 AI 輔助，詳見技術報告「捌、使用的外部資源與參考文獻」。

## 環境

- 合併器、認對手後處理、最後決策：Python 3.13、NumPy 2.5.4、pandas 3.1.1、scikit-learn 1.9.1、SciPy 1.18.1，只用 CPU（Windows）。套件見 `requirements.txt`。
- E1、E2、E2Q：Python 3.12、PyTorch 2.11.0+cu128（Windows、RTX 5080）。
- SE、認人網路、F10 抽取、個人化落子模型計分：Python 3.8、PyTorch 2.4.1+cu118（Linux、GTX 1080 Ti）。

各機器的詳細版本見技術報告「壹、環境」。

需要另外下載的外部資源（不在這個 repo）：

- 官方資料 v1.1（https://github.com/AILAB-NDHU/aicup2026-go-dataset ）：訓練資料放 `data\training\`，正式測試 `rank_prediction_test_{public,private}.csv` 放 `data\tests\`。
- KataGo Human SL 網路 `b18c384nbt-humanv0.ckpt`：KataGo v1.15.0 release，放 `models\`。
- KataGo v1.15.3 原始碼的 `python\` 資料夾：放 `third_party\katago\python\`（`tools\humansl.py` 從這裡 import，原檔未修改）。
- Strength Estimator 圍棋模型 `se_go.pt`（GPL-3.0）：https://github.com/rlglab/strength-estimator ，執行 `tools\se_beta.py` 時用 `--model` 指定。

以下指令都在 repo 根目錄執行。

## 執行順序

### 1. 本人那一方的特徵（Windows GPU）

1. E1：`python tools\humansl_extract.py --train data\training --tests data\tests --ckpt models\b18c384nbt-humanv0.ckpt --nproc 4` → `results\e1_features.npz`（驗證 40,000 盤＋正式測試 10,000 盤）。
2. E1MORE：同上，再加 `--work work\e1more --out results\e1more_features.npz --no-tests --exclude work\e1\games.csv --source ogs --per-rank 250 --seed 1`。
3. E2：`python tools\e2_rank.py all --train data\training --tests data\tests --ckpt models\b18c384nbt-humanv0.ckpt --nproc 4` → `work\e2\model_final.pt`。
4. E2Q：`python tools\e2q_rank.py all --work work\e2q --enc-dir work\e2\enc --games-csv work\e2\train_games.csv --e2-model work\e2\model_final.pt --e1-work work\e1 --train data\training --tests data\tests --ckpt models\b18c384nbt-humanv0.ckpt --out-prefix results\e2q_ --nproc 4` → `results\e2q_e2_features.npz`、`results\e2q_h_features.npz`（取第 2,000 步）。

### 2. 低活躍玩家、SE、對局資訊

1. `python tools\lowact_pick.py` → `work\lowact\train_*.csv`（2,782 位）。
2. 分 6 份抽 E1：`python tools\humansl_extract.py --train work\lowact --tests data\tests --ckpt models\b18c384nbt-humanv0.ckpt --no-tests --source ogs --per-rank 100000 --games-per-player 15 --min-games 5 --shard "i/6" --work work\lowact6_si --out results\lowact6_si.npz`（i = 0–5；我們第 0、1 份在 Linux 用 fp32、其餘在 Windows 用 bf16），再 `python tools\lowact_merge.py --parts work\lowact\parts` → `results\lowact_features.npz`。
3. SE：`python tools\se_pack.py`、`python tools\lowact_se_pack.py` 打包棋譜；Linux GPU 上 `python tools\se_beta.py --games <gz> --model <se_go.pt> --out <資料夾> --set {e1,e1more,lowact} --who all`；再 `python tools\se_agg.py --chunks <資料夾> --ref results\<set>_features.npz --out results\se_<set>_features.npz`。SE 這幾步的原始指令沒有存檔，以上是依程式與紀錄推回的。
4. 對局資訊（勝負代理）：`python tools\game_meta.py` → `results\meta_e1.npz`。

### 3. 認出對手（Linux GPU）

這幾步的原始指令沒有全部存檔，以下是依程式說明和當時的對照組指令推回的。

1. `tools\oidnn_prep.py`：訓練棋與查詢盤 → 習慣 token（hash 到 2^21 桶）。查詢盤用 `--qsrc e1_features,e1more_features,lowact_features --out prepl`；100 萬盤對手那一方另加 `--opp`（輸出 `prepo`）。
2. `tools\oidnn_train2.py --prep prepl --mode bag --epochs 3 --tag bagL`：認人網路。
3. `tools\oidnn_nbfuse.py --prep prepl --ckpt out\bagL.pth --mode bag --db 192 --tag bagnbL`：加上 naive Bayes 習慣分數（權重從留出盤自動挑，結果 0.1）。
4. `tools\oidnn_unseen.py --prep prepl --tag u70L`：名單 70% 的陌生玩家版本（名單外 30% 不進訓練）。
5. `tools\oidnn_topk.py --prep prepl --which bagnbL`、`--which u70L`：每盤前 20 名候選人。
6. `tools\oidnn_oppid.py --prep prepo --ckpt out\bagL.pth --w 0.1` → `results\oidnn\oppid.npz`（100 萬盤對手那一方的認人，用來重估配對表）。
7. F10：用競賽一 repo 的 `kata_dump3.py`、`train_mvpool.py embed` 抽查詢盤對手那一方的向量（`run_scripts\gpu\f10_nv_{a,b}.sh`）；`python tools\f10_enroll_missing.py` 找出沒有原型的名單玩家，同樣抽向量補上（`f10_nv_enroll.sh`）。
8. `python tools\f10_oid.py --lam 1 --fix`：F10 分數併入認人。我們把輸出另存為 `LI`；重跑時 `work\f10\enroll\` 只能有 `mvF10_bg*.npz` 與 `mvF10_bgmiss.npz`。
9. 個人化落子模型：Linux GPU 上 `python tools\movelik_opp.py prep` 與 `score`（`run_scripts\gpu\ml_score.sh`），再 `python tools\ml_oid.py --tau 16 --name LM1`。
10. `python tools\oidnn_remap.py --kappa 5 --suffix M5 --names "u70LM1,bagnbLM1"`（候選人的配對段位偏移 μ_p），`python tools\oid_mix.py results/oidnn/oidnn_u70LM1M5_e1_k70.npz results/oidnn/oidnn_bagnbLM1M5_e1_k100.npz results/oidnn/nnu70LM1M5_mix70_e1.npz`。

### 4. 認對手的段位概似與合併器（Windows、CPU）

1. `python oid\cand_dist_oos3.py` → `work\oid_r8\hd_rows.npy`。
2. `powershell -File run_scripts\run_v22all.ps1`：
   - 執行 `oid\oid_bayes_r8.py` 兩次（A 版不重估配對表、B 版 `--k-oppid 20`），都加 `--val-mix 0.35`，輸出 `work\v22o\`；
   - `run_scripts\run_v22.ps1`：A、B 合併器 `tools\e1_eval.py` 各用種子 0–5 訓練，輸出 `submissions\v22\v22_{A,B}_s{0..5}_proba.npz`。
   - `run_idea.ps1` 另外會跑本機 5 折輪替驗證（`work\oid_r8\`），不影響上傳檔。

### 5. 最後決策（Windows、CPU）

```
python tools\fuse_seeds.py --dir submissions/v22 --tag v22 --seeds 0,1,2,3,4,5 --sharpen 5:1.2,10:1.2,15:1.0,20:0.8 --max-jump 1 --out go2_v24_guard.csv
```

A、B 各自把 6 個種子的機率平均，兩者等權幾何平均，依盤數取次方，再用中段四捨五入加護欄決定答案。需要 `data\tests\rank_prediction_test_{public,private}.csv`（只讀盤數）。

## 版本說明

- 開發時 `oid\` 這個資料夾叫別的名字，輸出資料夾 `work\oid_r8\` 也跟著改名；程式內容沒有其他改動。
- `tools\oidnn_train2.py`：其他程式 import 的名稱。開發資料夾裡同內容的檔案叫 `oidnn_train.py`。
- v22 之後加的選項（`fuse_seeds.py --max-jump`、`oid_bayes_r8.py --val-qm`、`movelik_opp.py --sub`），預設值都維持原本的行為；v24 只用到 `--max-jump 1`。

## 中間檔與權重

放在這個 repo 的 Releases（檔案太大，不放進 git）。md5 見 Release 說明。

| 檔案 | 內容 | 大小 | 放回哪裡 |
|---|---|---|---|
| `go2_data.zip` | 從「4. 認對手的段位概似」開始重跑需要的 23 份中間檔：各組特徵（E1、E1MORE、低活躍、SE、E2Q、對局資訊）、認人與認對手的輸出、`work\v22o\` 的 6 份認對手概似、`work\oid_r8\hd_rows.npy`。內附 `MD5SUMS.txt` | 255 MB | 在 repo 根目錄解壓 |
| `bagL.pth` | 認人網路（bag 版） | 1.6 GB | `out\bagL.pth`（`oidnn_*.py` 的 `--ckpt`） |
| `u70L.pth` | 認人網路（名單 70% 的陌生玩家版本） | 1.6 GB | `out\u70L.pth` |
| `e2_model_final.pt` | E2（由 KataGo Human SL 網路微調） | 104 MB | `work\e2\model_final.pt` |
| `e2q_agg_e2_best.pt` | E2Q 的 E2 分支（第 2,000 步，監看分數 0.6169） | 1.2 MB | `work\e2q\agg_e2\best.pt` |
| `e2q_agg_h_best.pt` | E2Q 的 Human SL 分支（第 2,000 步，監看分數 0.6205） | 1.2 MB | `work\e2q\agg_h\best.pt` |

F10 和個人化落子模型 A7 的權重是競賽一訓練的，在競賽一 repo（https://github.com/fivefive55/aicup2026-go1 ）Releases 的 `go1_weights.zip`（解壓後 `weights\mvpool_f10.pt`、`weights\movelik_A7.pt`），這裡不重複放。

外部模型不放在這裡：KataGo Human SL 網路 `b18c384nbt-humanv0.ckpt`（約 309 MB，md5 `79231dd089531e204c2986a37bd7e579`）請從 KataGo 的發布頁下載；Strength Estimator 的 `se_go.pt` 是 GPL-3.0，請從原作者的 repo 下載。

`e2_model_final.pt` 和兩個 E2Q 權重含有 KataGo 網路的參數，授權見 `NOTICE`。
