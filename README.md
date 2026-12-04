# AI CUP 2026 圍棋棋力與風格預測競賽（競賽二）— TEAM_11733

> **Private Leaderboard: `#23 / 175` (`0.7384987`, jumped ▲ +11 from Public `#34` `0.7531229`)**  
> Final Submission: `B520_STK_20261124_1324.csv` (Official Baseline: `0.4631`)  
> Team: `TEAM_11733` (Captain: 林群淵 / `Qun-Yuan, Lin`)

![System Architecture](docs/figures/fig02_system_architecture.png)

---

## 1. 專案總覽與架構摘要

本專案針對 AI CUP 2026 競賽二「從圍棋棋譜預測玩家棋力等級」（10 級：`D..6D`，共 1,000,000 盤訓練譜、800 道官方測試題），在消費級雙機 GPU（RTX 3080 10 GB ＋ RTX 3060 Ti 8 GB）資源限制下，依開發階段分工並結合生成式 AI（ChatGPT、Claude、Gemini）輔助程式實作與除錯，構建雙階段混合架構：

- **Stage A (`phase1_chatgpt/` + `phase2_claude/`)**：建立 19×19 Numba 棋盤規則特徵與 NB 模型、1M 盤自訓 ResCNN（`v3.0/v3.1/v4.0`）、KataGo `1-visit` 物理失目特徵、HumanSL 6+4 profiles、中研院 ICLR 2025 Strength Estimator (`SE∞`) 與凍結全部手棋力頭 `fthall`。
- **Stage 1 表徵微調 (`B510`, `phase3_branchB/`)**：提出 **Dual-Tail Tail-Unfrozen KataGo Conditional Policy**（解凍 `b18c384nbt-humanv0` Blocks 14–17 並保留凍結教師尾、L2=50 錨定、FP32 無捷徑 `ResidualCondPolHead` 與解耦關鍵手精度權重門 `w_m`）。
- **除錯突破與 Stage 2 清潔融合 (`B520`, `phase3_branchB/`)**：透過無標籤逐折均值/RMS 對齊與 `HD>=2` NaN 遮罩破解「單局強但題組退步」悖論，並彙整三大異質題組學習器（`B521 Bayes/BT v6` + `B522 54-MIL` + `B523 6-GBDT`），以嚴格 5 折外層 Convex 校準與貝氏期望得分決策輸出最終預測。

![Journey Timeline](docs/figures/fig01_journey_timeline.png)

---

## 2. 安裝與環境配置（Environment Setup）

### 2.1 硬體與作業系統（已驗證）
- **主機 B（Branch B 主力訓練與融合）**：Windows 11, Intel Core i7-11700F, 79.9 GB RAM, **NVIDIA GeForce RTX 3060 Ti (8 GB VRAM)**, Driver 572.83
- **主機 A（Stage A 1M 盤先驗特徵抽取）**：Windows, 64+ GB RAM, **NVIDIA GeForce RTX 3080 (10 GB VRAM)**

### 2.2 軟體安裝指令
```bash
conda create -n aicup_go python=3.12.7 -y
conda activate aicup_go
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

---

## 3. 資料與外部預訓練權重準備（重要！）

> **保密規範提醒**：依 AI CUP 官方規則，本 Repository **不包含** 競賽官方資料集（`train_*.csv`、`rank_prediction_test_*.csv`）。請向主辦單位合法取得資料集後依下列路徑放置。

### 3.1 資料目錄結構與路徑設定說明（跨機重現必讀）
各腳本頂部定義可調整之工作目錄常數（`DATA_DIR` / `OUT_DIR` / `WORK_DIR` / `CODE_DIR` / `CLAUDE_DIR` 等），整體目錄層級對應單一工作根目錄 `<WORKSPACE_ROOT>/`：
```text
<WORKSPACE_ROOT>/
├── Data_set/棋力預測/
│   ├── train/train_D.csv ... train_6D.csv      # 官方訓練集 100 萬盤
│   └── test/
│       ├── rank_prediction_test_public.csv     # Public 400 題
│       ├── rank_prediction_test_private.csv    # Private 400 題
│       └── sample_submission_rank.csv
├── ChatGPT/棋力預測/                           # Stage A 前期產物 (對應 src/phase1_chatgpt/)
├── Claude/棋力預測/程式/
│   ├── work_v9.1.0/fth_train.npz               # 凍結棋力頭基礎索引
│   ├── work_v10.3/pergame_v10.3.0.npz          # Stage A 逐盤主表 (含 v31/、v40/ 子目錄)
│   └── work_v10.6/fthall_train.npz, fthall_test.npz
└── 分支B/work/                                 # dense_hs_B220, B300, b3_meta_folds, B450, B510 權重與快取
```
> 為了完整保留競賽提交與複審時之程式碼一致性，各 `.py` 腳本頂部仍保留開發主機之預設目錄常數；若於其他主機或作業系統重現，請先將各腳本檔頭的目錄常數修改為實際的 `<WORKSPACE_ROOT>` 對應路徑，並建議於執行時將 `src/phase1_chatgpt/`、`src/phase2_claude/` 或 `src/phase3_branchB/` 設為工作目錄（或加入 `PYTHONPATH`），確保同目錄模組可正確匯入。另原 Stage A 與 `run_all.py` 會呼叫本地已編譯之 `katago` 執行檔（`artifacts_v5.0.0-alpha.1/external/`）配合 `b18c384nbt-humanv0.bin.gz`；若無預先產出之中間檔，可先執行 `run_all.py` 或依下表順序完整重建。

### 3.2 外部開源預訓練權重與下載來源
1. **KataGo HumanSL (`b18c384nbt-humanv0.ckpt`)**（MIT License）：執行 `python src/phase3_branchB/branchB_B500_setup_katago.py` 將自動下載官方 KataGo `v1.15.0` Release 權重與 `katago` PyTorch 原始碼。
2. **KataGo Superhuman (`kata1-b18c384nbt-s9996604416-d4316597426`)**（MIT License，用於基礎物理特徵與 `B600` 前瞻消融）：執行 `python src/phase3_branchB/branchB_B600_setup.py` 自動下載驗證。
3. **ICLR 2025 Strength Estimator (`se_go.pt` / `se_infty_go.pt`)**：公開於 Chun-Jung Chen, Chung-Chin Shih, Ti-Rong Wu (ICLR 2025)《Strength Estimation and Human-Like Strength Adjustment in Games》，論文見 [`arXiv:2502.17109`](https://arxiv.org/abs/2502.17109)。

### 3.3 本隊自訓權重檔（GitHub Releases）
- 依 NDA 與 GitHub 單檔容量建議，本 Repository 程式碼分支不直接納入二進位權重檔；五折 `B510` Dual-Tail 自訓權重 **`b510_kg_fold0.pt` ~ `b510_kg_fold4.pt`**（每檔 26.1 MB，共 130.5 MB）已發佈於本專案 **GitHub Releases (`v1.0.0-b510-weights`)**，下載後放置於 `<WORKSPACE_ROOT>/分支B/work/b510_prod/`（或自訂 `OUT_DIR`）即可跳過 Stage 1 微調直接進行 `B510` 推論。

---

## 4. 重要模組輸入／輸出規格與完整中間檔重現順序

> **依賴模組完整性**：本 Repository 已完整收錄 **79 支 Python 腳本**（涵蓋 Phase 1～3 全部相依本機模組，含產生 `dense_hs_B220.npz` 之 `run_all.py`、`branchB_B500_pilot_c2_kg.py`、`go_rank_v2.py` 等）。

| 執行步驟 | 模組腳本路徑 | 主要輸入 (Inputs) | 產出中間檔／最終輸出 (Outputs) | 說明 |
|---|---|---|---|---|
| **Step 0 (Phase 1)** | `src/phase1_chatgpt/go_rank_v1.py` → `go_rank_next_v7.py` | 官方 `train_*.csv`, `test_*.csv` | Numba/NB 統計特徵、棋手 5 折 `fold`、SE 特徵 | 19×19 棋盤重演引擎、統計先驗與 Fold 分組 |
| **Step 1 (Phase 2)** | `go_nn_job_v3.0.0/v3.1.0/v4.0.0.py`、`go_katago_v2.0.0.py`、`go_humansl_dense_job_v6.0.0.py`、`go_se_job_v9.2.0.py`、`go_fthead_job_v9.1.0.py`、`go_fthead_allmoves_job_v10.6.1.py` → `go_make_pergame_v10.3.0.py` | Step 0 + 100 萬盤 SGF + `humanv0`/`kata1`/`SE` 權重 | `程式/work_v10.3/pergame_v10.3.0.npz`、`work_v9.1.0/fth_train.npz`、`work_v10.6/fthall_train.npz`、`work_v10.6/fthall_test.npz` | Stage A 1M 盤先驗、`pergame` 主表與凍結全部手 `fthall` |
| **Step 2A (Branch B 先驅)** | `code/go_branchB_bayes_v110.py` → `code/go_branchB_dualmil_v120.py` → `code/go_branchB_catboost_v130.py` | `pergame_v10.3.0.npz` | `work/milB_B121.npz`、`work/catB_B130.npz` | 產出 `B300` 與 `B520` Pool B 所需之先驅基準特徵流 |
| **Step 2B (Dense HumanSL)** | `src/phase3_branchB/run_all.py` | `pergame_v10.3.0.npz`、`fthall_*.npz`、`b18c384nbt-humanv0.bin.gz` | **`work/dense_hs_B220.npz`**（及 `B220..B250`） | Stage 2A 抽取 4 profiles × (8+8) 手密集 HumanSL 特徵 |
| **Step 2C (`B300` 基準支柱)** | `src/phase3_branchB/branchB_B300_track3a.py` | `pergame_v10.3.0.npz`、`fthall_*.npz`、`dense_hs_B220.npz`、`milB_B121.npz`、`catB_B130.npz` | `bayes_B310.npz`、`milB_B320.npz`、`gbdtB_B330.npz`、`mile2_ref_v1070.npz`、`branchB_B300_pure.npz` | 建構 `B520` 所需之 `B300` 清潔基準與 `MILE2` 參考流 |
| **Step 2D (`B400` Meta + `B450`)** | `src/phase3_branchB/branchB_B400_b3_allmoves.py` → `src/phase3_branchB/branchB_B450_train.py` | Step 1–2C 產物 + 100 萬盤 `train_*.csv` | **`work/b3_meta_folds.npz`**、`milB_B452.npz`、`gbdtB_B453.npz`、`branchB_B450_pure.npz` | **`B400` 產出 `B510` 必讀之 1M `b3_meta_folds.npz`**；`B450` 產出 `B520` 門檻比對與 Pool C 消融檔 |
| **Step 3 (KataGo PyTorch)** | `src/phase3_branchB/branchB_B500_setup_katago.py` + `branchB_B500_pilot_c2_kg.py` | KataGo Release URL | `katago_py/`、`b18c384nbt-humanv0.ckpt` | 初始化 KataGo PyTorch 模組與 22 平面位元抽樣工具 |
| **Step 4 (`B510` 5 折微調)** | `src/phase3_branchB/branchB_B510_train_kg_condpol.py` | `work/b3_meta_folds.npz`、`train_*.csv`、`b18c384nbt-humanv0.ckpt` | `work/b510_prod/b510_kg_fold0..4.pt` | **B510 5-Fold 雙尾微調**（亦可直接自 GitHub Releases 下載） |
| **Step 5 (`B510` 全手推論)** | `src/phase3_branchB/branchB_B510_infer_oof_test.py` | `b510_kg_fold0..4.pt`、`b3_meta_folds.npz`、`pergame_v10.3.0.npz` | `b510_allmoves_subset198k.npz`、`b510_allmoves_test.npz` | 198k OOF 與 10k 測試集 5 折確定性推論 |
| **Step 6 (診斷驗證)** | `src/phase3_branchB/branchB_B510_diag_query_gap.py` | `b510_allmoves_*.npz`、`fthall_*.npz` | `B510_diag_query_gap.txt` | 診斷跨折漂移 (`0.0156`) 與 `HD>=2` 分布外崩跌 |
| **Step 7 (`B520` 最終提交)** | `src/phase3_branchB/branchB_B520_train.py` | `b510_allmoves_*.npz`、`dense_hs_B220.npz`、`pergame_v10.3.0.npz`、`fthall_*.npz`、`B121/B130/B300/B450/MILE2` | **`summit/B520_STK_20261124_1324.csv`**（及 `B521..B523` 快取） | **零洩漏 OOF 跨折對齊 + 潔淨融合與貝氏決策輸出** |
| **Step 8 (賽後 Fold-0 探索)** | `branchB_B600_setup.py` → `branchB_B600_train_super_condpol.py` → `branchB_B600_decomp_ablation.py` | `kata1` + `B520` | `b600_kg_fold0.pt`、`B600_decomp_ablation.txt` | **賽後 Fold-0 探索消融**：驗證超人物理打破相關天花板 |

### 完整依序重現指令（自 Branch B Step 2A 起）
> 若已備妥 Stage A (`pergame_v10.3.0.npz`, `fth_train.npz`, `fthall_train.npz`, `fthall_test.npz`) 與官方資料集，以下腳本將依序完整產出 `branchB_B520_train.py` 所需之全部快取：
```bash
# 建議設定路徑與 PYTHONPATH（於 Repo 根目錄或各腳本目錄執行）
cd src/phase3_branchB

# 1. 安裝 KataGo PyTorch 模組與驗證 b18c384nbt-humanv0
python branchB_B500_setup_katago.py

# 2. 產出先驅模型快取 (milB_B121.npz, catB_B130.npz)
python code/go_branchB_bayes_v110.py
python code/go_branchB_dualmil_v120.py
python code/go_branchB_catboost_v130.py

# 3. 產出 Dense HumanSL 快取 (dense_hs_B220.npz)
python run_all.py

# 4. 產出 B300 清潔基準 (bayes_B310, milB_B320, gbdtB_B330, mile2_ref_v1070, branchB_B300_pure)
python branchB_B300_track3a.py

# 5. 產出 B510 必讀之 b3_meta_folds.npz (B400) 與 B520 比對快取 (B450)
python branchB_B400_b3_allmoves.py
python branchB_B450_train.py

# 6. (可選：若已從 Releases 下載 b510_kg_fold0..4.pt 可跳過) 訓練 B510 全 5 折
python branchB_B510_train_kg_condpol.py --folds 0,1,2,3,4

# 7. 抽取 198k OOF 與 10k Test 全手特徵
python branchB_B510_infer_oof_test.py

# 8. 執行零洩漏跨折對齊、Stage 2 清潔融合與貝氏期望得分決策輸出最終 CSV
python branchB_B520_train.py
```

---

## 5. 可重現性說明（Reproducibility）
所有腳本均顯式固定全域隨機種子（`B510`: `20261200 + 100 * fold_k`；`B520`: `SEED=20261124`、`MIL_SEEDS=[42, 17, 73]`）。在載入已保存權重進行推論與融合時，預測與官方分數幾乎完全一致；若從零於 GPU 重訓，因開啟 `cudnn.benchmark = True` 混合精度與 `CatBoost GPU` 平行浮點原子加總，會存在約 `±0.0005` 之極微小浮點隨機誤差，但整體 OOF（`~0.754`）與榜單泛化水準均可穩定重現。

## 6. 生成式 AI 輔助協作揭露
本專案開發過程依序使用 ChatGPT（第一階段棋盤特徵引擎與初版模型程式協助）、Claude（第二階段多實例架構與訓練腳本協助）及 Gemini（第三階段 B510 雙尾微調、B520 融合管線、除錯與文件整理協助），所有程式碼與實驗結果皆經實機執行與測試驗證。
