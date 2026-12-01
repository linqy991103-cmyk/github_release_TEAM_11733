# AI CUP 2026 圍棋棋力與風格預測競賽（競賽二）— TEAM_11733

> **Private Leaderboard: `#23 / 175` (`0.7384987`, jumped ▲ +11 from Public `#34` `0.7531229`)**  
> Final Submission: `B520_STK_20261124_1324.csv` (Official Baseline: `0.4631`)  
> Team: `TEAM_11733` (Captain: 林群淵 / `Qun-Yuan, Lin`)

![System Architecture](docs/figures/fig02_system_architecture.png)

---

## 1. 專案總覽與多 AI 協作研發歷程

本專案針對 AI CUP 2026 競賽二「從圍棋棋譜預測玩家棋力等級」（10 級：`D..6D`，共 1,000,000 盤訓練譜、800 道官方測試題），在消費級雙機 GPU（RTX 3080 10 GB ＋ RTX 3060 Ti 8 GB）資源限制下，採「人類領域決策把關 × 三代 AI 接力協作（ChatGPT → Claude → Gemini）」構建雙階段混合架構：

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

### 3.1 資料目錄與原開發機路徑說明（跨機重現必讀）
原開發環境採 Windows 本機固定路徑常數（集中於各腳本檔頭的 `DATA_DIR` / `OUT_DIR` / `WORK_DIR` / `CODE_DIR` / `B3_DIR` 等變數）：
```text
D:/圍棋/
├── Data_set/棋力預測/
│   ├── train/train_D.csv ... train_6D.csv      # 官方訓練集 100 萬盤
│   └── test/
│       ├── rank_prediction_test_public.csv     # Public 400 題
│       ├── rank_prediction_test_private.csv    # Private 400 題
│       └── sample_submission_rank.csv
├── ChatGPT/棋力預測/                           # Stage A 前期產物 (對應 src/phase1_chatgpt/)
├── Claude/棋力預測/work_v10.3.0/               # pergame_v10.3.0.npz 等 Stage A 匯出物
└── 分支B/work/                                 # B3_meta, B300, B510 權重與特徵快取
```
> 若於其他主機／作業系統重現，請先在執行前調整目標腳本頂部的目錄常數，並將對應階段資料夾加入 `PYTHONPATH`（或直接切換至 `src/phase1_chatgpt/`、`src/phase2_claude/`、`src/phase3_branchB/` 目錄下執行，確保同資料夾本機模組可正確匯入）。

### 3.2 外部開源預訓練權重與下載來源
1. **KataGo HumanSL (`b18c384nbt-humanv0.ckpt`)**（MIT License）：執行 `python src/phase3_branchB/branchB_B500_setup_katago.py` 將自動下載官方 KataGo `v1.15.0` Release 權重與 `katago` PyTorch 原始碼。
2. **KataGo Superhuman (`kata1-b18c384nbt-s9996604416-d4316597426`)**（MIT License，用於基礎物理特徵與 `B600` 前瞻消融）：執行 `python src/phase3_branchB/branchB_B600_setup.py` 自動下載驗證。
3. **ICLR 2025 Strength Estimator (`se_go.pt` / `se_infty_go.pt`)**：公開於 Chun-Jung Chen, Chung-Chin Shih, Ti-Rong Wu (ICLR 2025)《Strength Estimation and Human-Like Strength Adjustment in Games》，論文見 [`arXiv:2502.17109`](https://arxiv.org/abs/2502.17109)。

### 3.3 本隊自訓權重檔（GitHub Releases）
- 依 NDA 與 GitHub 單檔容量建議，本 Repository 程式碼分支不直接納入二進位權重檔；五折 `B510` Dual-Tail 自訓權重 **`b510_kg_fold0.pt` ~ `b510_kg_fold4.pt`**（每檔 26.1 MB，共 130.5 MB）請透過本專案 **GitHub Releases (`v1.0.0-b510-weights`)** 下載後放置於 `D:/圍棋/分支B/work/b510_prod/`（或您設定之 `OUT_DIR`），即可直接執行 `B510` 推論與 `B520` 清潔融合，無需從零重訓。

---

## 4. 重要模組輸入／輸出規格與完整中間檔重現順序

> **依賴模組完整性**：本 Repository 已完整收錄 **78 支 Python 腳本**（涵蓋 Phase 1～3 全部相依本機模組，包含 `branchB_B500_pilot_c2_kg.py`、`go_rank_v2.py`、`go_rank_features_v3.py` 等）。

| 執行階段與順序 | 模組腳本路徑 | 主要輸入 (Inputs) | 產出中間檔／最終輸出 (Outputs) | 說明 |
|---|---|---|---|---|
| **Step 0 (Phase 1)** | `src/phase1_chatgpt/go_rank_v1.py` → `go_rank_next_v7.py` | 官方 `train_*.csv`, `test_*.csv` | Numba/NB 統計特徵、玩家五折 `fold` 劃分、SE 介面特徵 | 19×19 棋盤重演引擎、統計先驗與 Fold 分組 |
| **Step 1 (Phase 2)** | `go_nn_job_v3.0.0/v3.1.0/v4.0.0.py`、`go_katago_v2.0.0.py`、`go_humansl_dense_job_v6.0.0.py`、`go_se_job_v9.2.0.py`、`go_fthead_job_v9.1.0.py`、`go_fthead_allmoves_job_v10.6.1.py` → `go_make_pergame_v10.3.0.py` | Step 0 特徵 + 100 萬盤 SGF + `humanv0`/`kata1`/`SE` 權重 | `pergame_v10.3.0.npz`、`fthall_198k_oof.npz`、`fthall_test.npz` | 萃取 Stage A 1M 盤先驗機率 `PA`、逐盤摘要表與凍結全部手 `fthall` |
| **Step 2 (Phase 3 Base)** | `src/phase3_branchB/branchB_B300_track3a.py` | `pergame_v10.3.0.npz` + `code/go_branchB_*` | `work/b3_meta_folds.npz`、`work/B300_*.npz` | 建構 **B3 元資料折別索引** 與乾淨基準多支柱模型 (`B300`) |
| **Step 3 (KataGo 環境)** | `src/phase3_branchB/branchB_B500_setup_katago.py` + `branchB_B500_pilot_c2_kg.py` | KataGo Release URL | `katago_py/`、`b18c384nbt-humanv0.ckpt`、22 平面提取器 | 初始化 KataGo PyTorch 模組與 993-byte Bitpack 位元引擎 |
| **Step 4 (Stage 1 微調)** | `src/phase3_branchB/branchB_B510_train_kg_condpol.py`（匯入 `branchB_B500_pilot_c2_kg.py`） | `work/b3_meta_folds.npz`、`train_*.csv` | `work/b510_prod/b510_kg_fold0..4.pt` | **B510 5-Fold 雙尾解凍微調**（各 12 萬盤 `HD<=1`） |
| **Step 5 (確定性推論)** | `src/phase3_branchB/branchB_B510_infer_oof_test.py` | `b510_kg_fold0..4.pt`、198k/10k 棋譜 | `b510_allmoves_subset198k.npz`、`b510_allmoves_test.npz` | 全手確定性 OOF 與測試集 5 折分片推論 |
| **Step 6 (診斷驗證)** | `src/phase3_branchB/branchB_B510_diag_query_gap.py` | `b510_allmoves_*.npz`、`fthall_*.npz` | `B510_diag_query_gap.txt` | 診斷跨折漂移 (`0.0156`) 與 `HD>=2` OOD 崩跌 |
| **Step 7 (終局融合)** | `src/phase3_branchB/branchB_B520_train.py` | `b510_allmoves_*.npz`、`pergame_v10.3.0.npz`、`B300` | `summit/B520_STK_*.csv` | **零洩漏跨折對齊 + `B521/B522/B523` 潔淨三支柱與貝氏決策** |
| **Step 8 (Fold-0 探索)** | `src/phase3_branchB/branchB_B600_setup.py` → `branchB_B600_train_super_condpol.py` → `branchB_B600_decomp_ablation.py` | `kata1` + `B520` | `b600_kg_fold0.pt`、`B600_decomp_ablation.txt` | **Fold-0 探索消融**：驗證超人物理打破 `A..4D` 同質相關 (`0.7764 → 0.7958`) |

### 快速重現指令（從 Step 2 接續或搭配預先產出之中間檔）
```bash
# 建議切換至 phase3_branchB 目錄或將其加入 PYTHONPATH
cd src/phase3_branchB

# 1. 安裝 KataGo 模組與驗證 b18c384nbt-humanv0
python branchB_B500_setup_katago.py

# 2. (需已備妥 Stage A pergame_v10.3.0.npz) 建構 b3_meta_folds.npz 與 B300 清潔基準
python branchB_B300_track3a.py

# 3. (可選：若已從 Releases 下載 b510_kg_fold0..4.pt 可跳過) 訓練 B510 全 5 折
python branchB_B510_train_kg_condpol.py --folds 0,1,2,3,4

# 4. 抽取 198k OOF 與 10k Test 全手特徵
python branchB_B510_infer_oof_test.py

# 5. 執行零洩漏跨折對齊、Stage 2 清潔集成與貝氏期望得分決策輸出提交 CSV
python branchB_B520_train.py
```

---

## 5. 可重現性說明（Reproducibility）
所有腳本均顯式固定全域隨機種子（`B510`: `20261200 + 100 * fold_k`；`B520`: `SEED=20261124`、`MIL_SEEDS=[42, 17, 73]`）。在載入已保存權重進行推論與融合時，預測與官方分數幾乎完全一致；若從零於 GPU 重訓，因開啟 `cudnn.benchmark = True` 混合精度與 `CatBoost GPU` 平行浮點原子加總，會存在約 `±0.0005` 之極微小浮點隨機誤差，但整體 OOF（`~0.754`）與榜單泛化水準均可穩定重現。

## 6. 生成式 AI 輔助協作揭露
本專案由人類隊長林群淵全程主導問題拆解、領域物理假設驗證、嚴格防洩漏 CV 制度與模型取捨（如淘汰 `B400/B450`）；開發過程依序藉助 ChatGPT、Claude 與 Gemini 輔助程式撰寫、表徵迭代與訓練除錯。
