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

### 3.1 資料目錄配置
```text
D:/圍棋/Data_set/棋力預測/
├── train/train_D.csv ... train_6D.csv          # 官方訓練集 100 萬盤
└── test/
    ├── rank_prediction_test_public.csv         # Public 400 題
    ├── rank_prediction_test_private.csv        # Private 400 題
    └── sample_submission_rank.csv
```

### 3.2 外部開源預訓練權重與下載來源
1. **KataGo HumanSL (`b18c384nbt-humanv0.ckpt`)**（MIT License）：執行 `python src/phase3_branchB/branchB_B500_setup_katago.py` 將自動下載官方 KataGo `v1.15.0` Release 權重與 `katago` PyTorch 原始碼。
2. **KataGo Superhuman (`kata1-b18c384nbt-s9996604416-d4316597426`)**（MIT License，用於基礎物理特徵與 `B600` 前瞻消融）：執行 `python src/phase3_branchB/branchB_B600_setup.py` 自動下載驗證。
3. **ICLR 2025 Strength Estimator (`se_go.pt` / `se_infty_go.pt`)**：公開於 Chen, Shih, Wu (ICLR 2025) 官方釋出套件，詳見 [Strength Estimation](https://arxiv.org/abs/2410.02521)。

### 3.3 本隊自訓權重檔（GitHub Releases）
- 我們已訓練完成之 5 折 `B510` Dual-Tail 模型權重 **`b510_kg_fold0.pt` ~ `b510_kg_fold4.pt`**（每檔 26.1 MB，共 130.5 MB）已隨本專案發佈於 **GitHub Releases**（或隨附雲端連結），下載後請放置於 `D:/圍棋/分支B/work/b510_prod/` 即可直接執行推論與融合，無需重訓 7.5 小時。

---

## 4. 重要模組輸入／輸出規格與端到端重現流程

| 執行步驟 | 模組腳本路徑 | 主要輸入 (Inputs) | 主要輸出 (Outputs) | 說明 |
|---|---|---|---|---|
| **Step 0** | `src/phase1_chatgpt/go_rank_v1.py` | 官方 `train_*.csv`, `test_*.csv` | 1M 盤 129 欄 Numba/NB 特徵 | 棋盤提子、氣數、鄰域 NB 與玩家 5 折分組 |
| **Step 1** | `src/phase2_claude/go_nn_job_v3.0.0.py` (`v3.1/v4.0`) & `go_fthead_allmoves_job_v10.6.1.py` | 1M 盤 SGF、`b18c384nbt-humanv0.ckpt` | `pergame_v10.3.0.npz`, `fthall_*.npz` | Stage-A 1M 盤先驗機率 `PA`、ResCNN 與凍結 `fthall` |
| **Step 2** | `src/phase3_branchB/branchB_B500_setup_katago.py` | KataGo Release URL | `katago_py/`, `b18c384nbt-humanv0.ckpt` | 初始化 KataGo PyTorch 模組與 22 平面位元引擎 |
| **Step 3** | `src/phase3_branchB/branchB_B510_train_kg_condpol.py` | `b3_meta_folds.npz`, `train_*.csv` | `work/b510_prod/b510_kg_fold0..4.pt` | **B510 5-Fold 雙尾解凍微調**（各 12 萬盤 `HD<=1`） |
| **Step 4** | `src/phase3_branchB/branchB_B510_infer_oof_test.py` | `b510_kg_fold0..4.pt`, 198k/10k 棋譜 | `b510_allmoves_subset198k.npz`, `b510_allmoves_test.npz` | 全手確定性 OOF 與測試集 5 折分片推論 |
| **Step 5** | `src/phase3_branchB/branchB_B510_diag_query_gap.py` | `b510_allmoves_*.npz`, `fthall_*.npz` | `B510_diag_query_gap.txt` | 診斷跨折漂移 (`0.0156`) 與 `HD>=2` OOD 崩跌驗證 |
| **Step 6** | `src/phase3_branchB/branchB_B520_train.py` | 對齊後 `B510` + `pergame_v10.3.0.npz` + `B300` | `summit/B520_STK_*.csv` | **B521/B522/B523 訓練與 `PoolB_Clean_M1` 最終提交輸出** |
| **Step 7 (前瞻)** | `src/phase3_branchB/branchB_B600_decomp_ablation.py` | `kata1` + `b600_kg_fold0.pt` + `B520` | `B600_decomp_ablation.txt` | 驗證超人物理打破 `A..4D` 相關性（`0.7764 → 0.7958`） |

### 快速重現指令（從 Step 2 開始）
```bash
# 1. 安裝 KataGo 模組與驗證 b18c384nbt-humanv0
python src/phase3_branchB/branchB_B500_setup_katago.py

# 2. (可選：若已從 Releases 下載 b510_kg_fold0..4.pt 可跳過訓練) 訓練 B510 全 5 折
python src/phase3_branchB/branchB_B510_train_kg_condpol.py --folds 0,1,2,3,4

# 3. 抽取 198k OOF 與 10k Test 全手特徵
python src/phase3_branchB/branchB_B510_infer_oof_test.py

# 4. 執行零洩漏跨折對齊、Stage-B 清潔集成與貝氏期望決策輸出提交 CSV
python src/phase3_branchB/branchB_B520_train.py
```

---

## 5. 可重現性說明（Reproducibility）
所有腳本均顯式固定全域隨機種子（`B510`: `20261200 + 100 * fold_k`；`B520`: `SEED=20261124`、`MIL_SEEDS=[42, 17, 73]`）。在載入已保存權重進行推論與融合時，預測與官方分數幾乎完全一致；若從零於 GPU 重訓，因開啟 `cudnn.benchmark = True` 混合精度與 `CatBoost GPU` 平行浮點原子加總，會存在約 `±0.0005` 之極微小浮點隨機誤差，但整體 OOF（`~0.754`）與榜單泛化水準均可穩定重現。

## 6. 生成式 AI 輔助協作揭露
本專案由人類隊長林群淵全程主導問題拆解、領域物理假設驗證、嚴格防洩漏 CV 制度與模型取捨（如淘汰 `B400/B450`）；開發過程依序藉助 ChatGPT、Claude 與 Gemini 輔助程式撰寫、表徵迭代與訓練除錯。
