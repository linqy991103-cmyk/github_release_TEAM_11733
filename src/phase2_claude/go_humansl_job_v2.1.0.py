# =============================================================================
# AI CUP 2026 圍棋棋力預測 — KataGo Human SL 批次分析（Claude 版）
# 程式版本：v2.1.0   建立日期：2026-11-10
#
# 用 KataGo human SL 模型（b18c384nbt-humanv0），對每盤棋「目標玩家第 10～150 手」
# 計算實際落子在 10 個棋力 profile 下的機率（20 級 ～ 9 段）。
# 試點結果（150 組、5～8 盤題組）：v1.1 單獨 0.482 → 加 human SL 0.526。
#
# 背景執行：python go_humansl_job_v2.1.0.py
# 順序：測試集 10,000 盤 → 訓練子集 A → 訓練子集 B（子集與 v2.0.0 相同）
# 每 KG_CHUNK 盤存一個 npz，中斷後重跑會從斷點接續。
# =============================================================================

# ============================== 參數區 =======================================
VERSION     = "2.1.0"
TRAIN_DIR   = r"D:\圍棋\Data_set\棋力預測\train"
TEST_DIR    = r"D:\圍棋\Data_set\棋力預測\test"
CODE_DIR    = r"D:\圍棋\Claude\棋力預測\程式"
SUBSET_CSV  = CODE_DIR + r"\work_v2.0.0\train_subset.csv"
WORK_DIR    = CODE_DIR + r"\work_v2.1.0"
HS_OUT      = WORK_DIR + r"\humansl"
PROFILES    = ["rank_20k", "rank_15k", "rank_10k", "rank_6k", "rank_3k", "rank_1k",
               "rank_2d", "rank_4d", "rank_6d", "rank_9d"]
TURN_LO, TURN_HI = 10, 150
# ============================================================================

import os, time, datetime
import numpy as np
import pandas as pd

os.makedirs(HS_OUT, exist_ok=True)
LOG = open(os.path.join(WORK_DIR, "humansl_job.log"), "a", encoding="utf-8")


def log(*a):
    s = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


exec(open(os.path.join(CODE_DIR, "go_katago_v2.0.0.py"), encoding="utf-8").read())
KG_THREADS, KG_BATCH, KG_NN_THREADS, KG_INFLIGHT, KG_CHUNK = 128, 96, 2, 96, 250
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]


def run_retry(*a, **k):
    """KataGo 偶發 CUDA 錯誤時自動重啟（已完成的批會跳過）"""
    for attempt in range(30):
        try:
            return run_analysis(*a, **k)
        except Exception as e:
            log(f"第 {attempt + 1} 次失敗：{str(e)[:200]}，30 秒後重試")
            time.sleep(30)
    raise RuntimeError("重試 30 次仍失敗")


def make_turns_fn(tcolors):
    def f(mv, g):
        return [t for t in range(TURN_LO, min(TURN_HI, len(mv))) if mv[t][0] == tcolors[g]]
    return f


# 測試集
SG_T, CL_T = [], []
for fn in ("rank_prediction_test_public.csv", "rank_prediction_test_private.csv"):
    q = pd.read_csv(os.path.join(TEST_DIR, fn), dtype=str, keep_default_na=False)
    for i in range(len(q)):
        for j in range(1, int(q.loc[i, "num_games"]) + 1):
            SG_T.append(q.loc[i, f"sgf_{j}"])
            CL_T.append(q.loc[i, f"color_{j}"])
log("測試盤數", len(SG_T))
t0 = time.time()
run_retry(SG_T, HS_OUT, "test", profiles=PROFILES, log=log, turns_fn=make_turns_fn(CL_T), with_main=False)

# 訓練子集
sub = pd.read_csv(SUBSET_CSV, dtype={"row": int})
sgf_map = {}
for r in RANKS:
    need = sub[sub["rank"] == r]
    d = pd.read_csv(os.path.join(TRAIN_DIR, f"train_{r}.csv"), usecols=["sgf_content"], dtype=str)
    for i, w in zip(need.index, need.row):
        sgf_map[i] = d.sgf_content.values[w]
    del d
for part in ("A", "B"):
    # 打散順序（固定亂數），中途停下時各棋力的盤數也大致平均；v2.1 主程式用同樣順序對回
    ss = sub[sub.part == part].sample(frac=1.0, random_state=11)
    sg = [sgf_map[i] for i in ss.index]
    run_retry(sg, HS_OUT, "train" + part, profiles=PROFILES, log=log,
                 turns_fn=make_turns_fn(ss.color.values), with_main=False)
log("全部完成，耗時 %.1f 小時" % ((time.time() - t0) / 3600))
