# =============================================================================
# AI CUP 2026 圍棋棋力預測 — human SL「密集段位 profile」分析（Claude 版）
# 程式版本：v6.0.0   建立日期：2026-11-13
#
# 動機（11-13 診斷）：在子集 D 上算各 Fox 棋力在 6 個 human SL profile 下的平均 log 機率，
#   B～5D 全部最貼近 rank_3k，6D 介於 rank_3k 與 rank_6d 之間；也就是 Fox 1D～6D 擠在
#   KataGo human SL 的 3k～6d 之間，而我們原本在這一段只有 rank_3k、rank_6d 兩個 profile。
#   1D～4D 正好是目前最弱的棋力（階段 B 只有 0.49～0.56）。
#   → 補上這一段的密集 profile：4k、2k、1k、1d、2d、3d、4d、5d。
#
# 做法：human SL 模型、只看目標玩家第 10～150 手（與 v4.2/v4.4 相同），不跑主模型。
#   1. 先跑測試集 10,000 盤（順序與主程式 test_sg 相同）
#   2. 再跑訓練子集 A/B/C/D 全部玩家；以「組（玩家+執色）」為單位隨機排序，
#      中途停下時，已完成的組是完整的，且各棋力大致平均。順序存在 dense_order.csv。
# 背景執行：python go_humansl_dense_job_v6.0.0.py   （每批存檔，重跑會接續）
# =============================================================================

# ============================== 參數區 =======================================
VERSION      = "6.0.0"
TRAIN_DIR    = r"D:\圍棋\Data_set\棋力預測\train"
TEST_DIR     = r"D:\圍棋\Data_set\棋力預測\test"
CODE_DIR     = r"D:\圍棋\Claude\棋力預測\程式"
SUBSETS      = [CODE_DIR + r"\work_v2.0.0\train_subset.csv",      # A / B
                CODE_DIR + r"\work_v4.2.0\train_subset_C.csv",    # C
                CODE_DIR + r"\work_v4.4.0\train_subset_D.csv"]    # D
WORK_DIR     = CODE_DIR + r"\work_v6.0.0"
HS_OUT       = WORK_DIR + r"\humansl_dense"
HS_PROFILES  = ["rank_4k", "rank_2k", "rank_1k", "rank_1d", "rank_2d", "rank_3d", "rank_4d", "rank_5d"]
TURN_LO, TURN_HI = 10, 150
SEED         = 6000
CHUNK        = 250
# ============================================================================

import os, time, datetime
import numpy as np
import pandas as pd

os.makedirs(HS_OUT, exist_ok=True)
LOG = open(os.path.join(WORK_DIR, "dense_job.log"), "a", encoding="utf-8")


def log(*a):
    s = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


exec(open(os.path.join(CODE_DIR, "go_katago_v2.0.0.py"), encoding="utf-8").read())
KG_THREADS, KG_BATCH, KG_NN_THREADS, KG_INFLIGHT = 128, 96, 2, 96
KG_CHUNK = CHUNK
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]


def run_retry(*a, **k):
    for attempt in range(30):
        try:
            return run_analysis(*a, **k)
        except Exception as e:
            log(f"第 {attempt + 1} 次失敗：{str(e)[:200]}，30 秒後重試")
            time.sleep(30)
    raise RuntimeError("重試 30 次仍失敗")


def turns_for(colors):
    return lambda mv, g: [t for t in range(TURN_LO, min(TURN_HI, len(mv))) if mv[t][0] == colors[g]]


log(f"v{VERSION} 開始，profiles = {HS_PROFILES}")
t0 = time.time()

# ---- 1. 測試集（順序與主程式相同）----
test_sg, test_cl = [], []
for fn in ("rank_prediction_test_public.csv", "rank_prediction_test_private.csv"):
    q = pd.read_csv(os.path.join(TEST_DIR, fn), dtype=str, keep_default_na=False)
    for i in range(len(q)):
        for j in range(1, int(q.loc[i, "num_games"]) + 1):
            test_sg.append(q.loc[i, f"sgf_{j}"])
            test_cl.append(q.loc[i, f"color_{j}"])
log("測試集", len(test_sg), "盤")
run_retry(test_sg, HS_OUT, "test", profiles=HS_PROFILES, log=log, with_main=False, turns_fn=turns_for(test_cl))
log("測試集完成 %.1f 小時" % ((time.time() - t0) / 3600))

# ---- 2. 訓練子集 A～D，以組為單位隨機排序 ----
ord_fn = os.path.join(WORK_DIR, "dense_order.csv")
if not os.path.exists(ord_fn):
    sub = pd.concat([pd.read_csv(f, dtype=str) for f in SUBSETS], ignore_index=True)
    sub["row"] = sub["row"].astype(int)
    keys = sorted(set(zip(sub.player_id, sub.color)))
    rng = np.random.RandomState(SEED)
    rank_of = {k: i for i, k in enumerate(rng.permutation(len(keys)))}
    pos = {k: rank_of[i] for i, k in enumerate(keys)}
    sub["gorder"] = [pos[k] for k in zip(sub.player_id, sub.color)]
    sub = sub.sort_values(["gorder", "rank", "row"], kind="stable").reset_index(drop=True)
    sub.to_csv(ord_fn, index=False)
sub = pd.read_csv(ord_fn, dtype={"row": int})
log("訓練子集", len(sub), "盤", sub.groupby(["player_id", "color"]).ngroups, "組")

SG = [None] * len(sub)
for r in RANKS:
    need = sub[sub["rank"] == r]
    d = pd.read_csv(os.path.join(TRAIN_DIR, f"train_{r}.csv"), usecols=["sgf_content"], dtype=str)
    for i, w in zip(need.index, need.row):
        SG[i] = d.sgf_content.values[w]
    del d
assert all(s is not None for s in SG)
TC = sub.color.values
run_retry(SG, HS_OUT, "train", profiles=HS_PROFILES, log=log, with_main=False, turns_fn=turns_for(TC))
log("全部完成，耗時 %.1f 小時" % ((time.time() - t0) / 3600))
