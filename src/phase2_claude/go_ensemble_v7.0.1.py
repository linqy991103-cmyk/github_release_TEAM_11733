# =============================================================================
# AI CUP 2026 圍棋棋力預測 — 多模型融合（Claude 版）
# 程式版本：v7.0.1   建立日期：2026-11-13
# v7.0.1：加入子集 E、模擬題盤數 5/10/15/20 的 v3.0.5 / v3.1.5 / v4.0.5 三者融合
#
# 讀取各版本存下的「測試集機率 + 子集題 OOF 機率」（同一批 6 萬題、依玩家 5 折），
# 在 OOF 上用格點搜尋找加權（權重和 = 1，間隔 0.1），以官方計分最高者產生 submission。
# 也會列出等權平均的分數，若最佳權重只比等權高一點點，建議用等權（較不容易過度擬合）。
# 使用方式：整份貼到 Jupyter 單一 cell 執行。
# =============================================================================

# ============================== 參數區 =======================================
VERSION    = "7.0.1"
CODE_DIR   = r"D:\圍棋\Claude\棋力預測\程式"
TEST_DIR   = r"D:\圍棋\Data_set\棋力預測\test"
SUBMIT_DIR = r"D:\圍棋\Claude\棋力預測\summit"
PROB_FILES = [CODE_DIR + r"\work_v3.0.0\test_probs_v3.0.5.npz",
              CODE_DIR + r"\work_v3.1.0\test_probs_v3.1.5.npz",
              CODE_DIR + r"\work_v4.0.0\test_probs_v4.0.5.npz"]
GRID_STEP  = 0.1
USE_EQUAL_IF_WITHIN = 0.002   # 最佳權重若只比等權高不到這個值，就用等權
# ============================================================================

import os, math, itertools, datetime
import numpy as np
import pandas as pd

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
INV_E = 1.0 / math.e


def expected_pick(P):
    S = P.copy()
    S[:, 1:] += INV_E * P[:, :-1]
    S[:, :-1] += INV_E * P[:, 1:]
    return S.argmax(1)


def qscore(pred, true):
    d = np.abs(np.asarray(pred) - np.asarray(true))
    return float(np.where(d == 0, 1.0, np.where(d == 1, INV_E, 0.0)).mean())


names, Ps, Os, qid, y = [], [], [], None, None
for fn in PROB_FILES:
    if not os.path.exists(fn):
        print("略過（不存在）", fn)
        continue
    with np.load(fn, allow_pickle=False) as z:
        if qid is None:
            qid, y = z["question_id"], z["y"]
        assert (qid == z["question_id"]).all() and (y == z["y"]).all(), "題目順序不一致"
        Ps.append(z["P"]); Os.append(z["oof"]); names.append(os.path.basename(fn))
    print(f"{names[-1]:28s} 單獨本機分數 {qscore(expected_pick(Os[-1]), y):.4f}")
m = len(Ps)
eq = np.full(m, 1.0 / m)
s_eq = qscore(expected_pick(sum(w * o for w, o in zip(eq, Os))), y)
print(f"等權平均 本機分數 {s_eq:.4f}")
best_w, best_s = eq, s_eq
steps = int(round(1 / GRID_STEP))
for c in itertools.product(range(steps + 1), repeat=m - 1):
    if sum(c) > steps:
        continue
    w = np.array(list(c) + [steps - sum(c)]) / steps
    s = qscore(expected_pick(sum(wi * o for wi, o in zip(w, Os))), y)
    if s > best_s + 1e-9:
        best_w, best_s = w, s
print("最佳權重", dict(zip(names, np.round(best_w, 2))), f"本機分數 {best_s:.4f}")
use_w = eq if best_s - s_eq < USE_EQUAL_IF_WITHIN else best_w
print("採用權重", dict(zip(names, np.round(use_w, 2))))

pk = expected_pick(sum(w * p for w, p in zip(use_w, Ps)))
sub = pd.DataFrame({"question_id": qid, "pred_rank": [RANKS[k] for k in pk]})
samp = pd.read_csv(os.path.join(TEST_DIR, "sample_submission_rank.csv"), dtype=str)
assert list(sub.columns) == list(samp.columns) and len(sub) == 800
assert (sub.question_id.values == samp.question_id.values).all() and sub.pred_rank.isin(RANKS).all()
out_fn = os.path.join(SUBMIT_DIR, f"submission_rank_claude_v{VERSION}_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv")
sub.to_csv(out_fn, index=False)
print("輸出", out_fn)
print(sub.pred_rank.value_counts().reindex(RANKS))
