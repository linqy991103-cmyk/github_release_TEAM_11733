# =============================================================================
# AI CUP 2026 圍棋棋力預測 — 分支 B Phase 4：MD B3 (100 萬盤 × 全部手自訓策略網) + B400 全鏈整合
# 程式版本：B-v4.0.0   建立日期：2026-11-21
# 核心路線（與主線 100% 不重複，針對 RTX 3060 Ti 8 GB 最佳化，全程斷點續跑）：
#   Stage 0 : 啟動前 Numba/CUDA 速度與對稱性壓測 (實測 CPU 模擬/GPU 訓練/GPU 推論 pos/s 與顯存)
#   Stage 1 : 依玩家 5 折 (嚴格對齊 Z30 cvf)，自全量 100 萬盤每盤分層抽取 18 手 (佈局/中盤/後盤)
#             升級 9 態氣數編碼 + 近 8 手歷史 + 簡單劫 (ko) + 邊界距離 (D4 不變性)
#   Stage 2 : 訓練 5 折「多等級策略 + 單手序數」聯合網路 RankPolicyNetB3 (6 SE-ResBlocks × 80 ch)
#             Joint Loss = L_gen (361路 NLL) + 0.35 * L_bayes (10級對比) + 0.25 * L_ord (9門檻序數)
#   Stage 3 : CPU Numba 與 GPU FP16 雙線交疊「全盤全部手 (MAX_TURN=999)」全量推論：
#             先推論 10,000 測試盤 (5 折平均)，再嚴格 OOF 推論 100 萬訓練盤，產出手數加權原始加總
#             同步對齊匯出 subset 197,554 盤 (100% key 對齊 pergame_v10.3.0.npz)
#   Stage 4 : B405 — 用 [v1 129欄 + B3 全部手特徵] 在 100 萬盤訓練升級版 5 折 Stage-A (PA_B3)
#   Stage 5 : B400 全鏈重訓與融合：
#             B410 (逐盤 LR/CB + fthall/B3 手數加權貝氏 BT v4) ->
#             B420 (6 異質 GPU-Resident MIL × 3 資料 × 3 種子 = 54 模型, 含 HD<=1 測試分佈加權版) ->
#             B430 (極速向量化題目統計 + 5 家族 GBDT) ->
#             B440 (解析梯度 L-BFGS-B Convex Stack, 輸出純分支 B400、B400+MILE2 與提交 CSV)
# 規範：
#   - 嚴格唯讀 D:\圍棋\Claude\ 與 D:\圍棋\ChatGPT\；所有檔案寫入 D:\圍棋\分支B\
#   - 單一 Jupyter cell 可直接執行；二進位 handle 讀寫；提交檔名不含「-」
# =============================================================================

# ============================== 參數區 =======================================
VERSION             = "B-v4.0.0"
TAG                 = "B400"

TRAIN_DIR           = r"D:\圍棋\Data_set\棋力預測\train"
TEST_DIR            = r"D:\圍棋\Data_set\棋力預測\test"
SAMPLE_SUB          = TEST_DIR + r"\sample_submission_rank.csv"

CLAUDE_DIR          = r"D:\圍棋\Claude\棋力預測\程式"
V1_ALL_NPZ          = CLAUDE_DIR + r"\work_v1.1.1\train_features.npz"
PG_V30              = CLAUDE_DIR + r"\work_v10.3\pergame_v10.3.0.npz"
PG_V31              = CLAUDE_DIR + r"\work_v10.3\v31\pergame_v10.3.0.npz"
PG_V40              = CLAUDE_DIR + r"\work_v10.3\v40\pergame_v10.3.0.npz"
FTH_NPZ             = CLAUDE_DIR + r"\work_v9.1.0\fth_train.npz"
FTHALL_TR           = CLAUDE_DIR + r"\work_v10.6\fthall_train.npz"
FTHALL_TE           = CLAUDE_DIR + r"\work_v10.6\fthall_test.npz"
MILE_NPZ            = CLAUDE_DIR + r"\work_v10.3\test_probs_v10.3.4.npz"

OUT_DIR             = r"D:\圍棋\分支B\work"
SUBMIT_DIR          = r"D:\圍棋\分支B\summit"
DHS_NPZ             = OUT_DIR + r"\dense_hs_B220.npz"
MILE2_REF_NPZ       = OUT_DIR + r"\mile2_ref_v1070.npz"
B121_NPZ            = OUT_DIR + r"\milB_B121.npz"
B130_NPZ            = OUT_DIR + r"\catB_B130.npz"
B300_PURE_NPZ       = OUT_DIR + r"\branchB_B300_pure.npz"

B3_SAMPLE_DIR       = OUT_DIR + r"\b3_samples"
B3_MODEL_DIR        = OUT_DIR + r"\b3_models"
B3_INFER_DIR        = OUT_DIR + r"\b3_infer"
B3_TEST_NPZ         = OUT_DIR + r"\b3_allmoves_test.npz"
B3_SUBSET_NPZ       = OUT_DIR + r"\b3_allmoves_subset198k.npz"
B3_META_NPZ         = OUT_DIR + r"\b3_meta_folds.npz"
STAGEA_B405_NPZ     = OUT_DIR + r"\stageA_1M_B405.npz"

B410_BAYES_NPZ      = OUT_DIR + r"\bayes_B410.npz"
B410_PG_NPZ         = OUT_DIR + r"\pergame_B410.npz"
B420_PARTS_DIR      = OUT_DIR + r"\milB_B420_parts"
B420_NPZ            = OUT_DIR + r"\milB_B420.npz"
B430_PARTS_DIR      = OUT_DIR + r"\gbdtB_B430_parts"
B430_NPZ            = OUT_DIR + r"\gbdtB_B430.npz"
B400_PURE_NPZ       = OUT_DIR + r"\branchB_B400_pure.npz"
B400_BLEND_NPZ      = OUT_DIR + r"\branchB_B400_blend.npz"
SUMMARY_TXT         = OUT_DIR + r"\B400_summary.txt"
LOG_PATH            = OUT_DIR + r"\B400_b3_allmoves.log"

# B3 模型與抽樣參數
B3_SAMPLES_PER_GAME = 18
B3_BLOCKS           = 6
B3_CHANNELS         = 80
B3_BATCH            = 512
B3_EPOCHS           = 1.5
B3_MAX_LR           = 2.0e-3
B3_WD               = 1e-4
B3_ACT              = "relu"
B3_USE_NHWC         = False
B3_MAX_TURN         = 999
B3_INFER_CHUNK      = 10000
B3_INFER_BATCH      = 2048
B3_MAX_HOURS_CAP    = 11.5       # Stage 0 若估算總耗時超過此值，自動下調 EPOCHS (1.5 -> 1.25 -> 1.0)
B3_HARD_ABORT_HOURS = 16.0       # 即使 EPOCHS=1.0 仍超標則中止並回報

# B400 MIL 參數
MIL_SEEDS_B4        = [42, 7, 11]
MIL_BATCH           = 1024
MIL_LR              = 1e-3
MIL_WD              = 1e-3
MIL_GDROP           = 0.25
MIL_NOISE           = 0.10
MAXG                = 20
SEED                = 20261121
# ============================================================================

import os, re, gc, sys, time, math, hashlib, datetime, warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import numba as nb
from numba import njit, prange
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from catboost import CatBoostClassifier

try:
    import lightgbm as lgb
    HAS_LGB = True
except Exception:
    lgb = None
    HAS_LGB = False

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

for d_ in [OUT_DIR, SUBMIT_DIR, B3_SAMPLE_DIR, B3_MODEL_DIR, B3_INFER_DIR, B420_PARTS_DIR, B430_PARTS_DIR]:
    os.makedirs(d_, exist_ok=True)

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
ORDER_1M = ["1D", "2D", "3D", "4D", "5D", "6D", "A", "B", "C", "D"]
R2I = {r: i for i, r in enumerate(RANKS)}
NR = len(RANKS)
E1 = 1.0 / math.e
NS = (5, 10, 15, 20)
PASS = 361
BW = 21
PHASE_CUT = (60, 150)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T0 = time.time()

HANDI = {
    2: [(15, 3), (3, 15)], 3: [(15, 3), (3, 15), (3, 3)], 4: [(15, 3), (3, 15), (3, 3), (15, 15)],
    5: [(15, 3), (3, 15), (3, 3), (15, 15), (9, 9)],
    6: [(15, 3), (3, 15), (3, 3), (15, 15), (3, 9), (15, 9)],
    7: [(15, 3), (3, 15), (3, 3), (15, 15), (3, 9), (15, 9), (9, 9)],
    8: [(15, 3), (3, 15), (3, 3), (15, 15), (3, 9), (15, 9), (9, 3), (9, 15)],
    9: [(x, y) for x in (3, 9, 15) for y in (3, 9, 15)],
}
HANDI_ARR = np.full((10, 9), -1, dtype=np.int32)
for _h, _pl in HANDI.items():
    for _k, (_x, _y) in enumerate(_pl):
        HANDI_ARR[_h, _k] = _y * 19 + _x


def log(*a):
    msg = f"[{time.strftime('%H:%M:%S')} {time.time() - T0:8.1f}s] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")
    except Exception:
        pass


def load_npz(path):
    with open(path, "rb") as fh:
        z = np.load(fh, allow_pickle=True)
        return {k: z[k] for k in z.files}


def save_npz_atomic(path, **kwargs):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, **kwargs)
    os.replace(tmp, path)


def save_torch_atomic(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        torch.save(obj, fh)
    os.replace(tmp, path)


def load_torch_bin(path, map_location="cpu"):
    with open(path, "rb") as fh:
        return torch.load(fh, map_location=map_location, weights_only=False)


def pick(P):
    S = P.copy()
    S[:, 1:] += P[:, :-1] * E1
    S[:, :-1] += P[:, 1:] * E1
    return S.argmax(1)


def score_arr(pr, y):
    d = np.abs(pr - y)
    return np.where(d == 0, 1.0, np.where(d == 1, E1, 0.0))


def eq4(P, y, n):
    pr = pick(P)
    sc = score_arr(pr, y)
    byn = {k: round(float(sc[n == k].mean()), 4) for k in NS}
    return float(np.mean(list(byn.values()))), byn


def eval_full(P, y, n, hd2_q=None, label=""):
    pr = pick(P)
    sc = score_arr(pr, y)
    byn = {k: round(float(sc[n == k].mean()), 4) for k in NS}
    eq4_val = float(np.mean(list(byn.values())))
    pc = np.clip(P, 1e-7, 1.0)
    pc = pc / pc.sum(axis=1, keepdims=True)
    nll = float(-np.log(pc[np.arange(len(y)), y]).mean())
    if hd2_q is not None:
        m01 = ~hd2_q
        eq4_01 = float(np.mean([sc[m01 & (n == k)].mean() for k in NS]))
        macro_01 = float(np.mean([np.mean([sc[m01 & (y == r) & (n == k)].mean() for k in NS]) for r in range(NR)]))
    else:
        eq4_01 = eq4_val
        macro_01 = float(np.mean([np.mean([sc[(y == r) & (n == k)].mean() for k in NS]) for r in range(NR)]))
    log(f"  [{label:28s}] eq4={eq4_val:.4f} (HD<=1={eq4_01:.4f}, Macro={macro_01:.4f}) {byn} NLL={nll:.4f}")
    return dict(eq4=eq4_val, eq4_01=eq4_01, macro_01=macro_01, byn=byn, nll=nll)


def print_per_rank(P, y, n, hd2_q=None, label=""):
    pr = pick(P)
    sc = score_arr(pr, y)
    m_use = (~hd2_q) if hd2_q is not None else np.ones(len(y), dtype=bool)
    log(f"--- [各段位明細 ({label})] ---")
    for r in range(NR):
        mr = m_use & (y == r)
        byn_r = [float(sc[mr & (n == ng)].mean()) for ng in NS]
        ex20 = float((pr[mr & (n == 20)] == r).mean())
        log(f"  {RANKS[r]:2s}: eq4={np.mean(byn_r):.4f} (5:{byn_r[0]:.3f} 10:{byn_r[1]:.3f} 15:{byn_r[2]:.3f} 20:{byn_r[3]:.3f}) n20_exact={ex20:.3f}")


def cum_to_probs(Q):
    Q = np.minimum.accumulate(np.clip(Q, 0.0, 1.0), axis=1)
    C = np.hstack([np.ones((len(Q), 1), dtype=Q.dtype), Q, np.zeros((len(Q), 1), dtype=Q.dtype)])
    P = np.clip(C[:, :-1] - C[:, 1:], 1e-7, None)
    return (P / P.sum(1, keepdims=True)).astype(np.float32)


def temper(P, T):
    Q = np.power(np.clip(P, 1e-7, 1.0), 1.0 / T)
    return (Q / Q.sum(1, keepdims=True)).astype(np.float32)


def softmax_from_lp(lp):
    z = lp - lp.max(axis=1, keepdims=True)
    p = np.exp(z)
    return (p / np.maximum(p.sum(1, keepdims=True), 1e-12)).astype(np.float32)


def expected_from_lp(lp):
    p = softmax_from_lp(lp)
    return (p * np.arange(NR)[None, :]).sum(1).astype(np.float32)


def fit_norm(X):
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
    iqr = q3 - q1
    sc = np.where(np.isfinite(iqr) & (iqr > 1e-6), iqr, np.nanstd(X, axis=0) + 1e-6)
    sc = np.where(np.isfinite(sc) & (sc > 1e-6), sc, 1.0)
    return med.astype(np.float32), sc.astype(np.float32)


def apply_norm_f32(X, med, sc, clip=6.0):
    Z = (X - med) / sc
    return np.clip(np.nan_to_num(Z, nan=0.0, posinf=clip, neginf=-clip), -clip, clip).astype(np.float32)


log("=" * 76)
log(f"===== {VERSION} ({TAG}) B3 100 萬盤全部手 + B400 全鏈啟動 =====")
log(f"GPU={torch.cuda.get_device_name(0) if DEV.type=='cuda' else 'CPU'} | Torch={torch.__version__} | Numba={nb.__version__} | Threads={nb.get_num_threads()}")


# =============================================================================
# SGF 快速解析與 Numba 9-State 棋盤模擬器 (含 8 手歷史 + Simple Ko)
# =============================================================================
RX_MV = re.compile(r";([BW])\[([a-s]{2})?\]")


def parse_sgfs(sgfs):
    n = len(sgfs)
    offs = np.zeros(n + 1, dtype=np.int64)
    hd = np.zeros(n, dtype=np.int8)
    P, C = [], []
    for i, s in enumerate(sgfs):
        j = s.find("HD[")
        if j >= 0:
            k = s.index("]", j)
            hd[i] = int(s[j + 3:k])
            body = s[k + 1:].rstrip(")")
        else:
            body = s[s.index(";", 1):].rstrip(")")
        if len(body) % 6 == 0 and len(body) > 0:
            b = np.frombuffer(body.encode("ascii"), dtype=np.uint8).reshape(-1, 6)
            if (b[:, 0] == 59).all() and (b[:, 2] == 91).all() and (b[:, 5] == 93).all():
                c = np.where(b[:, 1] == ord("B"), 1, 2).astype(np.int8)
                x = b[:, 3].astype(np.int16) - 97
                y = b[:, 4].astype(np.int16) - 97
                p = np.where((x >= 0) & (x < 19) & (y >= 0) & (y < 19), y * 19 + x, PASS).astype(np.int16)
                P.append(p); C.append(c); offs[i + 1] = offs[i] + len(p)
                continue
        mv = RX_MV.findall(body)
        c = np.array([1 if a == "B" else 2 for a, _ in mv], dtype=np.int8)
        p = np.array([(ord(q[1]) - 97) * 19 + (ord(q[0]) - 97) if q and q != "tt" else PASS for _, q in mv], dtype=np.int16)
        P.append(p); C.append(c); offs[i + 1] = offs[i] + len(p)
    return (np.concatenate(P) if P else np.zeros(0, np.int16),
            np.concatenate(C) if C else np.zeros(0, np.int8),
            offs, hd)


@njit
def _flood_b3(board, p, ms, st, stack, gl):
    col = board[p]
    st[0] += 1
    s = st[0]
    top = 0
    stack[top] = p
    top += 1
    ms[p] = s
    ng = 0
    nl = 0
    while top > 0:
        top -= 1
        q = stack[top]
        gl[ng] = q
        ng += 1
        for d in (-1, 1, -BW, BW):
            r = q + d
            v = board[r]
            if v == 0:
                if ms[r] != -s:
                    ms[r] = -s
                    nl += 1
            elif v == col and ms[r] != s:
                ms[r] = s
                stack[top] = r
                top += 1
    return nl, ng


@njit
def _play_b3_ko(board, q, c, ms, st, stack, gl):
    """下子、提子並判斷是否形成 Simple Ko (單石提單石且僅餘 1 氣)；回傳 ko 0..360 或 -1。"""
    o = 3 - c
    board[q] = c
    tot_cap = 0
    last_cap_q = -1
    for d in (-1, 1, -BW, BW):
        nq_pt = q + d
        if board[nq_pt] == o:
            nl, ng = _flood_b3(board, nq_pt, ms, st, stack, gl)
            if nl == 0:
                for k in range(ng):
                    cp = gl[k]
                    board[cp] = 0
                    last_cap_q = cp
                tot_cap += ng
    nl, ng = _flood_b3(board, q, ms, st, stack, gl)
    if nl == 0:
        for k in range(ng):
            board[gl[k]] = 0
        return -1
    if tot_cap == 1 and ng == 1 and nl == 1 and last_cap_q >= 0:
        kr = (last_cap_q // BW) - 1
        kc = (last_cap_q % BW) - 1
        if 0 <= kr < 19 and 0 <= kc < 19:
            return kr * 19 + kc
    return -1


@njit
def _emit_b3(board, c, ms, st, stack, gl, libmap, out_row):
    """9 態編碼：0=空, 1..4=行棋方(1,2,3,4+氣), 5..8=對手(1,2,3,4+氣)。"""
    for q in range(BW * BW):
        libmap[q] = 0
    for y_ in range(19):
        row_b = (y_ + 1) * BW + 1
        for x_ in range(19):
            q = row_b + x_
            if (board[q] == 1 or board[q] == 2) and libmap[q] == 0:
                nl, ng = _flood_b3(board, q, ms, st, stack, gl)
                v = nl if nl < 4 else 4
                if v < 1:
                    v = 1
                for k in range(ng):
                    libmap[gl[k]] = v
    for y_ in range(19):
        row_b = (y_ + 1) * BW + 1
        out_b = y_ * 19
        for x_ in range(19):
            q = row_b + x_
            b = board[q]
            if b == 0:
                out_row[out_b + x_] = 0
            elif b == c:
                out_row[out_b + x_] = libmap[q]
            else:
                out_row[out_b + x_] = 4 + libmap[q]


@njit(parallel=True)
def encode_b3(pts, cols, offs, hd, tcol, sel_offs, sel_turn, states, lasts, metas, handi):
    """
    metas: (N, 7) = [game_idx, turn, is_target, is_black, hd, actual_move (or -1 if occupied), ko_pt]
    """
    ng = len(offs) - 1
    for g in prange(ng):
        board = np.full(BW * BW, 3, dtype=np.int8)
        for y_ in range(19):
            rb = (y_ + 1) * BW + 1
            for x_ in range(19):
                board[rb + x_] = 0
        h = hd[g]
        if h >= 2:
            hi = min(int(h), 9)
            for k in range(9):
                v = handi[hi, k]
                if v >= 0:
                    board[(v // 19 + 1) * BW + (v % 19) + 1] = 1
        ms = np.zeros(BW * BW, dtype=np.int32)
        st = np.zeros(1, dtype=np.int32)
        stack = np.zeros(BW * BW, dtype=np.int32)
        gl = np.zeros(BW * BW, dtype=np.int32)
        libmap = np.zeros(BW * BW, dtype=np.int8)
        ko_pt = -1

        si = sel_offs[g]
        se = sel_offs[g + 1]
        o0 = offs[g]
        nm = offs[g + 1] - o0
        for t in range(nm):
            if si >= se:
                break
            m = o0 + t
            c = cols[m]
            p = pts[m]
            if sel_turn[si] == t:
                _emit_b3(board, c, ms, st, stack, gl, libmap, states[si])
                for k in range(8):
                    lasts[si, k] = pts[m - 1 - k] if t - 1 - k >= 0 else -1
                metas[si, 0] = g
                metas[si, 1] = t
                metas[si, 2] = 1 if c == tcol[g] else 0
                metas[si, 3] = 1 if c == 1 else 0
                metas[si, 4] = h
                if p != PASS:
                    q_chk = (p // 19 + 1) * BW + (p % 19) + 1
                    metas[si, 5] = p if board[q_chk] == 0 else -1
                else:
                    metas[si, 5] = -1
                metas[si, 6] = ko_pt
                si += 1
            if p != PASS:
                q = (p // 19 + 1) * BW + (p % 19) + 1
                if board[q] != 0:
                    board[q] = 0
                ko_pt = _play_b3_ko(board, q, c, ms, st, stack, gl)
            else:
                ko_pt = -1


def select_turns_b3(pts, cols, offs, tcol, mode, rng=None, k=B3_SAMPLES_PER_GAME):
    ng = len(offs) - 1
    sel = []
    so = np.zeros(ng + 1, dtype=np.int64)
    k_sub = k // 3  # 6+6+6 分層抽樣 (佈局 <60, 中盤 60..149, 後盤 >=150)
    for g in range(ng):
        a, b = offs[g], offs[g + 1]
        t = np.arange(b - a, dtype=np.int32)
        ok = pts[a:b] != PASS
        if mode == "train":
            ok &= (cols[a:b] == tcol[g])
            cand = t[ok]
            if len(cand) > k:
                c0 = cand[cand < PHASE_CUT[0]]
                c1 = cand[(cand >= PHASE_CUT[0]) & (cand < PHASE_CUT[1])]
                c2 = cand[cand >= PHASE_CUT[1]]
                picked = []
                for arr_c in (c0, c1, c2):
                    if len(arr_c) > 0:
                        take_n = min(k_sub, len(arr_c))
                        picked.append(rng.choice(arr_c, take_n, replace=False))
                pk = np.concatenate(picked) if picked else np.zeros(0, dtype=np.int32)
                if len(pk) < k:
                    rem = np.setdiff1d(cand, pk, assume_unique=True)
                    if len(rem) > 0:
                        extra = rng.choice(rem, min(k - len(pk), len(rem)), replace=False)
                        pk = np.concatenate([pk, extra])
                cand = np.sort(pk.astype(np.int32))
        else:
            cand = t[ok & (t < B3_MAX_TURN)]
        sel.append(cand)
        so[g + 1] = so[g] + len(cand)
    return so, (np.concatenate(sel).astype(np.int32) if sel else np.zeros(0, dtype=np.int32))


def encode_games_b3(sgfs, tcolors, mode, rng=None):
    pts, cols, offs, hd = parse_sgfs(sgfs)
    tcol = np.where(np.asarray(tcolors) == "B", 1, 2).astype(np.int8)
    so, st = select_turns_b3(pts, cols, offs, tcol, mode, rng)
    N = len(st)
    states = np.zeros((N, 361), dtype=np.uint8)
    lasts = np.zeros((N, 8), dtype=np.int16)
    metas = np.zeros((N, 7), dtype=np.int32)
    encode_b3(pts, cols, offs, hd, tcol, so, st, states, lasts, metas, HANDI_ARR)
    return states, lasts, metas, hd


# =============================================================================
# GPU D4 對稱表、邊界距離特徵與 RankPolicyNetB3 (6 × 80 ch SE-ResNet)
# =============================================================================
def _build_sym_and_edge():
    idx = np.arange(361).reshape(19, 19)
    perms = []
    for k in range(4):
        a = np.rot90(idx, k)
        perms.append(a.reshape(-1).copy())
        perms.append(np.fliplr(a).reshape(-1).copy())
    P = np.stack(perms)
    inv = np.zeros_like(P)
    for s in range(8):
        inv[s, P[s]] = np.arange(361)

    yy, xx = np.mgrid[0:19, 0:19]
    ed = np.minimum(np.minimum(xx, 18 - xx), np.minimum(yy, 18 - yy)).astype(np.float32) / 9.0
    return (torch.tensor(P, dtype=torch.long, device=DEV),
            torch.tensor(inv, dtype=torch.long, device=DEV),
            torch.tensor(ed.reshape(1, 1, 361), dtype=torch.float32, device=DEV))


SYM_P_D, SYM_INV_D, EDGE_DIST_D = _build_sym_and_edge()


def build_input_b3(states, lasts, metas, sym=None, use_nhwc=False):
    """
    states: (B, 361) uint8, lasts: (B, 8) int16, metas: (B, 7) int32
    輸出: x_img (B, 24, 19, 19) NCHW (或 channels_last), s_board (B, 361) long (對稱後棋盤)
    """
    B = states.shape[0]
    s = states.long()
    x = F.one_hot(s, 9).float()                                    # (B, 361, 9)

    L_idx = torch.cat([lasts.long(), metas[:, 6:7].long()], dim=1)  # (B, 9)
    L_idx = torch.where((L_idx >= 0) & (L_idx < 361), L_idx, 361)
    L = torch.zeros(B, 9, 362, device=DEV, dtype=torch.float32)
    L.scatter_(2, L_idx.unsqueeze(2), 1.0)
    L = L[:, :, :361]                                               # (B, 9, 361)

    if sym is not None:
        P = SYM_P_D[sym]                                            # (B, 361)
        s = torch.gather(s, 1, P)
        x = torch.gather(x, 1, P.unsqueeze(2).expand(-1, -1, 9))
        L = torch.gather(L, 2, P.unsqueeze(1).expand(-1, 9, -1))

    x = x.permute(0, 2, 1)                                          # (B, 9, 361)
    edge = EDGE_DIST_D.expand(B, 1, 361)                            # (B, 1, 361)
    m = metas.float()
    const = torch.stack([
        m[:, 3],                                                    # is_black
        m[:, 4] / 9.0,                                              # hd / 9
        (m[:, 4] == 1).float(),                                     # is_hd1
        torch.clamp(m[:, 1] / 300.0, 0.0, 1.5),                     # turn / 300
        torch.ones(B, device=DEV),                                  # bias
    ], dim=1).unsqueeze(2).expand(-1, -1, 361)                      # (B, 5, 361)

    inp = torch.cat([x, L, edge, const], dim=1).view(B, 24, 19, 19)
    return (inp.contiguous(memory_format=torch.channels_last) if use_nhwc else inp.contiguous()), s


class SEBlockB3(nn.Module):
    def __init__(self, c, r=4, act="relu"):
        super().__init__()
        self.use_relu = (act == "relu")
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)
        self.se = nn.Sequential(
            nn.Linear(c, c // r),
            nn.ReLU(inplace=True) if self.use_relu else nn.SiLU(),
            nn.Linear(c // r, c),
            nn.Sigmoid(),
        )

    def forward(self, x):
        if self.use_relu:
            y = F.relu(self.b1(self.c1(x)), inplace=True)
            y = self.b2(self.c2(y))
            w = self.se(y.mean((2, 3))).unsqueeze(-1).unsqueeze(-1)
            return F.relu(x + y * w, inplace=True)
        y = F.silu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        w = self.se(y.mean((2, 3))).unsqueeze(-1).unsqueeze(-1)
        return F.silu(x + y * w)


class RankPolicyNetB3(nn.Module):
    def __init__(self, c=B3_CHANNELS, blocks=B3_BLOCKS, act=B3_ACT):
        super().__init__()
        self.c = c
        self.use_relu = (act == "relu")
        act_layer = nn.ReLU(inplace=True) if self.use_relu else nn.SiLU()
        ord_act = nn.ReLU(inplace=True) if self.use_relu else nn.SiLU()
        self.stem = nn.Sequential(nn.Conv2d(24, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), act_layer)
        self.blocks = nn.Sequential(*[SEBlockB3(c, act=act) for _ in range(blocks)])
        self.gfc = nn.Linear(c, c)
        self.head_pol = nn.Conv2d(c, NR, 1)
        self.head_ord = nn.Sequential(
            nn.Linear(c * 2 + 2 * NR + 4, 128), ord_act,
            nn.Dropout(0.15), nn.Linear(128, NR - 1),
        )
        self.log_tau = nn.Parameter(torch.zeros(1))

    def forward(self, x, s_board, tgt, meta_f):
        B = x.shape[0]
        h = self.blocks(self.stem(x))
        g = self.gfc(h.mean((2, 3)))
        if self.use_relu:
            h = F.relu(h + g[:, :, None, None], inplace=True)
        else:
            h = F.silu(h + g[:, :, None, None])

        logits = self.head_pol(h).reshape(B, NR, 361).float()       # (B, 10, 361)
        occ = (s_board > 0).unsqueeze(1)
        lp = F.log_softmax(logits.masked_fill(occ, -1e4), dim=-1)  # (B, 10, 361)

        lpt = lp.gather(2, tgt.view(-1, 1, 1).expand(-1, NR, 1)).squeeze(2)
        lmax = lp.detach().amax(dim=2)
        gap_t = lpt - lmax

        h_mv = h.reshape(B, self.c, 361).gather(2, tgt.view(-1, 1, 1).expand(-1, self.c, 1)).squeeze(2).float()
        h_avg = h.mean((2, 3)).float()
        ord_in = torch.cat([h_mv, h_avg, lpt.detach(), gap_t.detach(), meta_f.float()], dim=1)
        ord_logits = self.head_ord(ord_in)
        tau = self.log_tau.exp().clamp(0.3, 4.0)
        return lp, lpt, gap_t, ord_logits, tau


# =============================================================================
# Stage 0: 啟動前速度、VRAM 與 D4 對稱性壓測 (含多配置自我診斷與自動選優)
# =============================================================================
log("\n" + "=" * 76)
log("Stage 0: Numba/CUDA 速度、顯存與 D4 對稱性啟動前自我驗證...")

# D4 反演精確性驗證
_sym_eye = torch.arange(361, device=DEV)
for _s in range(8):
    assert (SYM_INV_D[_s, SYM_P_D[_s]] == _sym_eye).all(), f"SYM_INV[{_s}] 失敗"
    assert (SYM_P_D[_s, SYM_INV_D[_s]] == _sym_eye).all(), f"SYM_P[{_s}] 失敗"

# 載入 2,500 盤實戰資料預熱 Numba 與壓測 GPU 速度
_df_bench = pd.read_csv(os.path.join(TRAIN_DIR, "train_D.csv"), nrows=2500, usecols=["color", "sgf_content"], dtype=str)
_bm_sgf = _df_bench["sgf_content"].tolist()
_bm_col = _df_bench["color"].values
# 先做 50 盤編譯 Numba JIT，不計入穩態測速
encode_games_b3(_bm_sgf[:50], _bm_col[:50], "all")
del _df_bench

_t_cpu0 = time.time()
_st_bm, _la_bm, _me_bm, _hd_bm = encode_games_b3(_bm_sgf, _bm_col, "all")
_cpu_dt = max(time.time() - _t_cpu0, 1e-6)
_ok_bm = _me_bm[:, 5] >= 0
_st_bm, _la_bm, _me_bm = _st_bm[_ok_bm], _la_bm[_ok_bm], _me_bm[_ok_bm]
_cpu_g_s = len(_bm_sgf) / _cpu_dt
_cpu_pos_s = len(_st_bm) / _cpu_dt
_avg_pos_per_g = len(_st_bm) / len(_bm_sgf)

# 驗證對稱增強後目標落子必為空點
_s_chk = torch.from_numpy(_st_bm[:512]).to(DEV)
_l_chk = torch.from_numpy(_la_bm[:512]).to(DEV)
_m_chk = torch.from_numpy(_me_bm[:512]).to(DEV)
_sym_chk = torch.randint(0, 8, (512,), device=DEV)
_x_chk, _sb_chk = build_input_b3(_s_chk, _l_chk, _m_chk, _sym_chk, use_nhwc=False)
_tgt_chk = SYM_INV_D[_sym_chk, _m_chk[:, 5].long()]
_board_at_tgt = _sb_chk.gather(1, _tgt_chk[:, None]).squeeze(1)
assert (_board_at_tgt == 0).all(), "D4 對稱轉換後落子點非空點！"
del _s_chk, _l_chk, _m_chk, _x_chk, _sb_chk, _sym_chk, _tgt_chk, _board_at_tgt

_n_tr_bm = len(_st_bm)
_thr_bm = torch.arange(NR - 1, device=DEV)


def _cuda_sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize()


def _bench_train_cand(c_name, c_ch, c_bs, c_act, c_nhwc, c_lr):
    gc.collect()
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    net_b = RankPolicyNetB3(c=c_ch, blocks=B3_BLOCKS, act=c_act).to(DEV)
    if c_nhwc:
        net_b = net_b.to(memory_format=torch.channels_last)
    n_p = sum(p.numel() for p in net_b.parameters())
    opt_b = torch.optim.AdamW(net_b.parameters(), lr=c_lr, weight_decay=B3_WD)
    scaler_b = torch.amp.GradScaler("cuda", enabled=DEV.type == "cuda")

    dt_data = dt_fwd = dt_bwd = dt_opt = 0.0
    _t_tot0 = None
    net_b.train()
    for _i in range(20):
        if _i == 5:
            _cuda_sync()
            _t_tot0 = time.time()
        _timed = (_i >= 5)

        _t0 = time.time()
        _ix = (_i * c_bs) % max(_n_tr_bm - c_bs, 1)
        _sb = torch.from_numpy(_st_bm[_ix:_ix + c_bs]).to(DEV)
        _lb = torch.from_numpy(_la_bm[_ix:_ix + c_bs]).to(DEV)
        _mb = torch.from_numpy(_me_bm[_ix:_ix + c_bs]).to(DEV)
        _sym = torch.randint(0, 8, (len(_sb),), device=DEV)
        _rb = torch.randint(0, NR, (len(_sb),), device=DEV)
        _xb, _sbd = build_input_b3(_sb, _lb, _mb, _sym, use_nhwc=c_nhwc)
        _tg = SYM_INV_D[_sym, _mb[:, 5].long()]
        _mf = _xb[:, 19:23, 0, 0]
        if _timed:
            _cuda_sync()
            dt_data += time.time() - _t0

        _t1 = time.time()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
            _lp, _lpt, _, _ol, _tau = net_b(_xb, _sbd, _tg, _mf)
            _l_gen = -_lpt.gather(1, _rb[:, None]).mean()
            _l_bay = F.cross_entropy(_lpt * _tau, _rb)
            _l_ord = F.binary_cross_entropy_with_logits(_ol.float(), (_rb[:, None] > _thr_bm).float())
            _loss = _l_gen + 0.35 * _l_bay + 0.25 * _l_ord
        if _timed:
            _cuda_sync()
            dt_fwd += time.time() - _t1

        _t2 = time.time()
        opt_b.zero_grad(set_to_none=True)
        scaler_b.scale(_loss).backward()
        if _timed:
            _cuda_sync()
            dt_bwd += time.time() - _t2

        _t3 = time.time()
        scaler_b.unscale_(opt_b)
        torch.nn.utils.clip_grad_norm_(net_b.parameters(), 2.0)
        scaler_b.step(opt_b)
        scaler_b.update()
        if _timed:
            _cuda_sync()
            dt_opt += time.time() - _t3

    _cuda_sync()
    _tot_dt = max(time.time() - _t_tot0, 1e-6)
    tr_ps = (15 * c_bs) / _tot_dt
    alloc_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if DEV.type == "cuda" else 0.0
    resv_gb = (torch.cuda.max_memory_reserved() / (1024 ** 3)) if DEV.type == "cuda" else 0.0

    log(f"  [Stage0 壓測] {c_name:20s} | {tr_ps:6,.0f} 手/秒 | step={(dt_data+dt_fwd+dt_bwd+dt_opt)*1000/15:5.1f}ms "
        f"(data={dt_data*1000/15:4.1f} fwd={dt_fwd*1000/15:4.1f} bwd={dt_bwd*1000/15:4.1f} opt={dt_opt*1000/15:4.1f}) | "
        f"VRAM alloc={alloc_gb:.2f}GB resv={resv_gb:.2f}GB")

    del net_b, opt_b, scaler_b, _sb, _lb, _mb, _sym, _rb, _xb, _sbd, _tg, _mf, _lp, _lpt, _ol, _tau, _loss
    gc.collect()
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    return dict(name=c_name, ch=c_ch, bs=c_bs, act=c_act, nhwc=c_nhwc, lr=c_lr,
                n_params=n_p, tr_pos_s=tr_ps, alloc_gb=alloc_gb, resv_gb=resv_gb)


def _bench_infer_cand(c_ch, c_act, c_nhwc):
    gc.collect()
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    net_i = RankPolicyNetB3(c=c_ch, blocks=B3_BLOCKS, act=c_act).to(DEV)
    if c_nhwc:
        net_i = net_i.to(memory_format=torch.channels_last)
    net_i.eval()
    _t_inf0 = None
    with torch.no_grad():
        for _i in range(25):
            if _i == 5:
                _cuda_sync()
                _t_inf0 = time.time()
            _ix = (_i * B3_INFER_BATCH) % max(_n_tr_bm - B3_INFER_BATCH, 1)
            _sb = torch.from_numpy(_st_bm[_ix:_ix + B3_INFER_BATCH]).to(DEV)
            _lb = torch.from_numpy(_la_bm[_ix:_ix + B3_INFER_BATCH]).to(DEV)
            _mb = torch.from_numpy(_me_bm[_ix:_ix + B3_INFER_BATCH]).to(DEV)
            _xb, _sbd = build_input_b3(_sb, _lb, _mb, None, use_nhwc=c_nhwc)
            _tg = _mb[:, 5].long()
            _mf = _xb[:, 19:23, 0, 0]
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
                _lp, _lpt, _gap, _ol, _ = net_i(_xb, _sbd, _tg, _mf)
    _cuda_sync()
    inf_ps = (20 * B3_INFER_BATCH) / max(time.time() - _t_inf0, 1e-6)
    inf_alloc = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if DEV.type == "cuda" else 0.0
    inf_resv = (torch.cuda.max_memory_reserved() / (1024 ** 3)) if DEV.type == "cuda" else 0.0

    del net_i, _sb, _lb, _mb, _xb, _sbd, _tg, _mf, _lp, _lpt, _gap, _ol
    gc.collect()
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return inf_ps, inf_alloc, inf_resv


_cands_bm = [
    ("NCHW_ReLU_B512_c80", 80, 512, "relu", False, 2.0e-3),
    ("NCHW_SiLU_B512_c80", 80, 512, "silu", False, 2.0e-3),
    ("NCHW_ReLU_B256_c80", 80, 256, "relu", False, 1.5e-3),
    ("NCHW_ReLU_B512_c64", 64, 512, "relu", False, 2.0e-3),
]
_bm_results = [_bench_train_cand(*_cfg) for _cfg in _cands_bm]

_tot_all_pos = 1000000.0 * _avg_pos_per_g
_est_s1_h = (1000000.0 / _cpu_g_s) * 0.55 / 3600.0
_est_s45_h = 2.0


def _proj_total_h(ep_val, tr_ps, inf_ps):
    _est_s2_h = (5.0 * (18000000.0 * 0.8) * ep_val / tr_ps) / 3600.0
    _est_s3_h_loc = max((_tot_all_pos + 10000.0 * _avg_pos_per_g * 5.0) / inf_ps, 1000000.0 / _cpu_g_s) / 3600.0
    return _est_s1_h + _est_s2_h + _est_s3_h_loc + _est_s45_h, _est_s2_h, _est_s3_h_loc


_c80_res = [r for r in _bm_results if r["ch"] == 80]
_c80_safe = [r for r in _c80_res if r["resv_gb"] < 4.0]
_sel = max(_c80_safe if _c80_safe else _c80_res, key=lambda r: r["tr_pos_s"])
_gpu_inf_pos_s, _inf_alloc_gb, _inf_resv_gb = _bench_infer_cand(_sel["ch"], _sel["act"], _sel["nhwc"])
_tot_1_c80, _, _ = _proj_total_h(1.0, _sel["tr_pos_s"], _gpu_inf_pos_s)
if _tot_1_c80 > B3_MAX_HOURS_CAP:
    _c64_res = [r for r in _bm_results if r["ch"] == 64]
    if _c64_res:
        _sel = max(_c64_res, key=lambda r: r["tr_pos_s"])
        _gpu_inf_pos_s, _inf_alloc_gb, _inf_resv_gb = _bench_infer_cand(_sel["ch"], _sel["act"], _sel["nhwc"])

B3_CHANNELS = _sel["ch"]
B3_BATCH    = _sel["bs"]
B3_ACT      = _sel["act"]
B3_USE_NHWC = _sel["nhwc"]
B3_MAX_LR   = _sel["lr"]
_n_params   = _sel["n_params"]
_gpu_tr_pos_s = _sel["tr_pos_s"]
_peak_vram_gb = max(_sel["alloc_gb"], _inf_alloc_gb)
_peak_resv_gb = max(_sel["resv_gb"], _inf_resv_gb)

del _st_bm, _la_bm, _me_bm, _hd_bm, _bm_sgf, _bm_col, _thr_bm, _bm_results, _cands_bm, _c80_res, _c80_safe
gc.collect()
if DEV.type == "cuda":
    torch.cuda.empty_cache()

_tot_h, _s2_h, _est_s3_h = _proj_total_h(B3_EPOCHS, _gpu_tr_pos_s, _gpu_inf_pos_s)
while _tot_h > B3_MAX_HOURS_CAP and B3_EPOCHS > 1.0:
    B3_EPOCHS = round(max(1.0, B3_EPOCHS - 0.25), 2)
    _tot_h, _s2_h, _est_s3_h = _proj_total_h(B3_EPOCHS, _gpu_tr_pos_s, _gpu_inf_pos_s)

log(f"D4 對稱驗證 PASS | 選定配置={_sel['name']} (ch={B3_CHANNELS}, bs={B3_BATCH}, act={B3_ACT}, nhwc={B3_USE_NHWC}, lr={B3_MAX_LR:.1e}) | "
    f"參數量={_n_params:,} | Peak VRAM alloc={_peak_vram_gb:.2f}GB resv={_peak_resv_gb:.2f}GB")
log(f"實測吞吐量: CPU模擬={_cpu_g_s:,.0f}盤/秒 ({_cpu_pos_s:,.0f}手/秒, 均{_avg_pos_per_g:.1f}手/盤) | "
    f"GPU訓練={_gpu_tr_pos_s:,.0f}手/秒 | GPU推論={_gpu_inf_pos_s:,.0f}手/秒 (infer_bs={B3_INFER_BATCH})")
log(f"預估總耗時 (B3_EPOCHS={B3_EPOCHS}): S1抽取={_est_s1_h:.2f}h + S2訓練={_s2_h:.2f}h + S3推論={_est_s3_h:.2f}h + S4~5={_est_s45_h:.2f}h = 總計 {_tot_h:.2f}h")
assert _tot_h <= B3_HARD_ABORT_HOURS and _peak_resv_gb < 5.5, f"預估超出資源限制: {_tot_h:.2f}h / resv={_peak_resv_gb:.2f}GB"


# =============================================================================
# Stage 1: 嚴格對齊玩家 5 折 (cvf) + 全量 100 萬盤 18 手分層抽樣
# =============================================================================
log("\n" + "=" * 76)
log("Stage 1: 建立 100 萬盤嚴格 5 折切分並分片抽取 18M 分層訓練局面...")

Z30 = load_npz(PG_V30)
y = Z30["y"].astype(np.int64)
nq = Z30["n"].astype(np.int64)
cvf = Z30["cvf"].astype(np.int64)
qid = Z30["question_id"]
qf, qo = Z30["q_flat"].astype(np.int64), Z30["q_off"].astype(np.int64)
tf, to = Z30["t_flat"].astype(np.int64), Z30["t_off"].astype(np.int64)
nt = np.diff(to).astype(np.int64)
N_Q, N_QT = len(y), len(qid)
N_G = len(Z30["KG"])
N_TE_GAMES = len(Z30["KGt"])

v30_cols_v1nn = [str(c) for c in Z30["cols_v1nn"]]
v30_cols_kg = [str(c) for c in Z30["cols_kg"]]
idx_hd = v30_cols_v1nn.index("hd")
idx_isb = v30_cols_v1nn.index("is_black")
idx_wr = v30_cols_kg.index("kg_final_wr_t")
idx_sl = v30_cols_kg.index("kg_final_sl_t")

hd_tr = Z30["X_v1nn"][:, idx_hd].astype(np.int64)
hd_te = Z30["Xt_v1nn"][:, idx_hd].astype(np.int64)
isb_tr = Z30["X_v1nn"][:, idx_isb].astype(np.int64)
isb_te = Z30["Xt_v1nn"][:, idx_isb].astype(np.int64)
wr_tr = Z30["KG"][:, idx_wr].astype(np.float32)
wr_te = Z30["KGt"][:, idx_wr].astype(np.float32)
sl_tr = Z30["KG"][:, idx_sl].astype(np.float32)
sl_te = Z30["KGt"][:, idx_sl].astype(np.float32)

qids_per_game = np.repeat(np.arange(N_Q, dtype=np.int64), np.diff(qo))
g_cvf = np.full(N_G, -1, dtype=np.int64)
g_cvf[qf] = cvf[qids_per_game]
assert (g_cvf[qf] == cvf[qids_per_game]).all()
g_in_q = g_cvf >= 0
g_y = np.zeros(N_G, dtype=np.int64)
g_y[qf] = y[qids_per_game]
if not g_in_q.all():
    g_cvf[~g_in_q] = np.arange((~g_in_q).sum()) % 5
hd2_q_tr = np.add.reduceat((hd_tr[qf] >= 2).astype(np.int32), qo[:-1]) > 0
m_g01 = hd_tr <= 1

# 建立與 Z30 pid/cvf 100% 一致的 1,000,000 盤 5 折表 (與 ORDER_1M 對應)
if os.path.exists(B3_META_NPZ):
    meta_z = load_npz(B3_META_NPZ)
    fold_1m = meta_z["fold_1m"].astype(np.int8)
    hd_1m_all = meta_z["hd_1m"].astype(np.int8)
    rank_1m = meta_z["rank_1m"].astype(np.int8)
    pid_1m = meta_z["pid_1m"].astype(str)
    key_1m = meta_z["key_1m"].astype(str)
    del meta_z
else:
    v1_z = load_npz(V1_ALL_NPZ)
    v1_pid = v1_z["pid"].astype(str)
    v1_rk = v1_z["rank"].astype(str)
    v1_cols = [str(c) for c in v1_z["cols"]]
    hd_1m_all = v1_z["X"][:, v1_cols.index("hd")].astype(np.int8)
    del v1_z

    pid_to_cvf = dict(zip(Z30["pid"].astype(str), Z30["cvf"].astype(np.int8)))
    fold_1m = np.empty(1000000, dtype=np.int8)
    for i_, p_ in enumerate(v1_pid):
        f_ = pid_to_cvf.get(p_)
        fold_1m[i_] = f_ if f_ is not None else (int(hashlib.md5(p_.encode()).hexdigest()[:8], 16) % 5)

    # 與 ORDER_1M CSV 逐列核對 player_id 與 rank|game_id key
    csv_pids, csv_keys = [], []
    for ri, rk in enumerate(ORDER_1M):
        sl_r = slice(ri * 100000, (ri + 1) * 100000)
        assert (v1_rk[sl_r] == rk).all(), f"V1_ALL_NPZ {rk} 順序不符"
        df_m = pd.read_csv(os.path.join(TRAIN_DIR, f"train_{rk}.csv"), usecols=["player_id", "game_id"], dtype=str)
        assert len(df_m) == 100000
        csv_pids.append(df_m["player_id"].values)
        csv_keys.append(np.char.add(f"{rk}|", df_m["game_id"].values.astype(str)))
        del df_m
    pid_1m = np.concatenate(csv_pids).astype(str)
    key_1m = np.concatenate(csv_keys).astype(str)
    assert (pid_1m == v1_pid).all(), "train_*.csv player_id 與 V1_ALL_NPZ 未完全對齊！"
    rank_1m = np.repeat(np.array([R2I[r] for r in ORDER_1M], dtype=np.int8), 100000)
    save_npz_atomic(B3_META_NPZ, fold_1m=fold_1m, hd_1m=hd_1m_all, rank_1m=rank_1m, pid_1m=pid_1m, key_1m=key_1m)
    del v1_pid, v1_rk, csv_pids, csv_keys

log(f"100 萬盤 5 折配比={np.bincount(fold_1m).tolist()} | Z30玩家對齊={len(set(Z30['pid'].astype(str))):,}人")

# 按 ORDER_1M 分片抽樣 (訓練集已有模型時可跳過大量載入)
all_folds_done = all(os.path.exists(os.path.join(B3_MODEL_DIR, f"b3_net_fold{k}.pt")) for k in range(5))
if not all_folds_done:
    rng_s1 = np.random.default_rng(SEED + 101)
    for ri, rk in enumerate(ORDER_1M):
        sp_fn = os.path.join(B3_SAMPLE_DIR, f"b3_samples_{rk}.npz")
        if os.path.exists(sp_fn):
            log(f"  [Stage 1 載入快取] {rk}")
            continue
        df_r = pd.read_csv(os.path.join(TRAIN_DIR, f"train_{rk}.csv"), usecols=["color", "sgf_content"], dtype=str)
        st, la, me, _ = encode_games_b3(df_r["sgf_content"].tolist(), df_r["color"].values, "train", rng=rng_s1)
        ok_m = me[:, 5] >= 0
        st, la, me = st[ok_m], la[ok_m], me[ok_m]
        gl_idx = ri * 100000 + me[:, 0]
        save_npz_atomic(
            sp_fn,
            states=st, lasts=la, metas=me,
            rank=np.full(len(st), R2I[rk], dtype=np.int8),
            fold=fold_1m[gl_idx].astype(np.int8),
        )
        log(f"  [Stage 1] {rk:2s}: 抽取 {len(st):,} 局面 ({100.0 * ok_m.mean():.3f}% 合法空點)")
        del df_r, st, la, me, ok_m


# =============================================================================
# Stage 2: 5 折聯合訓練 RankPolicyNetB3 (Generative + Bayes + Move Ordinal)
# =============================================================================
log("\n" + "=" * 76)
log(f"Stage 2: 訓練 5 折 RankPolicyNetB3 (6x{B3_CHANNELS} SE-ResNet[{B3_ACT}, {'NHWC' if B3_USE_NHWC else 'NCHW'}], bs={B3_BATCH}, lr={B3_MAX_LR}, EPOCHS={B3_EPOCHS})...")

if not all_folds_done:
    S_l, L_l, M_l, R_l, F_l = [], [], [], [], []
    for rk in ORDER_1M:
        z_s = load_npz(os.path.join(B3_SAMPLE_DIR, f"b3_samples_{rk}.npz"))
        S_l.append(z_s["states"]); L_l.append(z_s["lasts"]); M_l.append(z_s["metas"])
        R_l.append(z_s["rank"]); F_l.append(z_s["fold"])
        del z_s
    STATES = np.concatenate(S_l); LASTS = np.concatenate(L_l); METAS = np.concatenate(M_l)
    RANKY  = np.concatenate(R_l); FOLDY = np.concatenate(F_l)
    del S_l, L_l, M_l, R_l, F_l
    gc.collect()
    log(f"全量訓練局面張量載入完成：{STATES.shape} (RAM 使用 {(STATES.nbytes+LASTS.nbytes+METAS.nbytes)/1e9:.2f} GB)")

    thr_g = torch.arange(NR - 1, device=DEV)

    for k in range(5):
        ckpt_p = os.path.join(B3_MODEL_DIR, f"b3_net_fold{k}.pt")
        if os.path.exists(ckpt_p):
            log(f"  [Fold {k}] 偵測到既有權重 {ckpt_p}，跳過")
            continue

        t_fk = time.time()
        tr_ix = np.where(FOLDY != k)[0]
        va_ix = np.where(FOLDY == k)[0]
        rng_k = np.random.default_rng(SEED + 1000 + k)
        va_sub = rng_k.choice(va_ix, size=min(50000, len(va_ix)), replace=False)

        torch.manual_seed(SEED + 500 + k)
        net = RankPolicyNetB3(c=B3_CHANNELS, blocks=B3_BLOCKS, act=B3_ACT).to(DEV)
        if B3_USE_NHWC:
            net = net.to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=B3_MAX_LR, weight_decay=B3_WD)
        steps = max(100, int(len(tr_ix) * B3_EPOCHS / B3_BATCH))
        log_every = max(2000, steps // 6)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=B3_MAX_LR, total_steps=steps, pct_start=0.05)
        scaler = torch.amp.GradScaler("cuda", enabled=DEV.type == "cuda")

        def eval_b3_val():
            net.eval()
            tot_nll = 0.0; tot_t1 = 0.0; tot_rk = 0.0; tot_ord = 0.0; cnt_v = 0
            with torch.no_grad():
                for s_v in range(0, len(va_sub), 2048):
                    ix_v = va_sub[s_v:s_v + 2048]
                    sb = torch.from_numpy(STATES[ix_v]).to(DEV)
                    lb = torch.from_numpy(LASTS[ix_v]).to(DEV)
                    mb = torch.from_numpy(METAS[ix_v]).to(DEV)
                    rb = torch.from_numpy(RANKY[ix_v].astype(np.int64)).to(DEV)
                    xb, sbd = build_input_b3(sb, lb, mb, None, use_nhwc=B3_USE_NHWC)
                    tg = mb[:, 5].long()
                    mf = xb[:, 19:23, 0, 0]
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
                        lp, lpt, _, ol, _ = net(xb, sbd, tg, mf)
                    own_lp = lpt.gather(1, rb[:, None]).squeeze(1)
                    tot_nll += float((-own_lp).sum().item())
                    tot_t1  += float((lp.gather(1, rb[:, None, None].expand(-1, 1, 361)).squeeze(1).argmax(1) == tg).sum().item())
                    tot_rk  += float((lpt.argmax(1) == rb).sum().item())
                    p_o = torch.from_numpy(cum_to_probs(torch.sigmoid(ol).cpu().numpy())).to(DEV)
                    S_sc = p_o.clone(); S_sc[:, 1:] += p_o[:, :-1] * E1; S_sc[:, :-1] += p_o[:, 1:] * E1
                    d_o = (S_sc.argmax(1) - rb).abs()
                    tot_ord += float(torch.where(d_o == 0, 1.0, torch.where(d_o == 1, E1, 0.0)).sum().item())
                    cnt_v += len(rb)
            net.train()
            return tot_nll / cnt_v, tot_t1 / cnt_v, tot_rk / cnt_v, tot_ord / cnt_v

        net.train()
        n_tr_len = len(tr_ix)
        for step in range(steps):
            pick_i = tr_ix[rng_k.integers(0, n_tr_len, size=B3_BATCH)]
            sb = torch.from_numpy(STATES[pick_i]).to(DEV)
            lb = torch.from_numpy(LASTS[pick_i]).to(DEV)
            mb = torch.from_numpy(METAS[pick_i]).to(DEV)
            rb = torch.from_numpy(RANKY[pick_i].astype(np.int64)).to(DEV)

            sym = torch.randint(0, 8, (B3_BATCH,), device=DEV)
            xb, sbd = build_input_b3(sb, lb, mb, sym, use_nhwc=B3_USE_NHWC)
            tg_s = SYM_INV_D[sym, mb[:, 5].long()]
            mf = xb[:, 19:23, 0, 0]

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
                lp, lpt, _, ol, tau = net(xb, sbd, tg_s, mf)
                l_gen = -lpt.gather(1, rb[:, None]).mean()
                l_bay = F.cross_entropy(lpt * tau, rb)
                l_ord = F.binary_cross_entropy_with_logits(ol.float(), (rb[:, None] > thr_g).float())
                loss = l_gen + 0.35 * l_bay + 0.25 * l_ord

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

            if step % log_every == 0 or step == steps - 1:
                vnll, vt1, vrk, vord = eval_b3_val()
                sp_s = (step + 1) * B3_BATCH / max(time.time() - t_fk, 1e-6)
                log(f"  [Fold {k}] {step:5d}/{steps} | loss={loss.item():.3f} | {sp_s:,.0f}pos/s | "
                    f"val_nll={vnll:.3f} top1={vt1:.3f} 單手猜棋力={vrk:.3f} 序數1m={vord:.3f}")

        save_torch_atomic(
            {
                "state_dict": net.state_dict(),
                "cfg": {"c": B3_CHANNELS, "blocks": B3_BLOCKS, "act": B3_ACT, "nhwc": B3_USE_NHWC},
            },
            ckpt_p,
        )
        log(f"  [Fold {k}] 完成並存檔：{(time.time() - t_fk)/60:.1f} 分")
        del net, opt, sched, scaler
        torch.cuda.empty_cache()

    del STATES, LASTS, METAS, RANKY, FOLDY, thr_g
    gc.collect()
else:
    log("偵測到全部 5 折 RankPolicyNetB3 權重已就緒，跳過 Stage 2 訓練。")


# =============================================================================
# Stage 3: CPU+GPU 交疊全盤全部手推論 (先測 10,000 盤，再 100 萬盤 OOF) + 對齊 198k 子集
# =============================================================================
log("\n" + "=" * 76)
log("Stage 3: 全部手 (MAX_TURN=999) 雙線交疊推論 Test 10,000 + Train 1,000,000...")


def load_b3_nets(fold_list):
    nets = []
    nhwcs = []
    for k in fold_list:
        ckpt = load_torch_bin(os.path.join(B3_MODEL_DIR, f"b3_net_fold{k}.pt"), map_location=DEV)
        if isinstance(ckpt, dict) and "state_dict" in ckpt and "cfg" in ckpt:
            cfg = ckpt["cfg"]
            net = RankPolicyNetB3(c=int(cfg["c"]), blocks=int(cfg["blocks"]), act=str(cfg["act"])).to(DEV)
            use_nhwc = bool(cfg.get("nhwc", False))
            sd = ckpt["state_dict"]
        else:
            net = RankPolicyNetB3(c=B3_CHANNELS, blocks=B3_BLOCKS, act=B3_ACT).to(DEV)
            use_nhwc = B3_USE_NHWC
            sd = ckpt
        if use_nhwc:
            net = net.to(memory_format=torch.channels_last)
        net.load_state_dict(sd)
        net.eval()
        nets.append(net)
        nhwcs.append(use_nhwc)
    assert len(set(nhwcs)) <= 1, f"B3 折間 nhwc 設定不一致: {nhwcs}"
    return nets, (nhwcs[0] if nhwcs else False)


def infer_b3_allmoves_chunked(sgfs, tcolors, nets, net_nhwc=False, game_folds=None, label=""):
    """
    CPU Numba 預先編碼下一片 (chunk+1)，與 GPU FP16 推論當前片 (chunk) 交疊執行。
    回傳每盤各區段原始加總與計數：[2(own/opp), 4(all/op/mid/end), ngames, ...]
    """
    ng = len(sgfs)
    sums_lp   = np.zeros((2, 4, ng, NR), dtype=np.float32)
    sums_gap  = np.zeros((2, 4, ng, NR), dtype=np.float32)
    sums_top1 = np.zeros((2, 4, ng, NR), dtype=np.float32)
    sums_ord  = np.zeros((2, 4, ng, NR - 1), dtype=np.float32)
    sums_ent  = np.zeros((2, 4, ng), dtype=np.float32)
    cnts      = np.zeros((2, 4, ng), dtype=np.float32)
    hds_out   = np.zeros(ng, dtype=np.int8)

    chunks = [(c0, min(ng, c0 + B3_INFER_CHUNK)) for c0 in range(0, ng, B3_INFER_CHUNK)]
    t_inf_start = time.time()
    tot_pos_done = 0

    with ThreadPoolExecutor(max_workers=1) as pool:
        def submit_c(c0, c1):
            return pool.submit(encode_games_b3, sgfs[c0:c1], tcolors[c0:c1], "all", None)

        fut = submit_c(*chunks[0])
        for ci, (c0, c1) in enumerate(chunks):
            st, la, me, hd_c = fut.result()
            hds_out[c0:c1] = hd_c
            if ci + 1 < len(chunks):
                fut = submit_c(*chunks[ci + 1])

            valid_p = np.where(me[:, 5] >= 0)[0]
            if len(valid_p) == 0:
                continue
            tot_pos_done += len(valid_p)
            gl_all = me[:, 0] + c0

            if game_folds is None:
                groups_run = [(nets, valid_p)]
            else:
                groups_run = []
                gf_v = game_folds[gl_all[valid_p]]
                for fk in range(len(nets)):
                    sub_m = valid_p[gf_v == fk]
                    if len(sub_m) > 0:
                        groups_run.append(([nets[fk]], sub_m))

            for net_grp, idx_arr in groups_run:
                m_len = len(idx_arr)
                v_lp   = np.empty((m_len, NR), dtype=np.float32)
                v_gap  = np.empty((m_len, NR), dtype=np.float32)
                v_top1 = np.empty((m_len, NR), dtype=np.float32)
                v_ord  = np.empty((m_len, NR - 1), dtype=np.float32)
                v_ent  = np.empty(m_len, dtype=np.float32)

                with torch.no_grad():
                    for b0 in range(0, m_len, B3_INFER_BATCH):
                        b1 = min(m_len, b0 + B3_INFER_BATCH)
                        ix = idx_arr[b0:b1]
                        sb = torch.from_numpy(st[ix]).to(DEV)
                        lb = torch.from_numpy(la[ix]).to(DEV)
                        mb = torch.from_numpy(me[ix]).to(DEV)
                        xb, sbd = build_input_b3(sb, lb, mb, None, use_nhwc=net_nhwc)
                        tg = mb[:, 5].long()
                        mf = xb[:, 19:23, 0, 0]

                        acc_lp = acc_gap = acc_t1 = acc_ord = acc_ent = None
                        for net in net_grp:
                            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
                                lp, lpt, gap_t, ol, _ = net(xb, sbd, tg, mf)
                            t1 = (lp.argmax(dim=2) == tg[:, None]).float()
                            # 合法空點對應機率與熵 (occ 點 exp ~ 0)
                            ent = -(lp.exp() * lp.clamp(min=-30.0)).sum(dim=2).mean(dim=1)
                            op = torch.sigmoid(ol.float())
                            if acc_lp is None:
                                acc_lp, acc_gap, acc_t1, acc_ord, acc_ent = lpt, gap_t, t1, op, ent
                            else:
                                acc_lp = acc_lp + lpt; acc_gap = acc_gap + gap_t
                                acc_t1 = acc_t1 + t1;  acc_ord = acc_ord + op; acc_ent = acc_ent + ent
                        inv_m = 1.0 / len(net_grp)
                        v_lp[b0:b1]   = (acc_lp * inv_m).cpu().numpy()
                        v_gap[b0:b1]  = (acc_gap * inv_m).cpu().numpy()
                        v_top1[b0:b1] = (acc_t1 * inv_m).cpu().numpy()
                        v_ord[b0:b1]  = (acc_ord * inv_m).cpu().numpy()
                        v_ent[b0:b1]  = (acc_ent * inv_m).cpu().numpy()

                mm = me[idx_arr]
                g_id = gl_all[idx_arr]
                is_own = (mm[:, 2] == 1)
                turns  = mm[:, 1]
                phase  = np.where(turns < PHASE_CUT[0], 1, np.where(turns < PHASE_CUT[1], 2, 3))

                for sd_idx, sd_msk in ((0, is_own), (1, ~is_own)):
                    if not sd_msk.any():
                        continue
                    g_s = g_id[sd_msk]
                    np.add.at(sums_lp[sd_idx, 0],   g_s, v_lp[sd_msk])
                    np.add.at(sums_gap[sd_idx, 0],  g_s, v_gap[sd_msk])
                    np.add.at(sums_top1[sd_idx, 0], g_s, v_top1[sd_msk])
                    np.add.at(sums_ord[sd_idx, 0],  g_s, v_ord[sd_msk])
                    np.add.at(sums_ent[sd_idx, 0],  g_s, v_ent[sd_msk])
                    np.add.at(cnts[sd_idx, 0],      g_s, 1.0)
                    for ph in (1, 2, 3):
                        pm = sd_msk & (phase == ph)
                        if pm.any():
                            g_p = g_id[pm]
                            np.add.at(sums_lp[sd_idx, ph],   g_p, v_lp[pm])
                            np.add.at(sums_gap[sd_idx, ph],  g_p, v_gap[pm])
                            np.add.at(sums_top1[sd_idx, ph], g_p, v_top1[pm])
                            np.add.at(sums_ord[sd_idx, ph],  g_p, v_ord[pm])
                            np.add.at(sums_ent[sd_idx, ph],  g_p, v_ent[pm])
                            np.add.at(cnts[sd_idx, ph],      g_p, 1.0)

            el = max(time.time() - t_inf_start, 1e-6)
            log(f"  [推論 {label}] {c1:,}/{ng:,} 盤 | 累計 {tot_pos_done:,} 手 ({tot_pos_done/el:,.0f} 手/秒)")
            del st, la, me

    return dict(sums_lp=sums_lp, sums_gap=sums_gap, sums_top1=sums_top1,
                sums_ord=sums_ord, sums_ent=sums_ent, cnts=cnts, hd=hds_out)


# 3.1 先做測試集 10,000 盤推論
if not os.path.exists(B3_TEST_NPZ):
    te_sgfs, te_cols = [], []
    for fn in ("rank_prediction_test_public.csv", "rank_prediction_test_private.csv"):
        q_df = pd.read_csv(os.path.join(TEST_DIR, fn), dtype=str, keep_default_na=False)
        for i in range(len(q_df)):
            for j in range(1, int(q_df.loc[i, "num_games"]) + 1):
                te_sgfs.append(q_df.loc[i, f"sgf_{j}"])
                te_cols.append(q_df.loc[i, f"color_{j}"])
    assert len(te_sgfs) == len(hd_te)
    nets_5, net_nhwc = load_b3_nets(range(5))
    res_te = infer_b3_allmoves_chunked(te_sgfs, np.array(te_cols), nets_5, net_nhwc=net_nhwc, game_folds=None, label="Test_10k")
    assert (res_te["hd"].astype(np.int64) == hd_te).all(), "測試盤 HD 順序與 Z30 不符！"
    save_npz_atomic(B3_TEST_NPZ, **res_te)
    del nets_5, te_sgfs, te_cols, res_te
    gc.collect(); torch.cuda.empty_cache()
else:
    log(f"偵測到既有 B3 測試集推論檔：{B3_TEST_NPZ}")

# 3.2 依 ORDER_1M 逐段推論全部 100 萬盤訓練資料 (嚴格使用各盤對應未看過該玩家之 OOF 網路)
todo_infer_ranks = [rk for rk in ORDER_1M if not os.path.exists(os.path.join(B3_INFER_DIR, f"b3_allmoves_train_{rk}.npz"))]
if todo_infer_ranks:
    nets_5, net_nhwc = load_b3_nets(range(5))
    for ri, rk in enumerate(ORDER_1M):
        out_rk = os.path.join(B3_INFER_DIR, f"b3_allmoves_train_{rk}.npz")
        if os.path.exists(out_rk):
            log(f"  [Stage 3 載入快取] {rk}")
            continue
        df_r = pd.read_csv(os.path.join(TRAIN_DIR, f"train_{rk}.csv"), usecols=["player_id", "game_id", "color", "sgf_content"], dtype=str)
        sl_r = slice(ri * 100000, (ri + 1) * 100000)
        assert (df_r["player_id"].values.astype(str) == pid_1m[sl_r]).all()
        gf_r = fold_1m[sl_r].astype(np.int64)
        res_r = infer_b3_allmoves_chunked(df_r["sgf_content"].tolist(), df_r["color"].values, nets_5, net_nhwc=net_nhwc, game_folds=gf_r, label=f"Train_{rk}")
        keys_r = np.char.add(f"{rk}|", df_r["game_id"].values.astype(str))
        save_npz_atomic(out_rk, key=keys_r, pid=pid_1m[sl_r], fold=fold_1m[sl_r], **res_r)
        del df_r, res_r, keys_r
        gc.collect()
    del nets_5
    torch.cuda.empty_cache()
else:
    log("全部 10 段位 1,000,000 盤 B3 全部手推論快取已齊備！")


def build_b3_pergame_features(sums_lp, sums_gap, sums_top1, sums_ord, sums_ent, cnts):
    """由 B3 raw sums/cnts 抽出乾淨對稱 Own / Opp / Match 逐盤特徵 (~210 欄)。"""
    ar = np.arange(NR, dtype=np.float32)[None, :]
    ar_ord = np.arange(NR, dtype=np.float32)[None, :]
    own_b, opp_b, mat_b = [], [], []
    own_n, opp_n, mat_n = [], [], []

    e_map = {}
    lp_map = {}
    ord_e_map = {}
    for sd, sd_nm in [(0, "own"), (1, "opp")]:
        blks, nms = [], []
        for sg, sg_nm in [(0, "all"), (1, "op"), (2, "mid"), (3, "end")]:
            c = cnts[sd, sg]
            ok = c > 0
            c_safe = np.maximum(c, 1.0)
            m_lp = sums_lp[sd, sg] / c_safe[:, None]
            m_lp = m_lp - m_lp.mean(1, keepdims=True)
            lp_map[(sd, sg)] = np.where(ok[:, None], m_lp, np.nan)
            m_clean = np.where(ok[:, None], m_lp, 0.0)

            es = []
            for temp in (1.0, 3.0, 8.0):
                z = (m_clean * c_safe[:, None]) / temp
                z -= z.max(1, keepdims=True)
                p = np.exp(z); p /= np.maximum(p.sum(1, keepdims=True), 1e-12)
                ex = np.where(ok, (p * ar).sum(1), np.nan)
                es.append(ex)
                if temp == 3.0:
                    e_map[(sd, sg)] = ex

            m_gap = np.where(ok[:, None], sums_gap[sd, sg] / c_safe[:, None], np.nan)
            m_t1  = np.where(ok[:, None], sums_top1[sd, sg] / c_safe[:, None], np.nan)
            m_ent = np.where(ok, sums_ent[sd, sg] / c_safe, np.nan)

            m_g_ord = np.where(ok[:, None], sums_ord[sd, sg] / c_safe[:, None], np.nan)
            g_ord_clean = np.minimum.accumulate(np.clip(np.where(np.isfinite(m_g_ord), m_g_ord, 0.5), 1e-6, 1.0 - 1e-6), axis=1)
            C_o = np.hstack([np.ones((len(c), 1), np.float32), g_ord_clean, np.zeros((len(c), 1), np.float32)])
            P_o = np.clip(C_o[:, :-1] - C_o[:, 1:], 1e-6, None); P_o /= P_o.sum(1, keepdims=True)
            ex_ord = np.where(ok, (P_o * ar_ord).sum(1), np.nan)
            ord_e_map[(sd, sg)] = ex_ord

            if sg == 0:
                # 全部段保留完整 10 級 centered logp + gap(mean/min) + top1_mean + ord期望 + ent + log1p(cnt)
                blks += [
                    lp_map[(sd, sg)],
                    m_gap,
                    m_t1,
                    np.stack([es[0], es[1], es[2], ex_ord, m_ent, np.log1p(c), m_t1.mean(1), m_gap.mean(1)], axis=1),
                ]
                nms += ([f"b3_{sd_nm}_all_lp{r}" for r in range(NR)]
                        + [f"b3_{sd_nm}_all_gap{r}" for r in range(NR)]
                        + [f"b3_{sd_nm}_all_t1r{r}" for r in range(NR)]
                        + [f"b3_{sd_nm}_all_e1", f"b3_{sd_nm}_all_e3", f"b3_{sd_nm}_all_e8",
                           f"b3_{sd_nm}_all_ord", f"b3_{sd_nm}_all_ent", f"b3_{sd_nm}_all_cnt",
                           f"b3_{sd_nm}_all_t1mu", f"b3_{sd_nm}_all_gapmu"])
            else:
                blks += [
                    lp_map[(sd, sg)],
                    np.stack([es[0], es[1], es[2], ex_ord, m_ent, np.log1p(c),
                              np.where(ok, m_t1.mean(1), np.nan), np.where(ok, m_gap.mean(1), np.nan)], axis=1),
                ]
                nms += ([f"b3_{sd_nm}_{sg_nm}_lp{r}" for r in range(NR)]
                        + [f"b3_{sd_nm}_{sg_nm}_e1", f"b3_{sd_nm}_{sg_nm}_e3", f"b3_{sd_nm}_{sg_nm}_e8",
                           f"b3_{sd_nm}_{sg_nm}_ord", f"b3_{sd_nm}_{sg_nm}_ent", f"b3_{sd_nm}_{sg_nm}_cnt",
                           f"b3_{sd_nm}_{sg_nm}_t1mu", f"b3_{sd_nm}_{sg_nm}_gapmu"])

        # 階段演化差 (中盤-佈局 / 後盤-中盤 / 後盤-佈局)
        deltas = np.stack([
            e_map[(sd, 2)] - e_map[(sd, 1)],
            e_map[(sd, 3)] - e_map[(sd, 2)],
            e_map[(sd, 3)] - e_map[(sd, 1)],
            ord_e_map[(sd, 2)] - ord_e_map[(sd, 1)],
            ord_e_map[(sd, 3)] - ord_e_map[(sd, 2)],
            ord_e_map[(sd, 3)] - ord_e_map[(sd, 1)],
        ], axis=1).astype(np.float32)
        blks.append(deltas)
        nms += [f"b3_{sd_nm}_d_mid_op", f"b3_{sd_nm}_d_end_mid", f"b3_{sd_nm}_d_end_op",
                f"b3_{sd_nm}_dord_mid_op", f"b3_{sd_nm}_dord_end_mid", f"b3_{sd_nm}_dord_end_op"]

        if sd == 0:
            own_b, own_n = blks, nms
        else:
            opp_b, opp_n = blks, nms

    for sg, sg_nm in [(0, "all"), (1, "op"), (2, "mid"), (3, "end")]:
        both = (cnts[0, sg] > 0) & (cnts[1, sg] > 0)
        mo = np.where(both[:, None], lp_map[(0, sg)], 0.0)
        mp = np.where(both[:, None], lp_map[(1, sg)], 0.0)
        no = np.sqrt((mo * mo).sum(1)); np_ = np.sqrt((mp * mp).sum(1))
        cos_m = np.where(both, (mo * mp).sum(1) / np.maximum(no * np_, 1e-6), np.nan)
        mat_b.append(np.stack([
            e_map[(1, sg)] - e_map[(0, sg)],
            ord_e_map[(1, sg)] - ord_e_map[(0, sg)],
            cos_m,
        ], axis=1).astype(np.float32))
        mat_n += [f"b3_diff_{sg_nm}_e3", f"b3_diff_{sg_nm}_ord", f"b3_cos_{sg_nm}"]

    return (np.hstack(own_b).astype(np.float32), np.hstack(opp_b).astype(np.float32),
            np.hstack(mat_b).astype(np.float32), own_n, opp_n, mat_n)


# 3.3 對齊匯出 197,554 盤子集 (透過 FTH_NPZ key 100% 精準比對)
if not os.path.exists(B3_SUBSET_NPZ):
    fth_raw = load_npz(FTH_NPZ)
    fth_A = np.hstack([fth_raw["own_sum"], fth_raw["own_cnt"][:, None],
                       fth_raw["opp_sum"], fth_raw["opp_cnt"][:, None]]).astype(np.float32)
    fth_to_row = {r.tobytes(): i for i, r in enumerate(fth_A)}
    fth_keys = fth_raw["key"].astype(str)
    z30_keys = np.array([fth_keys[fth_to_row[r.tobytes()]] for r in Z30["FTH"].astype(np.float32)], dtype=str)
    assert len(z30_keys) == N_G
    del fth_raw, fth_A, fth_to_row, fth_keys

    key_to_1m = {k: i for i, k in enumerate(key_1m)}
    sub_idx = np.array([key_to_1m[k] for k in z30_keys], dtype=np.int64)
    assert (hd_1m_all[sub_idx] == hd_tr).all(), "子集對齊 HD 檢查失敗！"
    assert (fold_1m[sub_idx][g_in_q] == g_cvf[g_in_q]).all(), "子集對齊 fold 檢查失敗！"

    sub_lp   = np.zeros((2, 4, N_G, NR), dtype=np.float32)
    sub_gap  = np.zeros((2, 4, N_G, NR), dtype=np.float32)
    sub_top1 = np.zeros((2, 4, N_G, NR), dtype=np.float32)
    sub_ord  = np.zeros((2, 4, N_G, NR - 1), dtype=np.float32)
    sub_ent  = np.zeros((2, 4, N_G), dtype=np.float32)
    sub_cnt  = np.zeros((2, 4, N_G), dtype=np.float32)

    for ri, rk in enumerate(ORDER_1M):
        lo_r, hi_r = ri * 100000, (ri + 1) * 100000
        m_sub = (sub_idx >= lo_r) & (sub_idx < hi_r)
        if not m_sub.any():
            continue
        loc_r = sub_idx[m_sub] - lo_r
        zr = load_npz(os.path.join(B3_INFER_DIR, f"b3_allmoves_train_{rk}.npz"))
        assert (zr["key"].astype(str)[loc_r] == z30_keys[m_sub]).all()
        sub_lp[:, :, m_sub, :]   = zr["sums_lp"][:, :, loc_r, :]
        sub_gap[:, :, m_sub, :]  = zr["sums_gap"][:, :, loc_r, :]
        sub_top1[:, :, m_sub, :] = zr["sums_top1"][:, :, loc_r, :]
        sub_ord[:, :, m_sub, :]  = zr["sums_ord"][:, :, loc_r, :]
        sub_ent[:, :, m_sub]     = zr["sums_ent"][:, :, loc_r]
        sub_cnt[:, :, m_sub]     = zr["cnts"][:, :, loc_r]
        del zr

    save_npz_atomic(B3_SUBSET_NPZ, key=z30_keys, sums_lp=sub_lp, sums_gap=sub_gap, sums_top1=sub_top1,
                    sums_ord=sub_ord, sums_ent=sub_ent, cnts=sub_cnt)
    log(f"B3 子集 197,554 / {N_G:,} (100.0000%) key & fold 對齊完成並存檔：{B3_SUBSET_NPZ}")
    del key_to_1m, sub_idx, z30_keys
else:
    log(f"偵測到既有 B3 子集對齊檔：{B3_SUBSET_NPZ}")
    z_sb = load_npz(B3_SUBSET_NPZ)
    sub_lp, sub_gap, sub_top1, sub_ord, sub_ent, sub_cnt = (
        z_sb["sums_lp"], z_sb["sums_gap"], z_sb["sums_top1"],
        z_sb["sums_ord"], z_sb["sums_ent"], z_sb["cnts"],
    )
    del z_sb

b3_te_raw = load_npz(B3_TEST_NPZ)
b3_te_lp, b3_te_gap, b3_te_t1, b3_te_ord, b3_te_ent, b3_te_cnt = (
    b3_te_raw["sums_lp"], b3_te_raw["sums_gap"], b3_te_raw["sums_top1"],
    b3_te_raw["sums_ord"], b3_te_raw["sums_ent"], b3_te_raw["cnts"],
)
del b3_te_raw


# =============================================================================
# Stage 4 (B405): 全 1,000,000 盤 [v1 129 + B3 全部手] Stage-A 強化機率流 PA_B3
# =============================================================================
log("\n" + "=" * 76)
log("Stage 4 (B405): 用全部 100 萬盤 [v1 + B3 全部手] 訓練全新 Stage-A (PA_B3)...")

if os.path.exists(STAGEA_B405_NPZ):
    log(f"偵測到既有 Stage 4 快取 {STAGEA_B405_NPZ}，直接載入...")
    z405 = load_npz(STAGEA_B405_NPZ)
    pa_b3_tr = z405["pa_b3_tr"].astype(np.float32)
    pa_b3_te = z405["pa_b3_te"].astype(np.float32)
    b3_1m_sub_lp = z405["b3_1m_sub_lp"].astype(np.float32)
    b3_1m_te_lp  = z405["b3_1m_te_lp"].astype(np.float32)
    eval_full(pa_b3_tr, y, nq, hd2_q_tr, label="B405 Cached PA_B3")
    del z405
else:
    v1_z = load_npz(V1_ALL_NPZ)
    v1_X = v1_z["X"].astype(np.float32)
    v1_cols = [str(c) for c in v1_z["cols"]]
    del v1_z

    # 先在 test 測特徵欄數
    bo_t, bp_t, bm_t, _, _, _ = build_b3_pergame_features(b3_te_lp, b3_te_gap, b3_te_t1, b3_te_ord, b3_te_ent, b3_te_cnt)
    b3_te_feats = np.hstack([bo_t, bp_t, bm_t]).astype(np.float32)
    D_b3_pg = b3_te_feats.shape[1]
    X_1m_all = np.empty((1000000, v1_X.shape[1] + D_b3_pg), dtype=np.float32)
    X_1m_all[:, :v1_X.shape[1]] = v1_X
    del v1_X, bo_t, bp_t, bm_t

    for ri, rk in enumerate(ORDER_1M):
        sl_r = slice(ri * 100000, (ri + 1) * 100000)
        zr = load_npz(os.path.join(B3_INFER_DIR, f"b3_allmoves_train_{rk}.npz"))
        bo_r, bp_r, bm_r, _, _, _ = build_b3_pergame_features(
            zr["sums_lp"], zr["sums_gap"], zr["sums_top1"], zr["sums_ord"], zr["sums_ent"], zr["cnts"],
        )
        X_1m_all[sl_r, 129:] = np.hstack([bo_r, bp_r, bm_r]).astype(np.float32)
        del zr, bo_r, bp_r, bm_r

    X_1m_te = np.hstack([Z30["Xt_v1nn"][:, :129].astype(np.float32), b3_te_feats]).astype(np.float32)
    del b3_te_feats
    log(f"B405 全 100 萬盤特徵矩陣就緒：{X_1m_all.shape} (v1=129 + B3全部手={D_b3_pg})")

    # 1) 1,000,000 盤 5 折 GPU CatBoost (HD<=1=1.0, HD>=2=0.3)
    w_1m = np.where(hd_1m_all <= 1, 1.0, 0.3).astype(np.float32)
    m01_1m = (hd_1m_all <= 1)
    lp_1m_oof = np.zeros((1000000, NR), dtype=np.float32)
    lp_1m_te  = np.zeros((N_TE_GAMES, NR), dtype=np.float32)

    torch.cuda.empty_cache()
    for k in range(5):
        tr_m = fold_1m != k
        va_m = fold_1m == k
        cb = CatBoostClassifier(
            iterations=1200, depth=6, learning_rate=0.07, l2_leaf_reg=10.0,
            loss_function="MultiClass", task_type="GPU", gpu_ram_part=0.55,
            random_seed=SEED + 40 + k, verbose=0,
        )
        cb.fit(X_1m_all[tr_m], rank_1m[tr_m], sample_weight=w_1m[tr_m])
        pva = np.clip(cb.predict_proba(X_1m_all[va_m]), 1e-6, 1.0)
        pte = np.clip(cb.predict_proba(X_1m_te), 1e-6, 1.0)
        lva = np.log(pva); lva -= lva.mean(1, keepdims=True)
        lte = np.log(pte); lte -= lte.mean(1, keepdims=True)
        lp_1m_oof[va_m] = lva.astype(np.float32)
        lp_1m_te += lte.astype(np.float32) / 5.0
        sc_01 = float(score_arr(pick(pva[m01_1m[va_m]]), rank_1m[va_m][m01_1m[va_m]]).mean())
        log(f"  B405 1M-Game Fold {k}: 1-game(HD<=1)={sc_01:.4f}")
        del cb

    sc_1m_all = float(score_arr(pick(softmax_from_lp(lp_1m_oof[m01_1m])), rank_1m[m01_1m]).mean())
    log(f"  >>> B405 全 100 萬盤 1-game(HD<=1) OOF = {sc_1m_all:.4f} (原 v3.0 約 0.4261)")

    # 抽關鍵逐盤摘要欄以建構 1M Question-Level PA_B3 (X_1m_all[idx_wr/isb/hd + key B3 cols])
    fth_raw = load_npz(FTH_NPZ)
    fth_A = np.hstack([fth_raw["own_sum"], fth_raw["own_cnt"][:, None],
                       fth_raw["opp_sum"], fth_raw["opp_cnt"][:, None]]).astype(np.float32)
    fth_to_row = {r.tobytes(): i for i, r in enumerate(fth_A)}
    fth_keys = fth_raw["key"].astype(str)
    z30_keys = np.array([fth_keys[fth_to_row[r.tobytes()]] for r in Z30["FTH"].astype(np.float32)], dtype=str)
    key_to_1m = {k: i for i, k in enumerate(key_1m)}
    sub_idx_1m = np.array([key_to_1m[k] for k in z30_keys], dtype=np.int64)
    b3_1m_sub_lp = lp_1m_oof[sub_idx_1m].astype(np.float32)
    b3_1m_te_lp  = lp_1m_te.astype(np.float32)
    del fth_raw, fth_A, fth_to_row, fth_keys

    # 用 [lp_1m_oof, expected, hd/isb, B3 own_all(38), B3 opp_all(38), B3 match(12)] 建立精簡快速 1M 題目矩陣
    v1_hd_i = v1_cols.index("hd") if "hd" in v1_cols else 0
    v1_isb_i = v1_cols.index("is_black") if "is_black" in v1_cols else 1
    d_b3_side = (D_b3_pg - 12) // 2
    g_sum_1m = np.hstack([
        lp_1m_oof,
        expected_from_lp(lp_1m_oof)[:, None],
        X_1m_all[:, [v1_hd_i, v1_isb_i]],
        X_1m_all[:, 129:129 + 38],
        X_1m_all[:, 129 + d_b3_side:129 + d_b3_side + 38],
        X_1m_all[:, -12:],
    ]).astype(np.float32)
    g_sum_te = np.hstack([
        lp_1m_te,
        expected_from_lp(lp_1m_te)[:, None],
        X_1m_te[:, [v1_hd_i, v1_isb_i]],
        X_1m_te[:, 129:129 + 38],
        X_1m_te[:, 129 + d_b3_side:129 + d_b3_side + 38],
        X_1m_te[:, -12:],
    ]).astype(np.float32)
    del X_1m_all, X_1m_te
    gc.collect()

    # 合成 Z30 465,560 題之外的非 Z30 玩家題目 (每位剩餘玩家抽 up to 15 題純非重複/低重疊題)
    z30_pids_set = set(Z30["pid"].astype(str))
    extra_idx = np.where((~np.isin(pid_1m, list(z30_pids_set))) & m01_1m)[0]
    by_pf = defaultdict(list)
    for gi_ in extra_idx:
        by_pf[(pid_1m[gi_], int(rank_1m[gi_]), int(fold_1m[gi_]))].append(gi_)

    rng_ext = np.random.default_rng(SEED + 405)
    ext_q_list, ext_y_list, ext_f_list = [], [], []
    for (ps, yr, fk), gl in by_pf.items():
        if len(gl) < 5:
            continue
        ga = np.asarray(gl, dtype=np.int64)
        for _pass in range(3):
            rng_ext.shuffle(ga)
            pos_g = 0
            while pos_g + 5 <= len(ga) and len(ext_q_list) < 60000:
                nv = int(rng_ext.choice(NS))
                if pos_g + nv > len(ga):
                    break
                ext_q_list.append(ga[pos_g:pos_g + nv])
                ext_y_list.append(yr); ext_f_list.append(fk)
                pos_g += nv

    def pool_fast_1m_q(g_mat, flat_idx, off_idx):
        nq_ = len(off_idx) - 1
        lens = np.diff(off_idx)
        idx_pad = np.zeros((nq_, MAXG), dtype=np.int64)
        vm = np.zeros((nq_, MAXG), dtype=bool)
        for ii in range(nq_):
            L = min(int(lens[ii]), MAXG)
            idx_pad[ii, :L] = flat_idx[off_idx[ii]:off_idx[ii] + L]
            vm[ii, :L] = True
        D_g = g_mat.shape[1]
        out = np.empty((nq_, 2 * D_g + 1), dtype=np.float32)
        for s in range(0, nq_, 50000):
            e = min(nq_, s + 50000)
            sub = g_mat[idx_pad[s:e]]
            mk = vm[s:e, :, None] & np.isfinite(sub)
            cnt_ = np.maximum(mk.sum(axis=1), 1.0).astype(np.float32)
            sub_z = np.where(mk, sub, 0.0)
            mu = sub_z.sum(axis=1) / cnt_
            df = np.where(mk, sub_z - mu[:, None, :], 0.0)
            sd = np.sqrt(np.maximum((df * df).sum(axis=1) / cnt_, 0.0))
            out[s:e, :D_g] = np.where(mk.any(axis=1), mu, 0.0)
            out[s:e, D_g:2 * D_g] = np.where(mk.any(axis=1), sd, 0.0)
            out[s:e, -1] = lens[s:e].astype(np.float32)
        return np.nan_to_num(out, nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32)

    X_pa_tr = pool_fast_1m_q(g_sum_1m, sub_idx_1m[qf], qo)
    X_pa_te = pool_fast_1m_q(g_sum_te, tf, to)

    if ext_q_list:
        ext_off = np.zeros(len(ext_q_list) + 1, dtype=np.int64)
        ext_off[1:] = np.cumsum([len(q_) for q_ in ext_q_list])
        ext_flat = np.concatenate(ext_q_list).astype(np.int64)
        X_pa_ext = pool_fast_1m_q(g_sum_1m, ext_flat, ext_off)
        y_pa_ext = np.asarray(ext_y_list, dtype=np.int64)
        f_pa_ext = np.asarray(ext_f_list, dtype=np.int64)
    else:
        X_pa_ext = np.zeros((0, X_pa_tr.shape[1]), dtype=np.float32)
        y_pa_ext = np.zeros(0, dtype=np.int64); f_pa_ext = np.zeros(0, dtype=np.int64)

    log(f"B405 Stage-A 題目級矩陣：{X_pa_tr.shape[1]} 欄 | Z30題={N_Q:,} + 額外玩家題={len(X_pa_ext):,}")
    pa_b3_tr = np.zeros((N_Q, NR), dtype=np.float32)
    pa_b3_te = np.zeros((N_QT, NR), dtype=np.float32)
    for k in range(5):
        mz_tr = (cvf != k); mz_va = (cvf == k)
        if len(X_pa_ext) > 0:
            me_tr = (f_pa_ext != k)
            Xk = np.vstack([X_pa_tr[mz_tr], X_pa_ext[me_tr]])
            yk = np.concatenate([y[mz_tr], y_pa_ext[me_tr]])
        else:
            Xk, yk = X_pa_tr[mz_tr], y[mz_tr]
        cb_q = CatBoostClassifier(
            iterations=900, depth=6, learning_rate=0.05, l2_leaf_reg=12.0,
            loss_function="MultiClass", task_type="GPU", gpu_ram_part=0.55,
            random_seed=SEED + 405 + k, verbose=0,
        )
        cb_q.fit(Xk, yk)
        pa_b3_tr[mz_va] = cb_q.predict_proba(X_pa_tr[mz_va]).astype(np.float32)
        pa_b3_te += cb_q.predict_proba(X_pa_te).astype(np.float32) / 5.0
        del cb_q

    eval_full(pa_b3_tr, y, nq, hd2_q_tr, label="B405 PA_B3 (vs old 0.6345)")
    save_npz_atomic(STAGEA_B405_NPZ, pa_b3_tr=pa_b3_tr, pa_b3_te=pa_b3_te,
                    b3_1m_sub_lp=b3_1m_sub_lp, b3_1m_te_lp=b3_1m_te_lp)
    del g_sum_1m, g_sum_te, lp_1m_oof, lp_1m_te, X_pa_tr, X_pa_te, X_pa_ext
    gc.collect(); torch.cuda.empty_cache()


# =============================================================================
# Stage 5: B400 全鏈整合 (fthall + Dense_HS + B3 全部手 + PA_B3)
# =============================================================================
log("\n" + "=" * 76)
log("Stage 5 (B400): 整合 fthall + Dense_HS + B3 全部手 → B410 / B420 / B430 / B440...")

# 載入輔助特徵資源 (Dense_HS 與 fthall)
dhs_z = load_npz(DHS_NPZ)
dhs_has_tr = dhs_z["has_dhs_tr"].astype(bool)
dhs_own_tr = np.where(dhs_has_tr[:, None], dhs_z["X_dhs_own_tr"].astype(np.float32), np.nan)
dhs_opp_tr = np.where(dhs_has_tr[:, None], dhs_z["X_dhs_opp_tr"].astype(np.float32), np.nan)
dhs_mat_tr = np.where(dhs_has_tr[:, None], dhs_z["X_dhs_mat_tr"].astype(np.float32), np.nan)
dhs_own_te = dhs_z["X_dhs_own_te"].astype(np.float32)
dhs_opp_te = dhs_z["X_dhs_opp_te"].astype(np.float32)
dhs_mat_te = dhs_z["X_dhs_mat_te"].astype(np.float32)
dhs_own_cols = [str(c) for c in dhs_z["own_cols"]]
dhs_opp_cols = [str(c) for c in dhs_z["opp_cols"]]
dhs_mat_cols = [str(c) for c in dhs_z["mat_cols"]]
del dhs_z

fth_raw = load_npz(FTH_NPZ)
fth_A = np.hstack([fth_raw["own_sum"], fth_raw["own_cnt"][:, None],
                   fth_raw["opp_sum"], fth_raw["opp_cnt"][:, None]]).astype(np.float32)
FTH_TO_IDX = {r.tobytes(): i for i, r in enumerate(fth_A)}
fth_keys = fth_raw["key"].astype(str)
fthall_tr = load_npz(FTHALL_TR)
fthall_te = load_npz(FTHALL_TE)
fa_keys = fthall_tr["key"].astype(str)
if len(fth_keys) == len(fa_keys) and np.array_equal(fth_keys, fa_keys):
    FTH_ROW_TO_FA = np.arange(len(fth_keys), dtype=np.int64)
else:
    _km = {k: i for i, k in enumerate(fa_keys)}
    FTH_ROW_TO_FA = np.array([_km.get(k, -1) for k in fth_keys], dtype=np.int64)
raw_rows_v30 = np.array([FTH_TO_IDX.get(r.tobytes(), -1) for r in Z30["FTH"].astype(np.float32)], dtype=np.int64)
fa_idx_v30 = np.where(raw_rows_v30 >= 0, FTH_ROW_TO_FA[np.maximum(raw_rows_v30, 0)], -1)
fa_sums_v30 = np.zeros((2, 4, N_G, NR), dtype=np.float32); fa_cnts_v30 = np.zeros((2, 4, N_G), dtype=np.float32)
_mok = fa_idx_v30 >= 0
fa_sums_v30[:, :, _mok, :] = fthall_tr["sums"].astype(np.float32)[:, :, fa_idx_v30[_mok], :]
fa_cnts_v30[:, :, _mok]    = fthall_tr["cnts"].astype(np.float32)[:, :, fa_idx_v30[_mok]]
fa_sums_te = fthall_te["sums"].astype(np.float32); fa_cnts_te = fthall_te["cnts"].astype(np.float32)
del fth_raw, fth_A, fthall_tr, fthall_te

def fthall_96_48(sums, cnts):
    ar = np.arange(NR, dtype=np.float32)[None, :]
    b96, n48 = [], []
    e1 = np.full((2, 4, sums.shape[2]), np.nan, dtype=np.float32)
    e3 = np.full((2, 4, sums.shape[2]), np.nan, dtype=np.float32)
    e8 = np.full((2, 4, sums.shape[2]), np.nan, dtype=np.float32)
    s3 = np.full((2, 4, sums.shape[2]), np.nan, dtype=np.float32)
    ma = np.full((2, 4, sums.shape[2], NR), np.nan, dtype=np.float32)
    c48 = []
    for sd, sn in [(0, "own"), (1, "opp")]:
        for sg, gn in [(0, "all"), (1, "op"), (2, "mid"), (3, "end")]:
            c = cnts[sd, sg]; ok = c > 0; cs = np.maximum(c, 1.0)
            m = sums[sd, sg] / cs[:, None]; m -= m.mean(1, keepdims=True)
            mc = np.where(ok[:, None], m, 0.0)
            ma[sd, sg] = np.where(ok[:, None], m, np.nan)
            for T_, tgt_ in [(1.0, e1), (3.0, e3), (8.0, e8)]:
                z = (mc * cs[:, None]) / T_; z -= z.max(1, keepdims=True)
                p = np.exp(z); p /= np.maximum(p.sum(1, keepdims=True), 1e-12)
                ex = (p * ar).sum(1)
                tgt_[sd, sg] = np.where(ok, ex, np.nan)
                if T_ == 3.0:
                    s3[sd, sg] = np.where(ok, np.sqrt(np.maximum((p * ((ar - ex[:, None]) ** 2)).sum(1), 0.0)), np.nan)
            b96 += [ma[sd, sg], e1[sd, sg][:, None], np.log1p(c)[:, None]]
            c48 += [e3[sd, sg], e8[sd, sg], s3[sd, sg]]
            n48 += [f"faB_{sn}_{gn}_e3", f"faB_{sn}_{gn}_e8", f"faB_{sn}_{gn}_s3"]
    for sd, sn in [(0, "own"), (1, "opp")]:
        c48 += [e3[sd, 2] - e3[sd, 1], e3[sd, 3] - e3[sd, 2], e3[sd, 3] - e3[sd, 1],
                e1[sd, 2] - e1[sd, 1], e1[sd, 3] - e1[sd, 2], e1[sd, 3] - e1[sd, 1]]
        n48 += [f"faB_{sn}_d_mo3", f"faB_{sn}_d_em3", f"faB_{sn}_d_eo3", f"faB_{sn}_d_mo1", f"faB_{sn}_d_em1", f"faB_{sn}_d_eo1"]
    for sg, gn in [(0, "all"), (1, "op"), (2, "mid"), (3, "end")]:
        bk = (cnts[0, sg] > 0) & (cnts[1, sg] > 0)
        mo = np.where(bk[:, None], ma[0, sg], 0.0); mp = np.where(bk[:, None], ma[1, sg], 0.0)
        no = np.sqrt((mo * mo).sum(1)); np_ = np.sqrt((mp * mp).sum(1))
        c48 += [np.where(bk, e3[1, sg] - e3[0, sg], np.nan),
                np.where(bk, np.abs(mp - mo).sum(1), np.nan),
                np.where(bk, (mo * mp).sum(1) / np.maximum(no * np_, 1e-6), np.nan)]
        n48 += [f"faB_diff_{gn}_e3", f"faB_l1_{gn}", f"faB_cos_{gn}"]
    return np.hstack(b96).astype(np.float32), np.stack(c48, axis=1).astype(np.float32), n48

fa96_tr, fa48_tr, fa48_names = fthall_96_48(fa_sums_v30, fa_cnts_v30)
fa96_te, fa48_te, _          = fthall_96_48(fa_sums_te, fa_cnts_te)

b3_o_tr, b3_p_tr, b3_m_tr, b3_on, b3_pn, b3_mn = build_b3_pergame_features(sub_lp, sub_gap, sub_top1, sub_ord, sub_ent, sub_cnt)
b3_o_te, b3_p_te, b3_m_te, _, _, _             = build_b3_pergame_features(b3_te_lp, b3_te_gap, b3_te_t1, b3_te_ord, b3_te_ent, b3_te_cnt)

def build_b4_pergame(Z_cur, test=False):
    p = "t" if test else ""
    Xv = Z_cur["Xt_v1nn" if test else "X_v1nn"].astype(np.float32)
    KG = Z_cur["KGt" if test else "KG"].astype(np.float32)
    HSs, HSc = Z_cur[f"HS{p}_sum" if test else "HS_sum"].astype(np.float32), Z_cur[f"HS{p}_cnt" if test else "HS_cnt"].astype(np.float32)
    OSs, OSc = Z_cur[f"OS{p}_sum" if test else "OS_sum"].astype(np.float32), Z_cur[f"OS{p}_cnt" if test else "OS_cnt"].astype(np.float32)
    SE = Z_cur["SEt" if test else "SE"].astype(np.float32)
    FTH, FTO = Z_cur["FTHt" if test else "FTH"].astype(np.float32), Z_cur["FTOt" if test else "FTO"].astype(np.float32)

    cols_v1nn = [str(c) for c in Z_cur["cols_v1nn"]]
    if len(cols_v1nn) != Xv.shape[1]:
        cols_v1nn = list(v30_cols_v1nn[:129]) + [f"nn_u_{i}" for i in range(Xv.shape[1] - 129)]
    cols_kg = list(v30_cols_kg)

    own_b, opp_b, mat_b = [], [], []
    own_n, opp_n, mat_n = [], [], []
    v1o, v1p, v1m = [], [], []
    for i, nm in enumerate(cols_v1nn):
        nl = nm.lower()
        if nl.startswith("t_") or nl.startswith("nb_t") or ("_t_" in nl) or nl.endswith("_t") or nl.startswith("nn_t"): v1o.append(i)
        elif nl.startswith("o_") or nl.startswith("nb_o") or ("_o_" in nl) or nl.endswith("_o") or nl.startswith("nn_o"): v1p.append(i)
        else: v1m.append(i)
    own_b.append(Xv[:, v1o]); own_n += [cols_v1nn[i] for i in v1o]
    opp_b.append(Xv[:, v1p]); opp_n += [cols_v1nn[i] for i in v1p]
    mat_b.append(Xv[:, v1m]); mat_n += [cols_v1nn[i] for i in v1m]

    kgo, kgp, kgm = [], [], []
    for i, nm in enumerate(cols_kg):
        if nm in ("kg_final_wr_t", "kg_final_sl_t"): kgm.append(i)
        elif "_o_" in nm or nm.startswith("kg_o"): kgp.append(i)
        else: kgo.append(i)
    own_b.append(KG[:, kgo]); own_n += [cols_kg[i] for i in kgo]
    opp_b.append(KG[:, kgp]); opp_n += [cols_kg[i] for i in kgp]
    mat_b.append(KG[:, kgm]); mat_n += [cols_kg[i] for i in kgm]

    hs = HSs / np.maximum(HSc, 1.0)[:, None]; hs -= hs.mean(1, keepdims=True)
    os_ = OSs / np.maximum(OSc, 1.0)[:, None]; os_ -= os_.mean(1, keepdims=True)
    own_b += [hs, np.log1p(HSc)[:, None]]; own_n += [f"hs_{i}" for i in range(6)] + ["hs_n"]
    opp_b += [os_, np.log1p(OSc)[:, None]]; opp_n += [f"hso_{i}" for i in range(4)] + ["hso_n"]

    se = SE.reshape(len(SE), 2, 11); se_own, se_opp = [], []
    for m in range(2):
        x = se[:, m]; n_ = np.maximum(x[:, 4], 1.0); mu = x[:, 0] / n_
        se_own += [mu, np.sqrt(np.maximum(x[:, 1] / n_ - mu * mu, 0.0)), x[:, 2] / np.maximum(x[:, 3], 1e-6),
                   x[:, 5] / np.maximum(x[:, 6], 1.0), x[:, 7] / np.maximum(x[:, 8], 1.0)]
        se_opp += [x[:, 9] / np.maximum(x[:, 10], 1.0)]
    own_b.append(np.stack(se_own, 1)); own_n += [f"se_own_{i}" for i in range(len(se_own))]
    opp_b.append(np.stack(se_opp, 1)); opp_n += [f"se_opp_{i}" for i in range(len(se_opp))]

    ar = np.arange(NR, dtype=np.float32)[None, :]
    def ex_soft(L, c):
        z = L * np.maximum(c, 1.0)[:, None]; z -= z.max(1, keepdims=True)
        pp = np.exp(z); pp /= np.maximum(pp.sum(1, keepdims=True), 1e-12)
        return (pp * ar).sum(1)

    fth_eo = fth_ep = fto_ep = None
    for nm, A in [("fth", FTH), ("fto", FTO)]:
        own = A[:, :NR] / np.maximum(A[:, NR], 1.0)[:, None]; opp = A[:, NR + 1:2 * NR + 1] / np.maximum(A[:, 2 * NR + 1], 1.0)[:, None]
        own -= own.mean(1, keepdims=True); opp -= opp.mean(1, keepdims=True)
        eo = ex_soft(own, A[:, NR]); ep = ex_soft(opp, A[:, 2 * NR + 1])
        own_b.append(np.hstack([own, eo[:, None]])); own_n += [f"{nm}_own{r}" for r in range(NR)] + [f"{nm}_eown"]
        opp_b.append(np.hstack([opp, ep[:, None]])); opp_n += [f"{nm}_opp{r}" for r in range(NR)] + [f"{nm}_eopp"]
        if nm == "fth": fth_eo, fth_ep = eo, ep
        else: fto_ep = ep

    f96 = fa96_te if test else fa96_tr; f48 = fa48_te if test else fa48_tr
    own_b.append(f96[:, :48]); own_n += [f"fa96_o_{i}" for i in range(48)]
    opp_b.append(f96[:, 48:]); opp_n += [f"fa96_p_{i}" for i in range(48)]
    own_b.append(np.hstack([f48[:, :12], f48[:, 24:30]])); own_n += fa48_names[:12] + fa48_names[24:30]
    opp_b.append(np.hstack([f48[:, 12:24], f48[:, 30:36]])); opp_n += fa48_names[12:24] + fa48_names[30:36]
    mat_b.append(f48[:, 36:]); mat_n += fa48_names[36:]

    own_b.append(dhs_own_te if test else dhs_own_tr); own_n += dhs_own_cols
    opp_b.append(dhs_opp_te if test else dhs_opp_tr); opp_n += dhs_opp_cols
    mat_b.append(dhs_mat_te if test else dhs_mat_tr); mat_n += dhs_mat_cols

    # 加入 B3 全部手自訓網路特徵！
    own_b.append(b3_o_te if test else b3_o_tr); own_n += b3_on
    opp_b.append(b3_p_te if test else b3_p_tr); opp_n += b3_pn
    mat_b.append(b3_m_te if test else b3_m_tr); mat_n += b3_mn

    # 配對交互 (含 fthall 與 B3 全部手)
    wr_ = wr_te if test else wr_tr; sl_ = sl_te if test else sl_tr
    hd_ = (hd_te if test else hd_tr).astype(np.float32); isb_ = (isb_te if test else isb_tr).astype(np.float32)
    hs_sgn = (2.0 * isb_ - 1.0) * hd_
    b3_o_e3 = (b3_o_te if test else b3_o_tr)[:, 31]
    b3_p_e3 = (b3_p_te if test else b3_p_tr)[:, 31]
    b3_o_ord = (b3_o_te if test else b3_o_tr)[:, 33]
    b3_p_ord = (b3_p_te if test else b3_p_tr)[:, 33]

    opp_strs = [fth_ep, fto_ep, se_opp[0], se_opp[1], f96[:, 58], f48[:, 12], b3_p_e3, b3_p_ord]
    own_strs = [fth_eo, se_own[0], f96[:, 10], f48[:, 0], b3_o_e3, b3_o_ord]
    inter, inter_n = [], []
    for rnm, rval in [("wr", wr_ - 0.5), ("sl", np.tanh(sl_ / 20.0))]:
        for oi, ov in enumerate(opp_strs): inter.append(ov * rval); inter_n.append(f"int_opp{oi}_{rnm}")
        for oi, ov in enumerate(own_strs): inter.append(ov * rval); inter_n.append(f"int_own{oi}_{rnm}")
    inter += [hs_sgn, (wr_ - 0.5) * hs_sgn, fth_ep - fth_eo, fto_ep - fth_eo,
              f96[:, 58] - f96[:, 10], f48[:, 12] - f48[:, 0], b3_p_e3 - b3_o_e3, b3_p_ord - b3_o_ord,
              np.where(hd_ == 1, 1.0, 0.0), np.where(hd_ >= 2, 1.0, 0.0)]
    inter_n += ["hs_sgn", "wr_hs_sgn", "diff_fth", "diff_fto", "diff_fa", "diff_fa3", "diff_b3", "diff_b3_ord", "is_hd1", "is_hd2"]
    for oi, ov in enumerate(opp_strs): inter.append(ov * hs_sgn); inter_n.append(f"int_opp{oi}_hs")
    mat_b.append(np.stack(inter, 1)); mat_n += inter_n

    return np.hstack(own_b).astype(np.float32), np.hstack(opp_b).astype(np.float32), np.hstack(mat_b).astype(np.float32), own_n, opp_n, mat_n


def fast_question_stats(flat_idx, off_idx, n_q, mat_list, sum_scalars):
    """極速純向量化題內 mean / std + 排序插值 q25/q75/trimmed mean (取代龜速 np.nanpercentile)。"""
    nq_ = len(off_idx) - 1
    assert nq_ == n_q
    lens = np.diff(off_idx)
    idx_pad = np.zeros((nq_, MAXG), dtype=np.int64)
    vm = np.zeros((nq_, MAXG), dtype=bool)
    for k in range(nq_):
        L = min(int(lens[k]), MAXG)
        idx_pad[k, :L] = flat_idx[off_idx[k]:off_idx[k] + L]
        vm[k, :L] = True

    d_tot = sum(m.shape[1] for m in mat_list)
    d_sc = sum_scalars.shape[1]
    out_m = np.zeros((nq_, 2 * d_tot + 3 * d_sc), dtype=np.float32)

    chunk = 50000
    for s in range(0, nq_, chunk):
        e = min(nq_, s + chunk)
        ip = idx_pad[s:e]; mk = vm[s:e]; mk_f = mk[:, :, None]
        col_ptr = 0
        for mat in mat_list:
            sub = mat[ip]
            vf = mk_f & np.isfinite(sub)
            cf = np.maximum(vf.sum(axis=1), 1.0).astype(np.float32)
            sz = np.where(vf, sub, 0.0)
            mu = sz.sum(axis=1) / cf
            dz = np.where(vf, sz - mu[:, None, :], 0.0)
            sd = np.sqrt(np.maximum((dz * dz).sum(axis=1) / cf, 0.0))
            dm = mat.shape[1]
            any_v = vf.any(axis=1)
            out_m[s:e, col_ptr:col_ptr + dm] = np.where(any_v, mu, np.nan)
            out_m[s:e, col_ptr + dm:col_ptr + 2 * dm] = np.where(any_v, sd, np.nan)
            col_ptr += 2 * dm

        sc_sub = sum_scalars[ip]
        sc_ok = mk_f & np.isfinite(sc_sub)
        sc_cnt = sc_ok.sum(axis=1)  # (C, d_sc)
        sc_for_sort = np.where(sc_ok, sc_sub, np.inf)
        sc_sorted = np.sort(sc_for_sort, axis=1)
        sc_clean = np.where(np.isfinite(sc_sorted), sc_sorted, 0.0)

        def get_q(q_val):
            idx_f = q_val * np.maximum(sc_cnt - 1, 0).astype(np.float32)
            lo_i = np.floor(idx_f).astype(np.int64)[:, None, :]
            hi_i = np.ceil(idx_f).astype(np.int64)[:, None, :]
            fr = idx_f - lo_i[:, 0, :]
            v_lo = np.take_along_axis(sc_clean, lo_i, axis=1)[:, 0, :]
            v_hi = np.take_along_axis(sc_clean, hi_i, axis=1)[:, 0, :]
            return np.where(sc_cnt > 0, v_lo * (1.0 - fr) + v_hi * fr, 0.0)

        q25 = get_q(0.25); q75 = get_q(0.75)
        s_sum = np.where(sc_ok, sc_sub, 0.0).sum(axis=1)
        s_min = np.where(sc_ok, sc_sub, np.inf).min(axis=1)
        s_max = np.where(sc_ok, sc_sub, -np.inf).max(axis=1)
        s_mu = np.where(sc_cnt > 0, s_sum / np.maximum(sc_cnt, 1), 0.0)
        tmean = np.where(sc_cnt >= 5, (s_sum - s_min - s_max) / np.maximum(sc_cnt - 2.0, 1.0), s_mu)
        out_m[s:e, col_ptr:col_ptr + d_sc] = q25
        out_m[s:e, col_ptr + d_sc:col_ptr + 2 * d_sc] = q75
        out_m[s:e, col_ptr + 2 * d_sc:col_ptr + 3 * d_sc] = tmean

    return np.nan_to_num(out_m, nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32)


def compute_dual_move_weighted_q(fa_s, fa_c, b3_lp, b3_gap, b3_t1, b3_ord, b3_c, flat_idx, off_idx, n_q):
    """同時計算 fthall + B3 全部手之精準手數加權題目向量。"""
    ar = np.arange(NR, dtype=np.float32)[None, :]
    blocks, names = [], []

    for src_tag, src_s, src_c in [("fa", fa_s, fa_c), ("b3", b3_lp, b3_c)]:
        e_map = {}
        for sd, sn in [(0, "own"), (1, "opp")]:
            for sg, gn in [(0, "all"), (1, "op"), (2, "mid"), (3, "end")]:
                qs = np.add.reduceat(src_s[sd, sg, flat_idx], off_idx[:-1], axis=0).astype(np.float64)
                qc = np.add.reduceat(src_c[sd, sg, flat_idx], off_idx[:-1], axis=0).astype(np.float64)
                ok = qc > 0; cs = np.maximum(qc, 1.0)
                qm = qs / cs[:, None]; qm -= qm.mean(1, keepdims=True); qm[~ok] = 0.0
                es = {}
                for T_ in (5.0, 20.0, 60.0):
                    z = (qm * cs[:, None]) / T_; z -= z.max(1, keepdims=True)
                    p = np.exp(z); p /= np.maximum(p.sum(1, keepdims=True), 1e-12)
                    es[T_] = np.where(ok, (p * ar).sum(1), np.nan).astype(np.float32)
                e_map[(sd, sg)] = es
                if sg == 0:
                    blocks.append(qm.astype(np.float32)); names += [f"qmw_{src_tag}_{sn}_lp{r}" for r in range(NR)]
                    blocks.append(np.stack([es[5.0], es[20.0], es[60.0], np.log1p(qc).astype(np.float32)], axis=1))
                    names += [f"qmw_{src_tag}_{sn}_e5", f"qmw_{src_tag}_{sn}_e20", f"qmw_{src_tag}_{sn}_e60", f"qmw_{src_tag}_{sn}_cnt"]
                else:
                    blocks.append(np.stack([es[20.0], es[60.0], np.log1p(qc).astype(np.float32)], axis=1))
                    names += [f"qmw_{src_tag}_{sn}_e20", f"qmw_{src_tag}_{sn}_e60", f"qmw_{src_tag}_{sn}_cnt"]

                if src_tag == "b3" and sg == 0:
                    qg = np.add.reduceat(b3_gap[sd, 0, flat_idx], off_idx[:-1], axis=0).astype(np.float32) / cs[:, None]
                    qt = np.add.reduceat(b3_t1[sd, 0, flat_idx], off_idx[:-1], axis=0).astype(np.float32) / cs[:, None]
                    qo_p = np.add.reduceat(b3_ord[sd, 0, flat_idx], off_idx[:-1], axis=0).astype(np.float32) / cs[:, None]
                    blocks += [qg, qt, qo_p]
                    names += ([f"qmw_b3_{sn}_gap{r}" for r in range(NR)]
                              + [f"qmw_b3_{sn}_t1r{r}" for r in range(NR)]
                              + [f"qmw_b3_{sn}_ord{r}" for r in range(NR - 1)])

        dblks = []
        for sd, sn in [(0, "own"), (1, "opp")]:
            dblks += [e_map[(sd, 2)][20.0] - e_map[(sd, 1)][20.0],
                      e_map[(sd, 3)][20.0] - e_map[(sd, 2)][20.0],
                      e_map[(sd, 3)][20.0] - e_map[(sd, 1)][20.0]]
            names += [f"qmw_{src_tag}_{sn}_dmo", f"qmw_{src_tag}_{sn}_dem", f"qmw_{src_tag}_{sn}_deo"]
        for sg, gn in [(0, "all"), (1, "op"), (2, "mid"), (3, "end")]:
            dblks.append(e_map[(1, sg)][20.0] - e_map[(0, sg)][20.0])
            names.append(f"qmw_{src_tag}_diff_{gn}")
        blocks.append(np.stack(dblks, axis=1).astype(np.float32))

    return np.nan_to_num(np.hstack(blocks), nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32), names


# ---------- Stage 5.1: B410 ----------
log("\n" + "-" * 60)
log("Step B410: 逐盤雙分類器 + 雙源手數加權貝氏/BT v4...")

if os.path.exists(B410_BAYES_NPZ) and os.path.exists(B410_PG_NPZ):
    z410b = load_npz(B410_BAYES_NPZ); z410p = load_npz(B410_PG_NPZ)
    oof_b410 = z410b["oof"].astype(np.float32); P_b410 = z410b["P"].astype(np.float32)
    BQ_v4_tr = z410b["BQ_v4_tr"].astype(np.float32); BQ_v4_te = z410b["BQ_v4_te"].astype(np.float32)
    qmw_tr = z410b["qmw_tr"].astype(np.float32); qmw_te = z410b["qmw_te"].astype(np.float32)
    qmw_cols = [str(c) for c in z410b["qmw_cols"]]
    lr_pg_oof = {"own": z410p["lr_own_oof"], "opp": z410p["lr_opp_oof"], "joint": z410p["lr_jnt_oof"]}
    lr_pg_te  = {"own": z410p["lr_own_te"],  "opp": z410p["lr_opp_te"],  "joint": z410p["lr_jnt_te"]}
    cb_pg_oof = {"own": z410p["cb_own_oof"], "opp": z410p["cb_opp_oof"], "joint": z410p["cb_jnt_oof"]}
    cb_pg_te  = {"own": z410p["cb_own_te"],  "opp": z410p["cb_opp_te"],  "joint": z410p["cb_jnt_te"]}
    eval_full(oof_b410, y, nq, hd2_q_tr, label="B410 Cached Bayes/BT v4")
    del z410b, z410p
else:
    Xo_30, Xp_30, Xm_30, _, _, _ = build_b4_pergame(Z30, test=False)
    Xo_te, Xp_te, Xm_te, _, _, _ = build_b4_pergame(Z30, test=True)
    Xj_30 = np.hstack([Xo_30, Xp_30, Xm_30]).astype(np.float32)
    Xj_te = np.hstack([Xo_te, Xp_te, Xm_te]).astype(np.float32)
    log(f"B410 v30 逐盤總維度：Own={Xo_30.shape[1]}, Opp={Xp_30.shape[1]}, Match={Xm_30.shape[1]} (Joint={Xj_30.shape[1]})")

    w_g_b4 = np.where(hd_tr <= 1, 1.0, 0.4).astype(np.float32)
    lr_pg_oof, lr_pg_te = {}, {}
    for sn, Xtr_s, Xte_s in [("own", Xo_30, Xo_te), ("opp", Xp_30, Xp_te), ("joint", Xj_30, Xj_te)]:
        oo = np.zeros((N_G, NR), dtype=np.float32); te = np.zeros((N_TE_GAMES, NR), dtype=np.float32)
        for k in range(5):
            tr = g_in_q & (g_cvf != k); va = (g_cvf == k)
            med, sc = fit_norm(Xtr_s[tr & m_g01])
            clf = LogisticRegression(C=0.15, max_iter=250, tol=1e-3, solver="lbfgs")
            clf.fit(apply_norm_f32(Xtr_s[tr], med, sc), g_y[tr], sample_weight=w_g_b4[tr])
            lva = clf.predict_log_proba(apply_norm_f32(Xtr_s[va], med, sc)); lva -= lva.mean(1, keepdims=True)
            lte = clf.predict_log_proba(apply_norm_f32(Xte_s, med, sc));     lte -= lte.mean(1, keepdims=True)
            oo[va] = lva.astype(np.float32); te += lte.astype(np.float32) / 5.0
        lr_pg_oof[sn] = oo; lr_pg_te[sn] = te
        log(f"  B410 線性逐盤 {sn:5s}: 1-game(HD<=1)={score_arr(pick(softmax_from_lp(oo[m_g01 & g_in_q])), g_y[m_g01 & g_in_q]).mean():.4f}")

    cb_pg_oof, cb_pg_te = {}, {}
    torch.cuda.empty_cache()
    for sn, Xtr_s, Xte_s in [("own", Xo_30, Xo_te), ("opp", Xp_30, Xp_te), ("joint", Xj_30, Xj_te)]:
        oo = np.zeros((N_G, NR), dtype=np.float32); te = np.zeros((N_TE_GAMES, NR), dtype=np.float32)
        for k in range(5):
            tr = g_in_q & (g_cvf != k); va = (g_cvf == k)
            cb = CatBoostClassifier(iterations=1200, depth=6, learning_rate=0.07, l2_leaf_reg=10.0,
                                    loss_function="MultiClass", task_type="GPU", gpu_ram_part=0.55, random_seed=SEED + k, verbose=0)
            cb.fit(Xtr_s[tr], g_y[tr], sample_weight=w_g_b4[tr])
            pva = np.clip(cb.predict_proba(Xtr_s[va]), 1e-6, 1.0); pte = np.clip(cb.predict_proba(Xte_s), 1e-6, 1.0)
            lva = np.log(pva); lva -= lva.mean(1, keepdims=True); lte = np.log(pte); lte -= lte.mean(1, keepdims=True)
            oo[va] = lva.astype(np.float32); te += lte.astype(np.float32) / 5.0
            del cb
        cb_pg_oof[sn] = oo; cb_pg_te[sn] = te
        log(f"  B410 GPU CatBoost 逐盤 {sn:5s}: 1-game(HD<=1)={score_arr(pick(softmax_from_lp(oo[m_g01 & g_in_q])), g_y[m_g01 & g_in_q]).mean():.4f}")

    del Xo_30, Xp_30, Xm_30, Xj_30, Xo_te, Xp_te, Xm_te, Xj_te
    gc.collect(); torch.cuda.empty_cache()

    qmw_tr, qmw_cols = compute_dual_move_weighted_q(fa_sums_v30, fa_cnts_v30, sub_lp, sub_gap, sub_top1, sub_ord, sub_cnt, qf, qo, N_Q)
    qmw_te, _        = compute_dual_move_weighted_q(fa_sums_te, fa_cnts_te, b3_te_lp, b3_te_gap, b3_te_t1, b3_te_ord, b3_te_cnt, tf, to, N_QT)

    def build_b410_mat(flat_idx, off_idx, n_q, qmw_m, lro, lrp, lrj, l1m, pa_b3_m, hd_g, wr_g, sl_g, isb_g, n_vals):
        s_o = expected_from_lp(lro); s_p = expected_from_lp(lrp); s_j = expected_from_lp(lrj); s_1m = expected_from_lp(l1m)
        wrs = np.where(np.isfinite(wr_g), wr_g, 0.5).astype(np.float32)
        sls = np.tanh(np.where(np.isfinite(sl_g), sl_g, 0.0) / 20.0).astype(np.float32)
        hsg = ((2.0 * isb_g - 1.0) * hd_g).astype(np.float32)
        bt = s_p + 0.60 * (wrs - 0.5) + 0.45 * sls - 0.55 * hsg
        sc = np.stack([s_o, s_p, s_j, s_1m, bt, wrs, sls, hsg, (hd_g == 1).astype(np.float32), (hd_g >= 2).astype(np.float32)], axis=1)
        agg = fast_question_stats(flat_idx, off_idx, n_q, [lro, lrp, lrj, l1m], sc)
        sq = np.sqrt(np.maximum(n_vals, 1.0)).astype(np.float32)[:, None]
        lp_pa3 = np.log(np.clip(pa_b3_m, 1e-6, 1.0)) / 5.0
        oh_n = np.stack([(n_vals == k) for k in NS], axis=1).astype(np.float32)
        return np.hstack([qmw_m, agg[:, :NR] * sq, agg[:, NR:2*NR] * sq, agg[:, 2*NR:3*NR] * sq, agg[:, 3*NR:4*NR] * sq,
                          lp_pa3, agg, oh_n]).astype(np.float32)

    X_b410_tr = build_b410_mat(qf, qo, N_Q, qmw_tr, lr_pg_oof["own"], lr_pg_oof["opp"], lr_pg_oof["joint"], b3_1m_sub_lp,
                               pa_b3_tr, hd_tr, wr_tr, sl_tr, isb_tr, nq)
    X_b410_te = build_b410_mat(tf, to, N_QT, qmw_te, lr_pg_te["own"], lr_pg_te["opp"], lr_pg_te["joint"], b3_1m_te_lp,
                               pa_b3_te, hd_te, wr_te, sl_te, isb_te, nt)

    oof_b410 = np.zeros((N_Q, NR), dtype=np.float32)
    P_b410   = np.zeros((N_QT, NR), dtype=np.float32)
    for k in range(5):
        tr = (cvf != k); va = (cvf == k)
        med, sc = fit_norm(X_b410_tr[tr & (~hd2_q_tr)])
        Ztr = apply_norm_f32(X_b410_tr[tr], med, sc, clip=8.0)
        Zva = apply_norm_f32(X_b410_tr[va], med, sc, clip=8.0)
        Zte = apply_norm_f32(X_b410_te, med, sc, clip=8.0)
        w_q4 = np.where(hd2_q_tr[tr], 0.35, 1.0).astype(np.float32)

        clf_mc = LogisticRegression(C=0.20, max_iter=350, tol=1e-3, solver="lbfgs")
        clf_mc.fit(Ztr, y[tr], sample_weight=w_q4)
        q_va = np.zeros((va.sum(), NR - 1), dtype=np.float32); q_te = np.zeros((N_QT, NR - 1), dtype=np.float32)
        for rt in range(NR - 1):
            co = LogisticRegression(C=0.15, max_iter=250, tol=1e-3, solver="lbfgs")
            co.fit(Ztr, (y[tr] > rt).astype(np.int64), sample_weight=w_q4)
            q_va[:, rt] = co.predict_proba(Zva)[:, 1]; q_te[:, rt] = co.predict_proba(Zte)[:, 1]
        oof_b410[va] = 0.55 * clf_mc.predict_proba(Zva).astype(np.float32) + 0.45 * cum_to_probs(q_va)
        P_b410 += (0.55 * clf_mc.predict_proba(Zte).astype(np.float32) + 0.45 * cum_to_probs(q_te)) / 5.0

    eval_full(oof_b410, y, nq, hd2_q_tr, label="B410 Bayes/BT v4")

    def build_bq_v4(p_b4, qmw_m, flat_idx, off_idx, n_q):
        lp_b4 = np.log(np.clip(p_b4, 1e-6, 1.0)) / 5.0
        ex_b4 = ((p_b4 * np.arange(NR, dtype=np.float32)[None, :]).sum(1, keepdims=True)) / 9.0
        pick_q = [i for i, nm in enumerate(qmw_cols) if ("_lp" in nm) or nm.endswith("_e20") or nm.endswith("_cnt") or ("_d" in nm) or ("_diff_" in nm)]
        wrs = np.where(np.isfinite(wr_tr if n_q == N_Q else wr_te), wr_tr if n_q == N_Q else wr_te, 0.5)
        sls = np.tanh(np.where(np.isfinite(sl_tr if n_q == N_Q else sl_te), sl_tr if n_q == N_Q else sl_te, 0.0) / 20.0)
        hds = hd_tr if n_q == N_Q else hd_te
        qcnt = np.diff(off_idx).astype(np.float32)
        return np.hstack([
            lp_b4, ex_b4, qmw_m[:, pick_q],
            np.stack([np.add.reduceat((hds[flat_idx] == 1).astype(np.float32), off_idx[:-1]) / qcnt,
                      np.add.reduceat(wrs[flat_idx].astype(np.float32), off_idx[:-1]) / qcnt,
                      np.add.reduceat(sls[flat_idx].astype(np.float32), off_idx[:-1]) / qcnt], axis=1),
        ]).astype(np.float32)

    BQ_v4_tr = build_bq_v4(oof_b410, qmw_tr, qf, qo, N_Q)
    BQ_v4_te = build_bq_v4(P_b410, qmw_te, tf, to, N_QT)
    log(f"BQ_v4 零樹洩漏題目背景維度 = {BQ_v4_tr.shape[1]}")

    save_npz_atomic(B410_BAYES_NPZ, oof=oof_b410, P=P_b410, BQ_v4_tr=BQ_v4_tr, BQ_v4_te=BQ_v4_te,
                    qmw_tr=qmw_tr, qmw_te=qmw_te, qmw_cols=np.array(qmw_cols),
                    y=y, n=nq, cvf=cvf, question_id=qid, hd2_q_tr=hd2_q_tr)
    save_npz_atomic(B410_PG_NPZ,
                    lr_own_oof=lr_pg_oof["own"], lr_opp_oof=lr_pg_oof["opp"], lr_jnt_oof=lr_pg_oof["joint"],
                    lr_own_te=lr_pg_te["own"],   lr_opp_te=lr_pg_te["opp"],   lr_jnt_te=lr_pg_te["joint"],
                    cb_own_oof=cb_pg_oof["own"], cb_opp_oof=cb_pg_oof["opp"], cb_jnt_oof=cb_pg_oof["joint"],
                    cb_own_te=cb_pg_te["own"],   cb_opp_te=cb_pg_te["opp"],   cb_jnt_te=cb_pg_te["joint"])
    del X_b410_tr, X_b410_te


# ---------- Stage 5.2: B420 (6 異質 GPU-Resident MIL × 3 資料 × 3 種子 = 54 模型) ----------
log("\n" + "-" * 60)
log("Step B420: 訓練 54 個 GPU-Resident 異質 MIL (含 fthall + B3 全部手 + PA_B3 + HD<=1 加權)...")

B420_ARCHS = ["DualStreamMIL_B4", "DualStreamHD01_B4", "DualFiLMMIL_B4", "CrossGatedDual_B4", "ResFusedMIL_B4", "MoveWeightedE1_B4"]
B420_EPOCHS = {a: (1 if a == "MoveWeightedE1_B4" else 2) for a in B420_ARCHS}


class B4MILNet(nn.Module):
    def __init__(self, arch, d_all, idx_own, idx_opp, d_pa, d_bq):
        super().__init__()
        self.arch = arch
        self.register_buffer("idx_own", torch.tensor(idx_own, dtype=torch.long))
        self.register_buffer("idx_opp", torch.tensor(idx_opp, dtype=torch.long))
        self.bq_bot = nn.Sequential(nn.Dropout(0.10), nn.Linear(d_bq, 32), nn.GELU())
        cdim = d_pa + 32

        if arch in ("DualStreamMIL_B4", "DualStreamHD01_B4"):
            h = 96
            self.enc_own = nn.Sequential(nn.Dropout(0.15), nn.Linear(len(idx_own), h * 2), nn.GELU(), nn.Dropout(0.30), nn.Linear(h * 2, h), nn.GELU())
            self.enc_opp = nn.Sequential(nn.Dropout(0.15), nn.Linear(len(idx_opp), h * 2), nn.GELU(), nn.Dropout(0.30), nn.Linear(h * 2, h), nn.GELU())
            self.head = nn.Sequential(nn.Linear((h * 2) * 3 + cdim, 256), nn.GELU(), nn.Dropout(0.30), nn.Linear(256, NR - 1))
        elif arch in ("DualFiLMMIL_B4", "CrossGatedDual_B4"):
            h = 112
            self.enc_own = nn.Sequential(nn.Dropout(0.15), nn.Linear(len(idx_own), h * 2), nn.GELU(), nn.Dropout(0.30), nn.Linear(h * 2, h), nn.GELU())
            self.enc_opp = nn.Sequential(nn.Dropout(0.15), nn.Linear(len(idx_opp), h * 2), nn.GELU(), nn.Dropout(0.30), nn.Linear(h * 2, h), nn.GELU())
            if arch == "DualFiLMMIL_B4":
                self.fg = nn.Linear(h, h); self.fb = nn.Linear(h, h)
            else:
                self.go = nn.Linear(h, h); self.gp = nn.Linear(h, h)
            self.head = nn.Sequential(nn.Linear((h * 2) * 2 + cdim, 256), nn.GELU(), nn.Dropout(0.30), nn.Linear(256, NR - 1))
        elif arch == "ResFusedMIL_B4":
            self.proj = nn.Linear(d_all, 128)
            self.enc = nn.Sequential(nn.Dropout(0.15), nn.Linear(d_all, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.30), nn.Linear(256, 128))
            self.head = nn.Sequential(nn.Linear(128 * 3 + cdim, 256), nn.GELU(), nn.Dropout(0.30), nn.Linear(256, NR - 1))
        else:
            self.enc = nn.Sequential(nn.Dropout(0.15), nn.Linear(d_all, 256), nn.GELU(), nn.Dropout(0.30), nn.Linear(256, 128), nn.GELU())
            self.head = nn.Sequential(nn.Linear(128 * 3 + cdim, 256), nn.GELU(), nn.Dropout(0.30), nn.Linear(256, NR - 1))

    def pool_ms(self, h, M):
        hf = h.float(); mf = M.unsqueeze(-1).float(); cnt = mf.sum(1).clamp(min=1.0)
        mu = (hf * mf).sum(1) / cnt
        sd = (((hf - mu.unsqueeze(1)) ** 2) * mf).sum(1).div(cnt).clamp(min=1e-6).sqrt()
        return mu, sd

    def forward(self, X, Mw, M, Cpa, Cbq):
        cx = torch.cat([Cpa.float(), self.bq_bot(Cbq.float())], dim=1)
        if self.arch in ("DualStreamMIL_B4", "DualStreamHD01_B4"):
            h = torch.cat([self.enc_own(X.index_select(2, self.idx_own)), self.enc_opp(X.index_select(2, self.idx_opp))], dim=-1)
            mu, sd = self.pool_ms(h, M)
            wm = (Mw.float() * M.float()).unsqueeze(-1)
            mu_w = (h.float() * wm).sum(1) / wm.sum(1).clamp(min=1e-6)
            return self.head(torch.cat([mu, sd, mu_w, cx], dim=1))
        elif self.arch == "DualFiLMMIL_B4":
            ho = self.enc_own(X.index_select(2, self.idx_own)); hp = self.enc_opp(X.index_select(2, self.idx_opp))
            ho = ho * (1.0 + 0.5 * torch.tanh(self.fg(hp))) + 0.5 * self.fb(hp)
            mu, sd = self.pool_ms(torch.cat([ho, hp], dim=-1), M)
            return self.head(torch.cat([mu, sd, cx], dim=1))
        elif self.arch == "CrossGatedDual_B4":
            ho = self.enc_own(X.index_select(2, self.idx_own)); hp = self.enc_opp(X.index_select(2, self.idx_opp))
            mu, sd = self.pool_ms(torch.cat([ho * torch.sigmoid(self.go(hp)), hp * torch.sigmoid(self.gp(ho))], dim=-1), M)
            return self.head(torch.cat([mu, sd, cx], dim=1))
        elif self.arch == "ResFusedMIL_B4":
            h = F.gelu(self.enc(X) + self.proj(X))
            mu, sd = self.pool_ms(h, M)
            hf = h.float(); mf = M.unsqueeze(-1).bool(); cnt = mf.sum(1)
            h_min = hf.masked_fill(~mf, 1e9).min(1).values; h_max = hf.masked_fill(~mf, -1e9).max(1).values
            mu_tr = ((hf * mf.float()).sum(1) - h_min - h_max) / (cnt.float() - 2.0).clamp(min=1.0)
            return self.head(torch.cat([mu, sd, torch.where(cnt >= 5, mu_tr, mu), cx], dim=1))
        else:
            h = self.enc(X); mu, sd = self.pool_ms(h, M)
            wm = (Mw.float() * M.float()).unsqueeze(-1)
            mu_w = (h.float() * wm).sum(1) / wm.sum(1).clamp(min=1e-6)
            return self.head(torch.cat([mu, sd, mu_w, cx], dim=1))


def pad_idx(flat, off, fill):
    I = np.full((len(off) - 1, MAXG), fill, dtype=np.int64)
    for i in range(len(off) - 1):
        s, e = off[i], off[i + 1]; I[i, :e - s] = flat[s:e]
    return I


def ctx_dual_pa(PA, PA_b3, n_arr):
    oh = np.stack([(n_arr == k) for k in NS], axis=1).astype(np.float32)
    return np.hstack([
        np.log(np.clip(PA, 1e-6, 1.0)) / 5.0, (PA * np.arange(NR, dtype=np.float32)).sum(1, keepdims=True) / 9.0,
        np.log(np.clip(PA_b3, 1e-6, 1.0)) / 5.0, (PA_b3 * np.arange(NR, dtype=np.float32)).sum(1, keepdims=True) / 9.0,
        oh,
    ]).astype(np.float32)


if os.path.exists(B420_NPZ):
    log(f"偵測到既有 B420 快取：{B420_NPZ}")
    z420 = load_npz(B420_NPZ)
    oof_b420_avg = z420["oof"].astype(np.float32); P_b420_avg = z420["P"].astype(np.float32)
    oof_b420_archs = {a: z420[f"oof_{a}"].astype(np.float32) for a in B420_ARCHS}
    P_b420_archs   = {a: z420[f"P_{a}"].astype(np.float32)   for a in B420_ARCHS}
    eval_full(oof_b420_avg, y, nq, hd2_q_tr, label="B420 Cached 54-MIL")
    del z420
else:
    oof_b420_archs = {a: np.zeros((N_Q, NR), dtype=np.float32) for a in B420_ARCHS}
    P_b420_archs   = {a: np.zeros((N_QT, NR), dtype=np.float32) for a in B420_ARCHS}
    thr_g = torch.arange(NR - 1, device=DEV)
    y_g = torch.from_numpy(y).to(DEV)
    w_hd01_g = torch.from_numpy(np.where(hd2_q_tr, 0.30, 1.0).astype(np.float32)).to(DEV)

    mv_tr = np.log1p(fa_cnts_v30[0, 0] + fa_cnts_v30[1, 0] + sub_cnt[0, 0] + sub_cnt[1, 0]).astype(np.float32)
    mv_tr = np.clip(mv_tr / max(float(mv_tr.mean()), 1e-6), 0.10, 3.0).astype(np.float16)
    mv_te = np.log1p(fa_cnts_te[0, 0] + fa_cnts_te[1, 0] + b3_te_cnt[0, 0] + b3_te_cnt[1, 0]).astype(np.float32)
    mv_te = np.clip(mv_te / max(float(mv_tr.mean()), 1e-6), 0.10, 3.0).astype(np.float16)
    Mw_tr_d = torch.from_numpy(np.concatenate([mv_tr, np.zeros(1, np.float16)])).to(DEV)
    Mw_te_d = torch.from_numpy(np.concatenate([mv_te, np.zeros(1, np.float16)])).to(DEV)

    mbq, sbq = fit_norm(BQ_v4_tr)
    Cbq_d = torch.from_numpy(apply_norm_f32(BQ_v4_tr, mbq, sbq, clip=8.0)).to(DEV)
    Ctbq_d = torch.from_numpy(apply_norm_f32(BQ_v4_te, mbq, sbq, clip=8.0)).to(DEV)

    for dtag, dpath in [("v30", PG_V30), ("v31", PG_V31), ("v40", PG_V40)]:
        need_a = [a for a in B420_ARCHS if not os.path.exists(os.path.join(B420_PARTS_DIR, f"{dtag}_{a}.npz"))]
        if not need_a:
            for arch in B420_ARCHS:
                pz = load_npz(os.path.join(B420_PARTS_DIR, f"{dtag}_{arch}.npz"))
                oof_b420_archs[arch] += pz["oof"].astype(np.float32) / 3.0
                P_b420_archs[arch]   += pz["P"].astype(np.float32) / 3.0
                log(f"  [B420 載入分片] {dtag}_{arch}: eq4={eq4(pz['oof'], y, nq)[0]:.4f}")
            continue

        Z_cur = Z30 if dtag == "v30" else load_npz(dpath)
        assert (Z_cur["y"].astype(np.int64) == y).all() and (Z_cur["cvf"].astype(np.int64) == cvf).all()
        assert Z_cur["FTH"].shape == Z30["FTH"].shape and np.allclose(Z_cur["FTH"], Z30["FTH"], atol=1e-5, equal_nan=True)

        Xo_c, Xp_c, Xm_c, _, _, _ = build_b4_pergame(Z_cur, test=False)
        Xo_ct, Xp_ct, Xm_ct, _, _, _ = build_b4_pergame(Z_cur, test=True)
        G_raw_tr = np.hstack([Xo_c, Xp_c, Xm_c]).astype(np.float32)
        G_raw_te = np.hstack([Xo_ct, Xp_ct, Xm_ct]).astype(np.float32)
        d_own_raw = Xo_c.shape[1]; d_all_raw = G_raw_tr.shape[1]
        del Xo_c, Xp_c, Xm_c, Xo_ct, Xp_ct, Xm_ct

        med_g, sc_g = fit_norm(G_raw_tr)
        has_miss = np.isnan(G_raw_tr).mean(0) > 0.001
        def norm_p(A):
            X = np.clip(np.nan_to_num((A - med_g) / sc_g, nan=0.0, posinf=6.0, neginf=-6.0), -6.0, 6.0)
            return np.hstack([X, np.isnan(A)[:, has_miss].astype(np.float32)]).astype(np.float16)
        G_n_tr = norm_p(G_raw_tr); G_n_te = norm_p(G_raw_te); D_mil = G_n_tr.shape[1]
        del G_raw_tr, G_raw_te

        miss_o = np.where(has_miss)[0]
        idx_own = list(range(d_own_raw)) + [d_all_raw + j for j, orig in enumerate(miss_o) if orig < d_own_raw]
        idx_opp = list(range(d_own_raw, d_all_raw)) + [d_all_raw + j for j, orig in enumerate(miss_o) if orig >= d_own_raw]

        QI_d = torch.from_numpy(pad_idx(Z_cur["q_flat"].astype(np.int64), Z_cur["q_off"].astype(np.int64), len(G_n_tr))).to(DEV)
        TI_d = torch.from_numpy(pad_idx(Z_cur["t_flat"].astype(np.int64), Z_cur["t_off"].astype(np.int64), len(G_n_te))).to(DEV)
        Cpa_d  = torch.from_numpy(ctx_dual_pa(Z_cur["PA"].astype(np.float32), pa_b3_tr, nq)).to(DEV)
        Ctpa_d = torch.from_numpy(ctx_dual_pa(Z_cur["PAt"].astype(np.float32), pa_b3_te, nt)).to(DEV)
        Gd  = torch.from_numpy(np.vstack([G_n_tr, np.zeros((1, D_mil), np.float16)])).to(DEV)
        Gtd = torch.from_numpy(np.vstack([G_n_te, np.zeros((1, D_mil), np.float16)])).to(DEV)
        del G_n_tr, G_n_te

        log(f"  [B420 {dtag}] D={D_mil} (Own={len(idx_own)}, OppMat={len(idx_opp)}, PA={Cpa_d.shape[1]}, BQ={Cbq_d.shape[1]})...")
        for arch in B420_ARCHS:
            part_a = os.path.join(B420_PARTS_DIR, f"{dtag}_{arch}.npz")
            if os.path.exists(part_a):
                pz = load_npz(part_a)
                oof_b420_archs[arch] += pz["oof"].astype(np.float32) / 3.0
                P_b420_archs[arch]   += pz["P"].astype(np.float32) / 3.0
                log(f"  [B420 載入分片] {dtag}_{arch}: eq4={eq4(pz['oof'], y, nq)[0]:.4f}")
                continue

            ep_cnt = B420_EPOCHS[arch]; oofs_sd, Ps_sd = [], []
            use_hd01_w = (arch == "DualStreamHD01_B4")
            for sd in MIL_SEEDS_B4:
                OOF_s = np.zeros((N_Q, NR - 1), dtype=np.float32); PT_s = np.zeros((N_QT, NR - 1), dtype=np.float32)
                for k in range(5):
                    torch.manual_seed(sd * 100 + k + sum(ord(c) for c in arch))
                    rng_b = np.random.default_rng(sd * 100 + k)
                    tr = np.where(cvf != k)[0]; va = np.where(cvf == k)[0]
                    model = B4MILNet(arch, D_mil, idx_own, idx_opp, Cpa_d.shape[1], Cbq_d.shape[1]).to(DEV)
                    opt = torch.optim.AdamW(model.parameters(), lr=MIL_LR, weight_decay=MIL_WD)
                    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=MIL_LR * 2.0, total_steps=ep_cnt * math.ceil(len(tr) / MIL_BATCH), pct_start=0.2)
                    scaler = torch.amp.GradScaler("cuda")
                    for ep in range(ep_cnt):
                        model.train(); perm = rng_b.permutation(tr)
                        for s in range(0, len(perm), MIL_BATCH):
                            bi = torch.from_numpy(perm[s:s + MIL_BATCH]).to(DEV)
                            It = QI_d[bi]; X = Gd[It].float(); M = It != (len(Gd) - 1)
                            keep = M & ~((torch.rand(M.shape, device=DEV) < MIL_GDROP) & M)
                            few = keep.sum(1) < 3; keep[few] = M[few]
                            X = X + MIL_NOISE * torch.randn_like(X)
                            T = (y_g[bi].unsqueeze(1) > thr_g).float()
                            with torch.amp.autocast("cuda", dtype=torch.float16):
                                lg = model(X, Mw_tr_d[It], keep, Cpa_d[bi], Cbq_d[bi]).float()
                                if use_hd01_w:
                                    loss = (F.binary_cross_entropy_with_logits(lg, T, reduction="none").mean(1) * w_hd01_g[bi]).mean()
                                else:
                                    loss = F.binary_cross_entropy_with_logits(lg, T)
                            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
                            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                            scaler.step(opt); scaler.update(); sch.step()

                    model.eval()
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                        va_d = torch.from_numpy(va).to(DEV)
                        OOF_s[va] = np.vstack([
                            torch.sigmoid(model(Gd[QI_d[va_d[s:s+4096]]].float(), Mw_tr_d[QI_d[va_d[s:s+4096]]],
                                                QI_d[va_d[s:s+4096]] != (len(Gd)-1), Cpa_d[va_d[s:s+4096]], Cbq_d[va_d[s:s+4096]]).float()).cpu().numpy()
                            for s in range(0, len(va_d), 4096)
                        ])
                        PT_s += np.vstack([
                            torch.sigmoid(model(Gtd[TI_d[s:s+4096]].float(), Mw_te_d[TI_d[s:s+4096]],
                                                TI_d[s:s+4096] != (len(Gtd)-1), Ctpa_d[s:s+4096], Ctbq_d[s:s+4096]).float()).cpu().numpy()
                            for s in range(0, N_QT, 4096)
                        ]) / 5.0
                    del model, opt, sch
                p_o = cum_to_probs(OOF_s); p_t = cum_to_probs(PT_s)
                oofs_sd.append(p_o); Ps_sd.append(p_t)
                log(f"    B420 [{dtag}_{arch}_s{sd}] eq4={eq4(p_o, y, nq)[0]:.4f}")

            oof_a = np.mean(oofs_sd, axis=0).astype(np.float32); P_a = np.mean(Ps_sd, axis=0).astype(np.float32)
            save_npz_atomic(part_a, oof=oof_a, P=P_a)
            oof_b420_archs[arch] += oof_a / 3.0; P_b420_archs[arch] += P_a / 3.0
            eval_full(oof_a, y, nq, hd2_q_tr, label=f"B420 {dtag}_{arch}")

        del Gd, Gtd, QI_d, TI_d, Cpa_d, Ctpa_d
        if dtag != "v30": del Z_cur
        gc.collect(); torch.cuda.empty_cache()

    del Mw_tr_d, Mw_te_d, Cbq_d, Ctbq_d, y_g, thr_g, w_hd01_g
    for arch in B420_ARCHS:
        eval_full(oof_b420_archs[arch], y, nq, hd2_q_tr, label=f"B420 {arch}")
    oof_b420_avg = np.mean([oof_b420_archs[a] for a in B420_ARCHS], axis=0).astype(np.float32)
    P_b420_avg   = np.mean([P_b420_archs[a] for a in B420_ARCHS], axis=0).astype(np.float32)
    eval_full(oof_b420_avg, y, nq, hd2_q_tr, label="B420 ALL 54-MIL AVG")
    save_npz_atomic(B420_NPZ, oof=oof_b420_avg, P=P_b420_avg,
                    **{f"oof_{a}": oof_b420_archs[a] for a in B420_ARCHS},
                    **{f"P_{a}": P_b420_archs[a] for a in B420_ARCHS},
                    y=y, n=nq, cvf=cvf, question_id=qid)

gc.collect(); torch.cuda.empty_cache()


# ---------- Stage 5.3: B430 (極速向量化題目級特徵 + 5 家族 GBDT) ----------
log("\n" + "-" * 60)
log("Step B430: 極速向量化題目特徵與訓練 5 家族 GBDT...")

GBDT_FAMILIES = ["LGBM_Ord", "LGBM_Multi", "CB_Ord_d6", "CB_Multi_d6", "CB_Multi_d8"] if HAS_LGB else \
                ["CB_Ord_d6", "CB_Ord_d8", "CB_Multi_d6", "CB_Multi_d8", "HGB_Multi"]

if os.path.exists(B430_NPZ):
    log(f"偵測到既有 B430 快取：{B430_NPZ}")
    z430 = load_npz(B430_NPZ)
    oof_b430_avg = z430["oof"].astype(np.float32); P_b430_avg = z430["P"].astype(np.float32)
    oof_b430 = {k: z430[f"oof_{k}"].astype(np.float32) for k in GBDT_FAMILIES if f"oof_{k}" in z430}
    P_b430   = {k: z430[f"P_{k}"].astype(np.float32)   for k in GBDT_FAMILIES if f"P_{k}" in z430}
    eval_full(oof_b430_avg, y, nq, hd2_q_tr, label="B430 Cached 5-Family")
    del z430
else:
    z410_b = load_npz(B410_BAYES_NPZ); z410_p = load_npz(B410_PG_NPZ)
    oof_b410 = z410_b["oof"].astype(np.float32); P_b410 = z410_b["P"].astype(np.float32)
    qmw_tr = z410_b["qmw_tr"].astype(np.float32); qmw_te = z410_b["qmw_te"].astype(np.float32)
    cbo, cbp, cbj = z410_p["cb_own_oof"], z410_p["cb_opp_oof"], z410_p["cb_jnt_oof"]
    cbot, cbpt, cbjt = z410_p["cb_own_te"], z410_p["cb_opp_te"], z410_p["cb_jnt_te"]
    del z410_b, z410_p

    Z31 = load_npz(PG_V31); Z40 = load_npz(PG_V40)
    Xo30, Xp30, Xm30, no30, np30, nm30 = build_b4_pergame(Z30, test=False)
    Xo30_t, Xp30_t, Xm30_t, _, _, _    = build_b4_pergame(Z30, test=True)

    sel_o = [i for i, nm in enumerate(no30) if any(k in nm for k in ["b3_own", "fa96_o_", "faB_own", "dhs_o", "hs_", "fth_own", "fth_eown", "se_own", "kg_t_"])][:85]
    sel_p = [i for i, nm in enumerate(np30) if any(k in nm for k in ["b3_opp", "fa96_p_", "faB_opp", "dhs_p", "hso_", "fth_opp", "fto_opp", "fth_eopp", "se_opp", "kg_o_"])][:85]
    sel_m = [i for i, nm in enumerate(nm30) if any(k in nm for k in ["b3_", "faB_", "int_opp", "diff_", "hd", "wr", "sl", "dhs_"])][:45]

    pa30_tr = np.hstack([np.log(np.clip(Z30["PA"], 1e-6, 1.0)) / 5.0, ((Z30["PA"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pa31_tr = np.hstack([np.log(np.clip(Z31["PA"], 1e-6, 1.0)) / 5.0, ((Z31["PA"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pa40_tr = np.hstack([np.log(np.clip(Z40["PA"], 1e-6, 1.0)) / 5.0, ((Z40["PA"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pab3_tr = np.hstack([np.log(np.clip(pa_b3_tr, 1e-6, 1.0)) / 5.0, ((pa_b3_tr * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pa30_te = np.hstack([np.log(np.clip(Z30["PAt"], 1e-6, 1.0)) / 5.0, ((Z30["PAt"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pa31_te = np.hstack([np.log(np.clip(Z31["PAt"], 1e-6, 1.0)) / 5.0, ((Z31["PAt"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pa40_te = np.hstack([np.log(np.clip(Z40["PAt"], 1e-6, 1.0)) / 5.0, ((Z40["PAt"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pab3_te = np.hstack([np.log(np.clip(pa_b3_te, 1e-6, 1.0)) / 5.0, ((pa_b3_te * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    del Z31, Z40

    def sc_b4(cb_o, cb_p, cb_j, lp_1m, f96, b3o, b3p, wr_, sl_, hd_, isb_):
        wrs = np.where(np.isfinite(wr_), wr_, 0.5).astype(np.float32)
        sls = np.tanh(np.where(np.isfinite(sl_), sl_, 0.0) / 20.0).astype(np.float32)
        hsg = ((2.0 * isb_ - 1.0) * hd_).astype(np.float32)
        sj = expected_from_lp(cb_j); so = expected_from_lp(cb_o); sp = expected_from_lp(cb_p); s1m = expected_from_lp(lp_1m)
        bt = sp + 0.60 * (wrs - 0.5) + 0.45 * sls - 0.55 * hsg
        return np.stack([sj, so, sp, s1m, bt, f96[:, 10], f96[:, 58], b3o[:, 31], b3p[:, 31], b3p[:, 33] - b3o[:, 33]], axis=1).astype(np.float32)

    sc_tr = sc_b4(cbo, cbp, cbj, b3_1m_sub_lp, fa96_tr, b3_o_tr, b3_p_tr, wr_tr, sl_tr, hd_tr, isb_tr)
    sc_te = sc_b4(cbot, cbpt, cbjt, b3_1m_te_lp, fa96_te, b3_o_te, b3_p_te, wr_te, sl_te, hd_te, isb_te)

    agg_tr = fast_question_stats(qf, qo, N_Q, [cbo, cbp, cbj, b3_1m_sub_lp, Xo30[:, sel_o], Xp30[:, sel_p], Xm30[:, sel_m]], sc_tr)
    agg_te = fast_question_stats(tf, to, N_QT, [cbot, cbpt, cbjt, b3_1m_te_lp, Xo30_t[:, sel_o], Xp30_t[:, sel_p], Xm30_t[:, sel_m]], sc_te)
    del Xo30, Xp30, Xm30, Xo30_t, Xp30_t, Xm30_t, sc_tr, sc_te

    lp_b410_tr = np.log(np.clip(oof_b410, 1e-6, 1.0)) / 5.0
    lp_b410_te = np.log(np.clip(P_b410, 1e-6, 1.0)) / 5.0
    oh_tr = np.stack([(nq == k) for k in NS], axis=1).astype(np.float32)
    oh_te = np.stack([(nt == k) for k in NS], axis=1).astype(np.float32)
    X_gbdt_tr = np.nan_to_num(np.hstack([qmw_tr, lp_b410_tr, pa30_tr, pa31_tr, pa40_tr, pab3_tr, oh_tr, nq[:, None].astype(np.float32), agg_tr]),
                              nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32)
    X_gbdt_te = np.nan_to_num(np.hstack([qmw_te, lp_b410_te, pa30_te, pa31_te, pa40_te, pab3_te, oh_te, nt[:, None].astype(np.float32), agg_te]),
                              nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32)
    del agg_tr, agg_te, pa30_tr, pa31_tr, pa40_tr, pab3_tr, pa30_te, pa31_te, pa40_te, pab3_te
    gc.collect()
    log(f"B430 題目級 GBDT 特徵維度 = {X_gbdt_tr.shape[1]} 欄 (極速向量化完成)")

    pids_q = Z30["pid"].astype(str)
    f0_tr = np.where(cvf != 0)[0]
    u_f0 = np.array(sorted(set(pids_q[f0_tr])))
    val_pids = set(np.random.default_rng(SEED + 430).choice(u_f0, size=max(1, int(0.15 * len(u_f0))), replace=False))
    in_va = np.array([p in val_pids for p in pids_q[f0_tr]])
    in_tr = ~in_va

    fixed_iters = {}
    for mkey, depth, lr_cb, l2_cb, loss_fn in [
        ("CB_Ord_d6", 6, 0.06, 12.0, "Logloss"), ("CB_Ord_d8", 8, 0.05, 16.0, "Logloss"),
        ("CB_Multi_d6", 6, 0.06, 12.0, "MultiClass"), ("CB_Multi_d8", 8, 0.05, 20.0, "MultiClass"),
    ]:
        if mkey not in GBDT_FAMILIES:
            continue
        cb_p = CatBoostClassifier(iterations=1600, depth=depth, learning_rate=lr_cb, l2_leaf_reg=l2_cb,
                                  loss_function=loss_fn, task_type="GPU", gpu_ram_part=0.55, random_seed=SEED, early_stopping_rounds=90, verbose=0)
        cb_p.fit(X_gbdt_tr[f0_tr[in_tr]], (y[f0_tr[in_tr]] > 4).astype(int) if loss_fn == "Logloss" else y[f0_tr[in_tr]],
                 eval_set=(X_gbdt_tr[f0_tr[in_va]], (y[f0_tr[in_va]] > 4).astype(int) if loss_fn == "Logloss" else y[f0_tr[in_va]]))
        bi_ = cb_p.get_best_iteration()
        fixed_iters[mkey] = max(300, min(1400, int((550 if bi_ is None else int(bi_)) * 1.15)))
        del cb_p
    log(f"B430 鎖定迭代次數：{fixed_iters}")

    oof_b430, P_b430 = {}, {}
    torch.cuda.empty_cache()
    for mkey in GBDT_FAMILIES:
        pp_f = os.path.join(B430_PARTS_DIR, f"{mkey}.npz")
        if os.path.exists(pp_f):
            pz = load_npz(pp_f)
            oof_b430[mkey] = pz["oof"].astype(np.float32); P_b430[mkey] = pz["P"].astype(np.float32)
            eval_full(oof_b430[mkey], y, nq, hd2_q_tr, label=f"B430 {mkey} [Cache]")
            continue

        t_f = time.time()
        if mkey.startswith("CB_Multi_"):
            depth = int(mkey[-1]); iters = fixed_iters[mkey]
            oof_m = np.zeros((N_Q, NR), dtype=np.float32); P_m = np.zeros((N_QT, NR), dtype=np.float32)
            for k in range(5):
                tr = (cvf != k); va = (cvf == k)
                cb = CatBoostClassifier(iterations=iters, depth=depth, learning_rate=(0.06 if depth == 6 else 0.05),
                                        l2_leaf_reg=(12.0 if depth == 6 else 20.0), loss_function="MultiClass",
                                        task_type="GPU", gpu_ram_part=0.55, random_seed=SEED + depth * 10 + k, verbose=0)
                cb.fit(X_gbdt_tr[tr], y[tr])
                oof_m[va] = cb.predict_proba(X_gbdt_tr[va]).astype(np.float32)
                P_m += cb.predict_proba(X_gbdt_te).astype(np.float32) / 5.0
                del cb
        elif mkey.startswith("CB_Ord_"):
            depth = int(mkey[-1]); iters = fixed_iters[mkey]
            oof_g = np.zeros((N_Q, NR - 1), dtype=np.float32); P_g = np.zeros((N_QT, NR - 1), dtype=np.float32)
            for rt in range(NR - 1):
                yr = (y > rt).astype(int)
                for k in range(5):
                    tr = (cvf != k); va = (cvf == k)
                    cb = CatBoostClassifier(iterations=iters, depth=depth, learning_rate=(0.06 if depth == 6 else 0.05),
                                            l2_leaf_reg=(12.0 if depth == 6 else 16.0), loss_function="Logloss",
                                            task_type="GPU", gpu_ram_part=0.55, random_seed=SEED + depth * 100 + rt * 10 + k, verbose=0)
                    cb.fit(X_gbdt_tr[tr], yr[tr])
                    oof_g[va, rt] = cb.predict_proba(X_gbdt_tr[va])[:, 1].astype(np.float32)
                    P_g[:, rt] += cb.predict_proba(X_gbdt_te)[:, 1].astype(np.float32) / 5.0
                    del cb
            oof_m = cum_to_probs(oof_g); P_m = cum_to_probs(P_g)
        else:
            var_s = np.std(X_gbdt_tr[:25000], axis=0)
            vc = np.where(var_s > 1e-5)[0]
            if len(vc) > 260:
                vc = np.unique(np.concatenate([vc[:min(180, len(vc))], np.argsort(-var_s)[:90]]))
            oof_m = np.zeros((N_Q, NR), dtype=np.float32); P_m = np.zeros((N_QT, NR), dtype=np.float32)
            for k in range(5):
                tr = (cvf != k); va = (cvf == k)
                hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, max_bins=128,
                                                     l2_regularization=12.0, min_samples_leaf=50, random_state=SEED + k)
                hgb.fit(X_gbdt_tr[tr][:, vc], y[tr])
                oof_m[va] = hgb.predict_proba(X_gbdt_tr[va][:, vc]).astype(np.float32)
                P_m += hgb.predict_proba(X_gbdt_te[:, vc]).astype(np.float32) / 5.0
                del hgb

        oof_b430[mkey] = oof_m; P_b430[mkey] = P_m
        save_npz_atomic(pp_f, oof=oof_m, P=P_m)
        eval_full(oof_m, y, nq, hd2_q_tr, label=f"B430 {mkey} ({time.time()-t_f:.0f}s)")

    oof_b430_avg = np.mean([oof_b430[m] for m in GBDT_FAMILIES], axis=0).astype(np.float32)
    P_b430_avg   = np.mean([P_b430[m] for m in GBDT_FAMILIES], axis=0).astype(np.float32)
    eval_full(oof_b430_avg, y, nq, hd2_q_tr, label="B430 5-Family AVG")
    save_npz_atomic(B430_NPZ, oof=oof_b430_avg, P=P_b430_avg,
                    **{f"oof_{m}": oof_b430[m] for m in GBDT_FAMILIES},
                    **{f"P_{m}": P_b430[m] for m in GBDT_FAMILIES},
                    y=y, n=nq, cvf=cvf, question_id=qid)
    del X_gbdt_tr, X_gbdt_te

gc.collect(); torch.cuda.empty_cache()


# ---------- Stage 5.4: B440 (Convex L-BFGS Stacking + 輸出與提交) ----------
log("\n" + "-" * 60)
log("Step B440: 解析梯度 Convex L-BFGS-B Stacking 與 B400 定案輸出...")


def norm_probs_mat(P):
    Q = np.clip(P.astype(np.float64), 1e-6, 1.0)
    return Q / Q.sum(axis=-1, keepdims=True)


def fit_convex_lbfgs(M_oof_list, M_te_list, keys, per_n=False, mode="prob", reg=1e-4, T=1.0, hd01_only=False):
    K = len(keys)
    Mo = np.stack([norm_probs_mat(m) for m in M_oof_list], axis=0)
    Mt = np.stack([norm_probs_mat(m) for m in M_te_list], axis=0)
    if mode == "logprob":
        Lo = np.log(Mo); Lt = np.log(Mt)

    oof_out = np.zeros((N_Q, NR), dtype=np.float32)
    P_out   = np.zeros((N_QT, NR), dtype=np.float32)
    w_hist  = []
    groups_iter = [(ng,) for ng in NS] if per_n else [NS]
    base_tr_mask = (~hd2_q_tr) if hd01_only else np.ones(N_Q, dtype=bool)

    for k in range(5):
        va_all = (cvf == k); tr_all = (cvf != k) & base_tr_mask
        for ng_tup in groups_iter:
            mtr_idx = np.where(tr_all & np.isin(nq, ng_tup))[0]
            mva = va_all & np.isin(nq, ng_tup)
            mte = np.isin(nt, ng_tup)
            y_loc = y[mtr_idx]; N_loc = len(y_loc); row_loc = np.arange(N_loc)

            if mode == "prob":
                A_loc = Mo[:, mtr_idx, y_loc]
                def obj_grad(theta):
                    e = np.exp(theta - theta.max()); w = e / e.sum()
                    pm = np.maximum(w @ A_loc, 1e-12)
                    loss = -np.log(pm).mean() + reg * float(np.dot(theta, theta))
                    gw = -(A_loc / pm[None, :]).mean(axis=1)
                    return float(loss), (w * (gw - np.dot(w, gw)) + 2.0 * reg * theta).astype(np.float64)
            else:
                L_loc = Lo[:, mtr_idx, :]; invT = 1.0 / float(T)
                def obj_grad(theta):
                    e = np.exp(theta - theta.max()); w = e / e.sum()
                    S = np.tensordot(w, L_loc, axes=(0, 0)) * invT
                    S -= S.max(axis=1, keepdims=True)
                    Ps = np.exp(S); Ps /= Ps.sum(axis=1, keepdims=True)
                    loss = -np.log(np.maximum(Ps[row_loc, y_loc], 1e-12)).mean() + reg * float(np.dot(theta, theta))
                    dS = Ps; dS[row_loc, y_loc] -= 1.0; dS *= (invT / N_loc)
                    gw = np.einsum("knc,nc->k", L_loc, dS)
                    return float(loss), (w * (gw - np.dot(w, gw)) + 2.0 * reg * theta).astype(np.float64)

            res = minimize(obj_grad, np.zeros(K, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 200, "ftol": 1e-9})
            e = np.exp(res.x - res.x.max()); w_opt = e / e.sum(); w_hist.append(w_opt)

            if mode == "prob":
                p_va = np.tensordot(w_opt, Mo[:, mva, :], axes=(0, 0))
                p_te = np.tensordot(w_opt, Mt[:, mte, :], axes=(0, 0))
                oof_out[mva] = temper(p_va, T) if T != 1.0 else p_va.astype(np.float32)
                P_out[mte] += (temper(p_te, T) if T != 1.0 else p_te.astype(np.float32)) / 5.0
            else:
                oof_out[mva] = softmax_from_lp(np.tensordot(w_opt, Lo[:, mva, :], axes=(0, 0)) / float(T))
                P_out[mte] += softmax_from_lp(np.tensordot(w_opt, Lt[:, mte, :], axes=(0, 0)) / float(T)) / 5.0

    wm = np.mean(w_hist, axis=0)
    w_str = ", ".join(f"{keys[i]}:{wm[i]:.3f}" for i in np.argsort(-wm)[:6])
    return oof_out, P_out, wm, w_str


z410_b = load_npz(B410_BAYES_NPZ)
oof_b410 = z410_b["oof"].astype(np.float32); P_b410 = z410_b["P"].astype(np.float32)
del z410_b

b4_keys = ["B410_Bayes"] + [f"B420_{a}" for a in B420_ARCHS] + [f"B430_{m}" for m in GBDT_FAMILIES]
b4_oofs = [oof_b410] + [oof_b420_archs[a] for a in B420_ARCHS] + [oof_b430[m] for m in GBDT_FAMILIES]
b4_tes  = [P_b410]   + [P_b420_archs[a]   for a in B420_ARCHS] + [P_b430[m]   for m in GBDT_FAMILIES]
if os.path.exists(B300_PURE_NPZ):
    z300p = load_npz(B300_PURE_NPZ)
    b4_keys.append("B300_Pure"); b4_oofs.append(z300p["oof"].astype(np.float32)); b4_tes.append(z300p["P"].astype(np.float32))
    eval_full(b4_oofs[-1], y, nq, hd2_q_tr, label="Ref B300_Pure (LB 0.7509)")
    del z300p

best_pure = (-1.0, None, None, None, None)
for hd01_opt in (False, True):
    for per_n in (False, True):
        o_base, p_base, wm, wstr = fit_convex_lbfgs(b4_oofs, b4_tes, b4_keys, per_n=per_n, mode="prob", T=1.0, hd01_only=hd01_opt)
        for Tc in [1.0, 1.25, 1.5, 1.8]:
            oc = temper(o_base, Tc) if Tc != 1.0 else o_base
            pc = temper(p_base, Tc) if Tc != 1.0 else p_base
            rc = eval_full(oc, y, nq, hd2_q_tr, label=f"B4_{'H' if hd01_opt else 'A'}_{'N' if per_n else 'G'}_P_T{Tc:.2f}")
            key_sc = rc["eq4_01"] + 0.05 * rc["eq4"]
            if key_sc > best_pure[0]:
                best_pure = (key_sc, f"Pure_{'HD01' if hd01_opt else 'All'}_{'PerN' if per_n else 'Glob'}_Prob_T{Tc}", oc, pc, wstr)
        for Tc in [1.0, 1.25, 1.5]:
            oc, pc, wm, wstr = fit_convex_lbfgs(b4_oofs, b4_tes, b4_keys, per_n=per_n, mode="logprob", T=Tc, hd01_only=hd01_opt)
            rc = eval_full(oc, y, nq, hd2_q_tr, label=f"B4_{'H' if hd01_opt else 'A'}_{'N' if per_n else 'G'}_L_T{Tc:.2f}")
            key_sc = rc["eq4_01"] + 0.05 * rc["eq4"]
            if key_sc > best_pure[0]:
                best_pure = (key_sc, f"Pure_{'HD01' if hd01_opt else 'All'}_{'PerN' if per_n else 'Glob'}_LogP_T{Tc}", oc, pc, wstr)

_, pure_name, oof_b400_pure, P_b400_pure, pure_wstr = best_pure
res_pure = eval_full(oof_b400_pure, y, nq, hd2_q_tr, label="B400 Pure FINAL")
print_per_rank(oof_b400_pure, y, nq, hd2_q_tr, label="B400 Pure HD<=1")
save_npz_atomic(B400_PURE_NPZ, oof=oof_b400_pure.astype(np.float32), P=P_b400_pure.astype(np.float32),
                y=y, n=nq, question_id=qid, cvf=cvf)

# ---------- 與 MILE / MILE2 混合評估 ----------
if os.path.exists(MILE_NPZ):
    zm1 = load_npz(MILE_NPZ); m1o = (zm1["oof"] / zm1["oof"].sum(1, keepdims=True)).astype(np.float32)
    m1_sc = eq4(m1o, y, nq)[0]
    best_m1 = max((eq4(temper((1 - w) * m1o + w * oof_b400_pure, T), y, nq)[0], w, T) for w in [0.4, 0.6, 0.8, 1.0] for T in [1.0, 1.3, 1.6])
    log(f"對比 v10.3.4 MILE ({m1_sc:.4f}): + B400_pure (w={best_m1[1]}, T={best_m1[2]}) -> eq4={best_m1[0]:.4f} ({best_m1[0]-m1_sc:+.4f})")

oof_b400_blend, P_b400_blend, blend_name, blend_wstr = oof_b400_pure, P_b400_pure, pure_name, pure_wstr
m2_sc = 0.0
if os.path.exists(MILE2_REF_NPZ):
    zm2 = load_npz(MILE2_REF_NPZ); assert (zm2["y"] == y).all()
    oof_m2 = zm2["oof"].astype(np.float32); P_m2 = zm2["P"].astype(np.float32)
    m2_res = eval_full(oof_m2, y, nq, hd2_q_tr, label="Ref MILE2 (v10.7.0)")
    m2_sc = m2_res["eq4"]

    comp_keys = ["MILE2"] + b4_keys
    comp_oofs = [oof_m2] + b4_oofs
    comp_tes  = [P_m2]   + b4_tes
    best_bl = (res_pure["eq4_01"] + 0.05 * res_pure["eq4"], pure_name, oof_b400_pure, P_b400_pure, pure_wstr)
    for hd01_opt in (False, True):
        for per_n in (False, True):
            oc_b, pc_b, _, wstr_b = fit_convex_lbfgs(comp_oofs, comp_tes, comp_keys, per_n=per_n, mode="prob", T=1.0, hd01_only=hd01_opt)
            for Tc in [1.0, 1.25, 1.5]:
                oc = temper(oc_b, Tc) if Tc != 1.0 else oc_b
                pc = temper(pc_b, Tc) if Tc != 1.0 else pc_b
                rc = eval_full(oc, y, nq, hd2_q_tr, label=f"Bl_{'H' if hd01_opt else 'A'}_{'N' if per_n else 'G'}_P_T{Tc:.2f}")
                ksc = rc["eq4_01"] + 0.05 * rc["eq4"]
                if ksc > best_bl[0]:
                    best_bl = (ksc, f"Blend_{'HD01' if hd01_opt else 'All'}_{'PerN' if per_n else 'Glob'}_Prob_T{Tc}", oc, pc, wstr_b)
            for Tc in [1.0, 1.25]:
                oc, pc, _, wstr_b = fit_convex_lbfgs(comp_oofs, comp_tes, comp_keys, per_n=per_n, mode="logprob", T=Tc, hd01_only=hd01_opt)
                rc = eval_full(oc, y, nq, hd2_q_tr, label=f"Bl_{'H' if hd01_opt else 'A'}_{'N' if per_n else 'G'}_L_T{Tc:.2f}")
                ksc = rc["eq4_01"] + 0.05 * rc["eq4"]
                if ksc > best_bl[0]:
                    best_bl = (ksc, f"Blend_{'HD01' if hd01_opt else 'All'}_{'PerN' if per_n else 'Glob'}_LogP_T{Tc}", oc, pc, wstr_b)

    _, blend_name, oof_b400_blend, P_b400_blend, blend_wstr = best_bl
    save_npz_atomic(B400_BLEND_NPZ, oof=oof_b400_blend.astype(np.float32), P=P_b400_blend.astype(np.float32),
                    oof_pure=oof_b400_pure.astype(np.float32), P_pure=P_b400_pure.astype(np.float32),
                    y=y, n=nq, cvf=cvf, question_id=qid)

res_fin = eval_full(oof_b400_blend, y, nq, hd2_q_tr, label="B400 FINAL SELECTED")
print_per_rank(oof_b400_blend, y, nq, hd2_q_tr, label="B400 FINAL HD<=1")

# ---------- 驗證並匯出最終提交 CSV ----------
sample_sub = pd.read_csv(SAMPLE_SUB, dtype=str)
assert list(sample_sub["question_id"]) == [str(q) for q in qid]
pred_idx_te = pick(P_b400_blend)
pred_rank_te = [RANKS[int(i)] for i in pred_idx_te]
ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M")
csv_name = f"{TAG}_STK_{ts_str}.csv"
assert "-" not in csv_name
csv_path = os.path.join(SUBMIT_DIR, csv_name)
sub_df = pd.DataFrame({"question_id": sample_sub["question_id"], "pred_rank": pred_rank_te})
assert len(sub_df) == 800 and sub_df["pred_rank"].isin(RANKS).all() and not sub_df.isna().any().any()
sub_df.to_csv(csv_path, index=False, encoding="utf-8")

te_dist = np.round(np.bincount(pred_idx_te, minlength=NR) / len(pred_idx_te), 3)
te_mean_p = np.round(P_b400_blend.mean(axis=0), 3)

summary_lines = [
    f"VERSION={VERSION} ({TAG}) | B3_EPOCHS={B3_EPOCHS}",
    f"B400_PURE_OOF={res_pure['eq4']:.4f} (HD<=1={res_pure['eq4_01']:.4f}, Macro={res_pure['macro_01']:.4f}) [{pure_name}] weights=[{pure_wstr}]",
    f"MILE2_REF_OOF={m2_sc:.4f}",
    f"B400_FINAL_OOF={res_fin['eq4']:.4f} (HD<=1={res_fin['eq4_01']:.4f}, Macro={res_fin['macro_01']:.4f}, NLL={res_fin['nll']:.4f})",
    f"B400_FINAL_BY_N={res_fin['byn']}",
    f"B400_FINAL_COMBO={blend_name} | weights=[{blend_wstr}]",
    f"GAIN_VS_MILE2={res_fin['eq4'] - m2_sc:+.4f}",
    f"TEST_PRED_DIST={te_dist.tolist()}",
    f"TEST_MEAN_P={te_mean_p.tolist()}",
    f"CSV_PATH={csv_path}",
    f"TOTAL_HOURS={(time.time()-T0)/3600.0:.2f}",
]
with open(SUMMARY_TXT, "w", encoding="utf-8") as fh:
    fh.write("\n".join(summary_lines) + "\n")

log("\n" + "=" * 76)
for ln in summary_lines:
    log(" ", ln)
log(f"===== {VERSION} 全程順利結束！最終提交檔：{csv_path} =====")
