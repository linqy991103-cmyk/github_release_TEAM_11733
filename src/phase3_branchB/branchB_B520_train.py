# =============================================================================
# AI CUP 2026 圍棋棋力預測 — 分支 B Phase 5：B520 全量對齊融合 (5-Fold KataGo B510 KG-CondPol)
# 程式版本：B-v5.2.0   建立日期：2026-11-24
# 核心設計（嚴格基於 B510 198k/10k 稽核與 Query-Gap 診斷實證）：
#   Step 0 : 嚴格零洩漏逐折均值+尺度對齊 B510 (HD<=1)，測試集使用 sums_lpt_folds 逐折同式變換；
#            徹底遮罩 HD>=2 逐盤 B510 特徵為 NaN，杜絕 OOD 汙染；抽取精煉高訊噪 87+87+25=199 欄特徵。
#   Step 1 : B521 — 嚴格 HD<=1 逐盤線性 LR + GPU CatBoost + 手數精準加權貝氏/BT v6 + BQ_v6。
#   Step 2 : B522 — 乾淨高訊噪 54 模型 GPU-Resident MIL (v30/v31/v40 × 6 架構 × 3 種子)，
#            採 B320 乾淨基底 + 對齊 B510 + HD<=1 唯一缺值去重，僅於 HD<=1 題目訓練。
#   Step 3 : B523 — 零截斷題目級 6 家族 GBDT (完整納入 B510/B521 + B300 精選，嚴格 HD<=1 訓練)。
#   Step 4 : B524 — 嚴格 5 折外層 HD<=1 校準融合 (Pool A 純 B520 / Pool B +B300 / Pool C Hybrid)，
#            驗證通過 OOF Gate 後匯出驗證合格提交檔。
# 規範：
#   - 嚴格唯讀 D:\圍棋\Claude\ 與 D:\圍棋\ChatGPT\；所有腳本與快取寫入 D:\圍棋\分支B\
#   - 二進位 handle 讀寫 .npz 與原子替換 .tmp -> os.replace；提交檔名禁止包含「-」
# =============================================================================

# ============================== 參數區 =======================================
VERSION         = "B-v5.2.0"
TAG             = "B520"

CLAUDE_DIR      = r"D:\圍棋\Claude\棋力預測\程式"
PG_V30          = CLAUDE_DIR + r"\work_v10.3\pergame_v10.3.0.npz"
PG_V31          = CLAUDE_DIR + r"\work_v10.3\v31\pergame_v10.3.0.npz"
PG_V40          = CLAUDE_DIR + r"\work_v10.3\v40\pergame_v10.3.0.npz"
FTH_NPZ         = CLAUDE_DIR + r"\work_v9.1.0\fth_train.npz"
FTHALL_TR       = CLAUDE_DIR + r"\work_v10.6\fthall_train.npz"
FTHALL_TE       = CLAUDE_DIR + r"\work_v10.6\fthall_test.npz"
SAMPLE_SUB      = r"D:\圍棋\Data_set\棋力預測\test\sample_submission_rank.csv"

OUT_DIR         = r"D:\圍棋\分支B\work"
PROD_DIR        = OUT_DIR + r"\b510_prod"
SUBMIT_DIR      = r"D:\圍棋\分支B\summit"

B510_TR_NPZ     = PROD_DIR + r"\b510_allmoves_subset198k.npz"
B510_TE_NPZ     = PROD_DIR + r"\b510_allmoves_test.npz"
DHS_NPZ         = OUT_DIR + r"\dense_hs_B220.npz"

# 既有已驗證 Stage-B 快取 (供對照與 B524 外層融合)
B121_NPZ        = OUT_DIR + r"\milB_B121.npz"
B130_NPZ        = OUT_DIR + r"\catB_B130.npz"
B310_BAYES_NPZ  = OUT_DIR + r"\bayes_B310.npz"
B320_NPZ        = OUT_DIR + r"\milB_B320.npz"
B330_NPZ        = OUT_DIR + r"\gbdtB_B330.npz"
B300_PURE_NPZ   = OUT_DIR + r"\branchB_B300_pure.npz"
B452_NPZ        = OUT_DIR + r"\milB_B452.npz"
B453_NPZ        = OUT_DIR + r"\gbdtB_B453.npz"
B450_PURE_NPZ   = OUT_DIR + r"\branchB_B450_pure.npz"
MILE2_REF_NPZ   = OUT_DIR + r"\mile2_ref_v1070.npz"

# B520 本階段輸出快取
B521_PG_NPZ     = OUT_DIR + r"\pergame_B521.npz"
B521_BAYES_NPZ  = OUT_DIR + r"\bayes_B521.npz"
B522_PARTS_DIR  = OUT_DIR + r"\b522_parts"
B522_NPZ        = OUT_DIR + r"\milB_B522.npz"
B523_PARTS_DIR  = OUT_DIR + r"\b523_parts"
B523_NPZ        = OUT_DIR + r"\gbdtB_B523.npz"
B520_PURE_NPZ   = OUT_DIR + r"\branchB_B520_pure.npz"
B520_BLEND_NPZ  = OUT_DIR + r"\branchB_B520_blend.npz"
SUMMARY_TXT     = OUT_DIR + r"\B520_summary.txt"
LOG_PATH        = OUT_DIR + r"\B520_train.log"

MIL_SEEDS       = [42, 17, 73]
MIL_BATCH       = 1024
MIL_LR          = 1.0e-3
MIL_WD          = 1.0e-3
MIL_GDROP       = 0.25
MIL_NOISE       = 0.10
MAXG            = 20
SEED            = 20261124
GATE_HD01_EQ4   = 0.7491
# ============================================================================

import os
import gc
import sys
import math
import time
import datetime
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

for d_ in [OUT_DIR, SUBMIT_DIR, B522_PARTS_DIR, B523_PARTS_DIR]:
    os.makedirs(d_, exist_ok=True)

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
NR = len(RANKS)
E1 = 1.0 / math.e
NS = (5, 10, 15, 20)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T0 = time.time()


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


def pick(P):
    S = P.copy()
    S[:, 1:] += P[:, :-1] * E1
    S[:, :-1] += P[:, 1:] * E1
    return S.argmax(1)


def score_arr(pr, y):
    d = np.abs(pr - y)
    return np.where(d == 0, 1.0, np.where(d == 1, E1, 0.0))


def eq4(P, y, n, mask=None):
    if mask is not None:
        P, y, n = P[mask], y[mask], n[mask]
    pr = pick(P)
    sc = score_arr(pr, y)
    byn = {k: round(float(sc[n == k].mean()), 4) for k in NS}
    return float(np.mean(list(byn.values()))), byn


def eval_full(P, y, n, hd2_q=None, label=""):
    pr = pick(P)
    sc = score_arr(pr, y)
    byn = {k: round(float(sc[n == k].mean()), 4) for k in NS}
    eq4_val = float(np.mean(list(byn.values())))
    pc = np.clip(P.astype(np.float64), 1e-7, 1.0)
    pc = pc / pc.sum(axis=1, keepdims=True)
    nll_all = float(-np.log(pc[np.arange(len(y)), y]).mean())
    if hd2_q is not None:
        m01 = ~hd2_q
        eq4_01 = float(np.mean([sc[m01 & (n == k)].mean() for k in NS]))
        byn_01 = {k: round(float(sc[m01 & (n == k)].mean()), 4) for k in NS}
        macro_01 = float(np.mean([np.mean([sc[m01 & (y == r) & (n == k)].mean() for k in NS]) for r in range(NR)]))
        a4d_m = m01 & (y >= 3) & (y <= 7)
        a4d_01 = float(np.mean([sc[a4d_m & (n == k)].mean() for k in NS]))
        nll_01 = float(-np.log(pc[m01, y[m01]]).mean())
    else:
        eq4_01 = eq4_val
        byn_01 = byn
        macro_01 = float(np.mean([np.mean([sc[(y == r) & (n == k)].mean() for k in NS]) for r in range(NR)]))
        a4d_m = (y >= 3) & (y <= 7)
        a4d_01 = float(np.mean([sc[a4d_m & (n == k)].mean() for k in NS]))
        nll_01 = nll_all
    log(
        f"  [{label:30s}] HD<=1={eq4_01:.4f} (A..4D={a4d_01:.4f}, Macro={macro_01:.4f}, NLL01={nll_01:.4f}) "
        f"| ALL={eq4_val:.4f} | byN01={byn_01}"
    )
    return dict(eq4=eq4_val, eq4_01=eq4_01, a4d_01=a4d_01, macro_01=macro_01, byn=byn, byn_01=byn_01, nll=nll_all, nll_01=nll_01)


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


def entropy_mean(P):
    Q = np.clip(P.astype(np.float64), 1e-7, 1.0)
    Q = Q / Q.sum(1, keepdims=True)
    return float(-(Q * np.log(Q)).sum(1).mean())


def cum_to_probs(Q):
    Q = np.minimum.accumulate(np.clip(Q, 0.0, 1.0), axis=1)
    C = np.hstack([np.ones((len(Q), 1), dtype=Q.dtype), Q, np.zeros((len(Q), 1), dtype=Q.dtype)])
    P = np.clip(C[:, :-1] - C[:, 1:], 1e-7, None)
    return (P / P.sum(1, keepdims=True)).astype(np.float32)


def temper(P, T):
    if abs(T - 1.0) < 1e-9:
        return P.astype(np.float32)
    Q = np.power(np.clip(P.astype(np.float64), 1e-7, 1.0), 1.0 / float(T))
    return (Q / Q.sum(1, keepdims=True)).astype(np.float32)


def norm_probs_mat(P):
    Q = np.clip(P.astype(np.float64), 1e-6, 1.0)
    return Q / Q.sum(axis=-1, keepdims=True)


def softmax_from_lp(lp):
    z = lp - lp.max(axis=1, keepdims=True)
    p = np.exp(z)
    return (p / np.maximum(p.sum(1, keepdims=True), 1e-12)).astype(np.float32)


def expected_from_lp(lp):
    p = softmax_from_lp(lp)
    return (p * np.arange(NR, dtype=np.float32)[None, :]).sum(1).astype(np.float32)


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


def fast_question_stats_b5(flat_idx, off_idx, n_q, mat_list, sum_scalars):
    """極速純向量化題內 mean / std + 標量組 q25 / q50 / q75 / trimmed_mean。"""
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
    out_m = np.zeros((nq_, 2 * d_tot + 4 * d_sc), dtype=np.float32)

    chunk = 50000
    for s in range(0, nq_, chunk):
        e = min(nq_, s + chunk)
        ip = idx_pad[s:e]
        mk = vm[s:e]
        mk_f = mk[:, :, None]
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
        sc_cnt = sc_ok.sum(axis=1)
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

        q25 = get_q(0.25)
        q50 = get_q(0.50)
        q75 = get_q(0.75)
        s_sum = np.where(sc_ok, sc_sub, 0.0).sum(axis=1)
        s_min = np.where(sc_ok, sc_sub, np.inf).min(axis=1)
        s_max = np.where(sc_ok, sc_sub, -np.inf).max(axis=1)
        s_mu = np.where(sc_cnt > 0, s_sum / np.maximum(sc_cnt, 1), 0.0)
        tmean = np.where(sc_cnt >= 5, (s_sum - s_min - s_max) / np.maximum(sc_cnt - 2.0, 1.0), s_mu)
        out_m[s:e, col_ptr:col_ptr + d_sc] = q25
        out_m[s:e, col_ptr + d_sc:col_ptr + 2 * d_sc] = q50
        out_m[s:e, col_ptr + 2 * d_sc:col_ptr + 3 * d_sc] = q75
        out_m[s:e, col_ptr + 3 * d_sc:col_ptr + 4 * d_sc] = tmean

    return np.nan_to_num(out_m, nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32)


def calc_expected_soft(lp, cnt, temp):
    """對已經 center 過之平均對數似然 lp (N, 10) 與有效手數 cnt (N,) 計算軟期望與 std(T=3)。"""
    ok = cnt > 0
    cs = np.maximum(cnt.astype(np.float64), 1.0)[:, None]
    lc = np.where(ok[:, None], lp.astype(np.float64), 0.0)
    z = (lc * cs) / float(temp)
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    p /= np.maximum(p.sum(1, keepdims=True), 1e-12)
    ar = np.arange(NR, dtype=np.float64)[None, :]
    ex = (p * ar).sum(1)
    vr = (p * ((ar - ex[:, None]) ** 2)).sum(1)
    return (
        np.where(ok, ex, np.nan).astype(np.float32),
        np.where(ok, np.sqrt(np.maximum(vr, 0.0)), np.nan).astype(np.float32),
    )


def fthall_96_48(sums, cnts):
    ar = np.arange(NR, dtype=np.float32)[None, :]
    b96, n48, c48 = [], [], []
    e1 = np.full((2, 4, sums.shape[2]), np.nan, dtype=np.float32)
    e3 = np.full((2, 4, sums.shape[2]), np.nan, dtype=np.float32)
    e8 = np.full((2, 4, sums.shape[2]), np.nan, dtype=np.float32)
    s3 = np.full((2, 4, sums.shape[2]), np.nan, dtype=np.float32)
    ma = np.full((2, 4, sums.shape[2], NR), np.nan, dtype=np.float32)
    for sd, sn in [(0, "own"), (1, "opp")]:
        for sg, gn in [(0, "all"), (1, "op"), (2, "mid"), (3, "end")]:
            c = cnts[sd, sg]
            ok = c > 0
            cs = np.maximum(c, 1.0)
            m = sums[sd, sg] / cs[:, None]
            m -= m.mean(1, keepdims=True)
            mc = np.where(ok[:, None], m, 0.0)
            ma[sd, sg] = np.where(ok[:, None], m, np.nan)
            for T_, tgt_ in [(1.0, e1), (3.0, e3), (8.0, e8)]:
                z = (mc * cs[:, None]) / T_
                z -= z.max(1, keepdims=True)
                p = np.exp(z)
                p /= np.maximum(p.sum(1, keepdims=True), 1e-12)
                ex = (p * ar).sum(1)
                tgt_[sd, sg] = np.where(ok, ex, np.nan)
                if T_ == 3.0:
                    s3[sd, sg] = np.where(ok, np.sqrt(np.maximum((p * ((ar - ex[:, None]) ** 2)).sum(1), 0.0)), np.nan)
            b96 += [ma[sd, sg], e1[sd, sg][:, None], np.log1p(c)[:, None]]
            c48 += [e3[sd, sg], e8[sd, sg], s3[sd, sg]]
            n48 += [f"faB_{sn}_{gn}_e3", f"faB_{sn}_{gn}_e8", f"faB_{sn}_{gn}_s3"]
    for sd, sn in [(0, "own"), (1, "opp")]:
        c48 += [
            e3[sd, 2] - e3[sd, 1], e3[sd, 3] - e3[sd, 2], e3[sd, 3] - e3[sd, 1],
            e1[sd, 2] - e1[sd, 1], e1[sd, 3] - e1[sd, 2], e1[sd, 3] - e1[sd, 1],
        ]
        n48 += [f"faB_{sn}_d_mo3", f"faB_{sn}_d_em3", f"faB_{sn}_d_eo3", f"faB_{sn}_d_mo1", f"faB_{sn}_d_em1", f"faB_{sn}_d_eo1"]
    for sg, gn in [(0, "all"), (1, "op"), (2, "mid"), (3, "end")]:
        bk = (cnts[0, sg] > 0) & (cnts[1, sg] > 0)
        mo = np.where(bk[:, None], ma[0, sg], 0.0)
        mp = np.where(bk[:, None], ma[1, sg], 0.0)
        no = np.sqrt((mo * mo).sum(1))
        np_ = np.sqrt((mp * mp).sum(1))
        c48 += [
            np.where(bk, e3[1, sg] - e3[0, sg], np.nan),
            np.where(bk, np.abs(mp - mo).sum(1), np.nan),
            np.where(bk, (mo * mp).sum(1) / np.maximum(no * np_, 1e-6), np.nan),
        ]
        n48 += [f"faB_diff_{gn}_e3", f"faB_l1_{gn}", f"faB_cos_{gn}"]
    return np.hstack(b96).astype(np.float32), np.stack(c48, axis=1).astype(np.float32), n48


log("=" * 78)
log(f"===== {VERSION} ({TAG}) Phase 5 管線啟動 =====")
log(f"GPU={torch.cuda.get_device_name(0) if DEV.type == 'cuda' else 'CPU'} | Torch={torch.__version__}")


# =============================================================================
# Step 0: 基準載入、嚴格對齊檢查、零洩漏逐折標準化 B510 與 HD>=2 遮罩
# =============================================================================
log("\n" + "=" * 78)
log("Step 0: 載入基準資料、執行 B510 嚴格零洩漏逐折對齊 (HD<=1) 與 HD>=2 遮罩...")

Z30 = load_npz(PG_V30)
y = Z30["y"].astype(np.int64)
nq = Z30["n"].astype(np.int64)
cvf = Z30["cvf"].astype(np.int64)
qid = Z30["question_id"].astype(str)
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
assert (g_cvf[qf] == cvf[qids_per_game]).all(), "同一盤跨越不同折別！"
g_in_q = g_cvf >= 0
g_y = np.zeros(N_G, dtype=np.int64)
g_y[qf] = y[qids_per_game]

m_g01 = hd_tr <= 1
hd2_q_tr = np.add.reduceat((hd_tr[qf] >= 2).astype(np.int32), qo[:-1]) > 0
m_q01 = ~hd2_q_tr
hd1_frac_tr = (np.add.reduceat((hd_tr[qf] == 1).astype(np.float32), qo[:-1]) / np.diff(qo).astype(np.float32)).astype(np.float32)
hd1_frac_te = (np.add.reduceat((hd_te[tf] == 1).astype(np.float32), to[:-1]) / np.diff(to).astype(np.float32)).astype(np.float32)
hd2_frac_tr = (np.add.reduceat((hd_tr[qf] >= 2).astype(np.float32), qo[:-1]) / np.diff(qo).astype(np.float32)).astype(np.float32)
hd2_frac_te = (np.add.reduceat((hd_te[tf] >= 2).astype(np.float32), to[:-1]) / np.diff(to).astype(np.float32)).astype(np.float32)
pub_mask = np.array([q.startswith("pub_") for q in qid])
priv_mask = np.array([q.startswith("priv_") for q in qid])
assert pub_mask.sum() == 400 and priv_mask.sum() == 400

log(f"基準統計：N_Q={N_Q:,} (HD<=1={int(m_q01.sum()):,}, HD>=2={int(hd2_q_tr.sum()):,}), N_G={N_G:,} (HD<=1={int(m_g01.sum()):,}), N_TE_GAMES={N_TE_GAMES:,}")

# 載入 Dense HumanSL (HD>=2 mask 為 NaN)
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

# 載入並對齊 fthall (沿用 B300 基準對齊方式)
fth_raw = load_npz(FTH_NPZ)
fth_A = np.hstack([fth_raw["own_sum"], fth_raw["own_cnt"][:, None], fth_raw["opp_sum"], fth_raw["opp_cnt"][:, None]]).astype(np.float32)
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
assert (fa_idx_v30 >= 0).mean() > 0.99, "fthall v30 對齊失敗"
fa_sums_v30 = np.zeros((2, 4, N_G, NR), dtype=np.float32)
fa_cnts_v30 = np.zeros((2, 4, N_G), dtype=np.float32)
_mok = fa_idx_v30 >= 0
fa_sums_v30[:, :, _mok, :] = fthall_tr["sums"].astype(np.float32)[:, :, fa_idx_v30[_mok], :]
fa_cnts_v30[:, :, _mok] = fthall_tr["cnts"].astype(np.float32)[:, :, fa_idx_v30[_mok]]
fa_sums_te = fthall_te["sums"].astype(np.float32)
fa_cnts_te = fthall_te["cnts"].astype(np.float32)
del fth_raw, fth_A, fthall_tr, fthall_te

fa96_tr, fa48_tr, fa48_names = fthall_96_48(fa_sums_v30, fa_cnts_v30)
fa96_te, fa48_te, _ = fthall_96_48(fa_sums_te, fa_cnts_te)

# 載入 B510 並執行嚴格對齊驗證 Assertions
b510_tr = load_npz(B510_TR_NPZ)
b510_te = load_npz(B510_TE_NPZ)

assert len(b510_tr["hd"]) == N_G
assert np.array_equal(b510_tr["hd"].astype(np.int64), hd_tr)
assert np.array_equal(b510_tr["isb"].astype(np.int64), isb_tr)
fold_g = b510_tr["fold"].astype(np.int64)
assert np.array_equal(fold_g[g_in_q], g_cvf[g_in_q]), "B510 fold_g 與 g_cvf 在 g_in_q 上不一致！"
assert np.array_equal(b510_te["hd"].astype(np.int64), hd_te)
assert np.array_equal(b510_te["isb"].astype(np.int64), isb_te)
assert (hd_te <= 1).all(), "Test 含 HD>=2 異常"
assert b510_te["sums_lpt_folds"].shape == (5, 2, 4, N_TE_GAMES, NR)
fold_mean_diff = float(np.abs(b510_te["sums_lpt_folds"].mean(axis=0) - b510_te["sums_lpt"]).max())
assert np.allclose(b510_te["sums_lpt_folds"].mean(axis=0), b510_te["sums_lpt"], atol=2e-3), f"sums_lpt_folds 均值誤差過大: {fold_mean_diff}"
log(f"B510 嚴格對齊驗證全數通過！g_in_q={int(g_in_q.sum()):,}/{N_G:,} | sums_lpt_folds mean max_diff={fold_mean_diff:.6f}")


def align_b510_all(b5_tr, b5_te):
    """
    嚴格無標籤逐折對齊 (僅用 HD<=1 訓練盤統計 m_k, s_k)：
      - lpt: lp_al = (lp - m_k) * (s_ref / s_k) + m_glob; Test 採 sums_lpt_folds[k] 逐折同式對齊後平均
      - wlpt: 同理於 wcnts > 0 執行 (lp_w - u_k) * (sw_ref / sw_k) + u_glob
      - gap / top1 / ent: 先轉每手平均純量 (2, 4, N), 訓練集 OOF 扣除 (u_k - u_glob), HD>=2 全遮為 NaN
    """
    cnts_tr = b5_tr["cnts"].astype(np.float32)
    cnts_te = b5_te["cnts"].astype(np.float32)
    wcnts_tr = b5_tr["wcnts"].astype(np.float32)
    wcnts_te = b5_te["wcnts"].astype(np.float32)

    sums_lpt_tr = b5_tr["sums_lpt"].astype(np.float32)
    sums_lpt_folds_te = b5_te["sums_lpt_folds"].astype(np.float32)
    sums_wlpt_tr = b5_tr["sums_wlpt"].astype(np.float32)
    sums_wlpt_te = b5_te["sums_wlpt"].astype(np.float32)

    b5_lp_tr = np.full((2, 4, N_G, NR), np.nan, dtype=np.float32)
    b5_lp_te = np.full((2, 4, N_TE_GAMES, NR), np.nan, dtype=np.float32)
    b5_sums_al_tr = np.zeros((2, 4, N_G, NR), dtype=np.float32)
    b5_sums_al_te = np.zeros((2, 4, N_TE_GAMES, NR), dtype=np.float32)
    b5_cnts_al_tr = np.where(m_g01[None, None, :], cnts_tr, 0.0).astype(np.float32)
    b5_cnts_al_te = cnts_te.astype(np.float32)

    b5_wlp_tr = np.full((2, 4, N_G, NR), np.nan, dtype=np.float32)
    b5_wlp_te = np.full((2, 4, N_TE_GAMES, NR), np.nan, dtype=np.float32)
    b5_wsums_al_tr = np.zeros((2, 4, N_G, NR), dtype=np.float32)
    b5_wsums_al_te = np.zeros((2, 4, N_TE_GAMES, NR), dtype=np.float32)
    b5_wcnts_al_tr = np.where(m_g01[None, None, :], wcnts_tr, 0.0).astype(np.float32)
    b5_wcnts_al_te = wcnts_te.astype(np.float32)

    for sd in (0, 1):
        for sg in range(4):
            # --- 1) lpt 對齊 ---
            c_tr = cnts_tr[sd, sg].astype(np.float64)
            ok_tr = (c_tr > 0) & m_g01
            lp_tr = np.where(ok_tr[:, None], sums_lpt_tr[sd, sg].astype(np.float64) / np.maximum(c_tr, 1.0)[:, None], 0.0)
            lp_tr -= lp_tr.mean(axis=1, keepdims=True)

            m_list, s_list = [], []
            for k in range(5):
                mf = ok_tr & (fold_g == k)
                mk = lp_tr[mf].mean(axis=0)
                mk -= mk.mean()
                sk = float(np.sqrt(((lp_tr[mf] - mk) ** 2).mean()))
                m_list.append(mk)
                s_list.append(sk)
            m_glob = np.mean(m_list, axis=0)
            m_glob -= m_glob.mean()
            s_ref = float(np.mean(s_list))

            lp_al_tr = np.zeros((N_G, NR), dtype=np.float64)
            for k in range(5):
                mf = ok_tr & (fold_g == k)
                al = (lp_tr[mf] - m_list[k]) * (s_ref / max(s_list[k], 1e-8)) + m_glob
                al -= al.mean(axis=1, keepdims=True)
                lp_al_tr[mf] = al
            b5_lp_tr[sd, sg] = np.where(ok_tr[:, None], lp_al_tr.astype(np.float32), np.nan)
            b5_sums_al_tr[sd, sg] = np.where(ok_tr[:, None], (lp_al_tr * c_tr[:, None]).astype(np.float32), 0.0)

            c_te = cnts_te[sd, sg].astype(np.float64)
            ok_te = c_te > 0
            lp_al_te = np.zeros((N_TE_GAMES, NR), dtype=np.float64)
            for k in range(5):
                lp_k = np.where(ok_te[:, None], sums_lpt_folds_te[k, sd, sg].astype(np.float64) / np.maximum(c_te, 1.0)[:, None], 0.0)
                lp_k -= lp_k.mean(axis=1, keepdims=True)
                al_k = (lp_k - m_list[k]) * (s_ref / max(s_list[k], 1e-8)) + m_glob
                lp_al_te += al_k / 5.0
            lp_al_te[ok_te] -= lp_al_te[ok_te].mean(axis=1, keepdims=True)
            b5_lp_te[sd, sg] = np.where(ok_te[:, None], lp_al_te.astype(np.float32), np.nan)
            b5_sums_al_te[sd, sg] = np.where(ok_te[:, None], (lp_al_te * c_te[:, None]).astype(np.float32), 0.0)

            # --- 2) wlpt 對齊 ---
            wc_tr = wcnts_tr[sd, sg].astype(np.float64)
            wok_tr = (wc_tr > 0) & m_g01
            wlp_tr = np.where(wok_tr[:, None], sums_wlpt_tr[sd, sg].astype(np.float64) / np.maximum(wc_tr, 1.0)[:, None], 0.0)
            wlp_tr -= wlp_tr.mean(axis=1, keepdims=True)
            wm_list, ws_list = [], []
            for k in range(5):
                mf = wok_tr & (fold_g == k)
                mk = wlp_tr[mf].mean(axis=0)
                mk -= mk.mean()
                sk = float(np.sqrt(((wlp_tr[mf] - mk) ** 2).mean()))
                wm_list.append(mk)
                ws_list.append(sk)
            wm_glob = np.mean(wm_list, axis=0)
            wm_glob -= wm_glob.mean()
            ws_ref = float(np.mean(ws_list))

            wlp_al_tr = np.zeros((N_G, NR), dtype=np.float64)
            for k in range(5):
                mf = wok_tr & (fold_g == k)
                al = (wlp_tr[mf] - wm_list[k]) * (ws_ref / max(ws_list[k], 1e-8)) + wm_glob
                al -= al.mean(axis=1, keepdims=True)
                wlp_al_tr[mf] = al
            b5_wlp_tr[sd, sg] = np.where(wok_tr[:, None], wlp_al_tr.astype(np.float32), np.nan)
            b5_wsums_al_tr[sd, sg] = np.where(wok_tr[:, None], (wlp_al_tr * wc_tr[:, None]).astype(np.float32), 0.0)

            wc_te = wcnts_te[sd, sg].astype(np.float64)
            wok_te = wc_te > 0
            wlp_te = np.where(wok_te[:, None], sums_wlpt_te[sd, sg].astype(np.float64) / np.maximum(wc_te, 1.0)[:, None], 0.0)
            wlp_te[wok_te] -= wlp_te[wok_te].mean(axis=1, keepdims=True)
            b5_wlp_te[sd, sg] = np.where(wok_te[:, None], wlp_te.astype(np.float32), np.nan)
            b5_wsums_al_te[sd, sg] = np.where(wok_te[:, None], (wlp_te * wc_te[:, None]).astype(np.float32), 0.0)

    # --- 3) gap / top1 / ent 對齊與每手平均純量 ---
    scalar_tr, scalar_te = {}, {}
    qsum_tr, qsum_te = {}, {}
    for skey, raw_name in [("gap", "sums_gap"), ("top1", "sums_top1"), ("ent", "sums_ent")]:
        arr_tr_raw = b5_tr[raw_name]
        arr_te_raw = b5_te[raw_name]
        s_tr = np.full((2, 4, N_G), np.nan, dtype=np.float32)
        s_te = np.full((2, 4, N_TE_GAMES), np.nan, dtype=np.float32)
        qs_tr = np.zeros((2, 4, N_G), dtype=np.float32)
        qs_te = np.zeros((2, 4, N_TE_GAMES), dtype=np.float32)
        for sd in (0, 1):
            for sg in range(4):
                c_tr = cnts_tr[sd, sg].astype(np.float64)
                ok_tr = (c_tr > 0) & m_g01
                v_tr = np.where(ok_tr, (arr_tr_raw[sd, sg].astype(np.float64) / np.maximum(c_tr, 1.0)[:, None]).mean(axis=1), 0.0)
                uk = [float(v_tr[ok_tr & (fold_g == k)].mean()) for k in range(5)]
                ug = float(np.mean(uk))
                v_al = np.zeros(N_G, dtype=np.float64)
                for k in range(5):
                    mf = ok_tr & (fold_g == k)
                    v_al[mf] = v_tr[mf] - (uk[k] - ug)
                s_tr[sd, sg] = np.where(ok_tr, v_al.astype(np.float32), np.nan)
                qs_tr[sd, sg] = np.where(ok_tr, (v_al * c_tr).astype(np.float32), 0.0)

                c_te = cnts_te[sd, sg].astype(np.float64)
                ok_te = c_te > 0
                v_te = np.where(ok_te, (arr_te_raw[sd, sg].astype(np.float64) / np.maximum(c_te, 1.0)[:, None]).mean(axis=1), 0.0)
                s_te[sd, sg] = np.where(ok_te, v_te.astype(np.float32), np.nan)
                qs_te[sd, sg] = np.where(ok_te, (v_te * c_te).astype(np.float32), 0.0)
        scalar_tr[skey], scalar_te[skey] = s_tr, s_te
        qsum_tr[skey], qsum_te[skey] = qs_tr, qs_te

    # --- 4) Step 0 Post-Alignment Sanity Check Log ---
    for sd, sname in ((0, "own_all"), (1, "opp_all")):
        ok01 = (cnts_tr[sd, 0] > 0) & m_g01
        lp01 = b5_lp_tr[sd, 0]
        mk_chk = np.stack([lp01[ok01 & (fold_g == k)].mean(0) for k in range(5)], axis=0)
        sk_chk = [float(np.sqrt(((lp01[ok01 & (fold_g == k)] - mk_chk[k]) ** 2).mean())) for k in range(5)]
        max_sp = float((mk_chk.max(0) - mk_chk.min(0)).max())
        s_sp = float(max(sk_chk) - min(sk_chk))
        assert max_sp < 1e-5, f"{sname} 對齊後跨折均值漂移過大: {max_sp}"
        assert s_sp < 1e-5, f"{sname} 對齊後尺度差異過大: {s_sp}"

        e3_tr, _ = calc_expected_soft(b5_lp_tr[sd, 0], b5_cnts_al_tr[sd, 0], 3.0)
        e3_te, _ = calc_expected_soft(b5_lp_te[sd, 0], b5_cnts_al_te[sd, 0], 3.0)
        tr_e_m, tr_e_s = float(np.nanmean(e3_tr[m_g01])), float(np.nanstd(e3_tr[m_g01]))
        te_e_m, te_e_s = float(np.nanmean(e3_te)), float(np.nanstd(e3_te))
        z_e3 = (te_e_m - tr_e_m) / max(tr_e_s, 1e-6)
        rms_tr = float(np.nanmean(np.sqrt(np.mean(b5_lp_tr[sd, 0][ok01] ** 2, axis=1))))
        rms_te = float(np.nanmean(np.sqrt(np.mean(b5_lp_te[sd, 0] ** 2, axis=1))))
        log(
            f"  [Align {sname:7s}] max_fold_spread={max_sp:.2e}, sk_spread={s_sp:.2e} | "
            f"e3: Tr={tr_e_m:.4f}±{tr_e_s:.4f} Te={te_e_m:.4f}±{te_e_s:.4f} (z={z_e3:+.4f}) | lp_rms: Tr={rms_tr:.5f} Te={rms_te:.5f}"
        )

    for skey in ("gap", "top1", "ent"):
        v_tr = scalar_tr[skey][0, 0][m_g01]
        v_te = scalar_te[skey][0, 0]
        m1, s1 = float(np.nanmean(v_tr)), float(np.nanstd(v_tr))
        m2 = float(np.nanmean(v_te))
        log(f"  [Align own_{skey:4s}] Tr={m1:.4f}±{s1:.4f} Te={m2:.4f} (z={(m2-m1)/max(s1,1e-6):+.4f})")
    we_tr, _ = calc_expected_soft(b5_wlp_tr[0, 0], b5_wcnts_al_tr[0, 0], 3.0)
    we_te, _ = calc_expected_soft(b5_wlp_te[0, 0], b5_wcnts_al_te[0, 0], 3.0)
    wm1, ws1 = float(np.nanmean(we_tr[m_g01])), float(np.nanstd(we_tr[m_g01]))
    wm2 = float(np.nanmean(we_te))
    log(f"  [Align own_w_e3 ] Tr={wm1:.4f}±{ws1:.4f} Te={wm2:.4f} (z={(wm2-wm1)/max(ws1,1e-6):+.4f})")

    return dict(
        lp_tr=b5_lp_tr, lp_te=b5_lp_te,
        sums_tr=b5_sums_al_tr, sums_te=b5_sums_al_te,
        cnts_tr=b5_cnts_al_tr, cnts_te=b5_cnts_al_te,
        wlp_tr=b5_wlp_tr, wlp_te=b5_wlp_te,
        wsums_tr=b5_wsums_al_tr, wsums_te=b5_wsums_al_te,
        wcnts_tr=b5_wcnts_al_tr, wcnts_te=b5_wcnts_al_te,
        scalar_tr=scalar_tr, scalar_te=scalar_te,
        qsum_tr=qsum_tr, qsum_te=qsum_te,
    )


b5_al = align_b510_all(b510_tr, b510_te)
del b510_tr, b510_te
gc.collect()


def build_b510_pergame_blocks(test=False):
    """建構精煉高訊噪 B510 逐盤特徵：b5_own (87欄)、b5_opp (87欄)、b5_mat (25欄)，HD>=2 全數為 NaN。"""
    lp = b5_al["lp_te"] if test else b5_al["lp_tr"]
    cnt = b5_al["cnts_te"] if test else b5_al["cnts_tr"]
    wlp = b5_al["wlp_te"] if test else b5_al["wlp_tr"]
    wcnt = b5_al["wcnts_te"] if test else b5_al["wcnts_tr"]
    sc_map = b5_al["scalar_te"] if test else b5_al["scalar_tr"]
    n_g = N_TE_GAMES if test else N_G
    m01_local = np.ones(n_g, dtype=bool) if test else m_g01

    e1 = np.full((2, 4, n_g), np.nan, dtype=np.float32)
    e3 = np.full((2, 4, n_g), np.nan, dtype=np.float32)
    e8 = np.full((2, 4, n_g), np.nan, dtype=np.float32)
    s3 = np.full((2, 4, n_g), np.nan, dtype=np.float32)
    we3 = np.full((2, 4, n_g), np.nan, dtype=np.float32)

    side_blocks, side_names = [], []
    sg_names = ("all", "op", "mid", "end")
    for sd, sn in ((0, "own"), (1, "opp")):
        blks, nms = [], []
        for sg, gn in enumerate(sg_names):
            c_use = np.where(m01_local, cnt[sd, sg], 0.0)
            lp_use = np.where((c_use > 0)[:, None], lp[sd, sg], np.nan)
            blks.append(lp_use)
            nms += [f"b5_{sn}_{gn}_lp{r}" for r in range(NR)]

            v1, _ = calc_expected_soft(lp_use, c_use, 1.0)
            v3, vs3 = calc_expected_soft(lp_use, c_use, 3.0)
            v8, _ = calc_expected_soft(lp_use, c_use, 8.0)
            e1[sd, sg], e3[sd, sg], e8[sd, sg], s3[sd, sg] = v1, v3, v8, vs3
            blks.append(np.stack([v1, v3, v8, vs3], axis=1))
            nms += [f"b5_{sn}_{gn}_e1", f"b5_{sn}_{gn}_e3", f"b5_{sn}_{gn}_e8", f"b5_{sn}_{gn}_s3"]

            wc_use = np.where(m01_local, wcnt[sd, sg], 0.0)
            wlp_use = np.where((wc_use > 0)[:, None], wlp[sd, sg], np.nan)
            we3[sd, sg], _ = calc_expected_soft(wlp_use, wc_use, 3.0)

        # 階段演化差 (6)
        blks.append(np.stack([
            e3[sd, 2] - e3[sd, 1], e3[sd, 3] - e3[sd, 2], e3[sd, 3] - e3[sd, 1],
            e1[sd, 2] - e1[sd, 1], e1[sd, 3] - e1[sd, 2], e1[sd, 3] - e1[sd, 1],
        ], axis=1))
        nms += [f"b5_{sn}_d_mo3", f"b5_{sn}_d_em3", f"b5_{sn}_d_eo3", f"b5_{sn}_d_mo1", f"b5_{sn}_d_em1", f"b5_{sn}_d_eo1"]

        # 精煉關鍵手 wlpt 區塊 (16)
        wc0 = np.where(m01_local, wcnt[sd, 0], 0.0)
        wlp0 = np.where((wc0 > 0)[:, None], wlp[sd, 0], np.nan)
        blks.append(wlp0)
        nms += [f"b5_{sn}_all_wlp{r}" for r in range(NR)]
        blks.append(np.stack([
            we3[sd, 0], we3[sd, 1], we3[sd, 2], we3[sd, 3],
            we3[sd, 0] - e3[sd, 0], we3[sd, 2] - e3[sd, 2],
        ], axis=1))
        nms += [
            f"b5_{sn}_all_we3", f"b5_{sn}_op_we3", f"b5_{sn}_mid_we3", f"b5_{sn}_end_we3",
            f"b5_{sn}_all_dw", f"b5_{sn}_mid_dw",
        ]

        # 策略信心與不確定度區塊 (9)
        unc_cols = [
            np.where(m01_local & (cnt[sd, 0] > 0), sc_map["gap"][sd, 0], np.nan),
            np.where(m01_local & (cnt[sd, 0] > 0), sc_map["top1"][sd, 0], np.nan),
            np.where(m01_local & (cnt[sd, 0] > 0), sc_map["ent"][sd, 0], np.nan),
        ]
        unc_nms = [f"b5_{sn}_all_gap", f"b5_{sn}_all_top1", f"b5_{sn}_all_ent"]
        for sg_i in (1, 2, 3):
            ok_s = m01_local & (cnt[sd, sg_i] > 0)
            unc_cols += [
                np.where(ok_s, sc_map["top1"][sd, sg_i], np.nan),
                np.where(ok_s, sc_map["ent"][sd, sg_i], np.nan),
            ]
            unc_nms += [f"b5_{sn}_{sg_names[sg_i]}_top1", f"b5_{sn}_{sg_names[sg_i]}_ent"]
        blks.append(np.stack(unc_cols, axis=1))
        nms += unc_nms

        mat_s = np.hstack(blks).astype(np.float32)
        assert mat_s.shape[1] == 87, f"b5_{sn} expected 87 cols, got {mat_s.shape[1]}"
        side_blocks.append(mat_s)
        side_names.append(nms)

    # b5_mat (25 欄)
    mat_cols, mat_nms = [], []
    for sg, gn in enumerate(sg_names):
        bk = m01_local & (cnt[0, sg] > 0) & (cnt[1, sg] > 0)
        mo = np.where(bk[:, None], lp[0, sg], 0.0)
        mp = np.where(bk[:, None], lp[1, sg], 0.0)
        no = np.sqrt((mo * mo).sum(1))
        np_ = np.sqrt((mp * mp).sum(1))
        mat_cols += [
            np.where(bk, e3[1, sg] - e3[0, sg], np.nan),
            np.where(bk, np.abs(mp - mo).sum(1), np.nan),
            np.where(bk, (mo * mp).sum(1) / np.maximum(no * np_, 1e-6), np.nan),
        ]
        mat_nms += [f"b5_diff_{gn}_e3", f"b5_l1_{gn}", f"b5_cos_{gn}"]

    bk0 = m01_local & (cnt[0, 0] > 0) & (cnt[1, 0] > 0)
    w_ok0 = bk0 & (wcnt[0, 0] > 0) & (wcnt[1, 0] > 0)
    mat_cols += [
        np.where(w_ok0, we3[1, 0] - we3[0, 0], np.nan),
        np.where(bk0, sc_map["gap"][1, 0] - sc_map["gap"][0, 0], np.nan),
        np.where(bk0, sc_map["top1"][1, 0] - sc_map["top1"][0, 0], np.nan),
        np.where(bk0, sc_map["ent"][1, 0] - sc_map["ent"][0, 0], np.nan),
    ]
    mat_nms += ["b5_diff_all_we3", "b5_diff_all_gap", "b5_diff_all_top1", "b5_diff_all_ent"]

    wr_ = wr_te if test else wr_tr
    sl_ = sl_te if test else sl_tr
    hd_ = (hd_te if test else hd_tr).astype(np.float32)
    isb_ = (isb_te if test else isb_tr).astype(np.float32)
    wr_c = np.where(np.isfinite(wr_), wr_ - 0.5, 0.0).astype(np.float32)
    sl_c = np.tanh(np.where(np.isfinite(sl_), sl_, 0.0) / 20.0).astype(np.float32)
    hs_sgn = (2.0 * isb_ - 1.0) * hd_
    d_e3_0 = np.where(bk0, e3[1, 0] - e3[0, 0], np.nan)
    mat_cols += [
        np.where(bk0, e3[1, 0] * wr_c, np.nan),
        np.where(bk0, e3[0, 0] * wr_c, np.nan),
        np.where(bk0, e3[1, 0] * sl_c, np.nan),
        np.where(bk0, e3[0, 0] * sl_c, np.nan),
        np.where(bk0, e3[1, 0] * hs_sgn, np.nan),
        np.where(bk0, d_e3_0 * wr_c, np.nan),
        np.where(bk0, d_e3_0 * sl_c, np.nan),
        np.where(bk0, e1[1, 0] * wr_c, np.nan),
        np.where(bk0, e1[1, 0] * hs_sgn, np.nan),
    ]
    mat_nms += [
        "b5_opp_e3_wr", "b5_own_e3_wr", "b5_opp_e3_sl", "b5_own_e3_sl",
        "b5_opp_e3_hs", "b5_diff_e3_wr", "b5_diff_e3_sl", "b5_opp_e1_wr", "b5_opp_e1_hs",
    ]
    b5_mat = np.stack(mat_cols, axis=1).astype(np.float32)
    assert b5_mat.shape[1] == 25, f"b5_mat expected 25 cols, got {b5_mat.shape[1]}"
    return side_blocks[0], side_blocks[1], b5_mat, side_names[0], side_names[1], mat_nms


b5_o_tr, b5_p_tr, b5_m_tr, b5_on, b5_pn, b5_mn = build_b510_pergame_blocks(test=False)
b5_o_te, b5_p_te, b5_m_te, _, _, _ = build_b510_pergame_blocks(test=True)
assert np.isnan(b5_o_tr[~m_g01]).all() and np.isnan(b5_p_tr[~m_g01]).all() and np.isnan(b5_m_tr[~m_g01]).all()
log(f"B510 精煉逐盤特徵就緒：own={b5_o_tr.shape[1]}, opp={b5_p_tr.shape[1]}, mat={b5_m_tr.shape[1]} (合計 {87+87+25} 欄, HD>=2 100% NaN)")


def build_b520_pergame(Z_cur, test=False, ref_X129=None):
    """沿用 B300 乾淨基底 + 精煉對齊 B510 (絕不含稀釋版 B3)，整齊切分 Own / Opp / Match。"""
    p = "t" if test else ""
    Xv = Z_cur["Xt_v1nn" if test else "X_v1nn"].astype(np.float32)
    KG = Z_cur["KGt" if test else "KG"].astype(np.float32)
    HSs, HSc = Z_cur[f"HS{p}_sum" if test else "HS_sum"].astype(np.float32), Z_cur[f"HS{p}_cnt" if test else "HS_cnt"].astype(np.float32)
    OSs, OSc = Z_cur[f"OS{p}_sum" if test else "OS_sum"].astype(np.float32), Z_cur[f"OS{p}_cnt" if test else "OS_cnt"].astype(np.float32)
    SE = Z_cur["SEt" if test else "SE"].astype(np.float32)
    FTH, FTO = Z_cur["FTHt" if test else "FTH"].astype(np.float32), Z_cur["FTOt" if test else "FTO"].astype(np.float32)

    if ref_X129 is not None and not test:
        assert np.allclose(Xv[:50, :129], ref_X129, atol=1e-5, equal_nan=True), "前 129 欄 v1 特徵不匹配"

    cols_v1nn = [str(c) for c in Z_cur["cols_v1nn"]]
    if len(cols_v1nn) != Xv.shape[1]:
        cols_v1nn = list(v30_cols_v1nn[:129]) + [f"nn_u_{i}" for i in range(Xv.shape[1] - 129)]
    cols_kg = list(v30_cols_kg)

    own_b, opp_b, mat_b = [], [], []
    own_n, opp_n, mat_n = [], [], []

    v1o, v1p, v1m = [], [], []
    for i, nm in enumerate(cols_v1nn):
        nl = nm.lower()
        if nl.startswith("t_") or nl.startswith("nb_t") or ("_t_" in nl) or nl.endswith("_t") or nl.startswith("nn_t"):
            v1o.append(i)
        elif nl.startswith("o_") or nl.startswith("nb_o") or ("_o_" in nl) or nl.endswith("_o") or nl.startswith("nn_o"):
            v1p.append(i)
        else:
            v1m.append(i)
    own_b.append(Xv[:, v1o]); own_n += [cols_v1nn[i] for i in v1o]
    opp_b.append(Xv[:, v1p]); opp_n += [cols_v1nn[i] for i in v1p]
    mat_b.append(Xv[:, v1m]); mat_n += [cols_v1nn[i] for i in v1m]

    kgo, kgp, kgm = [], [], []
    for i, nm in enumerate(cols_kg):
        if nm in ("kg_final_wr_t", "kg_final_sl_t"):
            kgm.append(i)
        elif "_o_" in nm or nm.startswith("kg_o"):
            kgp.append(i)
        else:
            kgo.append(i)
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
        own = A[:, :NR] / np.maximum(A[:, NR], 1.0)[:, None]
        opp = A[:, NR + 1:2 * NR + 1] / np.maximum(A[:, 2 * NR + 1], 1.0)[:, None]
        own -= own.mean(1, keepdims=True); opp -= opp.mean(1, keepdims=True)
        eo = ex_soft(own, A[:, NR]); ep = ex_soft(opp, A[:, 2 * NR + 1])
        own_b.append(np.hstack([own, eo[:, None]])); own_n += [f"{nm}_own{r}" for r in range(NR)] + [f"{nm}_eown"]
        opp_b.append(np.hstack([opp, ep[:, None]])); opp_n += [f"{nm}_opp{r}" for r in range(NR)] + [f"{nm}_eopp"]
        if nm == "fth":
            fth_eo, fth_ep = eo, ep
        else:
            fto_ep = ep

    f96 = fa96_te if test else fa96_tr; f48 = fa48_te if test else fa48_tr
    own_b.append(f96[:, :48]); own_n += [f"fa96_o_{i}" for i in range(48)]
    opp_b.append(f96[:, 48:]); opp_n += [f"fa96_p_{i}" for i in range(48)]
    own_b.append(np.hstack([f48[:, :12], f48[:, 24:30]])); own_n += fa48_names[:12] + fa48_names[24:30]
    opp_b.append(np.hstack([f48[:, 12:24], f48[:, 30:36]])); opp_n += fa48_names[12:24] + fa48_names[30:36]
    mat_b.append(f48[:, 36:]); mat_n += fa48_names[36:]

    own_b.append(dhs_own_te if test else dhs_own_tr); own_n += dhs_own_cols
    opp_b.append(dhs_opp_te if test else dhs_opp_tr); opp_n += dhs_opp_cols
    mat_b.append(dhs_mat_te if test else dhs_mat_tr); mat_n += dhs_mat_cols

    wr_ = wr_te if test else wr_tr; sl_ = sl_te if test else sl_tr
    hd_ = (hd_te if test else hd_tr).astype(np.float32); isb_ = (isb_te if test else isb_tr).astype(np.float32)
    hs_sgn = (2.0 * isb_ - 1.0) * hd_
    wr_c = wr_ - 0.5; sl_c = np.tanh(sl_ / 20.0)
    opp_strs = [fth_ep, fto_ep, se_opp[0], se_opp[1], f96[:, 58], f48[:, 12]]
    own_strs = [fth_eo, se_own[0], f96[:, 10], f48[:, 0]]
    inter, inter_n = [], []
    for rnm, rval in [("wr", wr_c), ("sl", sl_c)]:
        for oi, ov in enumerate(opp_strs):
            inter.append(ov * rval); inter_n.append(f"int_opp{oi}_{rnm}")
        for oi, ov in enumerate(own_strs):
            inter.append(ov * rval); inter_n.append(f"int_own{oi}_{rnm}")
    inter += [
        hs_sgn, wr_c * hs_sgn, fth_ep - fth_eo, fto_ep - fth_eo,
        f96[:, 58] - f96[:, 10], f48[:, 12] - f48[:, 0], wr_c * (f48[:, 12] - f48[:, 0]),
        sl_c * (f48[:, 12] - f48[:, 0]), np.where(hd_ == 1, 1.0, 0.0), np.where(hd_ >= 2, 1.0, 0.0),
    ]
    inter_n += [
        "hs_sgn", "wr_hs_sgn", "diff_fth_e", "diff_fto_e",
        "diff_fa_e", "diff_fa_e3", "wr_diff_fa3", "sl_diff_fa3", "is_hd1", "is_hd2",
    ]
    for oi, ov in enumerate(opp_strs):
        inter.append(ov * hs_sgn); inter_n.append(f"int_opp{oi}_hs")
    mat_b.append(np.stack(inter, 1)); mat_n += inter_n

    # 併入精煉對齊 B510 區塊
    own_b.append(b5_o_te if test else b5_o_tr); own_n += b5_on
    opp_b.append(b5_p_te if test else b5_p_tr); opp_n += b5_pn
    mat_b.append(b5_m_te if test else b5_m_tr); mat_n += b5_mn

    return (
        np.hstack(own_b).astype(np.float32),
        np.hstack(opp_b).astype(np.float32),
        np.hstack(mat_b).astype(np.float32),
        own_n, opp_n, mat_n,
    )


def compute_move_weighted_b510_q(flat_idx, off_idx, n_q, test=False):
    """使用 np.add.reduceat 建構對齊 B510 手數加權題目特徵 (108 欄)。"""
    sums = b5_al["sums_te"] if test else b5_al["sums_tr"]
    cnts = b5_al["cnts_te"] if test else b5_al["cnts_tr"]
    wsums = b5_al["wsums_te"] if test else b5_al["wsums_tr"]
    wcnts = b5_al["wcnts_te"] if test else b5_al["wcnts_tr"]
    qsum_map = b5_al["qsum_te"] if test else b5_al["qsum_tr"]

    ar = np.arange(NR, dtype=np.float64)[None, :]
    starts = off_idx[:-1]
    out_blocks, out_names = [], []
    e_dict = {}

    for sd, sd_nm in [(0, "own"), (1, "opp")]:
        for sg, sg_nm in [(0, "all"), (1, "op"), (2, "mid"), (3, "end")]:
            q_s = np.add.reduceat(sums[sd, sg, flat_idx], starts, axis=0).astype(np.float64)
            q_c = np.add.reduceat(cnts[sd, sg, flat_idx], starts, axis=0).astype(np.float64)
            ok = q_c > 0
            cs = np.maximum(q_c, 1.0)
            q_m = q_s / cs[:, None]
            q_m -= q_m.mean(1, keepdims=True)
            q_m[~ok] = 0.0
            e_sub = {}
            for temp in (5.0, 20.0, 60.0):
                z = (q_m * cs[:, None]) / temp
                z -= z.max(1, keepdims=True)
                p = np.exp(z)
                p /= np.maximum(p.sum(1, keepdims=True), 1e-12)
                e_sub[temp] = np.where(ok, (p * ar).sum(1), np.nan).astype(np.float32)
            e_dict[(sd, sg)] = e_sub
            if sg == 0:
                out_blocks.append(q_m.astype(np.float32))
                out_names += [f"qmw_b5_{sd_nm}_all_lp{r}" for r in range(NR)]
                out_blocks.append(np.stack([e_sub[5.0], e_sub[20.0], e_sub[60.0], np.log1p(q_c).astype(np.float32)], axis=1))
                out_names += [f"qmw_b5_{sd_nm}_all_e5", f"qmw_b5_{sd_nm}_all_e20", f"qmw_b5_{sd_nm}_all_e60", f"qmw_b5_{sd_nm}_all_cnt"]
            else:
                if sg == 2:
                    out_blocks.append(q_m.astype(np.float32))
                    out_names += [f"qmw_b5_{sd_nm}_mid_lp{r}" for r in range(NR)]
                out_blocks.append(np.stack([e_sub[20.0], e_sub[60.0], np.log1p(q_c).astype(np.float32)], axis=1))
                out_names += [f"qmw_b5_{sd_nm}_{sg_nm}_e20", f"qmw_b5_{sd_nm}_{sg_nm}_e60", f"qmw_b5_{sd_nm}_{sg_nm}_cnt"]

        # wlpt all-stage 22/2=11 欄 (lp10 + e20)
        qw_s = np.add.reduceat(wsums[sd, 0, flat_idx], starts, axis=0).astype(np.float64)
        qw_c = np.add.reduceat(wcnts[sd, 0, flat_idx], starts, axis=0).astype(np.float64)
        wok = qw_c > 0
        wcs = np.maximum(qw_c, 1.0)
        qw_m = qw_s / wcs[:, None]
        qw_m -= qw_m.mean(1, keepdims=True)
        qw_m[~wok] = 0.0
        zw = (qw_m * wcs[:, None]) / 20.0
        zw -= zw.max(1, keepdims=True)
        pw = np.exp(zw); pw /= np.maximum(pw.sum(1, keepdims=True), 1e-12)
        w_e20 = np.where(wok, (pw * ar).sum(1), np.nan).astype(np.float32)
        out_blocks.append(qw_m.astype(np.float32))
        out_names += [f"qmw_b5_{sd_nm}_all_wlp{r}" for r in range(NR)]
        out_blocks.append(w_e20[:, None])
        out_names.append(f"qmw_b5_{sd_nm}_all_we20")

        # 題內手數加權 gap / top1 / ent (all:3 + mid top1/ent:2 = 5 欄)
        qc_all = np.add.reduceat(cnts[sd, 0, flat_idx], starts, axis=0).astype(np.float64)
        qc_mid = np.add.reduceat(cnts[sd, 2, flat_idx], starts, axis=0).astype(np.float64)
        sc_cols = []
        for skey in ("gap", "top1", "ent"):
            qs_v = np.add.reduceat(qsum_map[skey][sd, 0, flat_idx], starts, axis=0).astype(np.float64)
            sc_cols.append(np.where(qc_all > 0, qs_v / np.maximum(qc_all, 1.0), np.nan).astype(np.float32))
        for skey in ("top1", "ent"):
            qs_v = np.add.reduceat(qsum_map[skey][sd, 2, flat_idx], starts, axis=0).astype(np.float64)
            sc_cols.append(np.where(qc_mid > 0, qs_v / np.maximum(qc_mid, 1.0), np.nan).astype(np.float32))
        out_blocks.append(np.stack(sc_cols, axis=1))
        out_names += [f"qmw_b5_{sd_nm}_all_gap", f"qmw_b5_{sd_nm}_all_top1", f"qmw_b5_{sd_nm}_all_ent", f"qmw_b5_{sd_nm}_mid_top1", f"qmw_b5_{sd_nm}_mid_ent"]

    # 階段演化與攻防差 (10)
    dblks, dnms = [], []
    for sd, sd_nm in [(0, "own"), (1, "opp")]:
        dblks += [e_dict[(sd, 2)][20.0] - e_dict[(sd, 1)][20.0], e_dict[(sd, 3)][20.0] - e_dict[(sd, 2)][20.0], e_dict[(sd, 3)][20.0] - e_dict[(sd, 1)][20.0]]
        dnms += [f"qmw_b5_{sd_nm}_d_mid_op", f"qmw_b5_{sd_nm}_d_end_mid", f"qmw_b5_{sd_nm}_d_end_op"]
    for sg, sg_nm in [(0, "all"), (1, "op"), (2, "mid"), (3, "end")]:
        dblks.append(e_dict[(1, sg)][20.0] - e_dict[(0, sg)][20.0])
        dnms.append(f"qmw_b5_diff_{sg_nm}_e20")
    out_blocks.append(np.stack(dblks, axis=1).astype(np.float32))
    out_names += dnms

    Q_mat = np.hstack(out_blocks).astype(np.float32)
    assert Q_mat.shape[1] == 108, f"qmw_b510 expected 108 cols, got {Q_mat.shape[1]}"
    return Q_mat, out_names


# =============================================================================
# Step 1 (B521): HD<=1 逐盤 LR + GPU CatBoost 與手數精準加權貝氏/BT v6
# =============================================================================
log("\n" + "=" * 78)
log("Step 1 (B521): HD<=1 逐盤雙分類器 (LR + GPU CatBoost) 與手數精準加權貝氏/BT v6...")

if os.path.exists(B521_PG_NPZ) and os.path.exists(B521_BAYES_NPZ):
    log(f"偵測到既有 B521 快取，直接載入：{B521_BAYES_NPZ}")
    z521_b = load_npz(B521_BAYES_NPZ)
    z521_p = load_npz(B521_PG_NPZ)
    oof_b521 = z521_b["oof"].astype(np.float32)
    P_b521 = z521_b["P"].astype(np.float32)
    oof_b510_pure = z521_b["oof_b510_pure"].astype(np.float32)
    P_b510_pure = z521_b["P_b510_pure"].astype(np.float32)
    BQ_v6_tr = z521_b["BQ_v6_tr"].astype(np.float32)
    BQ_v6_te = z521_b["BQ_v6_te"].astype(np.float32)
    qmw_b5_tr = z521_b["qmw_tr"].astype(np.float32)
    qmw_b5_te = z521_b["qmw_te"].astype(np.float32)
    qmw_b5_cols = [str(c) for c in z521_b["qmw_cols"]]
    lr_pg_oof = {"own": z521_p["lr_own_oof"], "opp": z521_p["lr_opp_oof"], "joint": z521_p["lr_jnt_oof"]}
    lr_pg_te = {"own": z521_p["lr_own_te"], "opp": z521_p["lr_opp_te"], "joint": z521_p["lr_jnt_te"]}
    cb_pg_oof = {"own": z521_p["cb_own_oof"], "opp": z521_p["cb_opp_oof"], "joint": z521_p["cb_jnt_oof"]}
    cb_pg_te = {"own": z521_p["cb_own_te"], "opp": z521_p["cb_opp_te"], "joint": z521_p["cb_jnt_te"]}
    eval_full(oof_b510_pure, y, nq, hd2_q_tr, label="B521 Cached B510Only Bayes")
    eval_full(oof_b521, y, nq, hd2_q_tr, label="B521 Cached Bayes/BT v6")
    del z521_b, z521_p
else:
    Xo_v30, Xp_v30, Xm_v30, _, _, _ = build_b520_pergame(Z30, test=False)
    Xo_te, Xp_te, Xm_te, _, _, _ = build_b520_pergame(Z30, test=True)
    Xj_v30 = np.hstack([Xo_v30, Xp_v30, Xm_v30]).astype(np.float32)
    Xj_te = np.hstack([Xo_te, Xp_te, Xm_te]).astype(np.float32)
    log(f"B521 v30 逐盤維度：Own={Xo_v30.shape[1]}, Opp={Xp_v30.shape[1]}, Match={Xm_v30.shape[1]} (Joint={Xj_v30.shape[1]})")

    a4d_g01 = m_g01 & g_in_q & (g_y >= 3) & (g_y <= 7)

    # 1) 逐盤線性 LogisticRegression OOF (嚴格於 HD<=1 擬合，對照組為 B310 0.5266)
    lr_pg_oof, lr_pg_te = {}, {}
    for sname, Xtr_s, Xte_s in [("own", Xo_v30, Xo_te), ("opp", Xp_v30, Xp_te), ("joint", Xj_v30, Xj_te)]:
        oof_lp = np.zeros((N_G, NR), dtype=np.float32)
        te_lp = np.zeros((N_TE_GAMES, NR), dtype=np.float32)
        for k in range(5):
            tr = g_in_q & m_g01 & (fold_g != k)
            va = (fold_g == k)
            med, sc = fit_norm(Xtr_s[tr])
            Ztr = apply_norm_f32(Xtr_s[tr], med, sc)
            Zva = apply_norm_f32(Xtr_s[va], med, sc)
            Zte = apply_norm_f32(Xte_s, med, sc)
            clf = LogisticRegression(C=0.15, max_iter=250, tol=1e-3, solver="lbfgs")
            clf.fit(Ztr, g_y[tr])
            lva = clf.predict_log_proba(Zva); lva -= lva.mean(1, keepdims=True)
            lte = clf.predict_log_proba(Zte); lte -= lte.mean(1, keepdims=True)
            oof_lp[va] = lva.astype(np.float32)
            te_lp += lte.astype(np.float32) / 5.0
        lr_pg_oof[sname] = oof_lp; lr_pg_te[sname] = te_lp
        p_o = softmax_from_lp(oof_lp)
        sc_01 = float(score_arr(pick(p_o[m_g01 & g_in_q]), g_y[m_g01 & g_in_q]).mean())
        sc_a4 = float(score_arr(pick(p_o[a4d_g01]), g_y[a4d_g01]).mean())
        log(f"  B521 線性逐盤 {sname:5s}: 1-game(HD<=1)={sc_01:.4f}, A..4D={sc_a4:.4f}")

    # 2) GPU CatBoost 逐盤 5 折 (嚴格於 HD<=1 擬合，專供 B523 GBDT 使用)
    cb_pg_oof, cb_pg_te = {}, {}
    torch.cuda.empty_cache()
    for sname, Xtr_s, Xte_s in [("own", Xo_v30, Xo_te), ("opp", Xp_v30, Xp_te), ("joint", Xj_v30, Xj_te)]:
        oof_lp = np.zeros((N_G, NR), dtype=np.float32)
        te_lp = np.zeros((N_TE_GAMES, NR), dtype=np.float32)
        for k in range(5):
            tr = g_in_q & m_g01 & (fold_g != k)
            va = (fold_g == k)
            cb = CatBoostClassifier(
                iterations=1200, depth=6, learning_rate=0.07, l2_leaf_reg=10.0,
                loss_function="MultiClass", task_type="GPU", gpu_ram_part=0.70,
                random_seed=SEED + k, verbose=0,
            )
            cb.fit(Xtr_s[tr], g_y[tr])
            pva = np.clip(cb.predict_proba(Xtr_s[va]), 1e-6, 1.0)
            pte = np.clip(cb.predict_proba(Xte_s), 1e-6, 1.0)
            lva = np.log(pva); lva -= lva.mean(1, keepdims=True)
            lte = np.log(pte); lte -= lte.mean(1, keepdims=True)
            oof_lp[va] = lva.astype(np.float32)
            te_lp += lte.astype(np.float32) / 5.0
            del cb
        cb_pg_oof[sname] = oof_lp; cb_pg_te[sname] = te_lp
        p_o = softmax_from_lp(oof_lp)
        sc_01 = float(score_arr(pick(p_o[m_g01 & g_in_q]), g_y[m_g01 & g_in_q]).mean())
        sc_a4 = float(score_arr(pick(p_o[a4d_g01]), g_y[a4d_g01]).mean())
        log(f"  B521 GPU CatBoost 逐盤 {sname:5s}: 1-game(HD<=1)={sc_01:.4f}, A..4D={sc_a4:.4f}")

    del Xo_v30, Xp_v30, Xm_v30, Xj_v30, Xo_te, Xp_te, Xm_te, Xj_te
    gc.collect(); torch.cuda.empty_cache()

    # 3) 對齊 B510 手數加權題目特徵 + 獨立 B510Only Bayes 檢驗
    qmw_b5_tr, qmw_b5_cols = compute_move_weighted_b510_q(qf, qo, N_Q, test=False)
    qmw_b5_te, _ = compute_move_weighted_b510_q(tf, to, N_QT, test=True)
    oh_n_tr = np.stack([(nq == k) for k in NS], axis=1).astype(np.float32)
    oh_n_te = np.stack([(nt == k) for k in NS], axis=1).astype(np.float32)

    X_b510_q_tr = np.hstack([qmw_b5_tr, hd1_frac_tr[:, None], oh_n_tr]).astype(np.float32)
    X_b510_q_te = np.hstack([qmw_b5_te, hd1_frac_te[:, None], oh_n_te]).astype(np.float32)
    oof_b510_pure = np.zeros((N_Q, NR), dtype=np.float32)
    P_b510_pure = np.zeros((N_QT, NR), dtype=np.float32)
    for k in range(5):
        tr = (cvf != k) & m_q01
        va = (cvf == k)
        med, sc = fit_norm(X_b510_q_tr[tr])
        Ztr = apply_norm_f32(X_b510_q_tr[tr], med, sc, clip=8.0)
        Zva = apply_norm_f32(X_b510_q_tr[va], med, sc, clip=8.0)
        Zte = apply_norm_f32(X_b510_q_te, med, sc, clip=8.0)
        clf_mc = LogisticRegression(C=0.20, max_iter=350, tol=1e-3, solver="lbfgs")
        clf_mc.fit(Ztr, y[tr])
        p_va_mc = clf_mc.predict_proba(Zva).astype(np.float32)
        p_te_mc = clf_mc.predict_proba(Zte).astype(np.float32)
        q_va_o = np.zeros((va.sum(), NR - 1), dtype=np.float32)
        q_te_o = np.zeros((N_QT, NR - 1), dtype=np.float32)
        for r_t in range(NR - 1):
            c_ord = LogisticRegression(C=0.15, max_iter=250, tol=1e-3, solver="lbfgs")
            c_ord.fit(Ztr, (y[tr] > r_t).astype(np.int64))
            q_va_o[:, r_t] = c_ord.predict_proba(Zva)[:, 1]
            q_te_o[:, r_t] = c_ord.predict_proba(Zte)[:, 1]
        oof_b510_pure[va] = 0.55 * p_va_mc + 0.45 * cum_to_probs(q_va_o)
        P_b510_pure += (0.55 * p_te_mc + 0.45 * cum_to_probs(q_te_o)) / 5.0
    del X_b510_q_tr, X_b510_q_te
    eval_full(oof_b510_pure, y, nq, hd2_q_tr, label="B521 B510Only Bayes")

    # 4) Full B521 Bayes/BT v6 (融合 qmw_b510 + qmw_fa + 逐盤線性對數機率 + 11 題內純量)
    z310_b = load_npz(B310_BAYES_NPZ)
    qmw_fa_tr = z310_b["qmw_tr"].astype(np.float32)
    qmw_fa_te = z310_b["qmw_te"].astype(np.float32)
    qmw_fa_cols = [str(c) for c in z310_b["qmw_cols"]]
    oof_b310_ref = z310_b["oof"].astype(np.float32)
    del z310_b

    def build_b521_bayes_mat(flat_idx, off_idx, n_q, qb5_mat, qfa_mat, lro, lrp, lrj, hd_g, wr_g, sl_g, isb_g, n_vals, test_f=False):
        s_o = expected_from_lp(lro)
        s_p = expected_from_lp(lrp)
        s_j = expected_from_lp(lrj)
        wr_s = np.where(np.isfinite(wr_g), wr_g, 0.5).astype(np.float32)
        sl_s = np.tanh(np.where(np.isfinite(sl_g), sl_g, 0.0) / 20.0).astype(np.float32)
        hs_g = ((2.0 * isb_g - 1.0) * hd_g).astype(np.float32)
        bt_1 = s_p + 0.60 * (wr_s - 0.5) + 0.45 * sl_s - 0.55 * hs_g
        lp_src = b5_al["lp_te"] if test_f else b5_al["lp_tr"]
        c_src = b5_al["cnts_te"] if test_f else b5_al["cnts_tr"]
        b5_oe3, _ = calc_expected_soft(lp_src[0, 0], c_src[0, 0], 3.0)
        b5_pe3, _ = calc_expected_soft(lp_src[1, 0], c_src[1, 0], 3.0)
        scalars = np.stack([
            s_o, s_p, s_j, bt_1, b5_oe3, b5_pe3, b5_pe3 - b5_oe3,
            wr_s, sl_s, hs_g, (hd_g == 1).astype(np.float32),
        ], axis=1).astype(np.float32)
        agg = fast_question_stats_b5(flat_idx, off_idx, n_q, [lro, lrp, lrj], scalars)
        sq = np.sqrt(np.maximum(n_vals, 1.0)).astype(np.float32)[:, None]
        lp_sum_lro = agg[:, 0:NR] * sq
        lp_sum_lrp = agg[:, 2 * NR:3 * NR] * sq
        lp_sum_lrj = agg[:, 4 * NR:5 * NR] * sq
        oh_n = np.stack([(n_vals == k) for k in NS], axis=1).astype(np.float32)
        return np.hstack([qb5_mat, qfa_mat, lp_sum_lro, lp_sum_lrp, lp_sum_lrj, agg, oh_n]).astype(np.float32)

    X_b521_tr = build_b521_bayes_mat(
        qf, qo, N_Q, qmw_b5_tr, qmw_fa_tr, lr_pg_oof["own"], lr_pg_oof["opp"], lr_pg_oof["joint"],
        hd_tr, wr_tr, sl_tr, isb_tr, nq, test_f=False,
    )
    X_b521_te = build_b521_bayes_mat(
        tf, to, N_QT, qmw_b5_te, qmw_fa_te, lr_pg_te["own"], lr_pg_te["opp"], lr_pg_te["joint"],
        hd_te, wr_te, sl_te, isb_te, nt, test_f=True,
    )

    oof_b521 = np.zeros((N_Q, NR), dtype=np.float32)
    P_b521 = np.zeros((N_QT, NR), dtype=np.float32)
    for k in range(5):
        tr = (cvf != k) & m_q01
        va = (cvf == k)
        med, sc = fit_norm(X_b521_tr[tr])
        Ztr = apply_norm_f32(X_b521_tr[tr], med, sc, clip=8.0)
        Zva = apply_norm_f32(X_b521_tr[va], med, sc, clip=8.0)
        Zte = apply_norm_f32(X_b521_te, med, sc, clip=8.0)

        clf_mc = LogisticRegression(C=0.20, max_iter=350, tol=1e-3, solver="lbfgs")
        clf_mc.fit(Ztr, y[tr])
        p_va_mc = clf_mc.predict_proba(Zva).astype(np.float32)
        p_te_mc = clf_mc.predict_proba(Zte).astype(np.float32)

        q_va_o = np.zeros((va.sum(), NR - 1), dtype=np.float32)
        q_te_o = np.zeros((N_QT, NR - 1), dtype=np.float32)
        for r_t in range(NR - 1):
            c_ord = LogisticRegression(C=0.15, max_iter=250, tol=1e-3, solver="lbfgs")
            c_ord.fit(Ztr, (y[tr] > r_t).astype(np.int64))
            q_va_o[:, r_t] = c_ord.predict_proba(Zva)[:, 1]
            q_te_o[:, r_t] = c_ord.predict_proba(Zte)[:, 1]

        oof_b521[va] = 0.55 * p_va_mc + 0.45 * cum_to_probs(q_va_o)
        P_b521 += (0.55 * p_te_mc + 0.45 * cum_to_probs(q_te_o)) / 5.0

    eval_full(oof_b310_ref, y, nq, hd2_q_tr, label="Ref B310 Bayes/BT v3")
    eval_full(oof_b521, y, nq, hd2_q_tr, label="B521 Bayes/BT v6")
    del X_b521_tr, X_b521_te, oof_b310_ref

    # 5) 零樹洩漏 BQ_v6 題目背景特徵 (供 B522 MIL 使用)
    def build_bq_v6(p_521, p_b5, qb5_mat, qfa_mat, flat_idx, off_idx, n_q):
        ar_r = np.arange(NR, dtype=np.float32)[None, :]
        lp_521 = np.log(np.clip(p_521, 1e-6, 1.0)) / 5.0
        ex_521 = (p_521 * ar_r).sum(1, keepdims=True) / 9.0
        lp_b5 = np.log(np.clip(p_b5, 1e-6, 1.0)) / 5.0
        ex_b5 = (p_b5 * ar_r).sum(1, keepdims=True) / 9.0

        pick_b5 = [
            i for i, nm in enumerate(qmw_b5_cols)
            if ("_all_lp" in nm) or nm.endswith("_e20") or nm.endswith("_e60") or nm.endswith("_cnt")
            or nm.endswith("_we20") or ("_d_" in nm) or ("_diff_" in nm)
            or nm.endswith("_all_gap") or nm.endswith("_all_top1") or nm.endswith("_all_ent")
        ]
        pick_fa = [
            i for i, nm in enumerate(qmw_fa_cols)
            if ("_lp" in nm) or nm.endswith("_e20") or nm.endswith("_e60") or nm.endswith("_cnt") or ("_d_" in nm) or ("_diff_" in nm)
        ]
        is_tr = (n_q == N_Q)
        wr_s = np.where(np.isfinite(wr_tr if is_tr else wr_te), wr_tr if is_tr else wr_te, 0.5).astype(np.float32)
        sl_s = np.tanh(np.where(np.isfinite(sl_tr if is_tr else sl_te), sl_tr if is_tr else sl_te, 0.0) / 20.0).astype(np.float32)
        hd_s = hd_tr if is_tr else hd_te
        q_cnts = np.diff(off_idx).astype(np.float32)
        hd1_r = np.add.reduceat((hd_s[flat_idx] == 1).astype(np.float32), off_idx[:-1]) / q_cnts
        wr_m = np.add.reduceat(wr_s[flat_idx], off_idx[:-1]) / q_cnts
        sl_m = np.add.reduceat(sl_s[flat_idx], off_idx[:-1]) / q_cnts
        return np.hstack([
            lp_521, ex_521, lp_b5, ex_b5,
            qb5_mat[:, pick_b5], qfa_mat[:, pick_fa],
            np.stack([hd1_r, wr_m, sl_m], axis=1),
        ]).astype(np.float32)

    BQ_v6_tr = build_bq_v6(oof_b521, oof_b510_pure, qmw_b5_tr, qmw_fa_tr, qf, qo, N_Q)
    BQ_v6_te = build_bq_v6(P_b521, P_b510_pure, qmw_b5_te, qmw_fa_te, tf, to, N_QT)
    log(f"BQ_v6 零樹洩漏題目背景維度 = {BQ_v6_tr.shape[1]} 欄")

    save_npz_atomic(
        B521_BAYES_NPZ,
        oof=oof_b521, P=P_b521,
        oof_b510_pure=oof_b510_pure, P_b510_pure=P_b510_pure,
        BQ_v6_tr=BQ_v6_tr, BQ_v6_te=BQ_v6_te,
        qmw_tr=qmw_b5_tr, qmw_te=qmw_b5_te, qmw_cols=np.array(qmw_b5_cols),
        y=y, n=nq, cvf=cvf, question_id=qid, hd2_q_tr=hd2_q_tr,
    )
    save_npz_atomic(
        B521_PG_NPZ,
        lr_own_oof=lr_pg_oof["own"], lr_opp_oof=lr_pg_oof["opp"], lr_jnt_oof=lr_pg_oof["joint"],
        lr_own_te=lr_pg_te["own"], lr_opp_te=lr_pg_te["opp"], lr_jnt_te=lr_pg_te["joint"],
        cb_own_oof=cb_pg_oof["own"], cb_opp_oof=cb_pg_oof["opp"], cb_jnt_oof=cb_pg_oof["joint"],
        cb_own_te=cb_pg_te["own"], cb_opp_te=cb_pg_te["opp"], cb_jnt_te=cb_pg_te["joint"],
    )
    del qmw_fa_tr, qmw_fa_te


# =============================================================================
# Step 2 (B522): 乾淨高訊噪 GPU-Resident MIL (6 架構 × 3 資料 × 3 種子 = 54 模型, HD<=1 聚焦)
# =============================================================================
log("\n" + "=" * 78)
log("Step 2 (B522): 訓練 54 個乾淨高訊噪 GPU-Resident MIL (B320 基底 + 對齊 B510 + HD<=1 唯一去重)...")

B522_ARCHS = [
    "DualStreamMIL_B6",
    "DualFiLMMIL_B6",
    "CrossGatedDual_B6",
    "SetAttnDualMIL_B6",
    "ResFusedMIL_B6",
    "MoveWeightedE1_B6",
]
B522_EPOCHS = {a: (1 if a == "MoveWeightedE1_B6" else 2) for a in B522_ARCHS}


def pad_index(flat, off, fill):
    I = np.full((len(off) - 1, MAXG), fill, dtype=np.int64)
    for i in range(len(off) - 1):
        s, e = off[i], off[i + 1]
        I[i, :e - s] = flat[s:e]
    return I


def ctx_v1070(PA, n_arr):
    oh = np.stack([(n_arr == k) for k in NS], axis=1).astype(np.float32)
    return np.hstack([
        np.log(np.clip(PA, 1e-6, 1.0)) / 5.0,
        (PA * np.arange(NR, dtype=np.float32)).sum(1, keepdims=True) / 9.0,
        oh,
    ]).astype(np.float32)


class B6MILNet(nn.Module):
    def __init__(self, arch, d_all, idx_own, idx_opp, d_pa_oh, d_bq):
        super().__init__()
        self.arch = arch
        self.register_buffer("idx_own", torch.tensor(idx_own, dtype=torch.long))
        self.register_buffer("idx_opp", torch.tensor(idx_opp, dtype=torch.long))
        self.bq_bot = nn.Sequential(nn.Dropout(0.15), nn.Linear(d_bq, 48), nn.GELU())
        cdim = d_pa_oh + 48

        if arch == "DualStreamMIL_B6":
            h = 112
            self.enc_own = nn.Sequential(nn.Dropout(0.15), nn.Linear(len(idx_own), 224), nn.GELU(), nn.Dropout(0.30), nn.Linear(224, h), nn.GELU())
            self.enc_opp = nn.Sequential(nn.Dropout(0.15), nn.Linear(len(idx_opp), 224), nn.GELU(), nn.Dropout(0.30), nn.Linear(224, h), nn.GELU())
            self.head = nn.Sequential(nn.Linear((h * 2) * 3 + cdim, 288), nn.GELU(), nn.Dropout(0.30), nn.Linear(288, NR - 1))
        elif arch in ("DualFiLMMIL_B6", "CrossGatedDual_B6"):
            h = 112
            self.enc_own = nn.Sequential(nn.Dropout(0.15), nn.Linear(len(idx_own), 224), nn.GELU(), nn.Dropout(0.30), nn.Linear(224, h), nn.GELU())
            self.enc_opp = nn.Sequential(nn.Dropout(0.15), nn.Linear(len(idx_opp), 224), nn.GELU(), nn.Dropout(0.30), nn.Linear(224, h), nn.GELU())
            if arch == "DualFiLMMIL_B6":
                self.film_g = nn.Linear(h, h); self.film_b = nn.Linear(h, h)
            else:
                self.g_o2p = nn.Linear(h, h); self.g_p2o = nn.Linear(h, h)
            self.head = nn.Sequential(nn.Linear((h * 2) * 2 + cdim, 288), nn.GELU(), nn.Dropout(0.30), nn.Linear(288, NR - 1))
        elif arch == "SetAttnDualMIL_B6":
            h = 112
            d_m = h * 2  # 224 = 4 * 56
            self.enc_own = nn.Sequential(nn.Dropout(0.15), nn.Linear(len(idx_own), 224), nn.GELU(), nn.Dropout(0.30), nn.Linear(224, h), nn.GELU())
            self.enc_opp = nn.Sequential(nn.Dropout(0.15), nn.Linear(len(idx_opp), 224), nn.GELU(), nn.Dropout(0.30), nn.Linear(224, h), nn.GELU())
            self.ln_attn = nn.LayerNorm(d_m)
            self.qkv = nn.Linear(d_m, d_m * 3)
            self.proj_attn = nn.Linear(d_m, d_m)
            self.drop_attn = nn.Dropout(0.15)
            self.head = nn.Sequential(nn.Linear(d_m * 3 + cdim, 320), nn.GELU(), nn.Dropout(0.30), nn.Linear(320, NR - 1))
        elif arch == "ResFusedMIL_B6":
            self.proj = nn.Linear(d_all, 144)
            self.enc = nn.Sequential(nn.Dropout(0.15), nn.Linear(d_all, 288), nn.LayerNorm(288), nn.GELU(), nn.Dropout(0.30), nn.Linear(288, 144))
            self.head = nn.Sequential(nn.Linear(144 * 3 + cdim, 288), nn.GELU(), nn.Dropout(0.30), nn.Linear(288, NR - 1))
        else:  # MoveWeightedE1_B6
            self.enc = nn.Sequential(nn.Dropout(0.15), nn.Linear(d_all, 288), nn.GELU(), nn.Dropout(0.30), nn.Linear(288, 144), nn.GELU())
            self.head = nn.Sequential(nn.Linear(144 * 3 + cdim, 288), nn.GELU(), nn.Dropout(0.30), nn.Linear(288, NR - 1))

    def pool_mu_sd(self, h, M):
        hf = h.float()
        mf = M.unsqueeze(-1).float()
        cnt = mf.sum(1).clamp(min=1.0)
        mu = (hf * mf).sum(1) / cnt
        sd = (((hf - mu.unsqueeze(1)) ** 2) * mf).sum(1).div(cnt).clamp(min=1e-6).sqrt()
        return mu, sd

    def forward(self, X, Mw, M, C_pa, C_bq):
        cx = torch.cat([C_pa.float(), self.bq_bot(C_bq.float())], dim=1)
        if self.arch == "DualStreamMIL_B6":
            ho = self.enc_own(X.index_select(2, self.idx_own))
            hp = self.enc_opp(X.index_select(2, self.idx_opp))
            h = torch.cat([ho, hp], dim=-1)
            mu, sd = self.pool_mu_sd(h, M)
            wm = (Mw.float() * M.float()).unsqueeze(-1)
            mu_w = (h.float() * wm).sum(1) / wm.sum(1).clamp(min=1e-6)
            return self.head(torch.cat([mu, sd, mu_w, cx], dim=1))
        elif self.arch == "DualFiLMMIL_B6":
            ho = self.enc_own(X.index_select(2, self.idx_own))
            hp = self.enc_opp(X.index_select(2, self.idx_opp))
            ho = ho * (1.0 + 0.5 * torch.tanh(self.film_g(hp))) + 0.5 * self.film_b(hp)
            mu, sd = self.pool_mu_sd(torch.cat([ho, hp], dim=-1), M)
            return self.head(torch.cat([mu, sd, cx], dim=1))
        elif self.arch == "CrossGatedDual_B6":
            ho = self.enc_own(X.index_select(2, self.idx_own))
            hp = self.enc_opp(X.index_select(2, self.idx_opp))
            ho2 = ho * torch.sigmoid(self.g_o2p(hp))
            hp2 = hp * torch.sigmoid(self.g_p2o(ho))
            mu, sd = self.pool_mu_sd(torch.cat([ho2, hp2], dim=-1), M)
            return self.head(torch.cat([mu, sd, cx], dim=1))
        elif self.arch == "SetAttnDualMIL_B6":
            B, G, _ = X.shape
            hs = torch.cat([self.enc_own(X.index_select(2, self.idx_own)), self.enc_opp(X.index_select(2, self.idx_opp))], dim=-1)
            zn = self.ln_attn(hs).float()
            qkv = self.qkv(zn).view(B, G, 3, 4, 56).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            att = (q @ k.transpose(-2, -1)) * (56.0 ** -0.5)
            att = F.softmax(att.float().masked_fill((~M).unsqueeze(1).unsqueeze(2), -1e4), dim=-1).to(v.dtype)
            out_att = (self.drop_attn(att) @ v).transpose(1, 2).contiguous().view(B, G, 224)
            hs2 = (hs.float() + self.proj_attn(out_att).float()) * M.unsqueeze(-1).float()
            mu, sd = self.pool_mu_sd(hs2, M)
            wm = (Mw.float() * M.float()).unsqueeze(-1)
            mu_w = (hs2 * wm).sum(1) / wm.sum(1).clamp(min=1e-6)
            return self.head(torch.cat([mu, sd, mu_w, cx], dim=1))
        elif self.arch == "ResFusedMIL_B6":
            h = F.gelu(self.enc(X) + self.proj(X))
            mu, sd = self.pool_mu_sd(h, M)
            hf = h.float(); mf = M.unsqueeze(-1).bool(); cnt = mf.sum(1)
            h_min = hf.masked_fill(~mf, 1e9).min(1).values
            h_max = hf.masked_fill(~mf, -1e9).max(1).values
            h_sum = (hf * mf.float()).sum(1)
            mu_tr = (h_sum - h_min - h_max) / (cnt.float() - 2.0).clamp(min=1.0)
            mu_tr = torch.where(cnt >= 5, mu_tr, mu)
            return self.head(torch.cat([mu, sd, mu_tr, cx], dim=1))
        else:  # MoveWeightedE1_B6
            h = self.enc(X)
            mu, sd = self.pool_mu_sd(h, M)
            wm = (Mw.float() * M.float()).unsqueeze(-1)
            mu_w = (h.float() * wm).sum(1) / wm.sum(1).clamp(min=1e-6)
            return self.head(torch.cat([mu, sd, mu_w, cx], dim=1))


if os.path.exists(B522_NPZ):
    log(f"偵測到既有 B522 快取：{B522_NPZ}")
    z522 = load_npz(B522_NPZ)
    oof_b522_avg = z522["oof"].astype(np.float32)
    P_b522_avg = z522["P"].astype(np.float32)
    oof_b522_archs = {a: z522[f"oof_{a}"].astype(np.float32) for a in B522_ARCHS}
    P_b522_archs = {a: z522[f"P_{a}"].astype(np.float32) for a in B522_ARCHS}
    eval_full(oof_b522_avg, y, nq, hd2_q_tr, label="B522 Cached 54-MIL")
    del z522
else:
    oof_b522_archs = {a: np.zeros((N_Q, NR), dtype=np.float32) for a in B522_ARCHS}
    P_b522_archs = {a: np.zeros((N_QT, NR), dtype=np.float32) for a in B522_ARCHS}

    thr_g = torch.arange(NR - 1, device=DEV)
    y_g = torch.from_numpy(y).to(DEV)
    mbq, sbq = fit_norm(BQ_v6_tr[m_q01])
    Cbq_d = torch.from_numpy(apply_norm_f32(BQ_v6_tr, mbq, sbq, clip=8.0)).to(DEV)
    Ctbq_d = torch.from_numpy(apply_norm_f32(BQ_v6_te, mbq, sbq, clip=8.0)).to(DEV)

    # 手數權重 Mw: 優先使用對齊 B510 總手數，若 0 則回退 fthall 總手數；依 HD<=1 均值正規化
    cnt_b5_tot_tr = b5_al["cnts_tr"][0, 0] + b5_al["cnts_tr"][1, 0]
    cnt_fa_tot_tr = fa_cnts_v30[0, 0] + fa_cnts_v30[1, 0]
    mv_tr = np.log1p(np.where(cnt_b5_tot_tr > 0, cnt_b5_tot_tr, cnt_fa_tot_tr)).astype(np.float32)
    mv_ref = max(float(mv_tr[m_g01].mean()), 1e-6)
    mv_tr = np.clip(mv_tr / mv_ref, 0.10, 3.0).astype(np.float16)

    cnt_b5_tot_te = b5_al["cnts_te"][0, 0] + b5_al["cnts_te"][1, 0]
    cnt_fa_tot_te = fa_cnts_te[0, 0] + fa_cnts_te[1, 0]
    mv_te = np.log1p(np.where(cnt_b5_tot_te > 0, cnt_b5_tot_te, cnt_fa_tot_te)).astype(np.float32)
    mv_te = np.clip(mv_te / mv_ref, 0.10, 3.0).astype(np.float16)

    Mw_tr_d = torch.from_numpy(np.concatenate([mv_tr, np.zeros(1, np.float16)])).to(DEV)
    Mw_te_d = torch.from_numpy(np.concatenate([mv_te, np.zeros(1, np.float16)])).to(DEV)
    ref_x129 = Z30["X_v1nn"][:50, :129].astype(np.float32)

    for dtag, dpath in [("v30", PG_V30), ("v31", PG_V31), ("v40", PG_V40)]:
        need_archs = [a for a in B522_ARCHS if not os.path.exists(os.path.join(B522_PARTS_DIR, f"{dtag}_{a}.npz"))]
        if not need_archs:
            for arch in B522_ARCHS:
                pz = load_npz(os.path.join(B522_PARTS_DIR, f"{dtag}_{arch}.npz"))
                oof_b522_archs[arch] += pz["oof"].astype(np.float32) / 3.0
                P_b522_archs[arch] += pz["P"].astype(np.float32) / 3.0
                log(f"  [B522 載入分片] {dtag}_{arch}: HD<=1={eq4(pz['oof'], y, nq, m_q01)[0]:.4f}")
            continue

        Z_cur = Z30 if dtag == "v30" else load_npz(dpath)
        assert (Z_cur["y"].astype(np.int64) == y).all() and (Z_cur["cvf"].astype(np.int64) == cvf).all()
        if dtag != "v30":
            assert Z_cur["FTH"].shape == Z30["FTH"].shape and np.allclose(Z_cur["FTH"], Z30["FTH"], atol=1e-5, equal_nan=True)
            assert (Z_cur["X_v1nn"][:, idx_hd].astype(np.int64) == hd_tr).all()

        Xo_c, Xp_c, Xm_c, _, _, _ = build_b520_pergame(Z_cur, test=False, ref_X129=ref_x129)
        Xo_ct, Xp_ct, Xm_ct, _, _, _ = build_b520_pergame(Z_cur, test=True)
        G_raw_tr = np.hstack([Xo_c, Xp_c, Xm_c]).astype(np.float32)
        G_raw_te = np.hstack([Xo_ct, Xp_ct, Xm_ct]).astype(np.float32)
        d_own_raw = Xo_c.shape[1]
        d_all_raw = G_raw_tr.shape[1]
        del Xo_c, Xp_c, Xm_c, Xo_ct, Xp_ct, Xm_ct

        # 嚴格僅用 HD<=1 訓練盤 fit_norm 並對缺值模式於 m_g01 去重，避免 195+ 重複 is_hd2 稀釋維度
        med_g, sc_g = fit_norm(G_raw_tr[m_g01])
        nan_mask_01 = np.isnan(G_raw_tr[m_g01])
        cand_cols = np.where(nan_mask_01.mean(axis=0) > 0.001)[0]
        seen_sig = set()
        kept_miss_idx = []
        for col_i in cand_cols:
            sig = np.packbits(nan_mask_01[:, col_i]).tobytes()
            if sig not in seen_sig:
                seen_sig.add(sig)
                kept_miss_idx.append(int(col_i))
        del nan_mask_01

        def norm_pad(A):
            X = np.clip(np.nan_to_num((A - med_g) / sc_g, nan=0.0, posinf=6.0, neginf=-6.0), -6.0, 6.0)
            if len(kept_miss_idx) > 0:
                miss = np.isnan(A)[:, kept_miss_idx].astype(np.float32)
                return np.hstack([X, miss]).astype(np.float16)
            return X.astype(np.float16)

        G_n_tr = norm_pad(G_raw_tr)
        G_n_te = norm_pad(G_raw_te)
        D_mil = G_n_tr.shape[1]
        del G_raw_tr, G_raw_te

        idx_own = list(range(d_own_raw)) + [d_all_raw + j for j, orig in enumerate(kept_miss_idx) if orig < d_own_raw]
        idx_opp = list(range(d_own_raw, d_all_raw)) + [d_all_raw + j for j, orig in enumerate(kept_miss_idx) if orig >= d_own_raw]

        QI_d = torch.from_numpy(pad_index(Z_cur["q_flat"].astype(np.int64), Z_cur["q_off"].astype(np.int64), len(G_n_tr))).to(DEV)
        TI_d = torch.from_numpy(pad_index(Z_cur["t_flat"].astype(np.int64), Z_cur["t_off"].astype(np.int64), len(G_n_te))).to(DEV)
        Cpa_d = torch.from_numpy(ctx_v1070(Z_cur["PA"].astype(np.float32), nq)).to(DEV)
        Ctpa_d = torch.from_numpy(ctx_v1070(Z_cur["PAt"].astype(np.float32), nt)).to(DEV)
        Gd = torch.from_numpy(np.vstack([G_n_tr, np.zeros((1, D_mil), np.float16)])).to(DEV)
        Gtd = torch.from_numpy(np.vstack([G_n_te, np.zeros((1, D_mil), np.float16)])).to(DEV)
        del G_n_tr, G_n_te

        log(f"  [B522 {dtag}] D_mil={D_mil} (raw={d_all_raw} + unique_miss={len(kept_miss_idx)} | Own={len(idx_own)}, OppMat={len(idx_opp)}, PA={Cpa_d.shape[1]}, BQ={Cbq_d.shape[1]})")

        for arch in B522_ARCHS:
            part_a = os.path.join(B522_PARTS_DIR, f"{dtag}_{arch}.npz")
            if os.path.exists(part_a):
                pz = load_npz(part_a)
                oof_b522_archs[arch] += pz["oof"].astype(np.float32) / 3.0
                P_b522_archs[arch] += pz["P"].astype(np.float32) / 3.0
                log(f"  [B522 載入分片] {dtag}_{arch}: HD<=1={eq4(pz['oof'], y, nq, m_q01)[0]:.4f}")
                continue

            ep_cnt = B522_EPOCHS[arch]
            oofs_sd, Ps_sd = [], []
            for sd in MIL_SEEDS:
                OOF_s = np.zeros((N_Q, NR - 1), dtype=np.float32)
                PT_s = np.zeros((N_QT, NR - 1), dtype=np.float32)
                for k in range(5):
                    torch.manual_seed(sd * 100 + k + sum(ord(c) for c in arch))
                    rng_b = np.random.default_rng(sd * 100 + k)
                    tr = np.where((cvf != k) & m_q01)[0]
                    va = np.where(cvf == k)[0]
                    model = B6MILNet(arch, D_mil, idx_own, idx_opp, Cpa_d.shape[1], Cbq_d.shape[1]).to(DEV)
                    opt = torch.optim.AdamW(model.parameters(), lr=MIL_LR, weight_decay=MIL_WD)
                    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=MIL_LR * 2.0, total_steps=ep_cnt * math.ceil(len(tr) / MIL_BATCH), pct_start=0.2)
                    scaler = torch.amp.GradScaler("cuda")
                    for _ep in range(ep_cnt):
                        model.train()
                        perm = rng_b.permutation(tr)
                        for s in range(0, len(perm), MIL_BATCH):
                            bi = torch.from_numpy(perm[s:s + MIL_BATCH]).to(DEV)
                            It = QI_d[bi]
                            X = Gd[It].float()
                            Mw = Mw_tr_d[It]
                            M = (It != (len(Gd) - 1))
                            keep = M & ~((torch.rand(M.shape, device=DEV) < MIL_GDROP) & M)
                            few = keep.sum(1) < 3; keep[few] = M[few]
                            X = X + MIL_NOISE * torch.randn_like(X)
                            T = (y_g[bi].unsqueeze(1) > thr_g).float()
                            with torch.amp.autocast("cuda", dtype=torch.float16):
                                loss = F.binary_cross_entropy_with_logits(model(X, Mw, keep, Cpa_d[bi], Cbq_d[bi]).float(), T)
                            opt.zero_grad(set_to_none=True)
                            scaler.scale(loss).backward()
                            scaler.unscale_(opt)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                            scaler.step(opt); scaler.update(); sch.step()

                    model.eval()
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                        va_d = torch.from_numpy(va).to(DEV)
                        out_v = []
                        for s in range(0, len(va_d), 4096):
                            bi = va_d[s:s + 4096]; It = QI_d[bi]
                            out_v.append(torch.sigmoid(model(Gd[It].float(), Mw_tr_d[It], It != (len(Gd) - 1), Cpa_d[bi], Cbq_d[bi]).float()).cpu().numpy())
                        OOF_s[va] = np.vstack(out_v)
                        out_t = []
                        for s in range(0, N_QT, 4096):
                            It = TI_d[s:s + 4096]
                            out_t.append(torch.sigmoid(model(Gtd[It].float(), Mw_te_d[It], It != (len(Gtd) - 1), Ctpa_d[s:s + 4096], Ctbq_d[s:s + 4096]).float()).cpu().numpy())
                        PT_s += np.vstack(out_t) / 5.0
                    del model, opt, sch

                p_o = cum_to_probs(OOF_s); p_t = cum_to_probs(PT_s)
                oofs_sd.append(p_o); Ps_sd.append(p_t)
                log(f"    B522 [{dtag}_{arch}_s{sd}] HD<=1={eq4(p_o, y, nq, m_q01)[0]:.4f}")

            oof_a = np.mean(oofs_sd, axis=0).astype(np.float32)
            P_a = np.mean(Ps_sd, axis=0).astype(np.float32)
            save_npz_atomic(part_a, oof=oof_a, P=P_a)
            oof_b522_archs[arch] += oof_a / 3.0
            P_b522_archs[arch] += P_a / 3.0
            eval_full(oof_a, y, nq, hd2_q_tr, label=f"B522 {dtag}_{arch}")

        del Gd, Gtd, QI_d, TI_d, Cpa_d, Ctpa_d
        if dtag != "v30":
            del Z_cur
        gc.collect(); torch.cuda.empty_cache()

    del y_g, thr_g, Cbq_d, Ctbq_d, Mw_tr_d, Mw_te_d
    for arch in B522_ARCHS:
        eval_full(oof_b522_archs[arch], y, nq, hd2_q_tr, label=f"B522 {arch}")
    oof_b522_avg = np.mean([oof_b522_archs[a] for a in B522_ARCHS], axis=0).astype(np.float32)
    P_b522_avg = np.mean([P_b522_archs[a] for a in B522_ARCHS], axis=0).astype(np.float32)
    eval_full(oof_b522_avg, y, nq, hd2_q_tr, label="B522 ALL 54-MIL AVG")
    save_npz_atomic(
        B522_NPZ,
        oof=oof_b522_avg, P=P_b522_avg,
        **{f"oof_{a}": oof_b522_archs[a] for a in B522_ARCHS},
        **{f"P_{a}": P_b522_archs[a] for a in B522_ARCHS},
        y=y, n=nq, cvf=cvf, question_id=qid,
    )

gc.collect(); torch.cuda.empty_cache()


# =============================================================================
# Step 3 (B523): 零截斷題目級 6 家族 GBDT (完整 B510/B521 + B300 精選, 嚴格 HD<=1 訓練)
# =============================================================================
log("\n" + "=" * 78)
log("Step 3 (B523): 零截斷題目級特徵矩陣與訓練 6 家族 GBDT (HD<=1 聚焦)...")

B523_FAMILIES = [
    "CB_Multi_d6",
    "CB_Multi_d7",
    "CB_Multi_d8",
    "CB_Ord_d6",
    "CB_Ord_d7",
    "HGB_Multi",
]

if os.path.exists(B523_NPZ):
    log(f"偵測到既有 B523 快取：{B523_NPZ}")
    z523 = load_npz(B523_NPZ)
    oof_b523_avg = z523["oof"].astype(np.float32)
    P_b523_avg = z523["P"].astype(np.float32)
    oof_b523 = {k: z523[f"oof_{k}"].astype(np.float32) for k in B523_FAMILIES}
    P_b523 = {k: z523[f"P_{k}"].astype(np.float32) for k in B523_FAMILIES}
    eval_full(oof_b523_avg, y, nq, hd2_q_tr, label="B523 Cached 6-Family")
    del z523
else:
    z310_b = load_npz(B310_BAYES_NPZ)
    oof_b310 = z310_b["oof"].astype(np.float32)
    P_b310 = z310_b["P"].astype(np.float32)
    qmw_fa_tr = z310_b["qmw_tr"].astype(np.float32)
    qmw_fa_te = z310_b["qmw_te"].astype(np.float32)
    del z310_b

    Z31 = load_npz(PG_V31); Z40 = load_npz(PG_V40)
    Xo30, Xp30, Xm30, no30, np30, nm30 = build_b520_pergame(Z30, test=False)
    Xo30_t, Xp30_t, Xm30_t, _, _, _ = build_b520_pergame(Z30, test=True)

    # 顯式無截斷精選：完整納入全部 b5_* (87+87+25) + 高訊噪 B300 精選
    fa96_keep = {f"fa96_o_{k}" for k in (list(range(12)) + [22, 23, 34, 35, 46, 47])}
    fa96_p_keep = {f"fa96_p_{k}" for k in (list(range(12)) + [22, 23, 34, 35, 46, 47])}
    dhs_o_set, dhs_p_set, dhs_m_set = set(dhs_own_cols), set(dhs_opp_cols), set(dhs_mat_cols)

    sel_o = sorted(set(
        [i for i, c in enumerate(no30) if c.startswith("b5_")]
        + [i for i, c in enumerate(no30) if c.startswith("kg_t_") or c.startswith("hs_") or c.startswith("se_own_") or c.startswith("fth_own") or c == "fth_eown"]
        + [i for i, c in enumerate(no30) if (c in fa96_keep) or c.startswith("faB_own") or (c in dhs_o_set)]
    ))
    sel_p = sorted(set(
        [i for i, c in enumerate(np30) if c.startswith("b5_")]
        + [i for i, c in enumerate(np30) if c.startswith("kg_o_") or c.startswith("hso_") or c.startswith("se_opp_") or c.startswith("fth_opp") or c.startswith("fto_opp") or c in ("fth_eopp", "fto_eopp")]
        + [i for i, c in enumerate(np30) if (c in fa96_p_keep) or c.startswith("faB_opp") or (c in dhs_p_set)]
    ))
    m_b3_exact = {"hs_sgn", "wr_hs_sgn", "is_hd1", "is_hd2", "kg_final_wr_t", "kg_final_sl_t", "wr_diff_fa3", "sl_diff_fa3"}
    sel_m = sorted(set(
        [i for i, c in enumerate(nm30) if c.startswith("b5_")]
        + [i for i, c in enumerate(nm30) if c.startswith("faB_") or (c in dhs_m_set) or c.startswith("diff_") or c.startswith("int_opp") or (c in m_b3_exact)]
    ))

    nn30_tr, nn30_te = Z30["X_v1nn"][:, 129:149].astype(np.float32), Z30["Xt_v1nn"][:, 129:149].astype(np.float32)
    nn31_tr, nn31_te = Z31["X_v1nn"][:, 129:149].astype(np.float32), Z31["Xt_v1nn"][:, 129:149].astype(np.float32)
    nn40_tr, nn40_te = Z40["X_v1nn"][:, 129:149].astype(np.float32), Z40["Xt_v1nn"][:, 129:149].astype(np.float32)

    pa30_tr = np.hstack([np.log(np.clip(Z30["PA"], 1e-6, 1.0)) / 5.0, ((Z30["PA"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pa31_tr = np.hstack([np.log(np.clip(Z31["PA"], 1e-6, 1.0)) / 5.0, ((Z31["PA"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pa40_tr = np.hstack([np.log(np.clip(Z40["PA"], 1e-6, 1.0)) / 5.0, ((Z40["PA"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pa30_te = np.hstack([np.log(np.clip(Z30["PAt"], 1e-6, 1.0)) / 5.0, ((Z30["PAt"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pa31_te = np.hstack([np.log(np.clip(Z31["PAt"], 1e-6, 1.0)) / 5.0, ((Z31["PAt"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pa40_te = np.hstack([np.log(np.clip(Z40["PAt"], 1e-6, 1.0)) / 5.0, ((Z40["PAt"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    del Z31, Z40

    def sc_b523(cb_dict, lr_dict, test_f=False):
        wr_ = wr_te if test_f else wr_tr
        sl_ = sl_te if test_f else sl_tr
        hd_ = hd_te if test_f else hd_tr
        isb_ = isb_te if test_f else isb_tr
        wrs = np.where(np.isfinite(wr_), wr_, 0.5).astype(np.float32)
        sls = np.tanh(np.where(np.isfinite(sl_), sl_, 0.0) / 20.0).astype(np.float32)
        hsg = ((2.0 * isb_ - 1.0) * hd_).astype(np.float32)

        so_cb = expected_from_lp(cb_dict["own"])
        sp_cb = expected_from_lp(cb_dict["opp"])
        sj_cb = expected_from_lp(cb_dict["joint"])
        bt_cb = sp_cb + 0.60 * (wrs - 0.5) + 0.45 * sls - 0.55 * hsg
        so_lr = expected_from_lp(lr_dict["own"])
        sp_lr = expected_from_lp(lr_dict["opp"])
        sj_lr = expected_from_lp(lr_dict["joint"])

        lp_s = b5_al["lp_te"] if test_f else b5_al["lp_tr"]
        c_s = b5_al["cnts_te"] if test_f else b5_al["cnts_tr"]
        wlp_s = b5_al["wlp_te"] if test_f else b5_al["wlp_tr"]
        wc_s = b5_al["wcnts_te"] if test_f else b5_al["wcnts_tr"]
        sc_m = b5_al["scalar_te"] if test_f else b5_al["scalar_tr"]
        b5_oe3, _ = calc_expected_soft(lp_s[0, 0], c_s[0, 0], 3.0)
        b5_pe3, _ = calc_expected_soft(lp_s[1, 0], c_s[1, 0], 3.0)
        b5_oe1, _ = calc_expected_soft(lp_s[0, 0], c_s[0, 0], 1.0)
        b5_pe1, _ = calc_expected_soft(lp_s[1, 0], c_s[1, 0], 1.0)
        b5_owe3, _ = calc_expected_soft(wlp_s[0, 0], wc_s[0, 0], 3.0)
        fa_s = fa96_te if test_f else fa96_tr
        return np.stack([
            sj_cb, so_cb, sp_cb, bt_cb, sj_lr, so_lr, sp_lr,
            b5_oe3, b5_pe3, b5_oe1, b5_pe1, b5_pe3 - b5_oe3, b5_owe3,
            sc_m["top1"][0, 0], sc_m["ent"][0, 0], fa_s[:, 10], fa_s[:, 58], fa_s[:, 58] - fa_s[:, 10],
        ], axis=1).astype(np.float32)

    sc_tr = sc_b523(cb_pg_oof, lr_pg_oof, test_f=False)
    sc_te = sc_b523(cb_pg_te, lr_pg_te, test_f=True)
    assert sc_tr.shape[1] == 18

    tr_mats = [
        cb_pg_oof["own"], cb_pg_oof["opp"], cb_pg_oof["joint"],
        lr_pg_oof["own"], lr_pg_oof["opp"], lr_pg_oof["joint"],
        Xo30[:, sel_o], Xp30[:, sel_p], Xm30[:, sel_m],
        nn30_tr, nn31_tr, nn40_tr,
    ]
    te_mats = [
        cb_pg_te["own"], cb_pg_te["opp"], cb_pg_te["joint"],
        lr_pg_te["own"], lr_pg_te["opp"], lr_pg_te["joint"],
        Xo30_t[:, sel_o], Xp30_t[:, sel_p], Xm30_t[:, sel_m],
        nn30_te, nn31_te, nn40_te,
    ]
    log(f"  [B523] sel_o={len(sel_o)}, sel_p={len(sel_p)}, sel_m={len(sel_m)} | 逐盤總寬={sum(m.shape[1] for m in tr_mats)} -> agg={2*sum(m.shape[1] for m in tr_mats) + 4*sc_tr.shape[1]}")

    agg_tr = fast_question_stats_b5(qf, qo, N_Q, tr_mats, sc_tr)
    agg_te = fast_question_stats_b5(tf, to, N_QT, te_mats, sc_te)
    del Xo30, Xp30, Xm30, Xo30_t, Xp30_t, Xm30_t, tr_mats, te_mats, sc_tr, sc_te
    del nn30_tr, nn31_tr, nn40_tr, nn30_te, nn31_te, nn40_te

    lp_b521_tr = np.log(np.clip(oof_b521, 1e-6, 1.0)) / 5.0
    lp_b521_te = np.log(np.clip(P_b521, 1e-6, 1.0)) / 5.0
    lp_b510p_tr = np.log(np.clip(oof_b510_pure, 1e-6, 1.0)) / 5.0
    lp_b510p_te = np.log(np.clip(P_b510_pure, 1e-6, 1.0)) / 5.0
    lp_b310_tr = np.log(np.clip(oof_b310, 1e-6, 1.0)) / 5.0
    lp_b310_te = np.log(np.clip(P_b310, 1e-6, 1.0)) / 5.0
    oh_tr = np.stack([(nq == k) for k in NS], axis=1).astype(np.float32)
    oh_te = np.stack([(nt == k) for k in NS], axis=1).astype(np.float32)

    X_gbdt_tr = np.nan_to_num(np.hstack([
        qmw_b5_tr, qmw_fa_tr, lp_b521_tr, lp_b510p_tr, lp_b310_tr,
        pa30_tr, pa31_tr, pa40_tr, oh_tr, nq[:, None].astype(np.float32), hd1_frac_tr[:, None], agg_tr,
    ]), nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32)
    X_gbdt_te = np.nan_to_num(np.hstack([
        qmw_b5_te, qmw_fa_te, lp_b521_te, lp_b510p_te, lp_b310_te,
        pa30_te, pa31_te, pa40_te, oh_te, nt[:, None].astype(np.float32), hd1_frac_te[:, None], agg_te,
    ]), nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32)
    del agg_tr, agg_te, pa30_tr, pa31_tr, pa40_tr, pa30_te, pa31_te, pa40_te, qmw_fa_tr, qmw_fa_te, oof_b310, P_b310
    gc.collect()
    log(f"B523 零截斷題目級 GBDT 特徵維度 = {X_gbdt_tr.shape[1]} 欄 (RAM {X_gbdt_tr.nbytes/1e9:.2f} GB)")

    pids_q = Z30["pid"].astype(str)
    f0_tr = np.where((cvf != 0) & m_q01)[0]
    u_f0 = np.array(sorted(set(pids_q[f0_tr])))
    val_pids = set(np.random.default_rng(SEED + 523).choice(u_f0, size=max(1, int(0.15 * len(u_f0))), replace=False))
    in_va = np.array([p in val_pids for p in pids_q[f0_tr]])
    in_tr = ~in_va

    tune_specs = [
        ("CB_Multi_d6", 6, 0.06, 12.0, "MultiClass"),
        ("CB_Multi_d7", 7, 0.055, 16.0, "MultiClass"),
        ("CB_Multi_d8", 8, 0.05, 20.0, "MultiClass"),
        ("CB_Ord_d6", 6, 0.06, 12.0, "Logloss"),
        ("CB_Ord_d7", 7, 0.055, 16.0, "Logloss"),
    ]
    fixed_iters = {}
    for mkey, depth, lr_cb, l2_cb, loss_fn in tune_specs:
        cb_p = CatBoostClassifier(
            iterations=1700, depth=depth, learning_rate=lr_cb, l2_leaf_reg=l2_cb,
            loss_function=loss_fn, task_type="GPU", gpu_ram_part=0.60,
            random_seed=SEED, early_stopping_rounds=90, verbose=0,
        )
        yt_ = (y[f0_tr[in_tr]] > 4).astype(int) if loss_fn == "Logloss" else y[f0_tr[in_tr]]
        yv_ = (y[f0_tr[in_va]] > 4).astype(int) if loss_fn == "Logloss" else y[f0_tr[in_va]]
        cb_p.fit(X_gbdt_tr[f0_tr[in_tr]], yt_, eval_set=(X_gbdt_tr[f0_tr[in_va]], yv_))
        bi_ = cb_p.get_best_iteration()
        fixed_iters[mkey] = max(300, min(1500, int((550 if bi_ is None else int(bi_)) * 1.15)))
        del cb_p
    log(f"B523 HD<=1 內層 85/15 鎖定迭代數：{fixed_iters}")

    oof_b523, P_b523 = {}, {}
    torch.cuda.empty_cache()

    for mkey in B523_FAMILIES:
        pp_f = os.path.join(B523_PARTS_DIR, f"{mkey}.npz")
        imp_ok = (mkey != "CB_Multi_d6") or all(os.path.exists(os.path.join(B523_PARTS_DIR, f"imp_fold{k}.npy")) for k in range(5))
        if os.path.exists(pp_f) and imp_ok:
            pz = load_npz(pp_f)
            oof_b523[mkey] = pz["oof"].astype(np.float32); P_b523[mkey] = pz["P"].astype(np.float32)
            eval_full(oof_b523[mkey], y, nq, hd2_q_tr, label=f"B523 {mkey} [Cache]")
            continue

        t_f = time.time()
        if mkey.startswith("CB_Multi"):
            spec = [sp for sp in tune_specs if sp[0] == mkey][0]
            _, depth, lr_cb, l2_cb, _ = spec
            iters = fixed_iters[mkey]
            oof_m = np.zeros((N_Q, NR), dtype=np.float32); P_m = np.zeros((N_QT, NR), dtype=np.float32)
            for k in range(5):
                tr = (cvf != k) & m_q01; va = (cvf == k)
                cb = CatBoostClassifier(
                    iterations=iters, depth=depth, learning_rate=lr_cb, l2_leaf_reg=l2_cb,
                    loss_function="MultiClass", task_type="GPU", gpu_ram_part=0.60,
                    random_seed=SEED + depth * 10 + k, verbose=0,
                )
                cb.fit(X_gbdt_tr[tr], y[tr])
                oof_m[va] = cb.predict_proba(X_gbdt_tr[va]).astype(np.float32)
                P_m += cb.predict_proba(X_gbdt_te).astype(np.float32) / 5.0
                if mkey == "CB_Multi_d6":
                    imp_k = np.asarray(cb.get_feature_importance(), dtype=np.float32)
                    imp_p = os.path.join(B523_PARTS_DIR, f"imp_fold{k}.npy")
                    with open(imp_p + ".tmp", "wb") as f_imp:
                        np.save(f_imp, imp_k)
                    os.replace(imp_p + ".tmp", imp_p)
                del cb
        elif mkey.startswith("CB_Ord"):
            spec = [sp for sp in tune_specs if sp[0] == mkey][0]
            _, depth, lr_cb, l2_cb, _ = spec
            iters = fixed_iters[mkey]
            oof_g = np.zeros((N_Q, NR - 1), dtype=np.float32); P_g = np.zeros((N_QT, NR - 1), dtype=np.float32)
            for rt in range(NR - 1):
                yr = (y > rt).astype(int)
                for k in range(5):
                    tr = (cvf != k) & m_q01; va = (cvf == k)
                    cb = CatBoostClassifier(
                        iterations=iters, depth=depth, learning_rate=lr_cb, l2_leaf_reg=l2_cb,
                        loss_function="Logloss", task_type="GPU", gpu_ram_part=0.60,
                        random_seed=SEED + depth * 100 + rt * 10 + k, verbose=0,
                    )
                    cb.fit(X_gbdt_tr[tr], yr[tr])
                    oof_g[va, rt] = cb.predict_proba(X_gbdt_tr[va])[:, 1].astype(np.float32)
                    P_g[:, rt] += cb.predict_proba(X_gbdt_te)[:, 1].astype(np.float32) / 5.0
                    del cb
            oof_m = cum_to_probs(oof_g); P_m = cum_to_probs(P_g)
        else:  # HGB_Multi: 嚴格折內零洩漏選取 top300 (優先保留 qmw_b5 / lp_b521 核心欄 + 重要度排名)
            oof_m = np.zeros((N_Q, NR), dtype=np.float32); P_m = np.zeros((N_QT, NR), dtype=np.float32)
            core_prefix_end = qmw_b5_tr.shape[1] + 56 + 20  # qmw_b5(108) + qmw_fa(56) + lp_b521/lp_b510p(20)
            for k in range(5):
                tr = (cvf != k) & m_q01; va = (cvf == k)
                with open(os.path.join(B523_PARTS_DIR, f"imp_fold{k}.npy"), "rb") as f_imp:
                    imp_k = np.load(f_imp)
                imp_rank = list(np.argsort(-imp_k))
                prio = list(range(min(130, core_prefix_end)))
                chosen = set(prio)
                for idx_c in imp_rank:
                    if len(chosen) >= 300:
                        break
                    chosen.add(int(idx_c))
                top300 = np.array(sorted(chosen), dtype=np.int64)
                hgb = HistGradientBoostingClassifier(
                    max_iter=260, learning_rate=0.05, max_depth=6, max_bins=128,
                    l2_regularization=12.0, min_samples_leaf=50, random_state=SEED + k,
                )
                hgb.fit(X_gbdt_tr[tr][:, top300], y[tr])
                oof_m[va] = hgb.predict_proba(X_gbdt_tr[va][:, top300]).astype(np.float32)
                P_m += hgb.predict_proba(X_gbdt_te[:, top300]).astype(np.float32) / 5.0
                del hgb

        oof_b523[mkey] = oof_m; P_b523[mkey] = P_m
        save_npz_atomic(pp_f, oof=oof_m, P=P_m)
        eval_full(oof_m, y, nq, hd2_q_tr, label=f"B523 {mkey} ({time.time()-t_f:.0f}s)")

    oof_b523_avg = np.mean([oof_b523[m] for m in B523_FAMILIES], axis=0).astype(np.float32)
    P_b523_avg = np.mean([P_b523[m] for m in B523_FAMILIES], axis=0).astype(np.float32)
    eval_full(oof_b523_avg, y, nq, hd2_q_tr, label="B523 6-Family AVG")
    save_npz_atomic(
        B523_NPZ,
        oof=oof_b523_avg, P=P_b523_avg,
        **{f"oof_{m}": oof_b523[m] for m in B523_FAMILIES},
        **{f"P_{m}": P_b523[m] for m in B523_FAMILIES},
        y=y, n=nq, cvf=cvf, question_id=qid,
    )
    del X_gbdt_tr, X_gbdt_te

# 釋放不再使用的逐盤大矩陣以確保 Step 4 記憶體寬裕
del lr_pg_oof, lr_pg_te, cb_pg_oof, cb_pg_te, b5_o_tr, b5_p_tr, b5_m_tr, b5_o_te, b5_p_te, b5_m_te
del dhs_own_tr, dhs_opp_tr, dhs_mat_tr, dhs_own_te, dhs_opp_te, dhs_mat_te, fa96_tr, fa48_tr, fa96_te, fa48_te
gc.collect(); torch.cuda.empty_cache()


# =============================================================================
# Step 4 (B524): 嚴格 5 折外層 HD<=1 校準融合 + 多池比對 + Gate 驗證匯出 CSV
# =============================================================================
log("\n" + "=" * 78)
log("Step 4 (B524): 嚴格 5 折外層 HD<=1 校準融合 (Pool A / B / C × M1/M2/M3)...")

B320_ARCHS = ["DualStreamMIL_B3", "DualFiLMMIL_B3", "CrossGatedDual_B3", "ResFusedMIL_B3", "MoveWeightedE1_B3"]
B330_FAMILIES = ["CB_Ord_d6", "CB_Ord_d8", "CB_Multi_d6", "CB_Multi_d8", "HGB_Multi"]
B452_ARCHS = ["DualStreamWide_B5", "SetAttnDualMIL_B5", "GatedAttnPoolMIL_B5", "DualHeadOrdCE_B5", "ResFusedWide_B5", "MoveWeightedHD01_B5"]
B453_FAMILIES = ["CB_Multi_d6", "CB_Multi_d8", "CB_Multi_d7_HD01", "CB_Ord_d6", "CB_Ord_d8", "CB_Ord_d7_HD01", "HGB_Multi"]

z121 = load_npz(B121_NPZ); z130 = load_npz(B130_NPZ)
z310 = load_npz(B310_BAYES_NPZ); z320 = load_npz(B320_NPZ); z330 = load_npz(B330_NPZ); z300p = load_npz(B300_PURE_NPZ)
z452 = load_npz(B452_NPZ); z453 = load_npz(B453_NPZ); z450p = load_npz(B450_PURE_NPZ)
zm2 = load_npz(MILE2_REF_NPZ)

for ref_nm, rz in [("B300_Pure", z300p), ("B450_Pure", z450p), ("MILE2", zm2), ("B320", z320), ("B330", z330), ("B452", z452), ("B453", z453)]:
    assert (rz["y"].astype(np.int64) == y).all() and (rz["n"].astype(np.int64) == nq).all(), f"{ref_nm} y/n 不對齊！"

pr_b300_ref = pick(z300p["P"].astype(np.float32))
pr_b450_ref = pick(z450p["P"].astype(np.float32))

log("\n--- [既有基準與 B520 核心子系統總覽] ---")
eval_full(z300p["oof"].astype(np.float32), y, nq, hd2_q_tr, label="Ref B300_Pure (LB 0.7509)")
eval_full(z450p["oof"].astype(np.float32), y, nq, hd2_q_tr, label="Ref B450_Pure (LB 0.7443)")
eval_full(zm2["oof"].astype(np.float32), y, nq, hd2_q_tr, label="Ref MILE2 (LB 0.7421)")
eval_full(oof_b521, y, nq, hd2_q_tr, label="B521 Bayes/BT v6")
eval_full(oof_b522_avg, y, nq, hd2_q_tr, label="B522 54-MIL AVG")
eval_full(oof_b523_avg, y, nq, hd2_q_tr, label="B523 6-GBDT AVG")


def run_m1_global_prob_outer(M_oof_list, M_te_list, keys, reg=1e-4, tag=""):
    """嚴格 5 折外層 Convex Prob Mixing + 溫度選擇，全數僅於 HD<=1 訓練折擬合！"""
    K = len(keys)
    Mo = np.stack([norm_probs_mat(m) for m in M_oof_list], axis=0)
    Mt = np.stack([norm_probs_mat(m) for m in M_te_list], axis=0)
    oof_out = np.zeros((N_Q, NR), dtype=np.float32)
    P_out = np.zeros((N_QT, NR), dtype=np.float32)
    T_cands = [1.0, 1.15, 1.25, 1.35, 1.45, 1.55, 1.65, 1.80]
    w_hist, T_hist = [], []

    for k in range(5):
        va = (cvf == k)
        tr_fit = (cvf != k) & m_q01
        y_loc = y[tr_fit]
        A_loc = Mo[:, tr_fit, y_loc]

        def obj_grad(theta):
            e = np.exp(theta - theta.max()); w = e / e.sum()
            pm = np.maximum(w @ A_loc, 1e-12)
            loss = -np.log(pm).mean() + reg * float(np.dot(theta, theta))
            gw = -(A_loc / pm[None, :]).mean(axis=1)
            return float(loss), (w * (gw - np.dot(w, gw)) + 2.0 * reg * theta).astype(np.float64)

        res = minimize(obj_grad, np.zeros(K, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 250, "ftol": 1e-9})
        e = np.exp(res.x - res.x.max()); w_opt = e / e.sum(); w_hist.append(w_opt)

        p_tr = np.tensordot(w_opt, Mo[:, tr_fit, :], axes=(0, 0)).astype(np.float32)
        p_va = np.tensordot(w_opt, Mo[:, va, :], axes=(0, 0)).astype(np.float32)
        p_te = np.tensordot(w_opt, Mt, axes=(0, 0)).astype(np.float32)

        best_T = (-1.0, 1.0)
        for Tc in T_cands:
            pt = temper(p_tr, Tc)
            sc_01 = float(np.mean([score_arr(pick(pt[nq[tr_fit] == g_]), y_loc[nq[tr_fit] == g_]).mean() for g_ in NS]))
            if sc_01 > best_T[0]:
                best_T = (sc_01, Tc)
        T_star = best_T[1]; T_hist.append(T_star)
        oof_out[va] = temper(p_va, T_star)
        P_out += temper(p_te, T_star) / 5.0

    wm = np.mean(w_hist, axis=0)
    w_str = ", ".join(f"{keys[i]}:{wm[i]:.3f}" for i in np.argsort(-wm)[:8])
    r_m = eval_full(oof_out, y, nq, hd2_q_tr, label=f"{tag}_M1_GlobProb")
    te_h = entropy_mean(P_out)
    spub = int((pick(P_out)[pub_mask] == pr_b300_ref[pub_mask]).sum())
    log(f"    [{tag} M1] Ts={T_hist} | Te_H={te_h:.4f} | Pub==B300: {spub}/400 | Top=[{w_str}]")
    return dict(name=f"{tag}_M1_GlobProb", oof=oof_out, P=P_out, res=r_m, w_str=w_str, te_h=te_h)


def run_m2_precal_logp_outer(M_oof_list, M_te_list, keys, reg=1e-4, tag=""):
    """嚴格 5 折外層 Pre-Calibrated LogProb Mixing + 溫度選擇，全數僅於 HD<=1 訓練折擬合！"""
    K = len(keys)
    Lo_raw = [np.log(norm_probs_mat(m)) for m in M_oof_list]
    Lt_raw = [np.log(norm_probs_mat(m)) for m in M_te_list]
    oof_out = np.zeros((N_Q, NR), dtype=np.float32)
    P_out = np.zeros((N_QT, NR), dtype=np.float32)
    T_cands = [0.90, 1.00, 1.10, 1.20, 1.35, 1.50]
    w_hist, T_hist = [], []

    for k in range(5):
        va = (cvf == k)
        tr_fit = (cvf != k) & m_q01
        y_loc = y[tr_fit]; N_loc = len(y_loc); row_loc = np.arange(N_loc)

        L_tr_cal = np.empty((K, N_loc, NR), dtype=np.float64)
        L_va_cal = np.empty((K, int(va.sum()), NR), dtype=np.float64)
        L_te_cal = np.empty((K, N_QT, NR), dtype=np.float64)
        for m in range(K):
            lm_tr = Lo_raw[m][tr_fit]
            def _nll_1d(T_m):
                z = lm_tr / T_m; z -= z.max(axis=1, keepdims=True)
                lse = np.log(np.exp(z).sum(axis=1))
                return float((lse - z[row_loc, y_loc]).mean())
            T_m = float(minimize_scalar(_nll_1d, bounds=(0.4, 3.0), method="bounded", options={"maxiter": 25, "xatol": 1e-2}).x)
            for src_l, dst_arr in [(lm_tr, L_tr_cal[m]), (Lo_raw[m][va], L_va_cal[m]), (Lt_raw[m], L_te_cal[m])]:
                z = src_l / T_m; z -= z.max(axis=1, keepdims=True)
                dst_arr[:] = z - np.log(np.exp(z).sum(axis=1, keepdims=True))

        L_2d = np.ascontiguousarray(L_tr_cal.reshape(K, N_loc * NR))
        def obj_grad(theta):
            e = np.exp(theta - theta.max()); w = e / e.sum()
            S = (w @ L_2d).reshape(N_loc, NR); S -= S.max(axis=1, keepdims=True)
            Ps = np.exp(S); Ps /= Ps.sum(axis=1, keepdims=True)
            loss = -np.log(np.maximum(Ps[row_loc, y_loc], 1e-12)).mean() + reg * float(np.dot(theta, theta))
            dS = Ps; dS[row_loc, y_loc] -= 1.0; dS /= N_loc
            gw = L_2d @ dS.ravel()
            return float(loss), (w * (gw - np.dot(w, gw)) + 2.0 * reg * theta).astype(np.float64)

        res = minimize(obj_grad, np.zeros(K, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 200, "ftol": 1e-9})
        e = np.exp(res.x - res.x.max()); w_opt = e / e.sum(); w_hist.append(w_opt)

        s_tr = np.tensordot(w_opt, L_tr_cal, axes=(0, 0))
        s_va = np.tensordot(w_opt, L_va_cal, axes=(0, 0))
        s_te = np.tensordot(w_opt, L_te_cal, axes=(0, 0))

        best_T = (-1.0, 1.0)
        for Tc in T_cands:
            pt = softmax_from_lp(s_tr / Tc)
            sc_01 = float(np.mean([score_arr(pick(pt[nq[tr_fit] == g_]), y_loc[nq[tr_fit] == g_]).mean() for g_ in NS]))
            if sc_01 > best_T[0]:
                best_T = (sc_01, Tc)
        T_star = best_T[1]; T_hist.append(T_star)
        oof_out[va] = softmax_from_lp(s_va / T_star)
        P_out += softmax_from_lp(s_te / T_star) / 5.0

    wm = np.mean(w_hist, axis=0)
    w_str = ", ".join(f"{keys[i]}:{wm[i]:.3f}" for i in np.argsort(-wm)[:8])
    r_m = eval_full(oof_out, y, nq, hd2_q_tr, label=f"{tag}_M2_PreCalLogP")
    te_h = entropy_mean(P_out)
    spub = int((pick(P_out)[pub_mask] == pr_b300_ref[pub_mask]).sum())
    log(f"    [{tag} M2] Ts={T_hist} | Te_H={te_h:.4f} | Pub==B300: {spub}/400 | Top=[{w_str}]")
    return dict(name=f"{tag}_M2_PreCalLogP", oof=oof_out, P=P_out, res=r_m, w_str=w_str, te_h=te_h)


def run_m3_direct_coord_ascent(fam_items, tag=""):
    """嚴格 5 折外層 Family CoordAsc：折內 1D 溫度預校準 + 直接最大化 HD<=1 eq4 (僅於 HD<=1 訓練折擬合！)。"""
    fnames = [x[0] for x in fam_items]
    Fo_raw = [norm_probs_mat(x[1][0]) for x in fam_items]
    Ft_raw = [norm_probs_mat(x[2][0]) for x in fam_items]
    F = len(fnames)
    oof_out = np.zeros((N_Q, NR), dtype=np.float32)
    P_out = np.zeros((N_QT, NR), dtype=np.float32)
    w_hist, cfg_hist = [], []

    for k in range(5):
        va = (cvf == k)
        tr_fit = (cvf != k) & m_q01
        y_tr = y[tr_fit]; n_tr = nq[tr_fit]
        ns_masks_01 = [(n_tr == g_) for g_ in NS]

        Po_tr = np.empty((F, len(y_tr), NR), dtype=np.float32)
        Po_va = np.empty((F, int(va.sum()), NR), dtype=np.float32)
        Pt_te = np.empty((F, N_QT, NR), dtype=np.float32)
        Lo_tr = np.empty_like(Po_tr); Lo_va = np.empty_like(Po_va); Lt_te = np.empty_like(Pt_te)

        row_tr = np.arange(len(y_tr))
        for j in range(F):
            lj_tr = np.log(Fo_raw[j][tr_fit])
            def _nll_f(T_f):
                z = lj_tr / T_f; z -= z.max(axis=1, keepdims=True)
                return float((np.log(np.exp(z).sum(axis=1)) - z[row_tr, y_tr]).mean())
            T_f = float(minimize_scalar(_nll_f, bounds=(0.4, 3.0), method="bounded", options={"maxiter": 20, "xatol": 1e-2}).x)
            for src_, pdst, ldst in [(lj_tr, Po_tr[j], Lo_tr[j]), (np.log(Fo_raw[j][va]), Po_va[j], Lo_va[j]), (np.log(Ft_raw[j]), Pt_te[j], Lt_te[j])]:
                z = src_ / T_f; z -= z.max(axis=1, keepdims=True)
                lsm = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
                ldst[:] = lsm.astype(np.float32)
                pdst[:] = np.exp(lsm).astype(np.float32)

        def eval_tr_obj(w, alpha, T_post):
            w_n = w / max(float(w.sum()), 1e-12)
            mix_p = np.tensordot(w_n, Po_tr, axes=(0, 0))
            if alpha > 0.0:
                mix_l = softmax_from_lp(np.tensordot(w_n, Lo_tr, axes=(0, 0)))
                P_tr = (1.0 - alpha) * mix_p + alpha * mix_l
            else:
                P_tr = mix_p
            if T_post != 1.0:
                P_tr = temper(P_tr, T_post)
            sc = score_arr(pick(P_tr), y_tr)
            return float(np.mean([sc[mk].mean() for mk in ns_masks_01]))

        rng_m3 = np.random.default_rng(SEED + 300 + k)
        cands_init = [
            np.ones(F, dtype=np.float64) / F,
            np.array([1.0 if i < 6 else 0.25 for i in range(F)], dtype=np.float64),
        ] + [rng_m3.dirichlet(np.ones(F) * 1.5) for _ in range(10)]

        best_state = (-1.0, cands_init[0], 0.5, 1.15)
        for w0 in cands_init:
            w0 = w0 / w0.sum()
            for alpha0 in (0.0, 0.5, 1.0):
                for T0_ in (1.0, 1.25):
                    val = eval_tr_obj(w0, alpha0, T0_)
                    if val > best_state[0]:
                        best_state = (val, w0.copy(), alpha0, T0_)

        best_val, w_cur, alpha_cur, T_cur = best_state
        for step_sz in (0.16, 0.08, 0.03):
            for _round in range(2):
                for j in range(F):
                    for d_ in (-step_sz, step_sz):
                        w_try = w_cur.copy()
                        w_try[j] = max(0.0, w_try[j] + d_)
                        if w_try.sum() <= 1e-8:
                            continue
                        w_try /= w_try.sum()
                        v_try = eval_tr_obj(w_try, alpha_cur, T_cur)
                        if v_try > best_val + 1e-7:
                            best_val, w_cur = v_try, w_try
                for a_try in (0.0, 0.25, 0.50, 0.75, 1.0):
                    v_try = eval_tr_obj(w_cur, a_try, T_cur)
                    if v_try > best_val + 1e-7:
                        best_val, alpha_cur = v_try, a_try
                for T_try in (0.95, 1.05, 1.15, 1.25, 1.35, 1.50, 1.65):
                    v_try = eval_tr_obj(w_cur, alpha_cur, T_try)
                    if v_try > best_val + 1e-7:
                        best_val, T_cur = v_try, T_try

        w_cur = w_cur / w_cur.sum()
        w_hist.append(w_cur)
        cfg_hist.append((round(alpha_cur, 2), round(T_cur, 2)))

        for P_src, L_src, dst, div_f in [(Po_va, Lo_va, oof_out, 1.0), (Pt_te, Lt_te, P_out, 5.0)]:
            mp_ = np.tensordot(w_cur, P_src, axes=(0, 0))
            if alpha_cur > 0.0:
                ml_ = softmax_from_lp(np.tensordot(w_cur, L_src, axes=(0, 0)))
                res_p = (1.0 - alpha_cur) * mp_ + alpha_cur * ml_
            else:
                res_p = mp_
            res_p = temper(res_p, T_cur)
            if div_f == 1.0:
                dst[va] = res_p.astype(np.float32)
            else:
                dst += res_p.astype(np.float32) / div_f

    wm = np.mean(w_hist, axis=0)
    w_str = ", ".join(f"{fnames[i]}:{wm[i]:.3f}" for i in np.argsort(-wm)[:8])
    r_m = eval_full(oof_out, y, nq, hd2_q_tr, label=f"{tag}_M3_CoordAsc")
    te_h = entropy_mean(P_out)
    spub = int((pick(P_out)[pub_mask] == pr_b300_ref[pub_mask]).sum())
    log(f"    [{tag} M3] (alpha,T)={cfg_hist} | Te_H={te_h:.4f} | Pub==B300: {spub}/400 | W=[{w_str}]")
    return dict(name=f"{tag}_M3_CoordAsc", oof=oof_out, P=P_out, res=r_m, w_str=w_str, te_h=te_h)


def pick_best_candidate(cands):
    def _is_valid(c):
        if not (0.98 <= c["te_h"] <= 1.42):
            return False
        dist = np.bincount(pick(c["P"]), minlength=NR) / float(N_QT)
        return bool((dist >= 0.04).all() and (dist <= 0.18).all())
    ok = [c for c in cands if _is_valid(c)]
    pool = ok if ok else cands
    return max(pool, key=lambda c: (round(c["res"]["eq4_01"], 6), round(c["res"]["a4d_01"], 6), -round(c["res"]["nll_01"], 6)))


# --- Pool A: 純 B520 池 ---
keys_A = ["B521_Bayes"] + [f"B522_{a}" for a in B522_ARCHS] + [f"B523_{m}" for m in B523_FAMILIES]
oofs_A = [oof_b521] + [oof_b522_archs[a] for a in B522_ARCHS] + [oof_b523[m] for m in B523_FAMILIES]
tes_A = [P_b521] + [P_b522_archs[a] for a in B522_ARCHS] + [P_b523[m] for m in B523_FAMILIES]

fam_map_A = [
    ("B521_Bayes", [oof_b521], [P_b521]),
    ("B522_Dual", [np.mean([oof_b522_archs[a] for a in ("DualStreamMIL_B6", "DualFiLMMIL_B6", "CrossGatedDual_B6")], axis=0)],
                  [np.mean([P_b522_archs[a] for a in ("DualStreamMIL_B6", "DualFiLMMIL_B6", "CrossGatedDual_B6")], axis=0)]),
    ("B522_Attn", [oof_b522_archs["SetAttnDualMIL_B6"]], [P_b522_archs["SetAttnDualMIL_B6"]]),
    ("B522_Fused", [0.5 * oof_b522_archs["ResFusedMIL_B6"] + 0.5 * oof_b522_archs["MoveWeightedE1_B6"]],
                   [0.5 * P_b522_archs["ResFusedMIL_B6"] + 0.5 * P_b522_archs["MoveWeightedE1_B6"]]),
    ("B523_CB_Multi", [np.mean([oof_b523[m] for m in ("CB_Multi_d6", "CB_Multi_d7", "CB_Multi_d8")], axis=0)],
                      [np.mean([P_b523[m] for m in ("CB_Multi_d6", "CB_Multi_d7", "CB_Multi_d8")], axis=0)]),
    ("B523_CB_Ord", [0.5 * oof_b523["CB_Ord_d6"] + 0.5 * oof_b523["CB_Ord_d7"]],
                    [0.5 * P_b523["CB_Ord_d6"] + 0.5 * P_b523["CB_Ord_d7"]]),
    ("B523_HGB", [oof_b523["HGB_Multi"]], [P_b523["HGB_Multi"]]),
]

log(f"\n--- 4A. Pool A (純 B520, {len(keys_A)} 條原始流 / {len(fam_map_A)} 家族) ---")
cands_A = [
    run_m1_global_prob_outer(oofs_A, tes_A, keys_A, tag="PoolA_B520"),
    run_m2_precal_logp_outer(oofs_A, tes_A, keys_A, tag="PoolA_B520"),
    run_m3_direct_coord_ascent(fam_map_A, tag="PoolA_B520"),
]
best_A = pick_best_candidate(cands_A)
save_npz_atomic(B520_PURE_NPZ, oof=best_A["oof"].astype(np.float32), P=best_A["P"].astype(np.float32),
                y=y, n=nq, cvf=cvf, question_id=qid)

# --- Pool B: B520_Clean (+ B300 乾淨基底池, 零 B400/B450 B3 稀釋) ---
keys_B = keys_A + ["B310_Bayes"] + [f"B320_{a}" for a in B320_ARCHS] + [f"B330_{m}" for m in B330_FAMILIES] + ["B121_MIL", "B130_Cat"]
oofs_B = oofs_A + [z310["oof"].astype(np.float32)] + [z320[f"oof_{a}"].astype(np.float32) for a in B320_ARCHS] + [z330[f"oof_{m}"].astype(np.float32) for m in B330_FAMILIES] + [z121["oof"].astype(np.float32), z130["oof"].astype(np.float32)]
tes_B = tes_A + [z310["P"].astype(np.float32)] + [z320[f"P_{a}"].astype(np.float32) for a in B320_ARCHS] + [z330[f"P_{m}"].astype(np.float32) for m in B330_FAMILIES] + [z121["P"].astype(np.float32), z130["P"].astype(np.float32)]

fam_map_B = fam_map_A + [
    ("B310_Bayes", [z310["oof"].astype(np.float32)], [z310["P"].astype(np.float32)]),
    ("B320_MIL", [z320["oof"].astype(np.float32)], [z320["P"].astype(np.float32)]),
    ("B330_GBDT", [z330["oof"].astype(np.float32)], [z330["P"].astype(np.float32)]),
    ("B121_MIL", [z121["oof"].astype(np.float32)], [z121["P"].astype(np.float32)]),
    ("B130_Cat", [z130["oof"].astype(np.float32)], [z130["P"].astype(np.float32)]),
]

log(f"\n--- 4B. Pool B (B520 + B300 乾淨基底, {len(keys_B)} 條原始流 / {len(fam_map_B)} 家族) ---")
cands_B = [
    run_m1_global_prob_outer(oofs_B, tes_B, keys_B, tag="PoolB_Clean"),
    run_m2_precal_logp_outer(oofs_B, tes_B, keys_B, tag="PoolB_Clean"),
    run_m3_direct_coord_ascent(fam_map_B, tag="PoolB_Clean"),
]
best_B = pick_best_candidate(cands_B)

# --- Pool C: B520_Hybrid (+ B452/B453 + MILE2_45raw + MILE2) ---
keys_C = keys_B + [f"B452_{a}" for a in B452_ARCHS] + [f"B453_{m}" for m in B453_FAMILIES] + ["MILE2_45raw", "MILE2"]
oofs_C = oofs_B + [z452[f"oof_{a}"].astype(np.float32) for a in B452_ARCHS] + [z453[f"oof_{m}"].astype(np.float32) for m in B453_FAMILIES] + [zm2["oof_mil45"].astype(np.float32), zm2["oof"].astype(np.float32)]
tes_C = tes_B + [z452[f"P_{a}"].astype(np.float32) for a in B452_ARCHS] + [z453[f"P_{m}"].astype(np.float32) for m in B453_FAMILIES] + [zm2["P_mil45"].astype(np.float32), zm2["P"].astype(np.float32)]

fam_map_C = fam_map_B + [
    ("B452_MIL", [z452["oof"].astype(np.float32)], [z452["P"].astype(np.float32)]),
    ("B453_GBDT", [z453["oof"].astype(np.float32)], [z453["P"].astype(np.float32)]),
    ("MILE2_45raw", [zm2["oof_mil45"].astype(np.float32)], [zm2["P_mil45"].astype(np.float32)]),
    ("MILE2", [zm2["oof"].astype(np.float32)], [zm2["P"].astype(np.float32)]),
]

log(f"\n--- 4C. Pool C (Hybrid 全池, {len(keys_C)} 條原始流 / {len(fam_map_C)} 家族) ---")
cands_C = [
    run_m1_global_prob_outer(oofs_C, tes_C, keys_C, tag="PoolC_Hybrid"),
    run_m2_precal_logp_outer(oofs_C, tes_C, keys_C, tag="PoolC_Hybrid"),
    run_m3_direct_coord_ascent(fam_map_C, tag="PoolC_Hybrid"),
]
best_C = pick_best_candidate(cands_C)

all_cands = cands_A + cands_B + cands_C
final_c = pick_best_candidate(all_cands)
oof_fin, P_fin = final_c["oof"], final_c["P"]

log("\n" + "=" * 78)
log(f">>> B524 嚴格 5 折外層勝出者：{final_c['name']} <<<")
res_b300 = eval_full(z300p["oof"].astype(np.float32), y, nq, hd2_q_tr, label="Ref B300_Pure")
res_b450 = eval_full(z450p["oof"].astype(np.float32), y, nq, hd2_q_tr, label="Ref B450_Pure")
res_A = eval_full(best_A["oof"], y, nq, hd2_q_tr, label=f"B520_Pure ({best_A['name']})")
res_fin = eval_full(oof_fin, y, nq, hd2_q_tr, label=f"B520_SEL ({final_c['name']})")

print_per_rank(z300p["oof"].astype(np.float32), y, nq, hd2_q_tr, label="Ref B300_Pure HD<=1")
print_per_rank(oof_fin, y, nq, hd2_q_tr, label="B520_Selected HD<=1")

save_npz_atomic(
    B520_BLEND_NPZ,
    oof=best_C["oof"].astype(np.float32), P=best_C["P"].astype(np.float32),
    oof_poolA=best_A["oof"].astype(np.float32), P_poolA=best_A["P"].astype(np.float32),
    oof_poolB=best_B["oof"].astype(np.float32), P_poolB=best_B["P"].astype(np.float32),
    oof_selected=oof_fin.astype(np.float32), P_selected=P_fin.astype(np.float32),
    y=y, n=nq, cvf=cvf, question_id=qid,
)

# 差異統計 vs B300 / B450
pred_idx_te = pick(P_fin)
pub_same_b300 = int((pred_idx_te[pub_mask] == pr_b300_ref[pub_mask]).sum())
priv_same_b300 = int((pred_idx_te[priv_mask] == pr_b300_ref[priv_mask]).sum())
pub_same_b450 = int((pred_idx_te[pub_mask] == pr_b450_ref[pub_mask]).sum())
priv_same_b450 = int((pred_idx_te[priv_mask] == pr_b450_ref[priv_mask]).sum())
diff_b300_all = np.abs(pred_idx_te - pr_b300_ref)
d1_b300 = int((diff_b300_all == 1).sum())
d2p_b300 = int((diff_b300_all >= 2).sum())

te_dist = np.round(np.bincount(pred_idx_te, minlength=NR) / float(N_QT), 3)
te_mean_p = np.round(P_fin.mean(axis=0), 3)
te_ent = entropy_mean(P_fin)

log(f"測試集差異 vs B300: Pub相同={pub_same_b300}/400, Priv相同={priv_same_b300}/400 | |diff|==1:{d1_b300}, |diff|>=2:{d2p_b300}")
log(f"測試集差異 vs B450: Pub相同={pub_same_b450}/400, Priv相同={priv_same_b450}/400")
log(f"測試集預測 Entropy={te_ent:.4f} | 分布={te_dist.tolist()}")

# ---------- Submission Gate: 必須顯著擊敗 B300 (0.7486) 與 B450 (0.7491) 才匯出提交檔 ----------
gate_pass = (res_fin["eq4_01"] > GATE_HD01_EQ4) and (0.98 <= te_ent <= 1.42) and bool((te_dist >= 0.04).all() and (te_dist <= 0.18).all())
csv_path = "NOT_EXPORTED_GATE_FAILED"
if gate_pass:
    sample_sub = pd.read_csv(SAMPLE_SUB, dtype=str)
    assert list(sample_sub["question_id"]) == [str(q) for q in qid], "question_id 順序與官方範例檔不符！"
    pred_rank_te = [RANKS[int(i)] for i in pred_idx_te]
    ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    csv_name = f"{TAG}_STK_{ts_str}.csv"
    assert "-" not in csv_name, "檔名禁止包含 -"
    csv_path = os.path.join(SUBMIT_DIR, csv_name)
    sub_df = pd.DataFrame({"question_id": sample_sub["question_id"], "pred_rank": pred_rank_te})
    assert len(sub_df) == 800 and sub_df["pred_rank"].isin(RANKS).all() and not sub_df.isna().any().any()
    sub_df.to_csv(csv_path, index=False, encoding="utf-8")
    log(f"PASS Submission Gate (HD<=1={res_fin['eq4_01']:.4f} > {GATE_HD01_EQ4:.4f})! 已匯出驗證提交檔：{csv_path}")
else:
    log(f"WARNING Submission Gate NOT PASSED (HD<=1={res_fin['eq4_01']:.4f} vs {GATE_HD01_EQ4:.4f}, Te_H={te_ent:.4f}) -> 未匯出 CSV")

summary_lines = [
    f"VERSION={VERSION} ({TAG})",
    f"B521_B510ONLY_OOF={eval_full(oof_b510_pure, y, nq, hd2_q_tr, label='Summary_B510Only')['eq4_01']:.4f}",
    f"B521_BAYES_HD01={eval_full(oof_b521, y, nq, hd2_q_tr, label='Summary_B521')['eq4_01']:.4f}",
    f"B522_54MIL_HD01={eval_full(oof_b522_avg, y, nq, hd2_q_tr, label='Summary_B522')['eq4_01']:.4f}",
    f"B523_6GBDT_HD01={eval_full(oof_b523_avg, y, nq, hd2_q_tr, label='Summary_B523')['eq4_01']:.4f}",
    f"POOL_A_PURE_BEST={best_A['name']} | HD<=1={res_A['eq4_01']:.4f} A..4D={res_A['a4d_01']:.4f} ALL={res_A['eq4']:.4f} NLL01={res_A['nll_01']:.4f} | weights=[{best_A['w_str']}]",
    f"POOL_B_CLEAN_BEST={best_B['name']} | HD<=1={best_B['res']['eq4_01']:.4f} A..4D={best_B['res']['a4d_01']:.4f} ALL={best_B['res']['eq4']:.4f} | weights=[{best_B['w_str']}]",
    f"POOL_C_HYB_BEST={best_C['name']} | HD<=1={best_C['res']['eq4_01']:.4f} A..4D={best_C['res']['a4d_01']:.4f} ALL={best_C['res']['eq4']:.4f} | weights=[{best_C['w_str']}]",
    f"B520_FINAL_SELECTED={final_c['name']} | HD<=1={res_fin['eq4_01']:.4f} (A..4D={res_fin['a4d_01']:.4f}, Macro={res_fin['macro_01']:.4f}, NLL01={res_fin['nll_01']:.4f}, ALL={res_fin['eq4']:.4f})",
    f"B520_FINAL_BY_N_HD01={res_fin['byn_01']}",
    f"GAIN_HD01_VS_B300={res_fin['eq4_01'] - res_b300['eq4_01']:+.4f} (A..4D={res_fin['a4d_01'] - res_b300['a4d_01']:+.4f})",
    f"GAIN_HD01_VS_B450={res_fin['eq4_01'] - res_b450['eq4_01']:+.4f} (A..4D={res_fin['a4d_01'] - res_b450['a4d_01']:+.4f})",
    f"DIFF_VS_B300: Pub_same={pub_same_b300}/400, Priv_same={priv_same_b300}/400, abs_diff_1={d1_b300}, abs_diff_ge2={d2p_b300}",
    f"DIFF_VS_B450: Pub_same={pub_same_b450}/400, Priv_same={priv_same_b450}/400",
    f"TEST_PRED_ENTROPY={te_ent:.4f} | TEST_PRED_DIST={te_dist.tolist()}",
    f"TEST_MEAN_P={te_mean_p.tolist()}",
    f"GATE_PASS={gate_pass} | CSV_PATH={csv_path}",
    f"TOTAL_HOURS={(time.time()-T0)/3600.0:.2f}",
]
with open(SUMMARY_TXT, "w", encoding="utf-8") as fh:
    fh.write("\n".join(summary_lines) + "\n")

log("\n" + "=" * 78)
for ln in summary_lines:
    log(" ", ln)
log(f"===== {VERSION} 全程順利結束！=====")
