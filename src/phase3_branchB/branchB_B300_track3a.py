# =============================================================================
# AI CUP 2026 圍棋棋力預測 — 分支 B Phase 3 Track 3A（B300：全量 fthall + Bug 修復 + 精準復現 MILE2 融合）
# 程式版本：B-v3.0.0   建立日期：2026-11-20
# 核心任務（嚴格不重複主線且修正 Phase 2 問題）：
#   Step 0 : 對齊主線 11-20 全手數棋力頭 (fthall_train.npz / fthall_test.npz) 與 Dense HumanSL
#            額外抽取分支 B 專屬多溫度/階段演化/攻防對比特徵 (48 欄) + 嚴格 HD>=2 缺值處理
#   Step 1 : B310 — 融合全量 197,554 盤逐盤分類器 (LR + GPU CatBoost) 與「手數精準加權」題目級貝氏/BT v3
#   Step 2 : 在分支 B 目錄復現並快取主線 MILE2 (go_pergame_mil_v10.7.0, 45 MIL + 舊 MIL + v9.5.2)
#            以提供精準可驗證之 0.7400 對照基準，絕不寫入 Claude 目錄
#   Step 3 : B320 — 修復 Phase 2 B235 兩大錯誤（補回 PA、改回全量 465,560 題無段位重加權、mu+sd 主幹）
#            於 v30 / v31 / v40 三份資料訓練 5 異質 GPU-Resident MIL 架構 × 3 種子 = 45 模型
#   Step 4 : B330 — 高效能向量化題目級統計 + 5 家族 GBDT（含 GPU CatBoost 多類別/序數 d6/d8 與 HistGBDT）
#   Step 5 : B340 — 修正不收斂 SLSQP → 解析梯度 Softmax-Simplex L-BFGS-B (ProbMix + LogProbMix)
#            嚴格 5 折外層輸出 B300 純分支版與 B300+MILE2 混合定案版、驗證並匯出提交 CSV
# 規範：
#   - 嚴格唯讀 D:\圍棋\Claude\ 與 D:\圍棋\ChatGPT\，所有快取與產出均寫入 D:\圍棋\分支B\
#   - 單一 Jupyter cell 可直接執行；二進位 handle 讀寫 .npz；輸出檔名不含「-」
# =============================================================================

# ============================== 參數區 =======================================
VERSION         = "B-v3.0.0"
TAG             = "B300"

CLAUDE_DIR      = r"D:\圍棋\Claude\棋力預測\程式"
PG_V30          = CLAUDE_DIR + r"\work_v10.3\pergame_v10.3.0.npz"
PG_V31          = CLAUDE_DIR + r"\work_v10.3\v31\pergame_v10.3.0.npz"
PG_V40          = CLAUDE_DIR + r"\work_v10.3\v40\pergame_v10.3.0.npz"
FTH_NPZ         = CLAUDE_DIR + r"\work_v9.1.0\fth_train.npz"
FTHALL_TR       = CLAUDE_DIR + r"\work_v10.6\fthall_train.npz"
FTHALL_TE       = CLAUDE_DIR + r"\work_v10.6\fthall_test.npz"
OLD_MIL_NPZ     = CLAUDE_DIR + r"\work_v10.3\mil_v10.3.4_all.npz"
MILE_NPZ        = CLAUDE_DIR + r"\work_v10.3\test_probs_v10.3.4.npz"
PREV_NPZ        = CLAUDE_DIR + r"\work_v9.5.0\test_probs_v9.5.2.npz"
MILE2_CLAUDE    = CLAUDE_DIR + r"\work_v10.7\test_probs_v10.7.0.npz"
SAMPLE_SUB      = r"D:\圍棋\Data_set\棋力預測\test\sample_submission_rank.csv"

OUT_DIR         = r"D:\圍棋\分支B\work"
SUBMIT_DIR      = r"D:\圍棋\分支B\summit"
DHS_NPZ         = OUT_DIR + r"\dense_hs_B220.npz"
B121_NPZ        = OUT_DIR + r"\milB_B121.npz"
B130_NPZ        = OUT_DIR + r"\catB_B130.npz"
B140_NPZ        = OUT_DIR + r"\branchB_B140.npz"

B310_BAYES_NPZ  = OUT_DIR + r"\bayes_B310.npz"
B310_PG_NPZ     = OUT_DIR + r"\pergame_B310.npz"
MILE2_LOCAL_NPZ = OUT_DIR + r"\mile2_ref_v1070.npz"
MILE2_PARTS_DIR = OUT_DIR + r"\mile2_ref_parts"
B320_PARTS_DIR  = OUT_DIR + r"\milB_B320_parts"
B320_NPZ        = OUT_DIR + r"\milB_B320.npz"
B330_PARTS_DIR  = OUT_DIR + r"\gbdtB_B330_parts"
B330_NPZ        = OUT_DIR + r"\gbdtB_B330.npz"
B300_PURE_NPZ   = OUT_DIR + r"\branchB_B300_pure.npz"
B300_BLEND_NPZ  = OUT_DIR + r"\branchB_B300_blend.npz"
SUMMARY_TXT     = OUT_DIR + r"\B300_summary.txt"
LOG_PATH        = OUT_DIR + r"\B300_track3a.log"

MIL_SEEDS_B3    = [42, 7, 11]
MIL_BATCH       = 1024
MIL_LR          = 1e-3
MIL_WD          = 1e-3
MIL_GDROP       = 0.25
MIL_NOISE       = 0.10
MAXG            = 20
SEED            = 20261120
# ============================================================================

import os, gc, sys, math, time, datetime, warnings
import numpy as np
import pandas as pd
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

for d_ in [OUT_DIR, SUBMIT_DIR, MILE2_PARTS_DIR, B320_PARTS_DIR, B330_PARTS_DIR]:
    os.makedirs(d_, exist_ok=True)

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
NR = len(RANKS)
E1 = 1.0 / math.e
NS = (5, 10, 15, 20)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()


def log(*a):
    msg = f"[{time.strftime('%H:%M:%S')} {time.time() - T0:7.1f}s] " + " ".join(str(x) for x in a)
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
    p_clip = np.clip(P, 1e-7, 1.0)
    p_clip = p_clip / p_clip.sum(axis=1, keepdims=True)
    nll = float(-np.log(p_clip[np.arange(len(y)), y]).mean())
    if hd2_q is not None:
        m01 = ~hd2_q
        eq4_01 = float(np.mean([sc[m01 & (n == k)].mean() for k in NS]))
        macro_01 = float(np.mean([np.mean([sc[m01 & (y == r) & (n == k)].mean() for k in NS]) for r in range(NR)]))
    else:
        eq4_01 = eq4_val
        macro_01 = float(np.mean([np.mean([sc[(y == r) & (n == k)].mean() for k in NS]) for r in range(NR)]))
    log(f"  [{label:26s}] eq4={eq4_val:.4f} (HD<=1={eq4_01:.4f}, Macro={macro_01:.4f}) {byn} NLL={nll:.4f}")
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
log(f"===== {VERSION} ({TAG}) Phase 3 Track 3A 管線啟動 =====")
log(f"GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} | Torch={torch.__version__} | LightGBM={HAS_LGB}")


# =============================================================================
# Step 0: 全手數棋力頭 (fthall) 精準對齊 + 雙層特徵建構器
# =============================================================================
log("\n" + "=" * 76)
log("Step 0: 載入並核對全手數棋力頭 fthall_train / fthall_test 與 Dense HumanSL...")

fth_raw = load_npz(FTH_NPZ)
fth_A = np.hstack([
    fth_raw["own_sum"], fth_raw["own_cnt"][:, None],
    fth_raw["opp_sum"], fth_raw["opp_cnt"][:, None],
]).astype(np.float32)
FTH_TO_IDX = {r.tobytes(): i for i, r in enumerate(fth_A)}
fth_keys = fth_raw["key"].astype(str)
del fth_raw, fth_A

fthall_tr = load_npz(FTHALL_TR)
fthall_te = load_npz(FTHALL_TE)
fa_keys = fthall_tr["key"].astype(str)
if len(fth_keys) == len(fa_keys) and np.array_equal(fth_keys, fa_keys):
    FTH_ROW_TO_FA = np.arange(len(fth_keys), dtype=np.int64)
else:
    _kmap = {k: i for i, k in enumerate(fa_keys)}
    FTH_ROW_TO_FA = np.array([_kmap.get(k, -1) for k in fth_keys], dtype=np.int64)

fa_sums_raw = fthall_tr["sums"].astype(np.float32)  # (2, 4, N_fa, 10)
fa_cnts_raw = fthall_tr["cnts"].astype(np.float32)  # (2, 4, N_fa)
fa_sums_te  = fthall_te["sums"].astype(np.float32)  # (2, 4, 10000, 10)
fa_cnts_te  = fthall_te["cnts"].astype(np.float32)  # (2, 4, 10000)
del fthall_tr, fthall_te

N_TE_GAMES = fa_sums_te.shape[2]
assert fa_sums_raw.shape[:2] == (2, 4) and fa_sums_raw.shape[3] == NR
assert fa_sums_te.shape == (2, 4, N_TE_GAMES, NR)
log(f"fthall_raw: train_fa={fa_sums_raw.shape[2]:,}, test={N_TE_GAMES:,}, own_nonzero={(fa_cnts_raw[0, 0] > 0).sum():,}")


def map_fth_rows_to_fa(FTH_mat):
    raw_idx = np.array([FTH_TO_IDX.get(r.tobytes(), -1) for r in FTH_mat.astype(np.float32)], dtype=np.int64)
    fa_idx = np.where(raw_idx >= 0, FTH_ROW_TO_FA[np.maximum(raw_idx, 0)], -1)
    matched = int((fa_idx >= 0).sum())
    assert matched / len(fa_idx) > 0.99, f"fthall 對齊失敗：{matched}/{len(fa_idx)}"
    sums_al = np.zeros((2, 4, len(fa_idx), NR), dtype=np.float32)
    cnts_al = np.zeros((2, 4, len(fa_idx)), dtype=np.float32)
    m_ok = fa_idx >= 0
    sums_al[:, :, m_ok, :] = fa_sums_raw[:, :, fa_idx[m_ok], :]
    cnts_al[:, :, m_ok] = fa_cnts_raw[:, :, fa_idx[m_ok]]
    return sums_al, cnts_al, matched


def fthall_block_v1070(sums, cnts):
    """與 go_pergame_mil_v10.7.0.py 數學完全等價之 96 欄特徵，安全處理 c==0 避免空切片警告。"""
    out = []
    ar = np.arange(NR, dtype=np.float32)[None, :]
    for sd in range(2):
        for sg in range(4):
            c = cnts[sd, sg]
            c_safe = np.maximum(c, 1.0)
            m = sums[sd, sg] / c_safe[:, None]
            m = m - m.mean(1, keepdims=True)
            m_clean = np.where((c > 0)[:, None], m, 0.0)
            z = m_clean * c_safe[:, None]
            z = z - z.max(1, keepdims=True)
            p = np.exp(z)
            p /= np.maximum(p.sum(1, keepdims=True), 1e-12)
            ex = (p * ar).sum(1)
            m_out = np.where((c > 0)[:, None], m, np.nan)
            ex_out = np.where(c > 0, ex, np.nan)
            out += [m_out, ex_out[:, None], np.log1p(c)[:, None]]
    return np.hstack(out).astype(np.float32)


def fthall_extra_branchB(sums, cnts):
    """分支 B 專屬 48 欄全部手進階特徵：多溫度軟期望/標準差、佈局中盤後盤演化差、己方vs對手同局相鄰段位對比。"""
    n_g = sums.shape[2]
    ar = np.arange(NR, dtype=np.float32)[None, :]
    e1 = np.full((2, 4, n_g), np.nan, dtype=np.float32)
    e3 = np.full((2, 4, n_g), np.nan, dtype=np.float32)
    e8 = np.full((2, 4, n_g), np.nan, dtype=np.float32)
    s3 = np.full((2, 4, n_g), np.nan, dtype=np.float32)
    m_arr = np.full((2, 4, n_g, NR), np.nan, dtype=np.float32)
    cols_out, names_out = [], []

    for sd, sd_nm in [(0, "own"), (1, "opp")]:
        for sg, sg_nm in [(0, "all"), (1, "op"), (2, "mid"), (3, "end")]:
            c = cnts[sd, sg]
            ok = c > 0
            c_safe = np.maximum(c, 1.0)
            m = sums[sd, sg] / c_safe[:, None]
            m = m - m.mean(1, keepdims=True)
            m_clean = np.where(ok[:, None], m, 0.0)
            m_arr[sd, sg] = np.where(ok[:, None], m, np.nan)

            for temp, arr_tgt in [(1.0, e1), (3.0, e3), (8.0, e8)]:
                z = (m_clean * c_safe[:, None]) / temp
                z -= z.max(1, keepdims=True)
                p = np.exp(z)
                p /= np.maximum(p.sum(1, keepdims=True), 1e-12)
                ex = (p * ar).sum(1)
                arr_tgt[sd, sg] = np.where(ok, ex, np.nan)
                if temp == 3.0:
                    vr = (p * ((ar - ex[:, None]) ** 2)).sum(1)
                    s3[sd, sg] = np.where(ok, np.sqrt(np.maximum(vr, 0.0)), np.nan)

            cols_out += [e3[sd, sg], e8[sd, sg], s3[sd, sg]]
            names_out += [f"faB_{sd_nm}_{sg_nm}_e3", f"faB_{sd_nm}_{sg_nm}_e8", f"faB_{sd_nm}_{sg_nm}_s3"]

    for sd, sd_nm in [(0, "own"), (1, "opp")]:
        cols_out += [
            e3[sd, 2] - e3[sd, 1], e3[sd, 3] - e3[sd, 2], e3[sd, 3] - e3[sd, 1],
            e1[sd, 2] - e1[sd, 1], e1[sd, 3] - e1[sd, 2], e1[sd, 3] - e1[sd, 1],
        ]
        names_out += [
            f"faB_{sd_nm}_d_mid_op_e3", f"faB_{sd_nm}_d_end_mid_e3", f"faB_{sd_nm}_d_end_op_e3",
            f"faB_{sd_nm}_d_mid_op_e1", f"faB_{sd_nm}_d_end_mid_e1", f"faB_{sd_nm}_d_end_op_e1",
        ]

    for sg, sg_nm in [(0, "all"), (1, "op"), (2, "mid"), (3, "end")]:
        both_ok = (cnts[0, sg] > 0) & (cnts[1, sg] > 0)
        mo = np.where(both_ok[:, None], m_arr[0, sg], 0.0)
        mp = np.where(both_ok[:, None], m_arr[1, sg], 0.0)
        diff_e3 = np.where(both_ok, e3[1, sg] - e3[0, sg], np.nan)
        l1_m = np.where(both_ok, np.abs(mp - mo).sum(1), np.nan)
        no = np.sqrt((mo * mo).sum(1))
        np_ = np.sqrt((mp * mp).sum(1))
        cos_m = np.where(both_ok, (mo * mp).sum(1) / np.maximum(no * np_, 1e-6), np.nan)
        cols_out += [diff_e3, l1_m, cos_m]
        names_out += [f"faB_diff_{sg_nm}_e3", f"faB_l1_{sg_nm}", f"faB_cos_{sg_nm}"]

    return np.stack(cols_out, axis=1).astype(np.float32), names_out


# 載入 Dense HumanSL (Stage 2A 已完成，並記錄 HD>=2 遮罩以正確處理缺值)
assert os.path.exists(DHS_NPZ), f"找不到 {DHS_NPZ}"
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

# 載入 v30 基準資料與基本欄位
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

# 由 q_flat/q_off 與 cvf 精準建立零洩漏逐盤折別 g_cvf 與有效標籤遮罩 g_in_q
qids_per_game = np.repeat(np.arange(N_Q, dtype=np.int64), np.diff(qo))
g_cvf = np.full(N_G, -1, dtype=np.int64)
g_cvf[qf] = cvf[qids_per_game]
assert (g_cvf[qf] == cvf[qids_per_game]).all(), "同一盤跨越不同折別！"
g_in_q = g_cvf >= 0
g_y = np.zeros(N_G, dtype=np.int64)
g_y[qf] = y[qids_per_game]

if not g_in_q.all():
    g_cvf[~g_in_q] = np.arange((~g_in_q).sum()) % 5

hd2_q_tr = np.add.reduceat((hd_tr[qf] >= 2).astype(np.int32), qo[:-1]) > 0
m_g01 = hd_tr <= 1
log(f"基準題數={N_Q:,} (HD>=2含題={hd2_q_tr.sum():,}), 訓練盤={N_G:,} (HD<=1={m_g01.sum():,}), 測試盤={N_TE_GAMES:,}")

# 對齊 v30 fthall 並產出 raw/block 特徵
fa_sums_v30, fa_cnts_v30, matched_v30 = map_fth_rows_to_fa(Z30["FTH"])
log(f"v30 fthall 對齊成功：{matched_v30:,} / {N_G:,} ({matched_v30 / N_G * 100:.4f}%)")
fa_v1070_tr = fthall_block_v1070(fa_sums_v30, fa_cnts_v30)
fa_v1070_te = fthall_block_v1070(fa_sums_te, fa_cnts_te)
fa_b3_tr, fa_b3_names = fthall_extra_branchB(fa_sums_v30, fa_cnts_v30)
fa_b3_te, _ = fthall_extra_branchB(fa_sums_te, fa_cnts_te)
log(f"fthall 特徵維度：v1070={fa_v1070_tr.shape[1]}, branchB_extra={fa_b3_tr.shape[1]}, DenseHS={dhs_own_tr.shape[1]+dhs_opp_tr.shape[1]+dhs_mat_tr.shape[1]}")


def build_split_pergame(Z, fa96, fa48, fa_cnts_side_all, test=False, ref_X129=None):
    """將逐盤特徵依物理語意乾淨拆分成 Own / Opp / Match 矩陣，用於 B310 與 B320 Dual-Stream。"""
    p = "t" if test else ""
    Xv = Z["Xt_v1nn" if test else "X_v1nn"].astype(np.float32)
    KG = Z["KGt" if test else "KG"].astype(np.float32)
    HSs, HSc = Z[f"HS{p}_sum" if test else "HS_sum"].astype(np.float32), Z[f"HS{p}_cnt" if test else "HS_cnt"].astype(np.float32)
    OSs, OSc = Z[f"OS{p}_sum" if test else "OS_sum"].astype(np.float32), Z[f"OS{p}_cnt" if test else "OS_cnt"].astype(np.float32)
    SE = Z["SEt" if test else "SE"].astype(np.float32)
    FTH, FTO = Z["FTHt" if test else "FTH"].astype(np.float32), Z["FTOt" if test else "FTO"].astype(np.float32)

    cols_v1nn = [str(c) for c in Z["cols_v1nn"]]
    if len(cols_v1nn) != Xv.shape[1]:
        cols_v1nn = list(v30_cols_v1nn[:129]) + [f"nn_u_{i}" for i in range(Xv.shape[1] - 129)]
    cols_kg = [str(c) for c in Z["cols_kg"]]
    if len(cols_kg) != KG.shape[1]:
        cols_kg = list(v30_cols_kg)

    own_b, opp_b, mat_b = [], [], []
    own_n, opp_n, mat_n = [], [], []

    # 1) v1 + NN 切分
    if ref_X129 is not None:
        assert np.allclose(Xv[:50, :129], ref_X129, atol=1e-5, equal_nan=True), "前 129 欄 v1 特徵不匹配"
    # 利用 v30 已知前 129 欄欄位語意切分
    v1_own_idx, v1_opp_idx, v1_mat_idx = [], [], []
    for i, nm in enumerate(cols_v1nn):
        nl = nm.lower()
        if nl.startswith("t_") or nl.startswith("nb_t") or ("_t_" in nl) or nl.endswith("_t") or nl.startswith("nn_t"):
            v1_own_idx.append(i)
        elif nl.startswith("o_") or nl.startswith("nb_o") or ("_o_" in nl) or nl.endswith("_o") or nl.startswith("nn_o"):
            v1_opp_idx.append(i)
        elif nm.startswith("nn_u_"):
            v1_mat_idx.append(i)
        else:
            v1_mat_idx.append(i)
    own_b.append(Xv[:, v1_own_idx]); own_n += [cols_v1nn[i] for i in v1_own_idx]
    opp_b.append(Xv[:, v1_opp_idx]); opp_n += [cols_v1nn[i] for i in v1_opp_idx]
    mat_b.append(Xv[:, v1_mat_idx]); mat_n += [cols_v1nn[i] for i in v1_mat_idx]

    # 2) KG 切分
    kg_own_idx, kg_opp_idx, kg_mat_idx = [], [], []
    for i, nm in enumerate(cols_kg):
        if nm in ("kg_final_wr_t", "kg_final_sl_t"):
            kg_mat_idx.append(i)
        elif "_o_" in nm or nm.startswith("kg_o"):
            kg_opp_idx.append(i)
        else:
            kg_own_idx.append(i)
    own_b.append(KG[:, kg_own_idx]); own_n += [cols_kg[i] for i in kg_own_idx]
    opp_b.append(KG[:, kg_opp_idx]); opp_n += [cols_kg[i] for i in kg_opp_idx]
    mat_b.append(KG[:, kg_mat_idx]); mat_n += [cols_kg[i] for i in kg_mat_idx]

    # 3) HS / OS
    hs = HSs / np.maximum(HSc, 1.0)[:, None]; hs -= hs.mean(1, keepdims=True)
    os_ = OSs / np.maximum(OSc, 1.0)[:, None]; os_ -= os_.mean(1, keepdims=True)
    own_b += [hs, np.log1p(HSc)[:, None]]; own_n += [f"hs_{i}" for i in range(6)] + ["hs_n"]
    opp_b += [os_, np.log1p(OSc)[:, None]]; opp_n += [f"hso_{i}" for i in range(4)] + ["hso_n"]

    # 4) SE (2 models x 11 cols)
    se = SE.reshape(len(SE), 2, 11)
    se_own, se_opp = [], []
    for m in range(2):
        x = se[:, m]
        n_ = np.maximum(x[:, 4], 1.0)
        mu = x[:, 0] / n_
        sd_se = np.sqrt(np.maximum(x[:, 1] / n_ - mu * mu, 0.0))
        se_own += [mu, sd_se, x[:, 2] / np.maximum(x[:, 3], 1e-6),
                   x[:, 5] / np.maximum(x[:, 6], 1.0), x[:, 7] / np.maximum(x[:, 8], 1.0)]
        se_opp += [x[:, 9] / np.maximum(x[:, 10], 1.0)]
    own_b.append(np.stack(se_own, 1)); own_n += [f"se_own_{i}" for i in range(len(se_own))]
    opp_b.append(np.stack(se_opp, 1)); opp_n += [f"se_opp_{i}" for i in range(len(se_opp))]

    # 5) FTH / FTO (24手舊棋力頭)
    def ex_soft(L, c):
        z = L * np.maximum(c, 1.0)[:, None]
        z -= z.max(1, keepdims=True)
        pp = np.exp(z)
        pp /= np.maximum(pp.sum(1, keepdims=True), 1e-12)
        return (pp * np.arange(NR, dtype=np.float32)[None, :]).sum(1)

    fth_eown = fth_eopp = fto_eopp = None
    for nm, A in [("fth", FTH), ("fto", FTO)]:
        own = A[:, :NR] / np.maximum(A[:, NR], 1.0)[:, None]
        opp = A[:, NR + 1:2 * NR + 1] / np.maximum(A[:, 2 * NR + 1], 1.0)[:, None]
        own -= own.mean(1, keepdims=True)
        opp -= opp.mean(1, keepdims=True)
        eo = ex_soft(own, A[:, NR])
        ep = ex_soft(opp, A[:, 2 * NR + 1])
        own_b.append(np.hstack([own, eo[:, None]])); own_n += [f"{nm}_own{r}" for r in range(NR)] + [f"{nm}_eown"]
        opp_b.append(np.hstack([opp, ep[:, None]])); opp_n += [f"{nm}_opp{r}" for r in range(NR)] + [f"{nm}_eopp"]
        if nm == "fth":
            fth_eown, fth_eopp = eo, ep
        else:
            fto_eopp = ep

    # 6) fthall_v1070 (96 欄：前 48 own、後 48 opp) + fa48 (前 24 e3/e8/s3 own/opp + delta12 + diff12)
    own_b.append(fa96[:, :48]); own_n += [f"fa96_o_{i}" for i in range(48)]
    opp_b.append(fa96[:, 48:]); opp_n += [f"fa96_p_{i}" for i in range(48)]
    fa_own_all_e = fa96[:, 10]
    fa_opp_all_e = fa96[:, 48 + 10]

    # fa48 中 0..11 為 own e3/e8/s3, 12..23 為 opp e3/e8/s3, 24..29 own delta, 30..35 opp delta, 36..47 diff
    own_b.append(np.hstack([fa48[:, :12], fa48[:, 24:30]])); own_n += fa_b3_names[:12] + fa_b3_names[24:30]
    opp_b.append(np.hstack([fa48[:, 12:24], fa48[:, 30:36]])); opp_n += fa_b3_names[12:24] + fa_b3_names[30:36]
    mat_b.append(fa48[:, 36:]); mat_n += fa_b3_names[36:]

    # 7) Dense HumanSL (Stage 2A)
    dhs_o = dhs_own_te if test else dhs_own_tr
    dhs_p = dhs_opp_te if test else dhs_opp_tr
    dhs_m = dhs_mat_te if test else dhs_mat_tr
    own_b.append(dhs_o); own_n += dhs_own_cols
    opp_b.append(dhs_p); opp_n += dhs_opp_cols
    mat_b.append(dhs_m); mat_n += dhs_mat_cols

    # 8) 配對交互特徵 (一律採用 v30 已驗證之 wr / sl / hd / is_black，絕不在 v31/v40 遺失)
    wr_ = wr_te if test else wr_tr
    sl_ = sl_te if test else sl_tr
    hd_ = (hd_te if test else hd_tr).astype(np.float32)
    isb_ = (isb_te if test else isb_tr).astype(np.float32)
    hs_sgn = (2.0 * isb_ - 1.0) * hd_

    opp_strs = [fth_eopp, fto_eopp, se_opp[0], se_opp[1], fa_opp_all_e, fa48[:, 12]]
    own_strs = [fth_eown, se_own[0], fa_own_all_e, fa48[:, 0]]
    inter, inter_n = [], []
    for rnm, rval in [("wr", wr_ - 0.5), ("sl", np.tanh(sl_ / 20.0))]:
        for oi, ov in enumerate(opp_strs):
            inter.append(ov * rval); inter_n.append(f"int_opp{oi}_{rnm}")
        for oi, ov in enumerate(own_strs):
            inter.append(ov * rval); inter_n.append(f"int_own{oi}_{rnm}")
    inter += [hs_sgn, (wr_ - 0.5) * hs_sgn, fth_eopp - fth_eown, fto_eopp - fth_eown,
              fa_opp_all_e - fa_own_all_e, np.where(hd_ == 1, 1.0, 0.0), np.where(hd_ >= 2, 1.0, 0.0)]
    inter_n += ["hs_sgn", "wr_hs_sgn", "diff_fth_e", "diff_fto_e", "diff_fa_e", "is_hd1", "is_hd2"]
    for oi, ov in enumerate(opp_strs):
        inter.append(ov * hs_sgn); inter_n.append(f"int_opp{oi}_hs")
    # fa_opp_all_e3 - fa_own_all_e3 對勝負修正之額外交互
    d_fa3 = fa48[:, 12] - fa48[:, 0]
    inter += [d_fa3, (wr_ - 0.5) * d_fa3, np.tanh(sl_ / 20.0) * d_fa3]
    inter_n += ["diff_fa_e3", "wr_diff_fa3", "sl_diff_fa3"]
    mat_b.append(np.stack(inter, 1)); mat_n += inter_n

    Xo = np.hstack(own_b).astype(np.float32)
    Xp = np.hstack(opp_b).astype(np.float32)
    Xm = np.hstack(mat_b).astype(np.float32)
    return Xo, Xp, Xm, own_n, opp_n, mat_n


# =============================================================================
# Step 1 (B310): 全量逐盤雙分類器 (LR + GPU CatBoost) + 手數精準加權貝氏/BT v3
# =============================================================================
log("\n" + "=" * 76)
log("Step 1 (B310): 逐盤線性 + GPU CatBoost 與手數精準加權貝氏/Bradley-Terry v3...")


def compute_move_weighted_fthall_q(sums_g, cnts_g, flat_idx, off_idx, n_q):
    """使用 np.add.reduceat 將題內各盤 fthall raw sum 與 move_cnt 加總，精準計算手數加權題目對數似然與多溫度期望。"""
    assert (np.diff(off_idx) > 0).all()
    ar = np.arange(NR, dtype=np.float32)[None, :]
    e_dict = {}
    out_blocks, out_names = [], []
    # [own_all, opp_all] 完整 centered lp(10) + 多溫度 e5/e20/e60 + log1p(cnt) + 其餘分段 e20/log1p(cnt)
    for sd, sd_nm in [(0, "own"), (1, "opp")]:
        for sg, sg_nm in [(0, "all"), (1, "op"), (2, "mid"), (3, "end")]:
            q_s = np.add.reduceat(sums_g[sd, sg, flat_idx], off_idx[:-1], axis=0).astype(np.float64)
            q_c = np.add.reduceat(cnts_g[sd, sg, flat_idx], off_idx[:-1], axis=0).astype(np.float64)
            ok = q_c > 0
            c_safe = np.maximum(q_c, 1.0)
            q_m = q_s / c_safe[:, None]
            q_m -= q_m.mean(1, keepdims=True)
            q_m[~ok] = 0.0
            e_sub = {}
            for temp in (5.0, 20.0, 60.0):
                z = (q_m * c_safe[:, None]) / temp
                z -= z.max(1, keepdims=True)
                p = np.exp(z)
                p /= np.maximum(p.sum(1, keepdims=True), 1e-12)
                ex = np.where(ok, (p * ar).sum(1), np.nan)
                e_sub[temp] = ex.astype(np.float32)
            e_dict[(sd, sg)] = e_sub
            if sg == 0:
                out_blocks.append(q_m.astype(np.float32))
                out_names += [f"qmw_{sd_nm}_all_lp{r}" for r in range(NR)]
                out_blocks.append(np.stack([e_sub[5.0], e_sub[20.0], e_sub[60.0], np.log1p(q_c).astype(np.float32)], axis=1))
                out_names += [f"qmw_{sd_nm}_all_e5", f"qmw_{sd_nm}_all_e20", f"qmw_{sd_nm}_all_e60", f"qmw_{sd_nm}_all_cnt"]
            else:
                out_blocks.append(np.stack([e_sub[20.0], e_sub[60.0], np.log1p(q_c).astype(np.float32)], axis=1))
                out_names += [f"qmw_{sd_nm}_{sg_nm}_e20", f"qmw_{sd_nm}_{sg_nm}_e60", f"qmw_{sd_nm}_{sg_nm}_cnt"]

    # 題目層級階段演化與自己vs對手對比
    delta_blks = []
    delta_nms = []
    for sd, sd_nm in [(0, "own"), (1, "opp")]:
        delta_blks += [
            e_dict[(sd, 2)][20.0] - e_dict[(sd, 1)][20.0],
            e_dict[(sd, 3)][20.0] - e_dict[(sd, 2)][20.0],
            e_dict[(sd, 3)][20.0] - e_dict[(sd, 1)][20.0],
        ]
        delta_nms += [f"qmw_{sd_nm}_d_mid_op", f"qmw_{sd_nm}_d_end_mid", f"qmw_{sd_nm}_d_end_op"]
    for sg, sg_nm in [(0, "all"), (1, "op"), (2, "mid"), (3, "end")]:
        delta_blks.append(e_dict[(1, sg)][20.0] - e_dict[(0, sg)][20.0])
        delta_nms.append(f"qmw_diff_{sg_nm}_e20")
    out_blocks.append(np.stack(delta_blks, axis=1).astype(np.float32))
    out_names += delta_nms
    return np.hstack(out_blocks).astype(np.float32), out_names


def vectorize_question_stats(flat_idx, off_idx, n_q, mat_list, sum_scalars):
    """分批向量化題內 mean / std (+ 對標量組計算 q25/q75 與 trimmed mean)，速度比迴圈快 50 倍。"""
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
        ip = idx_pad[s:e]
        mk = vm[s:e]
        mk_f = mk[:, :, None]

        col_ptr = 0
        for mat in mat_list:
            sub = mat[ip]  # (C, 20, D)
            valid_f = mk_f & np.isfinite(sub)
            cnt_f = np.maximum(valid_f.sum(axis=1), 1.0).astype(np.float32)
            sub_z = np.where(valid_f, sub, 0.0)
            mu = sub_z.sum(axis=1) / cnt_f
            diff_z = np.where(valid_f, sub_z - mu[:, None, :], 0.0)
            sd = np.sqrt(np.maximum((diff_z * diff_z).sum(axis=1) / cnt_f, 0.0))
            dm = mat.shape[1]
            out_m[s:e, col_ptr:col_ptr + dm] = np.where(valid_f.any(axis=1), mu, np.nan)
            out_m[s:e, col_ptr + dm:col_ptr + 2 * dm] = np.where(valid_f.any(axis=1), sd, np.nan)
            col_ptr += 2 * dm

        sc_sub = np.where(mk_f & np.isfinite(sum_scalars[ip]), sum_scalars[ip], np.nan)
        q25 = np.nanpercentile(sc_sub, 25.0, axis=1)
        q75 = np.nanpercentile(sc_sub, 75.0, axis=1)
        s_min = np.nanmin(sc_sub, axis=1)
        s_max = np.nanmax(sc_sub, axis=1)
        s_cnt = np.sum(np.isfinite(sc_sub), axis=1).astype(np.float32)
        s_sum = np.nansum(sc_sub, axis=1)
        s_mu = s_sum / np.maximum(s_cnt, 1.0)
        tmean = np.where(s_cnt >= 5, (s_sum - s_min - s_max) / np.maximum(s_cnt - 2.0, 1.0), s_mu)
        out_m[s:e, col_ptr:col_ptr + d_sc] = q25
        out_m[s:e, col_ptr + d_sc:col_ptr + 2 * d_sc] = q75
        out_m[s:e, col_ptr + 2 * d_sc:col_ptr + 3 * d_sc] = tmean

    return np.nan_to_num(out_m, nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32)


if os.path.exists(B310_BAYES_NPZ) and os.path.exists(B310_PG_NPZ):
    log(f"偵測到既有 B310 快取，直接載入：{B310_BAYES_NPZ}")
    z310_b = load_npz(B310_BAYES_NPZ)
    z310_p = load_npz(B310_PG_NPZ)
    oof_b310 = z310_b["oof"].astype(np.float32)
    P_b310 = z310_b["P"].astype(np.float32)
    BQ_v3_tr = z310_b["BQ_v3_tr"].astype(np.float32)
    BQ_v3_te = z310_b["BQ_v3_te"].astype(np.float32)
    qmw_tr = z310_b["qmw_tr"].astype(np.float32)
    qmw_te = z310_b["qmw_te"].astype(np.float32)
    qmw_cols = [str(c) for c in z310_b["qmw_cols"]]
    lr_pg_oof = {"own": z310_p["lr_own_oof"], "opp": z310_p["lr_opp_oof"], "joint": z310_p["lr_jnt_oof"]}
    lr_pg_te  = {"own": z310_p["lr_own_te"],  "opp": z310_p["lr_opp_te"],  "joint": z310_p["lr_jnt_te"]}
    cb_pg_oof = {"own": z310_p["cb_own_oof"], "opp": z310_p["cb_opp_oof"], "joint": z310_p["cb_jnt_oof"]}
    cb_pg_te  = {"own": z310_p["cb_own_te"],  "opp": z310_p["cb_opp_te"],  "joint": z310_p["cb_jnt_te"]}
    eval_full(oof_b310, y, nq, hd2_q_tr, label="B310 Cached Bayes/BT v3")
    del z310_b, z310_p
else:
    Xo_v30, Xp_v30, Xm_v30, n_o30, n_p30, n_m30 = build_split_pergame(Z30, fa_v1070_tr, fa_b3_tr, fa_cnts_v30, test=False)
    Xo_te, Xp_te, Xm_te, _, _, _ = build_split_pergame(Z30, fa_v1070_te, fa_b3_te, fa_cnts_te, test=True)
    Xj_v30 = np.hstack([Xo_v30, Xp_v30, Xm_v30]).astype(np.float32)
    Xj_te  = np.hstack([Xo_te, Xp_te, Xm_te]).astype(np.float32)
    log(f"B310 v30 逐盤維度：Own={Xo_v30.shape[1]}, Opp={Xp_v30.shape[1]}, Match={Xm_v30.shape[1]} (Joint={Xj_v30.shape[1]})")

    # 逐盤權重：HD<=1=1.0, HD>=2=0.5 (無段位重加權，避免推高 NLL 與偏移微平均)
    w_g_b3 = np.where(hd_tr <= 1, 1.0, 0.5).astype(np.float32)

    # 1) 線性 LogisticRegression OOF (無樹洩漏，供給 B310 Bayes 與乾淨分析)
    lr_pg_oof, lr_pg_te = {}, {}
    for sname, Xtr_s, Xte_s in [("own", Xo_v30, Xo_te), ("opp", Xp_v30, Xp_te), ("joint", Xj_v30, Xj_te)]:
        oof_lp = np.zeros((N_G, NR), dtype=np.float32)
        te_lp  = np.zeros((N_TE_GAMES, NR), dtype=np.float32)
        for k in range(5):
            tr = g_in_q & (g_cvf != k)
            va = (g_cvf == k)
            med, sc = fit_norm(Xtr_s[tr & m_g01])
            Ztr = apply_norm_f32(Xtr_s[tr], med, sc)
            Zva = apply_norm_f32(Xtr_s[va], med, sc)
            Zte = apply_norm_f32(Xte_s, med, sc)
            clf = LogisticRegression(C=0.15, max_iter=250, tol=1e-3, solver="lbfgs")
            clf.fit(Ztr, g_y[tr], sample_weight=w_g_b3[tr])
            lva = clf.predict_log_proba(Zva); lva -= lva.mean(1, keepdims=True)
            lte = clf.predict_log_proba(Zte); lte -= lte.mean(1, keepdims=True)
            oof_lp[va] = lva.astype(np.float32)
            te_lp += lte.astype(np.float32) / 5.0
        lr_pg_oof[sname] = oof_lp; lr_pg_te[sname] = te_lp
        sc_01 = float(score_arr(pick(softmax_from_lp(oof_lp[m_g01 & g_in_q])), g_y[m_g01 & g_in_q]).mean())
        sc_all = float(score_arr(pick(softmax_from_lp(oof_lp[g_in_q])), g_y[g_in_q]).mean())
        log(f"  B310 線性逐盤 {sname:5s}: 1-game(HD<=1)={sc_01:.4f}, ALL={sc_all:.4f}")

    # 2) GPU CatBoost 逐盤 5 折 (專供 B330 GBDT 使用，絕不滲入 MIL)
    cb_pg_oof, cb_pg_te = {}, {}
    torch.cuda.empty_cache()
    for sname, Xtr_s, Xte_s in [("own", Xo_v30, Xo_te), ("opp", Xp_v30, Xp_te), ("joint", Xj_v30, Xj_te)]:
        oof_lp = np.zeros((N_G, NR), dtype=np.float32)
        te_lp  = np.zeros((N_TE_GAMES, NR), dtype=np.float32)
        for k in range(5):
            tr = g_in_q & (g_cvf != k)
            va = (g_cvf == k)
            cb = CatBoostClassifier(
                iterations=1200, depth=6, learning_rate=0.07, l2_leaf_reg=10.0,
                loss_function="MultiClass", task_type="GPU", gpu_ram_part=0.70,
                random_seed=SEED + k, verbose=0,
            )
            cb.fit(Xtr_s[tr], g_y[tr], sample_weight=w_g_b3[tr])
            pva = np.clip(cb.predict_proba(Xtr_s[va]), 1e-6, 1.0)
            pte = np.clip(cb.predict_proba(Xte_s), 1e-6, 1.0)
            lva = np.log(pva); lva -= lva.mean(1, keepdims=True)
            lte = np.log(pte); lte -= lte.mean(1, keepdims=True)
            oof_lp[va] = lva.astype(np.float32)
            te_lp += lte.astype(np.float32) / 5.0
            del cb
        cb_pg_oof[sname] = oof_lp; cb_pg_te[sname] = te_lp
        sc_01 = float(score_arr(pick(softmax_from_lp(oof_lp[m_g01 & g_in_q])), g_y[m_g01 & g_in_q]).mean())
        sc_all = float(score_arr(pick(softmax_from_lp(oof_lp[g_in_q])), g_y[g_in_q]).mean())
        log(f"  B310 GPU CatBoost 逐盤 {sname:5s}: 1-game(HD<=1)={sc_01:.4f}, ALL={sc_all:.4f}")

    del Xo_v30, Xp_v30, Xm_v30, Xj_v30, Xo_te, Xp_te, Xm_te, Xj_te
    gc.collect()
    torch.cuda.empty_cache()

    # 3) 手數加權 fthall 題目級特徵 (完全向量化 reduceat)
    qmw_tr, qmw_cols = compute_move_weighted_fthall_q(fa_sums_v30, fa_cnts_v30, qf, qo, N_Q)
    qmw_te, _        = compute_move_weighted_fthall_q(fa_sums_te, fa_cnts_te, tf, to, N_QT)

    # 4) 階層貝氏 / Bradley-Terry 模型 v3 (僅使用線性無洩漏逐盤分數 + 手數加權 fthall + 對局 BT)
    def build_b310_bayes_mat(flat_idx, off_idx, n_q, qmw_mat, lro, lrp, lrj, hd_g, wr_g, sl_g, isb_g, n_vals):
        s_o = expected_from_lp(lro)
        s_p = expected_from_lp(lrp)
        s_j = expected_from_lp(lrj)
        wr_s = np.where(np.isfinite(wr_g), wr_g, 0.5).astype(np.float32)
        sl_s = np.tanh(np.where(np.isfinite(sl_g), sl_g, 0.0) / 20.0).astype(np.float32)
        hs_g = ((2.0 * isb_g - 1.0) * hd_g).astype(np.float32)
        bt_1 = s_p + 0.60 * (wr_s - 0.5) + 0.45 * sl_s - 0.55 * hs_g
        scalars = np.stack([
            s_o, s_p, s_j, bt_1, wr_s, sl_s, hs_g,
            (hd_g == 1).astype(np.float32), (hd_g >= 2).astype(np.float32),
        ], axis=1)
        agg = vectorize_question_stats(flat_idx, off_idx, n_q, [lro, lrp, lrj], scalars)
        # 加上 sqrt(n) 縮放之線性 log-prob sum 與 n one-hot
        sq = np.sqrt(np.maximum(n_vals, 1.0)).astype(np.float32)[:, None]
        lp_sum_lro = agg[:, :NR] * sq
        lp_sum_lrp = agg[:, NR:2 * NR] * sq
        lp_sum_lrj = agg[:, 2 * NR:3 * NR] * sq
        oh_n = np.stack([(n_vals == k) for k in NS], axis=1).astype(np.float32)
        return np.hstack([qmw_mat, lp_sum_lro, lp_sum_lrp, lp_sum_lrj, agg, oh_n]).astype(np.float32)

    X_b310_tr = build_b310_bayes_mat(qf, qo, N_Q, qmw_tr, lr_pg_oof["own"], lr_pg_oof["opp"], lr_pg_oof["joint"],
                                     hd_tr, wr_tr, sl_tr, isb_tr, nq)
    X_b310_te = build_b310_bayes_mat(tf, to, N_QT, qmw_te, lr_pg_te["own"], lr_pg_te["opp"], lr_pg_te["joint"],
                                     hd_te, wr_te, sl_te, isb_te, nt)

    oof_b310 = np.zeros((N_Q, NR), dtype=np.float32)
    P_b310   = np.zeros((N_QT, NR), dtype=np.float32)
    for k in range(5):
        tr = (cvf != k)
        va = (cvf == k)
        med, sc = fit_norm(X_b310_tr[tr & (~hd2_q_tr)])
        Ztr = apply_norm_f32(X_b310_tr[tr], med, sc, clip=8.0)
        Zva = apply_norm_f32(X_b310_tr[va], med, sc, clip=8.0)
        Zte = apply_norm_f32(X_b310_te, med, sc, clip=8.0)

        clf_mc = LogisticRegression(C=0.20, max_iter=350, tol=1e-3, solver="lbfgs")
        clf_mc.fit(Ztr, y[tr])
        p_va_mc = clf_mc.predict_proba(Zva).astype(np.float32)
        p_te_mc = clf_mc.predict_proba(Zte).astype(np.float32)

        q_va_ord = np.zeros((va.sum(), NR - 1), dtype=np.float32)
        q_te_ord = np.zeros((N_QT, NR - 1), dtype=np.float32)
        for r_t in range(NR - 1):
            c_ord = LogisticRegression(C=0.15, max_iter=250, tol=1e-3, solver="lbfgs")
            c_ord.fit(Ztr, (y[tr] > r_t).astype(np.int64))
            q_va_ord[:, r_t] = c_ord.predict_proba(Zva)[:, 1]
            q_te_ord[:, r_t] = c_ord.predict_proba(Zte)[:, 1]
        p_va_ord = cum_to_probs(q_va_ord)
        p_te_ord = cum_to_probs(q_te_ord)

        oof_b310[va] = 0.55 * p_va_mc + 0.45 * p_va_ord
        P_b310 += (0.55 * p_te_mc + 0.45 * p_te_ord) / 5.0

    eval_full(oof_b310, y, nq, hd2_q_tr, label="B310 Bayes/BT v3")

    # 建構零樹洩漏之精簡 BQ_v3 特徵 (約 45 欄：log(oof_b310)/5, E[b310]/9, qmw_own/opp_all lp+e20, cnt, wr/sl/hd)
    def build_bq_v3(p_b3, qmw_mat, flat_idx, off_idx, n_q):
        lp_b3 = np.log(np.clip(p_b3, 1e-6, 1.0)) / 5.0
        ex_b3 = ((p_b3 * np.arange(NR, dtype=np.float32)[None, :]).sum(1, keepdims=True)) / 9.0
        # 挑出 qmw 中的關鍵欄：own_all_lp(10), own e5/e20/e60/cnt(4), op/mid/end e20(3), opp_all_lp(10), opp e5/e20/e60/cnt(4), op/mid/end e20(3), diff(7)
        pick_qmw = [i for i, nm in enumerate(qmw_cols) if ("_lp" in nm) or nm.endswith("_e20") or nm.endswith("_e60") or nm.endswith("_cnt") or ("_d_" in nm) or ("_diff_" in nm)]
        wr_s = np.where(np.isfinite(wr_tr if n_q == N_Q else wr_te), wr_tr if n_q == N_Q else wr_te, 0.5)
        sl_s = np.tanh(np.where(np.isfinite(sl_tr if n_q == N_Q else sl_te), sl_tr if n_q == N_Q else sl_te, 0.0) / 20.0)
        hd_s = (hd_tr if n_q == N_Q else hd_te)
        q_cnts = np.diff(off_idx).astype(np.float32)
        hd1_r = np.add.reduceat((hd_s[flat_idx] == 1).astype(np.float32), off_idx[:-1]) / q_cnts
        wr_m  = np.add.reduceat(wr_s[flat_idx].astype(np.float32), off_idx[:-1]) / q_cnts
        sl_m  = np.add.reduceat(sl_s[flat_idx].astype(np.float32), off_idx[:-1]) / q_cnts
        return np.hstack([lp_b3, ex_b3, qmw_mat[:, pick_qmw],
                          np.stack([hd1_r, wr_m, sl_m], axis=1)]).astype(np.float32)

    BQ_v3_tr = build_bq_v3(oof_b310, qmw_tr, qf, qo, N_Q)
    BQ_v3_te = build_bq_v3(P_b310, qmw_te, tf, to, N_QT)
    log(f"BQ_v3 零樹洩漏題目背景維度 = {BQ_v3_tr.shape[1]}")

    save_npz_atomic(
        B310_BAYES_NPZ,
        oof=oof_b310, P=P_b310, BQ_v3_tr=BQ_v3_tr, BQ_v3_te=BQ_v3_te,
        qmw_tr=qmw_tr, qmw_te=qmw_te, qmw_cols=np.array(qmw_cols),
        y=y, n=nq, cvf=cvf, question_id=qid, hd2_q_tr=hd2_q_tr,
    )
    save_npz_atomic(
        B310_PG_NPZ,
        lr_own_oof=lr_pg_oof["own"], lr_opp_oof=lr_pg_oof["opp"], lr_jnt_oof=lr_pg_oof["joint"],
        lr_own_te=lr_pg_te["own"],   lr_opp_te=lr_pg_te["opp"],   lr_jnt_te=lr_pg_te["joint"],
        cb_own_oof=cb_pg_oof["own"], cb_opp_oof=cb_pg_oof["opp"], cb_jnt_oof=cb_pg_oof["joint"],
        cb_own_te=cb_pg_te["own"],   cb_opp_te=cb_pg_te["opp"],   cb_jnt_te=cb_pg_te["joint"],
    )
    del X_b310_tr, X_b310_te


# =============================================================================
# Step 2: 精準復現 / 載入主線 MILE2 (go_pergame_mil_v10.7.0) 基準
# =============================================================================
log("\n" + "=" * 76)
log("Step 2: 確認/復現主線 MILE2 (v10.7.0) 嚴格對照基準...")


def pad_index_v1070(flat, off, fill):
    I = np.full((len(off) - 1, MAXG), fill, dtype=np.int64)
    for i in range(len(off) - 1):
        s, e = off[i], off[i + 1]
        I[i, :e - s] = flat[s:e]
    return I


def ctx_v1070(PA, n_arr):
    oh = np.stack([(n_arr == k) for k in NS], axis=1).astype(np.float32)
    return np.hstack([np.log(np.clip(PA, 1e-6, 1.0)) / 5.0,
                      (PA * np.arange(NR, dtype=np.float32)).sum(1, keepdims=True) / 9.0,
                      oh]).astype(np.float32)


class ClaudeMIL_v1070(nn.Module):
    def __init__(self, D, Cdim, drop=0.3, hid=256, emb=128):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Dropout(drop / 2.0), nn.Linear(D, hid), nn.GELU(),
            nn.Dropout(drop), nn.Linear(hid, emb), nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(emb * 2 + Cdim, hid), nn.GELU(),
            nn.Dropout(drop), nn.Linear(hid, NR - 1),
        )

    def forward(self, X, M, Cx):
        h = self.enc(X)
        m = M.unsqueeze(-1).float()
        cnt = m.sum(1).clamp(min=1.0)
        mu = (h * m).sum(1) / cnt
        sd = (((h - mu.unsqueeze(1)) ** 2) * m).sum(1).div(cnt).clamp(min=1e-6).sqrt()
        return self.head(torch.cat([mu, sd, Cx], dim=1))


if os.path.exists(MILE2_CLAUDE):
    log(f"直接載入主線已複製之 MILE2：{MILE2_CLAUDE}")
    zm2 = load_npz(MILE2_CLAUDE)
    assert (zm2["y"] == y).all()
    oof_mile2 = zm2["oof"].astype(np.float32)
    P_mile2   = zm2["P"].astype(np.float32)
    oof_mile2_45 = oof_mile2
    P_mile2_45   = P_mile2
elif os.path.exists(MILE2_LOCAL_NPZ):
    log(f"載入本地快取之 MILE2 參考基準：{MILE2_LOCAL_NPZ}")
    zm2 = load_npz(MILE2_LOCAL_NPZ)
    assert (zm2["y"] == y).all()
    oof_mile2 = zm2["oof"].astype(np.float32)
    P_mile2   = zm2["P"].astype(np.float32)
    oof_mile2_45 = zm2["oof_mil45"].astype(np.float32)
    P_mile2_45   = zm2["P_mil45"].astype(np.float32)
else:
    log("尚未同步 work_v10.7，在分支 B 本地依 go_pergame_mil_v10.7.0.py 完全復現 45 模型 MILE2 (不改 Claude 目錄)...")
    pg_paths_m2 = [("v30", PG_V30), ("v31", PG_V31), ("v40", PG_V40)]
    cfgs_m2 = [
        dict(name="e2", epochs=2, drop=0.3, wd=1e-3, gdrop=0.25, noise=0.10, hid=256, emb=128),
        dict(name="e1", epochs=1, drop=0.3, wd=1e-3, gdrop=0.25, noise=0.10, hid=256, emb=128),
        dict(name="e2_h128", epochs=2, drop=0.3, wd=1e-3, gdrop=0.25, noise=0.10, hid=128, emb=64),
    ]
    seeds_m2 = [42, 7, 11, 23, 99]

    def build_pergame_v1070(Z_cur, fa96, test=False):
        p = "t" if test else ""
        Xv = Z_cur["Xt_v1nn" if test else "X_v1nn"].astype(np.float32)
        KG = Z_cur["KGt" if test else "KG"].astype(np.float32)
        HSs, HSc = Z_cur[f"HS{p}_sum" if test else "HS_sum"].astype(np.float32), Z_cur[f"HS{p}_cnt" if test else "HS_cnt"].astype(np.float32)
        OSs, OSc = Z_cur[f"OS{p}_sum" if test else "OS_sum"].astype(np.float32), Z_cur[f"OS{p}_cnt" if test else "OS_cnt"].astype(np.float32)
        SE, FTH, FTO = Z_cur["SEt" if test else "SE"].astype(np.float32), Z_cur["FTHt" if test else "FTH"].astype(np.float32), Z_cur["FTOt" if test else "FTO"].astype(np.float32)
        cols_v1 = [str(c) for c in Z_cur["cols_v1nn"]]
        if len(cols_v1) != Xv.shape[1]:
            cols_v1 = [f"v1nn_{i}" for i in range(Xv.shape[1])]
        cols_k = [str(c) for c in Z_cur["cols_kg"]]
        blocks, names = [Xv, KG], list(cols_v1) + list(cols_k)
        hs = HSs / np.maximum(HSc, 1.0)[:, None]; hs = hs - hs.mean(1, keepdims=True)
        os_ = OSs / np.maximum(OSc, 1.0)[:, None]; os_ = os_ - os_.mean(1, keepdims=True)
        blocks += [hs, os_, np.log1p(HSc)[:, None], np.log1p(OSc)[:, None]]
        names += [f"hs{i}" for i in range(hs.shape[1])] + [f"hso{i}" for i in range(os_.shape[1])] + ["hs_n", "hso_n"]
        se = SE.reshape(len(SE), 2, 11); sb = []
        for m in range(2):
            x = se[:, m]; n_ = np.maximum(x[:, 4], 1.0); mu = x[:, 0] / n_
            sb += [mu, np.sqrt(np.maximum(x[:, 1] / n_ - mu * mu, 0.0)), x[:, 2] / np.maximum(x[:, 3], 1e-6),
                   x[:, 5] / np.maximum(x[:, 6], 1.0), x[:, 7] / np.maximum(x[:, 8], 1.0), x[:, 9] / np.maximum(x[:, 10], 1.0)]
        blocks.append(np.stack(sb, 1)); names += [f"se{i}" for i in range(12)]
        for nm, A in [("fth", FTH), ("fto", FTO)]:
            own = A[:, :NR] / np.maximum(A[:, NR], 1.0)[:, None]
            opp = A[:, NR + 1:2 * NR + 1] / np.maximum(A[:, 2 * NR + 1], 1.0)[:, None]
            own = own - own.mean(1, keepdims=True); opp = opp - opp.mean(1, keepdims=True)
            def ex(L, c):
                z = L * np.maximum(c, 1.0)[:, None]; z -= z.max(1, keepdims=True); pp = np.exp(z); pp /= np.maximum(pp.sum(1, keepdims=True), 1e-12)
                return (pp * np.arange(NR, dtype=np.float32)).sum(1)
            blocks += [own, opp, ex(own, A[:, NR])[:, None], ex(opp, A[:, 2 * NR + 1])[:, None]]
            names += [f"{nm}_own{i}" for i in range(NR)] + [f"{nm}_opp{i}" for i in range(NR)] + [f"{nm}_eown", f"{nm}_eopp"]
        blocks.append(fa96)
        for sd_nm in ("own", "opp"):
            for sg_nm in ("all", "op", "mid", "end"):
                names += [f"fa_{sd_nm}_{sg_nm}{i}" for i in range(NR)] + [f"fa_{sd_nm}_{sg_nm}_e", f"fa_{sd_nm}_{sg_nm}_n"]
        G_mat = np.hstack(blocks).astype(np.float32)
        def col(c): return G_mat[:, names.index(c)] if c in names else None
        wr, sl, hd_, isb_ = col("kg_final_wr_t"), col("kg_final_sl_t"), col("hd"), col("is_black")
        opp_str = [col("fth_eopp"), col("fto_eopp"), col("se5"), col("se11"), col("fa_opp_all_e")]
        own_str = [col("fth_eown"), col("se0"), col("fa_own_all_e")]
        inter = []
        for r in [wr - 0.5 if wr is not None else None, np.tanh(sl / 20.0) if sl is not None else None]:
            if r is None: continue
            inter += [o * r for o in opp_str] + [o * r for o in own_str]
        if hd_ is not None and isb_ is not None:
            hs_ = (2.0 * isb_ - 1.0) * hd_
            inter += [hs_] + [o * hs_ for o in opp_str]
            if wr is not None: inter.append((wr - 0.5) * hs_)
        inter += [opp_str[0] - own_str[0], opp_str[1] - own_str[0], opp_str[-1] - own_str[-1]]
        return np.hstack([G_mat, np.stack(inter, 1).astype(np.float32)])

    thr_m2 = torch.arange(NR - 1, device=DEV)
    m2_oofs, m2_Ps = [], []
    for dtag, dpath in pg_paths_m2:
        Z_cur = Z30 if dtag == "v30" else load_npz(dpath)
        assert (Z_cur["y"].astype(np.int64) == y).all() and (Z_cur["cvf"].astype(np.int64) == cvf).all()
        if dtag == "v30":
            fa_tr_cur = fa_v1070_tr
        else:
            fa_s_c, fa_c_c, _ = map_fth_rows_to_fa(Z_cur["FTH"])
            fa_tr_cur = fthall_block_v1070(fa_s_c, fa_c_c)

        part_d = os.path.join(MILE2_PARTS_DIR, f"mile2_{dtag}.npz")
        if os.path.exists(part_d):
            pz = load_npz(part_d)
            m2_oofs.append(pz["oof"].astype(np.float32))
            m2_Ps.append(pz["P"].astype(np.float32))
            log(f"  [MILE2 載入分片] {dtag}: eq4={eq4(pz['oof'], y, nq)[0]:.4f}")
            continue

        G_tr = build_pergame_v1070(Z_cur, fa_tr_cur, test=False)
        G_te = build_pergame_v1070(Z_cur, fa_v1070_te, test=True)
        med = np.nanmedian(G_tr, 0)
        med = np.where(np.isfinite(med), med, 0.0)
        q1, q3 = np.nanpercentile(G_tr, [25, 75], 0)
        sc = np.where(np.isfinite(q3 - q1) & ((q3 - q1) > 1e-6), q3 - q1, np.nanstd(G_tr, 0) + 1e-6)
        sc = np.where(np.isfinite(sc) & (sc > 1e-6), sc, 1.0)
        has_miss = np.isnan(G_tr).mean(0) > 0.001
        def norm_m2(A):
            X = (A - med) / sc; miss = np.isnan(X); X = np.clip(np.nan_to_num(X, nan=0.0), -6.0, 6.0)
            return np.hstack([X, miss[:, has_miss].astype(np.float32)]).astype(np.float16)
        G_tr = norm_m2(G_tr); G_te = norm_m2(G_te); Dm2 = G_tr.shape[1]
        QI = pad_index_v1070(Z_cur["q_flat"].astype(np.int64), Z_cur["q_off"].astype(np.int64), len(G_tr))
        TI = pad_index_v1070(Z_cur["t_flat"].astype(np.int64), Z_cur["t_off"].astype(np.int64), len(G_te))
        C_m2 = ctx_v1070(Z_cur["PA"].astype(np.float32), nq)
        Ct_m2 = ctx_v1070(Z_cur["PAt"].astype(np.float32), nt)
        Gd = torch.tensor(np.vstack([G_tr, np.zeros((1, Dm2), np.float16)]), device=DEV)
        Gtd = torch.tensor(np.vstack([G_te, np.zeros((1, Dm2), np.float16)]), device=DEV)
        QI_t = torch.from_numpy(QI).to(DEV)
        TI_t = torch.from_numpy(TI).to(DEV)
        C_t = torch.from_numpy(C_m2).to(DEV)
        Ct_t = torch.from_numpy(Ct_m2).to(DEV)
        y_t = torch.from_numpy(y).to(DEV)
        log(f"  [MILE2 訓練 {dtag}] D={Dm2}, 15 模型 (3 cfg x 5 seed)...")

        oofs_d, Ps_d = [], []
        for cfg in cfgs_m2:
            for sd in seeds_m2:
                OOF_s = np.zeros((N_Q, NR - 1), dtype=np.float32)
                PT_s  = np.zeros((N_QT, NR - 1), dtype=np.float32)
                for k in range(5):
                    torch.manual_seed(sd * 10 + k)
                    rng_m2 = np.random.default_rng(sd * 10 + k)
                    tr = np.where(cvf != k)[0]; va = np.where(cvf == k)[0]
                    model = ClaudeMIL_v1070(Dm2, C_m2.shape[1], cfg["drop"], cfg["hid"], cfg["emb"]).to(DEV)
                    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=cfg["wd"])
                    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=cfg["epochs"] * math.ceil(len(tr) / 1024), pct_start=0.2)
                    scaler = torch.amp.GradScaler("cuda")
                    for ep in range(cfg["epochs"]):
                        model.train()
                        perm = rng_m2.permutation(tr)
                        for s in range(0, len(perm), 1024):
                            bi = torch.from_numpy(perm[s:s + 1024]).to(DEV)
                            It = QI_t[bi]; X = Gd[It].float(); M = It != len(G_tr)
                            keep = M & ~((torch.rand(M.shape, device=DEV) < cfg["gdrop"]) & M)
                            few = keep.sum(1) < 3; keep[few] = M[few]
                            X = X + cfg["noise"] * torch.randn_like(X)
                            T = (y_t[bi].unsqueeze(1) > thr_m2).float()
                            with torch.amp.autocast("cuda", dtype=torch.float16):
                                loss = F.binary_cross_entropy_with_logits(model(X, keep, C_t[bi]).float(), T)
                            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
                    model.eval()
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                        va_t = torch.from_numpy(va).to(DEV)
                        out_va = []
                        for s in range(0, len(va_t), 4096):
                            bi = va_t[s:s + 4096]; It = QI_t[bi]
                            out_va.append(torch.sigmoid(model(Gd[It].float(), It != len(G_tr), C_t[bi]).float()).cpu().numpy())
                        OOF_s[va] = np.vstack(out_va)
                        out_te = []
                        for s in range(0, N_QT, 4096):
                            It = TI_t[s:s + 4096]
                            out_te.append(torch.sigmoid(model(Gtd[It].float(), It != len(G_te), Ct_t[s:s + 4096]).float()).cpu().numpy())
                        PT_s += np.vstack(out_te) / 5.0
                    del model, opt, sch
                Pm_va = cum_to_probs(OOF_s); Pm_te = cum_to_probs(PT_s)
                oofs_d.append(Pm_va); Ps_d.append(Pm_te)
                log(f"    MILE2 [{dtag}_{cfg['name']}_s{sd}] eq4={eq4(Pm_va, y, nq)[0]:.4f}")

        Mo_d = np.mean(oofs_d, axis=0).astype(np.float32)
        Mt_d = np.mean(Ps_d, axis=0).astype(np.float32)
        save_npz_atomic(part_d, oof=Mo_d, P=Mt_d)
        m2_oofs.append(Mo_d); m2_Ps.append(Mt_d)
        del Gd, Gtd, QI_t, TI_t, C_t, Ct_t, y_t, G_tr, G_te
        if dtag != "v30":
            del Z_cur
        gc.collect(); torch.cuda.empty_cache()

    oof_mile2_45 = np.mean(m2_oofs, axis=0).astype(np.float32)
    P_mile2_45   = np.mean(m2_Ps, axis=0).astype(np.float32)
    eval_full(oof_mile2_45, y, nq, hd2_q_tr, label="MILE2 45-MIL")

    pv = load_npz(PREV_NPZ); assert (pv["y"] == y).all()
    po = (pv["oof"] / pv["oof"].sum(1, keepdims=True)).astype(np.float32)
    pt = (pv["P"] / pv["P"].sum(1, keepdims=True)).astype(np.float32)
    om = load_npz(OLD_MIL_NPZ); assert (om["y"] == y).all()
    Oo = om["oof"].mean(0).astype(np.float32); Ot = om["P"].mean(0).astype(np.float32)

    best_m2 = (-1.0, (0.8, 0.0, 2.0))
    for a in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        for b in [0.0, 0.1, 0.2, 0.3, 0.4]:
            if a + b > 1.0 + 1e-9: continue
            mo = a * oof_mile2_45 + b * Oo + (1.0 - a - b) * po
            for T in [1.0, 1.4, 2.0]:
                s_val = eq4(temper(mo, T), y, nq)[0]
                if s_val > best_m2[0]:
                    best_m2 = (s_val, (a, b, T))
    a_m2, b_m2, T_m2 = best_m2[1]
    oof_mile2 = temper(a_m2 * oof_mile2_45 + b_m2 * Oo + (1.0 - a_m2 - b_m2) * po, T_m2)
    P_mile2   = temper(a_m2 * P_mile2_45   + b_m2 * Ot + (1.0 - a_m2 - b_m2) * pt, T_m2)
    log(f"  MILE2 復現定案權重: a={a_m2}, b={b_m2}, T={T_m2}")
    save_npz_atomic(MILE2_LOCAL_NPZ, oof=oof_mile2, P=P_mile2, oof_mil45=oof_mile2_45, P_mil45=P_mile2_45,
                    y=y, n=nq, cvf=cvf, question_id=qid, w=np.array([a_m2, b_m2, T_m2], dtype=np.float32))
    del pv, om, po, pt, Oo, Ot

eval_full(oof_mile2, y, nq, hd2_q_tr, label="Ref MILE2 (v10.7.0)")
gc.collect(); torch.cuda.empty_cache()


# =============================================================================
# Step 3 (B320): 分支 B 異質 GPU-Resident MIL (5 架構 × 3 資料 × 3 種子 = 45 模型)
# =============================================================================
log("\n" + "=" * 76)
log("Step 3 (B320): 訓練分支 B 45 模型異質 GPU-Resident MIL (修正 PA/全量/mu+sd/手數加權)...")

B320_ARCHS = ["DualStreamMIL_B3", "DualFiLMMIL_B3", "CrossGatedDual_B3", "ResFusedMIL_B3", "MoveWeightedE1_B3"]
B320_EPOCHS = {"DualStreamMIL_B3": 2, "DualFiLMMIL_B3": 2, "CrossGatedDual_B3": 2, "ResFusedMIL_B3": 2, "MoveWeightedE1_B3": 1}


class B3MILNet(nn.Module):
    def __init__(self, arch, d_all, idx_own, idx_opp, d_pa_oh, d_bq):
        super().__init__()
        self.arch = arch
        self.register_buffer("idx_own", torch.tensor(idx_own, dtype=torch.long))
        self.register_buffer("idx_opp", torch.tensor(idx_opp, dtype=torch.long))
        self.bq_bot = nn.Sequential(nn.Dropout(0.10), nn.Linear(d_bq, 32), nn.GELU())
        cdim = d_pa_oh + 32

        if arch == "DualStreamMIL_B3":
            h = 96
            self.enc_own = nn.Sequential(nn.Dropout(0.15), nn.Linear(len(idx_own), h * 2), nn.GELU(), nn.Dropout(0.30), nn.Linear(h * 2, h), nn.GELU())
            self.enc_opp = nn.Sequential(nn.Dropout(0.15), nn.Linear(len(idx_opp), h * 2), nn.GELU(), nn.Dropout(0.30), nn.Linear(h * 2, h), nn.GELU())
            self.head = nn.Sequential(nn.Linear((h * 2) * 3 + cdim, 256), nn.GELU(), nn.Dropout(0.30), nn.Linear(256, NR - 1))
        elif arch in ("DualFiLMMIL_B3", "CrossGatedDual_B3"):
            h = 112
            self.enc_own = nn.Sequential(nn.Dropout(0.15), nn.Linear(len(idx_own), h * 2), nn.GELU(), nn.Dropout(0.30), nn.Linear(h * 2, h), nn.GELU())
            self.enc_opp = nn.Sequential(nn.Dropout(0.15), nn.Linear(len(idx_opp), h * 2), nn.GELU(), nn.Dropout(0.30), nn.Linear(h * 2, h), nn.GELU())
            if arch == "DualFiLMMIL_B3":
                self.film_g = nn.Linear(h, h); self.film_b = nn.Linear(h, h)
            else:
                self.g_o2p = nn.Linear(h, h); self.g_p2o = nn.Linear(h, h)
            self.head = nn.Sequential(nn.Linear((h * 2) * 2 + cdim, 256), nn.GELU(), nn.Dropout(0.30), nn.Linear(256, NR - 1))
        elif arch == "ResFusedMIL_B3":
            self.proj = nn.Linear(d_all, 128)
            self.enc = nn.Sequential(nn.Dropout(0.15), nn.Linear(d_all, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.30), nn.Linear(256, 128))
            self.head = nn.Sequential(nn.Linear(128 * 3 + cdim, 256), nn.GELU(), nn.Dropout(0.30), nn.Linear(256, NR - 1))
        else:  # MoveWeightedE1_B3
            self.enc = nn.Sequential(nn.Dropout(0.15), nn.Linear(d_all, 256), nn.GELU(), nn.Dropout(0.30), nn.Linear(256, 128), nn.GELU())
            self.head = nn.Sequential(nn.Linear(128 * 3 + cdim, 256), nn.GELU(), nn.Dropout(0.30), nn.Linear(256, NR - 1))

    def pool_mu_sd(self, h, M):
        hf = h.float()
        mf = M.unsqueeze(-1).float()
        cnt = mf.sum(1).clamp(min=1.0)
        mu = (hf * mf).sum(1) / cnt
        sd = (((hf - mu.unsqueeze(1)) ** 2) * mf).sum(1).div(cnt).clamp(min=1e-6).sqrt()
        return mu, sd

    def forward(self, X, Mw, M, C_pa, C_bq):
        cx = torch.cat([C_pa.float(), self.bq_bot(C_bq.float())], dim=1)
        if self.arch == "DualStreamMIL_B3":
            ho = self.enc_own(X.index_select(2, self.idx_own))
            hp = self.enc_opp(X.index_select(2, self.idx_opp))
            h = torch.cat([ho, hp], dim=-1)
            mu, sd = self.pool_mu_sd(h, M)
            wm = (Mw.float() * M.float()).unsqueeze(-1)
            mu_w = (h.float() * wm).sum(1) / wm.sum(1).clamp(min=1e-6)
            return self.head(torch.cat([mu, sd, mu_w, cx], dim=1))
        elif self.arch == "DualFiLMMIL_B3":
            ho = self.enc_own(X.index_select(2, self.idx_own))
            hp = self.enc_opp(X.index_select(2, self.idx_opp))
            ho = ho * (1.0 + 0.5 * torch.tanh(self.film_g(hp))) + 0.5 * self.film_b(hp)
            mu, sd = self.pool_mu_sd(torch.cat([ho, hp], dim=-1), M)
            return self.head(torch.cat([mu, sd, cx], dim=1))
        elif self.arch == "CrossGatedDual_B3":
            ho = self.enc_own(X.index_select(2, self.idx_own))
            hp = self.enc_opp(X.index_select(2, self.idx_opp))
            ho2 = ho * torch.sigmoid(self.g_o2p(hp))
            hp2 = hp * torch.sigmoid(self.g_p2o(ho))
            mu, sd = self.pool_mu_sd(torch.cat([ho2, hp2], dim=-1), M)
            return self.head(torch.cat([mu, sd, cx], dim=1))
        elif self.arch == "ResFusedMIL_B3":
            h = F.gelu(self.enc(X) + self.proj(X))
            mu, sd = self.pool_mu_sd(h, M)
            hf = h.float(); mf = M.unsqueeze(-1).bool()
            cnt = mf.sum(1)
            h_min = hf.masked_fill(~mf, 1e9).min(1).values
            h_max = hf.masked_fill(~mf, -1e9).max(1).values
            h_sum = (hf * mf.float()).sum(1)
            mu_tr = (h_sum - h_min - h_max) / (cnt.float() - 2.0).clamp(min=1.0)
            mu_tr = torch.where(cnt >= 5, mu_tr, mu)
            return self.head(torch.cat([mu, sd, mu_tr, cx], dim=1))
        else:  # MoveWeightedE1_B3
            h = self.enc(X)
            mu, sd = self.pool_mu_sd(h, M)
            wm = (Mw.float() * M.float()).unsqueeze(-1)
            mu_w = (h.float() * wm).sum(1) / wm.sum(1).clamp(min=1e-6)
            return self.head(torch.cat([mu, sd, mu_w, cx], dim=1))


if os.path.exists(B320_NPZ):
    log(f"偵測到既有 Stage 3 (B320) 結果 {B320_NPZ}，直接載入...")
    z320 = load_npz(B320_NPZ)
    oof_b320_avg = z320["oof"].astype(np.float32)
    P_b320_avg   = z320["P"].astype(np.float32)
    oof_b320_archs = {a: z320[f"oof_{a}"].astype(np.float32) for a in B320_ARCHS}
    P_b320_archs   = {a: z320[f"P_{a}"].astype(np.float32) for a in B320_ARCHS}
    eval_full(oof_b320_avg, y, nq, hd2_q_tr, label="B320 Cached 45-MIL")
    del z320
else:
    oof_b320_archs = {a: np.zeros((N_Q, NR), dtype=np.float32) for a in B320_ARCHS}
    P_b320_archs   = {a: np.zeros((N_QT, NR), dtype=np.float32) for a in B320_ARCHS}
    bq_b3_z = load_npz(B310_BAYES_NPZ)
    BQ_v3_tr = bq_b3_z["BQ_v3_tr"].astype(np.float32)
    BQ_v3_te = bq_b3_z["BQ_v3_te"].astype(np.float32)
    del bq_b3_z

    thr_g = torch.arange(NR - 1, device=DEV)
    y_g = torch.from_numpy(y).to(DEV)
    ref_x129 = Z30["X_v1nn"][:50, :129].astype(np.float32)

    for dtag, dpath in [("v30", PG_V30), ("v31", PG_V31), ("v40", PG_V40)]:
        need_archs = [a for a in B320_ARCHS if not os.path.exists(os.path.join(B320_PARTS_DIR, f"{dtag}_{a}.npz"))]
        if not need_archs:
            for arch in B320_ARCHS:
                pz = load_npz(os.path.join(B320_PARTS_DIR, f"{dtag}_{arch}.npz"))
                oof_b320_archs[arch] += pz["oof"].astype(np.float32) / 3.0
                P_b320_archs[arch]   += pz["P"].astype(np.float32) / 3.0
                log(f"  [B320 載入分片] {dtag}_{arch}: eq4={eq4(pz['oof'], y, nq)[0]:.4f}")
            continue

        Z_cur = Z30 if dtag == "v30" else load_npz(dpath)
        assert (Z_cur["y"].astype(np.int64) == y).all() and (Z_cur["cvf"].astype(np.int64) == cvf).all()
        if dtag == "v30":
            fa_tr96, fa_tr48, fa_tr_cnts = fa_v1070_tr, fa_b3_tr, fa_cnts_v30
        else:
            assert np.allclose(Z_cur["FTH"], Z30["FTH"], atol=1e-5, equal_nan=True), f"{dtag} FTH 順序與 v30 不一致"
            fa_tr96, fa_tr48, fa_tr_cnts = fa_v1070_tr, fa_b3_tr, fa_cnts_v30

        Xo_tr, Xp_tr, Xm_tr, _, _, _ = build_split_pergame(Z_cur, fa_tr96, fa_tr48, fa_tr_cnts, test=False, ref_X129=ref_x129)
        Xo_te, Xp_te, Xm_te, _, _, _ = build_split_pergame(Z_cur, fa_v1070_te, fa_b3_te, fa_cnts_te, test=True)
        # 順序：[Xo | Xp+Xm]
        G_raw_tr = np.hstack([Xo_tr, Xp_tr, Xm_tr]).astype(np.float32)
        G_raw_te = np.hstack([Xo_te, Xp_te, Xm_te]).astype(np.float32)
        d_own_raw = Xo_tr.shape[1]
        d_all_raw = G_raw_tr.shape[1]
        del Xo_tr, Xp_tr, Xm_tr, Xo_te, Xp_te, Xm_te

        med_g, sc_g = fit_norm(G_raw_tr)
        has_miss = np.isnan(G_raw_tr).mean(0) > 0.001
        def norm_pad(A):
            X = np.clip(np.nan_to_num((A - med_g) / sc_g, nan=0.0, posinf=6.0, neginf=-6.0), -6.0, 6.0)
            miss = np.isnan(A)[:, has_miss].astype(np.float32)
            return np.hstack([X, miss]).astype(np.float16)

        G_n_tr = norm_pad(G_raw_tr)
        G_n_te = norm_pad(G_raw_te)
        D_mil = G_n_tr.shape[1]
        del G_raw_tr, G_raw_te

        # 建立 DualStream 索引 (miss flags 若源自 Xo (< d_own_raw) 進 idx_own，其餘進 idx_opp)
        miss_orig = np.where(has_miss)[0]
        idx_own = list(range(d_own_raw)) + [d_all_raw + j for j, orig in enumerate(miss_orig) if orig < d_own_raw]
        idx_opp = list(range(d_own_raw, d_all_raw)) + [d_all_raw + j for j, orig in enumerate(miss_orig) if orig >= d_own_raw]

        # 手數加權權重 mw_g
        mv_tr = np.log1p(fa_tr_cnts[0, 0] + fa_tr_cnts[1, 0]).astype(np.float32)
        mv_tr = np.clip(mv_tr / max(float(mv_tr.mean()), 1e-6), 0.10, 3.0).astype(np.float16)
        mv_te = np.log1p(fa_cnts_te[0, 0] + fa_cnts_te[1, 0]).astype(np.float32)
        mv_te = np.clip(mv_te / max(float(mv_tr.mean()), 1e-6), 0.10, 3.0).astype(np.float16)

        QI = pad_index_v1070(Z_cur["q_flat"].astype(np.int64), Z_cur["q_off"].astype(np.int64), len(G_n_tr))
        TI = pad_index_v1070(Z_cur["t_flat"].astype(np.int64), Z_cur["t_off"].astype(np.int64), len(G_n_te))
        C_pa = ctx_v1070(Z_cur["PA"].astype(np.float32), nq)
        Ct_pa = ctx_v1070(Z_cur["PAt"].astype(np.float32), nt)
        mbq, sbq = fit_norm(BQ_v3_tr)
        C_bq = apply_norm_f32(BQ_v3_tr, mbq, sbq, clip=8.0)
        Ct_bq = apply_norm_f32(BQ_v3_te, mbq, sbq, clip=8.0)

        Gd  = torch.from_numpy(np.vstack([G_n_tr, np.zeros((1, D_mil), np.float16)])).to(DEV)
        Gtd = torch.from_numpy(np.vstack([G_n_te, np.zeros((1, D_mil), np.float16)])).to(DEV)
        Mw_tr_d = torch.from_numpy(np.concatenate([mv_tr, np.zeros(1, np.float16)])).to(DEV)
        Mw_te_d = torch.from_numpy(np.concatenate([mv_te, np.zeros(1, np.float16)])).to(DEV)
        QI_d = torch.from_numpy(QI).to(DEV); TI_d = torch.from_numpy(TI).to(DEV)
        Cpa_d = torch.from_numpy(C_pa).to(DEV); Ctpa_d = torch.from_numpy(Ct_pa).to(DEV)
        Cbq_d = torch.from_numpy(C_bq).to(DEV); Ctbq_d = torch.from_numpy(Ct_bq).to(DEV)
        del G_n_tr, G_n_te, QI, TI, C_pa, Ct_pa, C_bq, Ct_bq

        log(f"  [B320 {dtag}] D={D_mil} (Own={len(idx_own)}, OppMat={len(idx_opp)}, PA={Cpa_d.shape[1]}, BQ={Cbq_d.shape[1]}) 開始訓練 {len(need_archs)} 架構 × 3 種子...")
        for arch in B320_ARCHS:
            part_a = os.path.join(B320_PARTS_DIR, f"{dtag}_{arch}.npz")
            if os.path.exists(part_a):
                pz = load_npz(part_a)
                oof_b320_archs[arch] += pz["oof"].astype(np.float32) / 3.0
                P_b320_archs[arch]   += pz["P"].astype(np.float32) / 3.0
                log(f"  [B320 載入分片] {dtag}_{arch}: eq4={eq4(pz['oof'], y, nq)[0]:.4f}")
                continue

            ep_cnt = B320_EPOCHS[arch]
            oofs_sd, Ps_sd = [], []
            for sd in MIL_SEEDS_B3:
                OOF_s = np.zeros((N_Q, NR - 1), dtype=np.float32)
                PT_s  = np.zeros((N_QT, NR - 1), dtype=np.float32)
                for k in range(5):
                    torch.manual_seed(sd * 100 + k + sum(ord(c) for c in arch))
                    rng_b = np.random.default_rng(sd * 100 + k)
                    tr = np.where(cvf != k)[0]; va = np.where(cvf == k)[0]
                    model = B3MILNet(arch, D_mil, idx_own, idx_opp, Cpa_d.shape[1], Cbq_d.shape[1]).to(DEV)
                    opt = torch.optim.AdamW(model.parameters(), lr=MIL_LR, weight_decay=MIL_WD)
                    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=MIL_LR * 2.0, total_steps=ep_cnt * math.ceil(len(tr) / MIL_BATCH), pct_start=0.2)
                    scaler = torch.amp.GradScaler("cuda")
                    for ep in range(ep_cnt):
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
                            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
                            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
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
                log(f"    B320 [{dtag}_{arch}_s{sd}] eq4={eq4(p_o, y, nq)[0]:.4f}")

            oof_a = np.mean(oofs_sd, axis=0).astype(np.float32)
            P_a   = np.mean(Ps_sd, axis=0).astype(np.float32)
            save_npz_atomic(part_a, oof=oof_a, P=P_a)
            oof_b320_archs[arch] += oof_a / 3.0
            P_b320_archs[arch]   += P_a / 3.0
            eval_full(oof_a, y, nq, hd2_q_tr, label=f"B320 {dtag}_{arch}")

        del Gd, Gtd, Mw_tr_d, Mw_te_d, QI_d, TI_d, Cpa_d, Ctpa_d, Cbq_d, Ctbq_d
        if dtag != "v30":
            del Z_cur
        gc.collect(); torch.cuda.empty_cache()

    del y_g, thr_g
    for arch in B320_ARCHS:
        eval_full(oof_b320_archs[arch], y, nq, hd2_q_tr, label=f"B320 {arch} (9-model)")
    oof_b320_avg = np.mean([oof_b320_archs[a] for a in B320_ARCHS], axis=0).astype(np.float32)
    P_b320_avg   = np.mean([P_b320_archs[a] for a in B320_ARCHS], axis=0).astype(np.float32)
    eval_full(oof_b320_avg, y, nq, hd2_q_tr, label="B320 ALL 45-MIL AVG")
    save_npz_atomic(
        B320_NPZ,
        oof=oof_b320_avg, P=P_b320_avg,
        **{f"oof_{a}": oof_b320_archs[a] for a in B320_ARCHS},
        **{f"P_{a}": P_b320_archs[a] for a in B320_ARCHS},
        y=y, n=nq, cvf=cvf, question_id=qid,
    )

gc.collect(); torch.cuda.empty_cache()


# =============================================================================
# Step 4 (B330): 向量化題目級高訊息特徵 + 5 家族 GBDT
# =============================================================================
log("\n" + "=" * 76)
log("Step 4 (B330): 向量化建構題目級特徵與訓練 5 家族 GBDT...")

GBDT_FAMILIES = ["LGBM_Ord", "LGBM_Multi", "CB_Ord_d6", "CB_Multi_d6", "CB_Multi_d8"] if HAS_LGB else \
                ["CB_Ord_d6", "CB_Ord_d8", "CB_Multi_d6", "CB_Multi_d8", "HGB_Multi"]

if os.path.exists(B330_NPZ):
    log(f"偵測到既有 Stage 4 (B330) 結果 {B330_NPZ}，直接載入...")
    z330 = load_npz(B330_NPZ)
    oof_b330_avg = z330["oof"].astype(np.float32)
    P_b330_avg   = z330["P"].astype(np.float32)
    oof_b330 = {k: z330[f"oof_{k}"].astype(np.float32) for k in GBDT_FAMILIES if f"oof_{k}" in z330}
    P_b330   = {k: z330[f"P_{k}"].astype(np.float32)   for k in GBDT_FAMILIES if f"P_{k}" in z330}
    eval_full(oof_b330_avg, y, nq, hd2_q_tr, label="B330 Cached 5-Family")
    del z330
else:
    z310_b = load_npz(B310_BAYES_NPZ)
    z310_p = load_npz(B310_PG_NPZ)
    oof_b310 = z310_b["oof"].astype(np.float32); P_b310 = z310_b["P"].astype(np.float32)
    qmw_tr = z310_b["qmw_tr"].astype(np.float32); qmw_te = z310_b["qmw_te"].astype(np.float32)
    cb_own_o, cb_opp_o, cb_jnt_o = z310_p["cb_own_oof"], z310_p["cb_opp_oof"], z310_p["cb_jnt_oof"]
    cb_own_t, cb_opp_t, cb_jnt_t = z310_p["cb_own_te"],  z310_p["cb_opp_te"],  z310_p["cb_jnt_te"]
    del z310_b, z310_p

    # 挑選高訊息逐盤特徵組建題目級摘要矩陣 (零循環秒級向量化)
    Z31 = load_npz(PG_V31); Z40 = load_npz(PG_V40)
    Xo30, Xp30, Xm30, no30, np30, nm30 = build_split_pergame(Z30, fa_v1070_tr, fa_b3_tr, fa_cnts_v30, test=False)
    Xo30_t, Xp30_t, Xm30_t, _, _, _    = build_split_pergame(Z30, fa_v1070_te, fa_b3_te, fa_cnts_te, test=True)

    sel_o = [i for i, nm in enumerate(no30) if any(k in nm for k in ["fa96_o_", "faB_own", "dhs_o", "hs_", "fth_own", "fth_eown", "se_own", "kg_t_"])][:75]
    sel_p = [i for i, nm in enumerate(np30) if any(k in nm for k in ["fa96_p_", "faB_opp", "dhs_p", "hso_", "fth_opp", "fto_opp", "fth_eopp", "fto_eopp", "se_opp", "kg_o_"])][:75]
    sel_m = [i for i, nm in enumerate(nm30) if any(k in nm for k in ["faB_diff", "int_opp", "diff_f", "hd", "wr", "sl", "dhs_"])][:40]

    # 加入 v31 / v40 NN 本盤預測機率期望與 PA
    pa30_tr = np.hstack([np.log(np.clip(Z30["PA"], 1e-6, 1.0)) / 5.0, ((Z30["PA"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pa31_tr = np.hstack([np.log(np.clip(Z31["PA"], 1e-6, 1.0)) / 5.0, ((Z31["PA"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pa40_tr = np.hstack([np.log(np.clip(Z40["PA"], 1e-6, 1.0)) / 5.0, ((Z40["PA"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pa30_te = np.hstack([np.log(np.clip(Z30["PAt"], 1e-6, 1.0)) / 5.0, ((Z30["PAt"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pa31_te = np.hstack([np.log(np.clip(Z31["PAt"], 1e-6, 1.0)) / 5.0, ((Z31["PAt"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pa40_te = np.hstack([np.log(np.clip(Z40["PAt"], 1e-6, 1.0)) / 5.0, ((Z40["PAt"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)

    nn30_tr, nn30_te = Z30["X_v1nn"][:, 129:149].astype(np.float32), Z30["Xt_v1nn"][:, 129:149].astype(np.float32)
    nn31_tr, nn31_te = Z31["X_v1nn"][:, 129:149].astype(np.float32), Z31["Xt_v1nn"][:, 129:149].astype(np.float32)
    nn40_tr, nn40_te = Z40["X_v1nn"][:, 129:149].astype(np.float32), Z40["Xt_v1nn"][:, 129:149].astype(np.float32)
    del Z31, Z40

    def sc_mat(Xo_, Xp_, cbo, cbp, cbj, fa96, fa48, wr_, sl_, hd_, isb_):
        wr_s = np.where(np.isfinite(wr_), wr_, 0.5).astype(np.float32)
        sl_s = np.tanh(np.where(np.isfinite(sl_), sl_, 0.0) / 20.0).astype(np.float32)
        hs_s = ((2.0 * isb_ - 1.0) * hd_).astype(np.float32)
        sc_j = expected_from_lp(cbj)
        sc_o = expected_from_lp(cbo)
        sc_p = expected_from_lp(cbp)
        bt_cb = sc_p + 0.60 * (wr_s - 0.5) + 0.45 * sl_s - 0.55 * hs_s
        return np.stack([sc_j, sc_o, sc_p, bt_cb, fa96[:, 10], fa96[:, 58], fa48[:, 0], fa48[:, 12], fa48[:, 12] - fa48[:, 0]], axis=1).astype(np.float32)

    sc_tr = sc_mat(Xo30, Xp30, cb_own_o, cb_opp_o, cb_jnt_o, fa_v1070_tr, fa_b3_tr, wr_tr, sl_tr, hd_tr, isb_tr)
    sc_te = sc_mat(Xo30_t, Xp30_t, cb_own_t, cb_opp_t, cb_jnt_t, fa_v1070_te, fa_b3_te, wr_te, sl_te, hd_te, isb_te)

    agg_tr = vectorize_question_stats(qf, qo, N_Q,
                                      [cb_own_o, cb_opp_o, cb_jnt_o, Xo30[:, sel_o], Xp30[:, sel_p], Xm30[:, sel_m], nn30_tr, nn31_tr, nn40_tr],
                                      sc_tr)
    agg_te = vectorize_question_stats(tf, to, N_QT,
                                      [cb_own_t, cb_opp_t, cb_jnt_t, Xo30_t[:, sel_o], Xp30_t[:, sel_p], Xm30_t[:, sel_m], nn30_te, nn31_te, nn40_te],
                                      sc_te)
    del Xo30, Xp30, Xm30, Xo30_t, Xp30_t, Xm30_t, nn30_tr, nn31_tr, nn40_tr, nn30_te, nn31_te, nn40_te, sc_tr, sc_te

    # 加入每題 CatBoost log-prob 總和軟期望、B310 Bayes、手數加權 fthall、PA30/31/40 與盤數
    lp_b310_tr = np.log(np.clip(oof_b310, 1e-6, 1.0)) / 5.0
    lp_b310_te = np.log(np.clip(P_b310, 1e-6, 1.0)) / 5.0
    oh_n_tr = np.stack([(nq == k) for k in NS], axis=1).astype(np.float32)
    oh_n_te = np.stack([(nt == k) for k in NS], axis=1).astype(np.float32)
    X_gbdt_tr = np.hstack([qmw_tr, lp_b310_tr, pa30_tr, pa31_tr, pa40_tr, oh_n_tr, nq[:, None].astype(np.float32), agg_tr]).astype(np.float32)
    X_gbdt_te = np.hstack([qmw_te, lp_b310_te, pa30_te, pa31_te, pa40_te, oh_n_te, nt[:, None].astype(np.float32), agg_te]).astype(np.float32)
    X_gbdt_tr = np.nan_to_num(X_gbdt_tr, nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32)
    X_gbdt_te = np.nan_to_num(X_gbdt_te, nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32)
    del agg_tr, agg_te, pa30_tr, pa31_tr, pa40_tr, pa30_te, pa31_te, pa40_te
    gc.collect()
    log(f"B330 題目級 GBDT 特徵維度 = {X_gbdt_tr.shape[1]} 欄 (零洩漏 / 全量 {N_Q:,} 題)")

    # 使用 Fold 0 內層 85/15 切分 (嚴格按玩家 pid 切) 鎖定各家族固定最佳迭代數
    pids_q = Z30["pid"].astype(str)
    f0_tr = np.where(cvf != 0)[0]
    u_f0 = np.array(sorted(set(pids_q[f0_tr])))
    val_pids = set(np.random.default_rng(SEED + 330).choice(u_f0, size=max(1, int(0.15 * len(u_f0))), replace=False))
    in_va = np.array([p in val_pids for p in pids_q[f0_tr]])
    in_tr = ~in_va

    fixed_iters = {}
    for mkey, depth, lr_cb, l2_cb, loss_fn in [
        ("CB_Ord_d6", 6, 0.06, 12.0, "Logloss"),
        ("CB_Ord_d8", 8, 0.05, 16.0, "Logloss"),
        ("CB_Multi_d6", 6, 0.06, 12.0, "MultiClass"),
        ("CB_Multi_d8", 8, 0.05, 20.0, "MultiClass"),
    ]:
        if mkey not in GBDT_FAMILIES:
            continue
        cb_p = CatBoostClassifier(
            iterations=1600, depth=depth, learning_rate=lr_cb, l2_leaf_reg=l2_cb,
            loss_function=loss_fn, task_type="GPU", gpu_ram_part=0.70,
            random_seed=SEED, early_stopping_rounds=90, verbose=0,
        )
        yt_in = (y[f0_tr[in_tr]] > 4).astype(int) if loss_fn == "Logloss" else y[f0_tr[in_tr]]
        yv_in = (y[f0_tr[in_va]] > 4).astype(int) if loss_fn == "Logloss" else y[f0_tr[in_va]]
        cb_p.fit(X_gbdt_tr[f0_tr[in_tr]], yt_in, eval_set=(X_gbdt_tr[f0_tr[in_va]], yv_in))
        bi_ = cb_p.get_best_iteration()
        bi_ = 550 if bi_ is None else int(bi_)
        fixed_iters[mkey] = max(300, min(1400, int(bi_ * 1.15)))
        del cb_p

    if HAS_LGB:
        for mkey, obj_l in [("LGBM_Ord", "binary"), ("LGBM_Multi", "multiclass")]:
            pr_l = dict(objective=obj_l, learning_rate=0.05, num_leaves=63, feature_fraction=0.45,
                        bagging_fraction=0.80, bagging_freq=1, min_child_samples=120, lambda_l2=10.0,
                        n_estimators=1600, n_jobs=-1, random_state=SEED, verbose=-1)
            if obj_l == "multiclass":
                pr_l["num_class"] = NR
            mdl = lgb.LGBMClassifier(**pr_l)
            yt_in = (y[f0_tr[in_tr]] > 4).astype(int) if obj_l == "binary" else y[f0_tr[in_tr]]
            yv_in = (y[f0_tr[in_va]] > 4).astype(int) if obj_l == "binary" else y[f0_tr[in_va]]
            mdl.fit(X_gbdt_tr[f0_tr[in_tr]], yt_in, eval_set=[(X_gbdt_tr[f0_tr[in_va]], yv_in)],
                    callbacks=[lgb.early_stopping(80, verbose=False)])
            bi_ = mdl.best_iteration_ if mdl.best_iteration_ else 450
            fixed_iters[mkey] = max(250, min(1200, int(bi_ * 1.15)))
            del mdl
    log(f"B330 內層 85/15 鎖定迭代數：{fixed_iters}")

    oof_b330, P_b330 = {}, {}
    torch.cuda.empty_cache()

    for mkey in GBDT_FAMILIES:
        pp_f = os.path.join(B330_PARTS_DIR, f"{mkey}.npz")
        if os.path.exists(pp_f):
            pz = load_npz(pp_f)
            oof_b330[mkey] = pz["oof"].astype(np.float32)
            P_b330[mkey]   = pz["P"].astype(np.float32)
            eval_full(oof_b330[mkey], y, nq, hd2_q_tr, label=f"B330 {mkey} [Cache]")
            continue

        t_f = time.time()
        if mkey.startswith("LGBM_") and HAS_LGB:
            iters = fixed_iters[mkey]
            if mkey == "LGBM_Multi":
                oof_m = np.zeros((N_Q, NR), dtype=np.float32)
                P_m   = np.zeros((N_QT, NR), dtype=np.float32)
                for k in range(5):
                    tr = (cvf != k); va = (cvf == k)
                    mdl = lgb.LGBMClassifier(objective="multiclass", num_class=NR, n_estimators=iters, learning_rate=0.05,
                                             num_leaves=63, feature_fraction=0.45, bagging_fraction=0.80, bagging_freq=1,
                                             min_child_samples=120, lambda_l2=10.0, n_jobs=-1, random_state=SEED + k, verbose=-1)
                    mdl.fit(X_gbdt_tr[tr], y[tr])
                    oof_m[va] = mdl.predict_proba(X_gbdt_tr[va]).astype(np.float32)
                    P_m += mdl.predict_proba(X_gbdt_te).astype(np.float32) / 5.0
                    del mdl
            else:
                oof_g = np.zeros((N_Q, NR - 1), dtype=np.float32)
                P_g   = np.zeros((N_QT, NR - 1), dtype=np.float32)
                for r_t in range(NR - 1):
                    yr = (y > r_t).astype(int)
                    for k in range(5):
                        tr = (cvf != k); va = (cvf == k)
                        mdl = lgb.LGBMClassifier(objective="binary", n_estimators=iters, learning_rate=0.05,
                                                 num_leaves=63, feature_fraction=0.45, bagging_fraction=0.80, bagging_freq=1,
                                                 min_child_samples=120, lambda_l2=10.0, n_jobs=-1, random_state=SEED + 100 * r_t + k, verbose=-1)
                        mdl.fit(X_gbdt_tr[tr], yr[tr])
                        oof_g[va, r_t] = mdl.predict_proba(X_gbdt_tr[va])[:, 1].astype(np.float32)
                        P_g[:, r_t] += mdl.predict_proba(X_gbdt_te)[:, 1].astype(np.float32) / 5.0
                        del mdl
                oof_m = cum_to_probs(oof_g); P_m = cum_to_probs(P_g)

        elif mkey.startswith("CB_Multi_"):
            depth = int(mkey[-1])
            iters = fixed_iters[mkey]
            lr_cb = 0.06 if depth == 6 else 0.05
            l2_cb = 12.0 if depth == 6 else 20.0
            oof_m = np.zeros((N_Q, NR), dtype=np.float32)
            P_m   = np.zeros((N_QT, NR), dtype=np.float32)
            for k in range(5):
                tr = (cvf != k); va = (cvf == k)
                cb = CatBoostClassifier(
                    iterations=iters, depth=depth, learning_rate=lr_cb, l2_leaf_reg=l2_cb,
                    loss_function="MultiClass", task_type="GPU", gpu_ram_part=0.70,
                    random_seed=SEED + depth * 10 + k, verbose=0,
                )
                cb.fit(X_gbdt_tr[tr], y[tr])
                oof_m[va] = cb.predict_proba(X_gbdt_tr[va]).astype(np.float32)
                P_m += cb.predict_proba(X_gbdt_te).astype(np.float32) / 5.0
                del cb

        elif mkey.startswith("CB_Ord_"):
            depth = int(mkey[-1])
            iters = fixed_iters[mkey]
            lr_cb = 0.06 if depth == 6 else 0.05
            l2_cb = 12.0 if depth == 6 else 16.0
            oof_g = np.zeros((N_Q, NR - 1), dtype=np.float32)
            P_g   = np.zeros((N_QT, NR - 1), dtype=np.float32)
            for r_t in range(NR - 1):
                yr = (y > r_t).astype(int)
                for k in range(5):
                    tr = (cvf != k); va = (cvf == k)
                    cb = CatBoostClassifier(
                        iterations=iters, depth=depth, learning_rate=lr_cb, l2_leaf_reg=l2_cb,
                        loss_function="Logloss", task_type="GPU", gpu_ram_part=0.70,
                        random_seed=SEED + depth * 100 + r_t * 10 + k, verbose=0,
                    )
                    cb.fit(X_gbdt_tr[tr], yr[tr])
                    oof_g[va, r_t] = cb.predict_proba(X_gbdt_tr[va])[:, 1].astype(np.float32)
                    P_g[:, r_t] += cb.predict_proba(X_gbdt_te)[:, 1].astype(np.float32) / 5.0
                    del cb
            oof_m = cum_to_probs(oof_g); P_m = cum_to_probs(P_g)

        else:  # HGB_Multi (Sklearn Histogram Trees)
            var_s = np.std(X_gbdt_tr[:25000], axis=0)
            valid_c = np.where(var_s > 1e-5)[0]
            if len(valid_c) > 260:
                valid_c = np.unique(np.concatenate([valid_c[:min(180, len(valid_c))],
                                                    np.argsort(-var_s)[:90]]))
            oof_m = np.zeros((N_Q, NR), dtype=np.float32)
            P_m   = np.zeros((N_QT, NR), dtype=np.float32)
            for k in range(5):
                tr = (cvf != k); va = (cvf == k)
                hgb = HistGradientBoostingClassifier(
                    max_iter=220, learning_rate=0.05, max_depth=6, max_bins=128,
                    l2_regularization=12.0, min_samples_leaf=50, random_state=SEED + k,
                )
                hgb.fit(X_gbdt_tr[tr][:, valid_c], y[tr])
                oof_m[va] = hgb.predict_proba(X_gbdt_tr[va][:, valid_c]).astype(np.float32)
                P_m += hgb.predict_proba(X_gbdt_te[:, valid_c]).astype(np.float32) / 5.0
                del hgb

        oof_b330[mkey] = oof_m; P_b330[mkey] = P_m
        save_npz_atomic(pp_f, oof=oof_m, P=P_m)
        eval_full(oof_m, y, nq, hd2_q_tr, label=f"B330 {mkey} ({time.time()-t_f:.0f}s)")

    oof_b330_avg = np.mean([oof_b330[m] for m in GBDT_FAMILIES], axis=0).astype(np.float32)
    P_b330_avg   = np.mean([P_b330[m] for m in GBDT_FAMILIES], axis=0).astype(np.float32)
    eval_full(oof_b330_avg, y, nq, hd2_q_tr, label="B330 5-Family AVG")
    save_npz_atomic(
        B330_NPZ,
        oof=oof_b330_avg, P=P_b330_avg,
        **{f"oof_{m}": oof_b330[m] for m in GBDT_FAMILIES},
        **{f"P_{m}": P_b330[m] for m in GBDT_FAMILIES},
        y=y, n=nq, cvf=cvf, question_id=qid,
    )
    del X_gbdt_tr, X_gbdt_te

gc.collect(); torch.cuda.empty_cache()


# =============================================================================
# Step 5 (B340): 解析梯度 Convex L-BFGS-B Stacking + 溫度校準 + 精準融合 MILE2
# =============================================================================
log("\n" + "=" * 76)
log("Step 5 (B340): 解析梯度 L-BFGS-B Convex Stacking + B300 純分支版與 B300+MILE2 定案...")


def norm_probs_mat(P):
    Q = np.clip(P.astype(np.float64), 1e-6, 1.0)
    return Q / Q.sum(axis=-1, keepdims=True)


def fit_convex_lbfgs(M_oof_list, M_te_list, keys, per_n=False, mode="prob", reg=1e-4, T=1.0):
    """
    使用解析梯度 L-BFGS-B (參數 w = softmax(theta)) 嚴格 5 折外層最佳化凸堆疊權重：
      mode='prob'   : P = sum_m w_m * P_m (最小化 NLL)
      mode='logprob': P = softmax((sum_m w_m * log(P_m)) / T) (幾何平均 + 溫度)
    """
    K = len(keys)
    Mo = np.stack([norm_probs_mat(m) for m in M_oof_list], axis=0)  # (K, Q, 10)
    Mt = np.stack([norm_probs_mat(m) for m in M_te_list], axis=0)   # (K, QT, 10)
    if mode == "logprob":
        Lo = np.log(Mo)
        Lt = np.log(Mt)

    oof_out = np.zeros((N_Q, NR), dtype=np.float32)
    P_out   = np.zeros((N_QT, NR), dtype=np.float32)
    w_hist  = []

    groups_iter = [(ng,) for ng in NS] if per_n else [NS]
    for k in range(5):
        va_all = (cvf == k)
        tr_all = (cvf != k)
        for ng_tup in groups_iter:
            mtr_idx = np.where(tr_all & np.isin(nq, ng_tup))[0]
            mva = va_all & np.isin(nq, ng_tup)
            mte = np.isin(nt, ng_tup)
            y_loc = y[mtr_idx]
            N_loc = len(y_loc)
            row_loc = np.arange(N_loc)

            if mode == "prob":
                A_loc = Mo[:, mtr_idx, y_loc]  # (K, N_loc)
                def obj_grad(theta):
                    e = np.exp(theta - theta.max())
                    w = e / e.sum()
                    p_mix = np.maximum(w @ A_loc, 1e-12)
                    loss = -np.log(p_mix).mean() + reg * float(np.dot(theta, theta))
                    g_w = -(A_loc / p_mix[None, :]).mean(axis=1)
                    grad = w * (g_w - np.dot(w, g_w)) + 2.0 * reg * theta
                    return float(loss), grad.astype(np.float64)
            else:
                L_loc = Lo[:, mtr_idx, :]  # (K, N_loc, 10)
                invT = 1.0 / float(T)
                def obj_grad(theta):
                    e = np.exp(theta - theta.max())
                    w = e / e.sum()
                    S = np.tensordot(w, L_loc, axes=(0, 0)) * invT  # (N_loc, 10)
                    S -= S.max(axis=1, keepdims=True)
                    P_s = np.exp(S)
                    P_s /= P_s.sum(axis=1, keepdims=True)
                    nll = -np.log(np.maximum(P_s[row_loc, y_loc], 1e-12)).mean()
                    loss = nll + reg * float(np.dot(theta, theta))
                    dS = P_s
                    dS[row_loc, y_loc] -= 1.0
                    dS *= (invT / N_loc)
                    g_w = np.einsum("knc,nc->k", L_loc, dS)
                    grad = w * (g_w - np.dot(w, g_w)) + 2.0 * reg * theta
                    return float(loss), grad.astype(np.float64)

            res = minimize(obj_grad, np.zeros(K, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 200, "ftol": 1e-9})
            e = np.exp(res.x - res.x.max())
            w_opt = e / e.sum()
            w_hist.append(w_opt)

            if mode == "prob":
                p_va = np.tensordot(w_opt, Mo[:, mva, :], axes=(0, 0))
                p_te = np.tensordot(w_opt, Mt[:, mte, :], axes=(0, 0))
                if T != 1.0:
                    oof_out[mva] = temper(p_va, T)
                    P_out[mte] += temper(p_te, T) / 5.0
                else:
                    oof_out[mva] = p_va.astype(np.float32)
                    P_out[mte] += p_te.astype(np.float32) / 5.0
            else:
                s_va = np.tensordot(w_opt, Lo[:, mva, :], axes=(0, 0)) / float(T)
                s_te = np.tensordot(w_opt, Lt[:, mte, :], axes=(0, 0)) / float(T)
                oof_out[mva] = softmax_from_lp(s_va)
                P_out[mte] += softmax_from_lp(s_te) / 5.0

    wm = np.mean(w_hist, axis=0)
    w_str = ", ".join(f"{keys[i]}:{wm[i]:.3f}" for i in np.argsort(-wm)[:6])
    return oof_out, P_out, wm, w_str


# 彙整所有 B300 純分支候選模型 (完全不含 MILE / MILE2 / v9.5.2)
z310_b = load_npz(B310_BAYES_NPZ)
oof_b310 = z310_b["oof"].astype(np.float32); P_b310 = z310_b["P"].astype(np.float32)
del z310_b

pure_keys = ["B310_Bayes"] + [f"B320_{a}" for a in B320_ARCHS] + [f"B330_{m}" for m in GBDT_FAMILIES]
pure_oofs = [oof_b310] + [oof_b320_archs[a] for a in B320_ARCHS] + [oof_b330[m] for m in GBDT_FAMILIES]
pure_tes  = [P_b310]   + [P_b320_archs[a]   for a in B320_ARCHS] + [P_b330[m]   for m in GBDT_FAMILIES]

log(f"B300 純分支堆疊候選流 ({len(pure_keys)} 條): {pure_keys}")
best_pure = (-1.0, None, None, None, None)

for per_n in (False, True):
    for mode, Ts in [("prob", [1.0, 1.25, 1.5, 1.8]), ("logprob", [1.0, 1.25, 1.5, 1.8])]:
        # 先對 T=1.0 擬合一次凸權重並同時驗證多溫度；logprob 針對每個 T 擬合
        if mode == "prob":
            o_base, p_base, wm, wstr = fit_convex_lbfgs(pure_oofs, pure_tes, pure_keys, per_n=per_n, mode="prob", T=1.0)
            for T_c in Ts:
                oc = temper(o_base, T_c) if T_c != 1.0 else o_base
                pc = temper(p_base, T_c) if T_c != 1.0 else p_base
                r_c = eval_full(oc, y, nq, hd2_q_tr, label=f"Pure_{'N' if per_n else 'G'}_Prob_T{T_c:.2f}")
                if r_c["eq4"] > best_pure[0]:
                    best_pure = (r_c["eq4"], f"Pure_{'PerN' if per_n else 'Global'}_Prob_T{T_c}", oc, pc, wstr)
        else:
            for T_c in Ts:
                oc, pc, wm, wstr = fit_convex_lbfgs(pure_oofs, pure_tes, pure_keys, per_n=per_n, mode="logprob", T=T_c)
                r_c = eval_full(oc, y, nq, hd2_q_tr, label=f"Pure_{'N' if per_n else 'G'}_LogP_T{T_c:.2f}")
                if r_c["eq4"] > best_pure[0]:
                    best_pure = (r_c["eq4"], f"Pure_{'PerN' if per_n else 'Global'}_LogP_T{T_c}", oc, pc, wstr)

# 也檢驗 B300 純分支 + 舊版 B121/B130 是否有幫助
if os.path.exists(B121_NPZ) and os.path.exists(B130_NPZ):
    z121 = load_npz(B121_NPZ); z130 = load_npz(B130_NPZ)
    ext_keys = pure_keys + ["B121", "B130"]
    ext_oofs = pure_oofs + [z121["oof"].astype(np.float32), z130["oof"].astype(np.float32)]
    ext_tes  = pure_tes  + [z121["P"].astype(np.float32),   z130["P"].astype(np.float32)]
    o_ext, p_ext, wm_e, wstr_e = fit_convex_lbfgs(ext_oofs, ext_tes, ext_keys, per_n=False, mode="prob", T=1.0)
    for T_c in [1.0, 1.25, 1.5, 1.8]:
        oc = temper(o_ext, T_c)
        pc = temper(p_ext, T_c)
        r_c = eval_full(oc, y, nq, hd2_q_tr, label=f"Pure+Old_Prob_T{T_c:.2f}")
        if r_c["eq4"] > best_pure[0]:
            best_pure = (r_c["eq4"], f"Pure+Old_Prob_T{T_c}", oc, pc, wstr_e)

pure_sc, pure_name, oof_b300_pure, P_b300_pure, pure_wstr = best_pure
log(f"\n>>> B300 純分支最佳定案 ({pure_name}): eq4={pure_sc:.4f} | 權重前六=[{pure_wstr}]")
eval_full(oof_b300_pure, y, nq, hd2_q_tr, label="B300 Pure FINAL")
print_per_rank(oof_b300_pure, y, nq, hd2_q_tr, label="B300 Pure HD<=1")

save_npz_atomic(
    B300_PURE_NPZ,
    oof=oof_b300_pure.astype(np.float32), P=P_b300_pure.astype(np.float32),
    y=y, n=nq, question_id=qid, cvf=cvf,
)

# ---------- 對照 MILE (v10.3.4) 與 MILE2 (v10.7.0) 混合評估 ----------
log("\n--- [B300 與主線 MILE / MILE2 混合測試 (嚴格 5 折外層與格點驗證)] ---")
if os.path.exists(MILE_NPZ):
    zm1 = load_npz(MILE_NPZ); assert (zm1["y"] == y).all()
    m1_oof = (zm1["oof"] / zm1["oof"].sum(1, keepdims=True)).astype(np.float32)
    m1_sc = eq4(m1_oof, y, nq)[0]
    best_m1 = (-1.0, 0.0, 1.0)
    for w_b in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        mix_o = (1.0 - w_b) * m1_oof + w_b * oof_b300_pure
        for T_c in [1.0, 1.2, 1.4, 1.6, 2.0]:
            s_v = eq4(temper(mix_o, T_c), y, nq)[0]
            if s_v > best_m1[0]:
                best_m1 = (s_v, w_b, T_c)
    log(f"對比 v10.3.4 MILE ({m1_sc:.4f}): + B300_pure 最佳 (w_B={best_m1[1]}, T={best_m1[2]}) -> eq4={best_m1[0]:.4f} ({best_m1[0]-m1_sc:+.4f})")

m2_base_res = eval_full(oof_mile2, y, nq, hd2_q_tr, label="Baseline MILE2")
m2_base_sc = m2_base_res["eq4"]

# Method A: 2-Way (MILE2 vs B300_pure) 格點 + 嚴格 5 折外層挑選
best_2way_oof_grid = (-1.0, 0.0, 1.0, None, None)
for w_b in [0.0, 0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 1.0]:
    mo = (1.0 - w_b) * oof_mile2 + w_b * oof_b300_pure
    mp = (1.0 - w_b) * P_mile2   + w_b * P_b300_pure
    for T_c in [1.0, 1.2, 1.4, 1.6, 2.0]:
        s_v, byn_v = eq4(temper(mo, T_c), y, nq)
        if s_v > best_2way_oof_grid[0]:
            best_2way_oof_grid = (s_v, w_b, T_c, temper(mo, T_c), temper(mp, T_c))

# Method A 外層 5 折交叉選擇 (每折只在另 4 折挑 (w_b, T_c) 以防選超參過擬合)
oof_2way_cv = np.zeros_like(oof_b300_pure)
P_2way_cv   = np.zeros_like(P_b300_pure)
chosen_2w = []
for k in range(5):
    tr_m = (cvf != k); va_m = (cvf == k)
    best_k = (-1.0, 0.4, 1.0)
    for w_b in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        mo_tr = (1.0 - w_b) * oof_mile2[tr_m] + w_b * oof_b300_pure[tr_m]
        for T_c in [1.0, 1.2, 1.4, 1.6]:
            s_k = eq4(temper(mo_tr, T_c), y[tr_m], nq[tr_m])[0]
            if s_k > best_k[0]:
                best_k = (s_k, w_b, T_c)
    _, w_k, T_k = best_k
    chosen_2w.append((w_k, T_k))
    oof_2way_cv[va_m] = temper((1.0 - w_k) * oof_mile2[va_m] + w_k * oof_b300_pure[va_m], T_k)
    P_2way_cv += temper((1.0 - w_k) * P_mile2 + w_k * P_b300_pure, T_k) / 5.0
res_2w_cv = eval_full(oof_2way_cv, y, nq, hd2_q_tr, label="Blend 2Way OuterCV")
log(f"  2-Way 全格點最佳: w_B300={best_2way_oof_grid[1]}, T={best_2way_oof_grid[2]} -> eq4={best_2way_oof_grid[0]:.4f} | OuterCV折選={chosen_2w}")

# Method B: 細粒度元件級 Convex L-BFGS-B (MILE2 + B310 + B320 5架構 + B330 5GBDT)
comp_keys = ["MILE2"] + pure_keys
comp_oofs = [oof_mile2] + pure_oofs
comp_tes  = [P_mile2]   + pure_tes
best_comp = (-1.0, None, None, None, None)
for per_n in (False, True):
    o_c, p_c, wm_c, wstr_c = fit_convex_lbfgs(comp_oofs, comp_tes, comp_keys, per_n=per_n, mode="prob", T=1.0)
    for T_c in [1.0, 1.2, 1.4, 1.6]:
        oc = temper(o_c, T_c) if T_c != 1.0 else o_c
        pc = temper(p_c, T_c) if T_c != 1.0 else p_c
        r_c = eval_full(oc, y, nq, hd2_q_tr, label=f"Comp_{'N' if per_n else 'G'}_Prob_T{T_c:.2f}")
        if r_c["eq4"] > best_comp[0]:
            best_comp = (r_c["eq4"], f"Comp_{'PerN' if per_n else 'Global'}_Prob_T{T_c}", oc, pc, wstr_c)
    for T_c in [1.0, 1.2, 1.4, 1.6]:
        oc, pc, wm_c, wstr_c = fit_convex_lbfgs(comp_oofs, comp_tes, comp_keys, per_n=per_n, mode="logprob", T=T_c)
        r_c = eval_full(oc, y, nq, hd2_q_tr, label=f"Comp_{'N' if per_n else 'G'}_LogP_T{T_c:.2f}")
        if r_c["eq4"] > best_comp[0]:
            best_comp = (r_c["eq4"], f"Comp_{'PerN' if per_n else 'Global'}_LogP_T{T_c}", oc, pc, wstr_c)

# 挑選嚴格驗證最終勝出者 (比較 2Way_OuterCV vs Component_OuterCV)
if res_2w_cv["eq4"] >= best_comp[0]:
    blend_name = f"2Way_OuterCV_{chosen_2w}"
    oof_blend, P_blend = oof_2way_cv, P_2way_cv
    blend_wstr = f"chosen_by_fold={chosen_2w}"
else:
    blend_name = best_comp[1]
    oof_blend, P_blend = best_comp[2], best_comp[3]
    blend_wstr = best_comp[4]

res_fin = eval_full(oof_blend, y, nq, hd2_q_tr, label="B300+MILE2 FINAL")
print_per_rank(oof_blend, y, nq, hd2_q_tr, label="B300+MILE2 HD<=1")

save_npz_atomic(
    B300_BLEND_NPZ,
    oof=oof_blend.astype(np.float32), P=P_blend.astype(np.float32),
    oof_pure=oof_b300_pure.astype(np.float32), P_pure=P_b300_pure.astype(np.float32),
    oof_mile2=oof_mile2.astype(np.float32), P_mile2=P_mile2.astype(np.float32),
    y=y, n=nq, cvf=cvf, question_id=qid,
)

# ---------- 匯出與嚴格驗證最終提交 CSV (選擇較強者，正常情況為 B300+MILE2) ----------
if res_fin["eq4"] >= pure_sc:
    oof_sub, P_sub, sub_tag = oof_blend, P_blend, blend_name
else:
    oof_sub, P_sub, sub_tag = oof_b300_pure, P_b300_pure, pure_name
res_sub = eval_full(oof_sub, y, nq, hd2_q_tr, label="EXPORTED CSV OOF")

sample_sub = pd.read_csv(SAMPLE_SUB, dtype=str)
assert list(sample_sub["question_id"]) == [str(q) for q in qid], "question_id 順序與官方範例檔不符！"
pred_idx_te = pick(P_sub)
pred_rank_te = [RANKS[int(i)] for i in pred_idx_te]

ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M")
csv_name = f"{TAG}_STK_{ts_str}.csv"
assert "-" not in csv_name, "檔名禁止包含 -"
csv_path = os.path.join(SUBMIT_DIR, csv_name)
sub_df = pd.DataFrame({"question_id": sample_sub["question_id"], "pred_rank": pred_rank_te})
assert len(sub_df) == 800
assert sub_df["pred_rank"].isin(RANKS).all()
assert not sub_df.isna().any().any()
sub_df.to_csv(csv_path, index=False, encoding="utf-8")

te_dist = np.round(np.bincount(pred_idx_te, minlength=NR) / len(pred_idx_te), 3)
te_mean_p = np.round(P_sub.mean(axis=0), 3)

summary_lines = [
    f"VERSION={VERSION} ({TAG})",
    f"B300_PURE_OOF={pure_sc:.4f} ({pure_name}) | weights=[{pure_wstr}]",
    f"MILE2_REF_OOF={m2_base_sc:.4f} ({m2_base_res['byn']})",
    f"B300_BLEND_OOF={res_fin['eq4']:.4f} (HD<=1={res_fin['eq4_01']:.4f}, Macro={res_fin['macro_01']:.4f}, NLL={res_fin['nll']:.4f})",
    f"B300_BLEND_BY_N={res_fin['byn']}",
    f"B300_BLEND_COMBO={blend_name} | weights=[{blend_wstr}]",
    f"GAIN_VS_MILE2={res_fin['eq4'] - m2_base_sc:+.4f}",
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
