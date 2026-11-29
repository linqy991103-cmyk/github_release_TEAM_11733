# =============================================================================
# AI CUP 2026 圍棋棋力預測 — 分支 B Phase 4.5：B450 全面強化 (B452 強化MIL + B453 零截斷GBDT + B454 全池校準融合)
# 程式版本：B-v4.5.0   建立日期：2026-11-22
# 設計依據（源自 B450_audit.txt 實測診斷）：
#   1. Stage 1-4 (100萬盤自訓網路與全部手推論 / PA_B3) 無誤且相關性高達 0.90-0.99，全數複用快取。
#   2. 修復 B330/B430 的 sel_o[:85]/sel_p[:85]/sel_m[:45] 截斷 Bug，補回全部 b3/faB/DenseHS/nn30/31/40。
#   3. 消除 B420 維度稀釋 (D=1015->精煉 ~755, 納入 b3_1m_lp, 精煉 BQ_v5, 6 異質寬/Attn/雙頭架構 + Weight EMA)。
#   4. B454 納入全部未預縮放原始 38 條純分支 (+MILE2_45raw/MILE2)，以折內單模型溫度校準＋4 路外層 CV 定案。
# 規範：
#   - 嚴格唯讀 D:\圍棋\Claude\ 與 D:\圍棋\ChatGPT\；所有輸出寫入 D:\圍棋\分支B\
#   - 二進位 handle 讀寫與原子替換 .tmp -> os.replace；提交檔名不含「-」
# =============================================================================

# ============================== 參數區 =======================================
VERSION         = "B-v4.5.0"
TAG             = "B450"

CLAUDE_DIR      = r"D:\圍棋\Claude\棋力預測\程式"
PG_V30          = CLAUDE_DIR + r"\work_v10.3\pergame_v10.3.0.npz"
PG_V31          = CLAUDE_DIR + r"\work_v10.3\v31\pergame_v10.3.0.npz"
PG_V40          = CLAUDE_DIR + r"\work_v10.3\v40\pergame_v10.3.0.npz"
FTH_NPZ         = CLAUDE_DIR + r"\work_v9.1.0\fth_train.npz"
FTHALL_TR       = CLAUDE_DIR + r"\work_v10.6\fthall_train.npz"
FTHALL_TE       = CLAUDE_DIR + r"\work_v10.6\fthall_test.npz"
MILE_NPZ        = CLAUDE_DIR + r"\work_v10.3\test_probs_v10.3.4.npz"
PREV_NPZ        = CLAUDE_DIR + r"\work_v9.5.0\test_probs_v9.5.2.npz"
SAMPLE_SUB      = r"D:\圍棋\Data_set\棋力預測\test\sample_submission_rank.csv"

OUT_DIR         = r"D:\圍棋\分支B\work"
SUBMIT_DIR      = r"D:\圍棋\分支B\summit"

DHS_NPZ         = OUT_DIR + r"\dense_hs_B220.npz"
B3_SUBSET_NPZ   = OUT_DIR + r"\b3_allmoves_subset198k.npz"
B3_TEST_NPZ     = OUT_DIR + r"\b3_allmoves_test.npz"
STAGEA_B405_NPZ = OUT_DIR + r"\stageA_1M_B405.npz"

MILE2_REF_NPZ   = OUT_DIR + r"\mile2_ref_v1070.npz"
B121_NPZ        = OUT_DIR + r"\milB_B121.npz"
B130_NPZ        = OUT_DIR + r"\catB_B130.npz"
B310_BAYES_NPZ  = OUT_DIR + r"\bayes_B310.npz"
B310_PG_NPZ     = OUT_DIR + r"\pergame_B310.npz"
B320_NPZ        = OUT_DIR + r"\milB_B320.npz"
B330_NPZ        = OUT_DIR + r"\gbdtB_B330.npz"
B300_PURE_NPZ   = OUT_DIR + r"\branchB_B300_pure.npz"
B410_BAYES_NPZ  = OUT_DIR + r"\bayes_B410.npz"
B410_PG_NPZ     = OUT_DIR + r"\pergame_B410.npz"
B420_NPZ        = OUT_DIR + r"\milB_B420.npz"
B430_NPZ        = OUT_DIR + r"\gbdtB_B430.npz"
B400_PURE_NPZ   = OUT_DIR + r"\branchB_B400_pure.npz"

B452_PARTS_DIR  = OUT_DIR + r"\milB_B452_parts"
B452_NPZ        = OUT_DIR + r"\milB_B452.npz"
B453_PARTS_DIR  = OUT_DIR + r"\gbdtB_B453_parts"
B453_NPZ        = OUT_DIR + r"\gbdtB_B453.npz"
B450_PURE_NPZ   = OUT_DIR + r"\branchB_B450_pure.npz"
B450_BLEND_NPZ  = OUT_DIR + r"\branchB_B450_blend.npz"
SUMMARY_TXT     = OUT_DIR + r"\B450_summary.txt"
LOG_PATH        = OUT_DIR + r"\B450_train.log"

MIL_SEEDS_B5    = [42, 7, 11]
MIL_BATCH       = 1024
MIL_LR          = 1.0e-3
MIL_MAX_LR      = 1.8e-3
MIL_WD          = 1.5e-3
MIL_GDROP       = 0.25
MIL_NOISE       = 0.10
EMA_DECAY       = 0.992
MAXG            = 20
SEED            = 20261122
# ============================================================================

import os, gc, sys, time, math, datetime, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize, minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

for d_ in [OUT_DIR, SUBMIT_DIR, B452_PARTS_DIR, B453_PARTS_DIR]:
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
    log(f"  [{label:30s}] eq4={eq4_val:.4f} (HD<=1={eq4_01:.4f}, Macro={macro_01:.4f}) {byn} NLL={nll:.4f}")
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
    Q = np.power(np.clip(P, 1e-7, 1.0), 1.0 / T)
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
    return (p * np.arange(NR)[None, :]).sum(1).astype(np.float32)


def expected_from_p(P):
    pc = np.clip(P, 1e-7, 1.0)
    pc = pc / pc.sum(axis=1, keepdims=True)
    return (pc * np.arange(NR)[None, :]).sum(1).astype(np.float32)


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
log(f"===== {VERSION} ({TAG}) B452(強化MIL) + B453(零截斷GBDT) + B454(全池融合) 啟動 =====")
log(f"GPU={torch.cuda.get_device_name(0) if DEV.type=='cuda' else 'CPU'} | Torch={torch.__version__}")


# =============================================================================
# Step 1: 載入全部既有快取並建構精煉高訊噪逐盤特徵與 BQ_v5
# =============================================================================
log("\n" + "=" * 76)
log("Step 1: 載入既有快取並建構精煉逐盤特徵 (B320乾淨基底 + 精煉65欄B3) 與 BQ_v5...")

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

hd2_q_tr = np.add.reduceat((hd_tr[qf] >= 2).astype(np.int32), qo[:-1]) > 0
m_g01 = hd_tr <= 1
hd1_frac_tr = (np.add.reduceat((hd_tr[qf] == 1).astype(np.float32), qo[:-1]) / np.diff(qo).astype(np.float32)).astype(np.float32)
hd1_frac_te = (np.add.reduceat((hd_te[tf] == 1).astype(np.float32), to[:-1]) / np.diff(to).astype(np.float32)).astype(np.float32)
hd2_frac_tr = (np.add.reduceat((hd_tr[qf] >= 2).astype(np.float32), qo[:-1]) / np.diff(qo).astype(np.float32)).astype(np.float32)
hd2_frac_te = (np.add.reduceat((hd_te[tf] >= 2).astype(np.float32), to[:-1]) / np.diff(to).astype(np.float32)).astype(np.float32)
pub_mask = np.array([q.startswith("pub_") for q in qid])
priv_mask = np.array([q.startswith("priv_") for q in qid])
assert pub_mask.sum() == 400 and priv_mask.sum() == 400

# Dense HumanSL (HD>=2 mask 為 NaN)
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

# fthall 精準對齊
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
assert (fa_idx_v30 >= 0).mean() > 0.99
fa_sums_v30 = np.zeros((2, 4, N_G, NR), dtype=np.float32)
fa_cnts_v30 = np.zeros((2, 4, N_G), dtype=np.float32)
_mok = fa_idx_v30 >= 0
fa_sums_v30[:, :, _mok, :] = fthall_tr["sums"].astype(np.float32)[:, :, fa_idx_v30[_mok], :]
fa_cnts_v30[:, :, _mok] = fthall_tr["cnts"].astype(np.float32)[:, :, fa_idx_v30[_mok]]
fa_sums_te = fthall_te["sums"].astype(np.float32)
fa_cnts_te = fthall_te["cnts"].astype(np.float32)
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

# 載入 Stage 4 B405 1M蒸餾特徵與 B3 全部手原始統計，抽出精煉 65 欄 B3 特徵
z405 = load_npz(STAGEA_B405_NPZ)
pa_b3_tr = z405["pa_b3_tr"].astype(np.float32)
pa_b3_te = z405["pa_b3_te"].astype(np.float32)
b3_1m_sub_lp = z405["b3_1m_sub_lp"].astype(np.float32)
b3_1m_te_lp  = z405["b3_1m_te_lp"].astype(np.float32)
del z405

b3_sub = load_npz(B3_SUBSET_NPZ)
b3_te  = load_npz(B3_TEST_NPZ)


def build_refined_b3_features(sums_lp, sums_gap, sums_top1, sums_ord, sums_ent, cnts, lp_1m):
    """從 B3 raw sums/cnts + 1M 蒸餾 logp 抽出精煉高訊噪 65 欄 (own 35 + opp 24 + mat 6)。"""
    ar = np.arange(NR, dtype=np.float32)[None, :]
    ar_ord = np.arange(NR, dtype=np.float32)[None, :]
    own_b, opp_b, mat_b = [], [], []
    own_n, opp_n, mat_n = [], [], []
    e3_map, ord_map, lp_all = {}, {}, {}

    b3_1m_e = expected_from_lp(lp_1m)
    own_b.append(lp_1m.astype(np.float32)); own_n += [f"b3_1m_lp{r}" for r in range(NR)]
    own_b.append(b3_1m_e[:, None].astype(np.float32)); own_n.append("b3_1m_e")

    for sd, sd_nm in [(0, "own"), (1, "opp")]:
        blks, nms = [], []
        for sg, sg_nm in [(0, "all"), (1, "op"), (2, "mid"), (3, "end")]:
            c = cnts[sd, sg]; ok = c > 0; cs = np.maximum(c, 1.0)
            m_lp = sums_lp[sd, sg] / cs[:, None]
            m_lp = m_lp - m_lp.mean(1, keepdims=True)
            m_clean = np.where(ok[:, None], m_lp, 0.0)
            if sg == 0:
                lp_all[sd] = np.where(ok[:, None], m_lp, np.nan)
                blks.append(lp_all[sd])
                nms += [f"b3_{sd_nm}_all_lp{r}" for r in range(NR)]

            z = (m_clean * cs[:, None]) / 3.0
            z -= z.max(1, keepdims=True)
            p = np.exp(z); p /= np.maximum(p.sum(1, keepdims=True), 1e-12)
            e3_map[(sd, sg)] = np.where(ok, (p * ar).sum(1), np.nan)

            m_g_ord = np.where(ok[:, None], sums_ord[sd, sg] / cs[:, None], np.nan)
            g_clean = np.minimum.accumulate(np.clip(np.where(np.isfinite(m_g_ord), m_g_ord, 0.5), 1e-6, 1.0 - 1e-6), axis=1)
            C_o = np.hstack([np.ones((len(c), 1), np.float32), g_clean, np.zeros((len(c), 1), np.float32)])
            P_o = np.clip(C_o[:, :-1] - C_o[:, 1:], 1e-6, None); P_o /= P_o.sum(1, keepdims=True)
            ord_map[(sd, sg)] = np.where(ok, (P_o * ar_ord).sum(1), np.nan)

            if sg == 0:
                m_gap = np.where(ok, (sums_gap[sd, sg] / cs[:, None]).mean(1), np.nan)
                m_t1  = np.where(ok, (sums_top1[sd, sg] / cs[:, None]).mean(1), np.nan)
                m_ent = np.where(ok, sums_ent[sd, sg] / cs, np.nan)
                blks.append(np.stack([m_gap, m_t1, m_ent], axis=1).astype(np.float32))
                nms += [f"b3_{sd_nm}_all_gapmu", f"b3_{sd_nm}_all_t1mu", f"b3_{sd_nm}_all_ent"]

        blks.append(np.stack([
            e3_map[(sd, 0)], e3_map[(sd, 1)], e3_map[(sd, 2)], e3_map[(sd, 3)],
            ord_map[(sd, 0)], ord_map[(sd, 1)], ord_map[(sd, 2)], ord_map[(sd, 3)],
            e3_map[(sd, 2)] - e3_map[(sd, 1)],
            e3_map[(sd, 3)] - e3_map[(sd, 2)],
            e3_map[(sd, 3)] - e3_map[(sd, 1)],
        ], axis=1).astype(np.float32))
        nms += [f"b3_{sd_nm}_{sg_nm}_e3" for sg_nm in ("all", "op", "mid", "end")]
        nms += [f"b3_{sd_nm}_{sg_nm}_ord" for sg_nm in ("all", "op", "mid", "end")]
        nms += [f"b3_{sd_nm}_d_mid_op", f"b3_{sd_nm}_d_end_mid", f"b3_{sd_nm}_d_end_op"]

        if sd == 0:
            own_b += blks; own_n += nms
        else:
            opp_b += blks; opp_n += nms

    both0 = (cnts[0, 0] > 0) & (cnts[1, 0] > 0)
    mo = np.where(both0[:, None], lp_all[0], 0.0)
    mp = np.where(both0[:, None], lp_all[1], 0.0)
    cos0 = np.where(both0, (mo * mp).sum(1) / np.maximum(np.sqrt((mo * mo).sum(1)) * np.sqrt((mp * mp).sum(1)), 1e-6), np.nan)
    mat_b = np.stack([
        e3_map[(1, 0)] - e3_map[(0, 0)],
        ord_map[(1, 0)] - ord_map[(0, 0)],
        cos0,
        e3_map[(1, 1)] - e3_map[(0, 1)],
        e3_map[(1, 2)] - e3_map[(0, 2)],
        e3_map[(1, 3)] - e3_map[(0, 3)],
    ], axis=1).astype(np.float32)
    mat_n = ["b3_diff_all_e3", "b3_diff_all_ord", "b3_cos_all", "b3_diff_op_e3", "b3_diff_mid_e3", "b3_diff_end_e3"]
    return np.hstack(own_b).astype(np.float32), np.hstack(opp_b).astype(np.float32), mat_b, own_n, opp_n, mat_n


b3r_o_tr, b3r_p_tr, b3r_m_tr, b3r_on, b3r_pn, b3r_mn = build_refined_b3_features(
    b3_sub["sums_lp"], b3_sub["sums_gap"], b3_sub["sums_top1"], b3_sub["sums_ord"], b3_sub["sums_ent"], b3_sub["cnts"], b3_1m_sub_lp,
)
b3r_o_te, b3r_p_te, b3r_m_te, _, _, _ = build_refined_b3_features(
    b3_te["sums_lp"], b3_te["sums_gap"], b3_te["sums_top1"], b3_te["sums_ord"], b3_te["sums_ent"], b3_te["cnts"], b3_1m_te_lp,
)
assert b3r_o_tr.shape[1] == 35 and b3r_p_tr.shape[1] == 24 and b3r_m_tr.shape[1] == 6
log(f"精煉 B3 逐盤特徵就緒：own={b3r_o_tr.shape[1]}, opp={b3r_p_tr.shape[1]}, mat={b3r_m_tr.shape[1]} (合計 {35+24+6} 欄)")
del b3_sub, b3_te


def build_b45_pergame(Z_cur, test=False):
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

    bo = b3r_o_te if test else b3r_o_tr
    bp = b3r_p_te if test else b3r_p_tr
    bm = b3r_m_te if test else b3r_m_tr
    own_b.append(bo); own_n += b3r_on
    opp_b.append(bp); opp_n += b3r_pn
    mat_b.append(bm); mat_n += b3r_mn

    wr_ = wr_te if test else wr_tr; sl_ = sl_te if test else sl_tr
    hd_ = (hd_te if test else hd_tr).astype(np.float32); isb_ = (isb_te if test else isb_tr).astype(np.float32)
    hs_sgn = (2.0 * isb_ - 1.0) * hd_
    b3_1m_e_v = bo[:, 10]
    b3_o_e3_v = bo[:, 24]
    b3_p_e3_v = bp[:, 13]

    wr_c = wr_ - 0.5; sl_c = np.tanh(sl_ / 20.0)
    opp_strs = [fth_ep, fto_ep, se_opp[0], se_opp[1], f96[:, 58], f48[:, 12], b3_p_e3_v]
    own_strs = [fth_eo, se_own[0], f96[:, 10], f48[:, 0], b3_o_e3_v, b3_1m_e_v]
    inter, inter_n = [], []
    for rnm, rval in [("wr", wr_c), ("sl", sl_c)]:
        for oi, ov in enumerate(opp_strs):
            inter.append(ov * rval); inter_n.append(f"int_opp{oi}_{rnm}")
        for oi, ov in enumerate(own_strs):
            inter.append(ov * rval); inter_n.append(f"int_own{oi}_{rnm}")
    inter += [
        hs_sgn, wr_c * hs_sgn, fth_ep - fth_eo, fto_ep - fth_eo,
        f96[:, 58] - f96[:, 10], f48[:, 12] - f48[:, 0], b3_p_e3_v - b3_o_e3_v,
        wr_c * (f48[:, 12] - f48[:, 0]), sl_c * (f48[:, 12] - f48[:, 0]),
        wr_c * (b3_p_e3_v - b3_o_e3_v),
        np.where(hd_ == 1, 1.0, 0.0), np.where(hd_ >= 2, 1.0, 0.0),
    ]
    inter_n += [
        "hs_sgn", "wr_hs_sgn", "diff_fth", "diff_fto",
        "diff_fa", "diff_fa3", "diff_b3_e3", "wr_diff_fa3", "sl_diff_fa3", "wr_diff_b3_e3",
        "is_hd1", "is_hd2",
    ]
    for oi, ov in enumerate(opp_strs):
        inter.append(ov * hs_sgn); inter_n.append(f"int_opp{oi}_hs")
    mat_b.append(np.stack(inter, 1)); mat_n += inter_n

    return np.hstack(own_b).astype(np.float32), np.hstack(opp_b).astype(np.float32), np.hstack(mat_b).astype(np.float32), own_n, opp_n, mat_n


# 載入 BQ_v3 與精煉 qmw_b3 建立零洩漏題目背景 BQ_v5 (~74欄)
z310_b = load_npz(B310_BAYES_NPZ)
BQ_v3_tr = z310_b["BQ_v3_tr"].astype(np.float32)
BQ_v3_te = z310_b["BQ_v3_te"].astype(np.float32)
qmw_fa_tr = z310_b["qmw_tr"].astype(np.float32)
qmw_fa_te = z310_b["qmw_te"].astype(np.float32)
qmw_fa_cols = [str(c) for c in z310_b["qmw_cols"]]
del z310_b

z410_b = load_npz(B410_BAYES_NPZ)
qmw410_tr = z410_b["qmw_tr"].astype(np.float32)
qmw410_te = z410_b["qmw_te"].astype(np.float32)
qmw410_cols = [str(c) for c in z410_b["qmw_cols"]]
del z410_b

qmw_b3_pick_names = (
    [f"qmw_b3_own_lp{r}" for r in range(NR)]
    + [f"qmw_b3_opp_lp{r}" for r in range(NR)]
    + ["qmw_b3_own_e20", "qmw_b3_opp_e20", "qmw_b3_diff_all", "qmw_b3_own_cnt", "qmw_b3_opp_cnt"]
)
qmw_b3_pick_idx = [qmw410_cols.index(nm) for nm in qmw_b3_pick_names]
BQ_v5_tr = np.hstack([BQ_v3_tr, qmw410_tr[:, qmw_b3_pick_idx]]).astype(np.float32)
BQ_v5_te = np.hstack([BQ_v3_te, qmw410_te[:, qmw_b3_pick_idx]]).astype(np.float32)
log(f"BQ_v5 零洩漏題目背景就緒：{BQ_v5_tr.shape[1]} 欄 (BQ_v3={BQ_v3_tr.shape[1]} + B3精煉={len(qmw_b3_pick_idx)})")


# =============================================================================
# Step 2 (B452): 強化版 6 異質 GPU-Resident MIL × 3 資料 × 3 種子 = 54 模型 (+ Weight EMA)
# =============================================================================
log("\n" + "=" * 76)
log("Step 2 (B452): 訓練 54 個強化 GPU-Resident MIL (精煉特徵 + 寬網路/Self-Attn/AttnPool/雙頭CE + EMA)...")

B452_ARCHS = [
    "DualStreamWide_B5",
    "SetAttnDualMIL_B5",
    "GatedAttnPoolMIL_B5",
    "DualHeadOrdCE_B5",
    "ResFusedWide_B5",
    "MoveWeightedHD01_B5",
]
B452_EPOCHS = {a: (2 if a == "MoveWeightedHD01_B5" else 3) for a in B452_ARCHS}


class B5MILNet(nn.Module):
    def __init__(self, arch, d_all, idx_own, idx_opp, d_pa, d_bq):
        super().__init__()
        self.arch = arch
        self.register_buffer("idx_own", torch.tensor(idx_own, dtype=torch.long))
        self.register_buffer("idx_opp", torch.tensor(idx_opp, dtype=torch.long))
        self.bq_bot = nn.Sequential(nn.Dropout(0.10), nn.Linear(d_bq, 48), nn.GELU())
        cdim = d_pa + 48

        if arch == "DualStreamWide_B5":
            h = 128
            self.enc_own = nn.Sequential(nn.Dropout(0.15), nn.Linear(len(idx_own), 256), nn.GELU(), nn.Dropout(0.30), nn.Linear(256, h), nn.GELU())
            self.enc_opp = nn.Sequential(nn.Dropout(0.15), nn.Linear(len(idx_opp), 256), nn.GELU(), nn.Dropout(0.30), nn.Linear(256, h), nn.GELU())
            self.head = nn.Sequential(nn.Linear((h * 2) * 3 + cdim, 320), nn.GELU(), nn.Dropout(0.30), nn.Linear(320, NR - 1))
        elif arch == "SetAttnDualMIL_B5":
            h = 112
            d_m = h * 2  # 224 = 4 * 56
            self.enc_own = nn.Sequential(nn.Dropout(0.15), nn.Linear(len(idx_own), 224), nn.GELU(), nn.Dropout(0.30), nn.Linear(224, h), nn.GELU())
            self.enc_opp = nn.Sequential(nn.Dropout(0.15), nn.Linear(len(idx_opp), 224), nn.GELU(), nn.Dropout(0.30), nn.Linear(224, h), nn.GELU())
            self.ln_attn = nn.LayerNorm(d_m)
            self.qkv = nn.Linear(d_m, d_m * 3)
            self.proj_attn = nn.Linear(d_m, d_m)
            self.drop_attn = nn.Dropout(0.15)
            self.head = nn.Sequential(nn.Linear(d_m * 3 + cdim, 320), nn.GELU(), nn.Dropout(0.30), nn.Linear(320, NR - 1))
        elif arch == "GatedAttnPoolMIL_B5":
            h = 128
            d_m = h * 2
            self.enc_own = nn.Sequential(nn.Dropout(0.15), nn.Linear(len(idx_own), 256), nn.GELU(), nn.Dropout(0.30), nn.Linear(256, h), nn.GELU())
            self.enc_opp = nn.Sequential(nn.Dropout(0.15), nn.Linear(len(idx_opp), 256), nn.GELU(), nn.Dropout(0.30), nn.Linear(256, h), nn.GELU())
            self.go = nn.Linear(h, h); self.gp = nn.Linear(h, h)
            self.attn_pool = nn.Sequential(nn.Linear(d_m, 64), nn.Tanh(), nn.Linear(64, 2))
            self.head = nn.Sequential(nn.Linear(d_m * 5 + cdim, 320), nn.GELU(), nn.Dropout(0.30), nn.Linear(320, NR - 1))
        elif arch == "DualHeadOrdCE_B5":
            h = 128
            self.enc_own = nn.Sequential(nn.Dropout(0.15), nn.Linear(len(idx_own), 256), nn.GELU(), nn.Dropout(0.30), nn.Linear(256, h), nn.GELU())
            self.enc_opp = nn.Sequential(nn.Dropout(0.15), nn.Linear(len(idx_opp), 256), nn.GELU(), nn.Dropout(0.30), nn.Linear(256, h), nn.GELU())
            self.fg = nn.Linear(h, h); self.fb = nn.Linear(h, h)
            self.trunk = nn.Sequential(nn.Linear((h * 2) * 2 + cdim, 320), nn.GELU(), nn.Dropout(0.30))
            self.head_ord = nn.Linear(320, NR - 1)
            self.head_ce  = nn.Linear(320, NR)
        elif arch == "ResFusedWide_B5":
            self.proj = nn.Linear(d_all, 160)
            self.enc = nn.Sequential(nn.Dropout(0.15), nn.Linear(d_all, 320), nn.LayerNorm(320), nn.GELU(), nn.Dropout(0.30), nn.Linear(320, 160))
            self.head = nn.Sequential(nn.Linear(160 * 3 + cdim, 320), nn.GELU(), nn.Dropout(0.30), nn.Linear(320, NR - 1))
        else:  # MoveWeightedHD01_B5
            self.enc = nn.Sequential(nn.Dropout(0.15), nn.Linear(d_all, 320), nn.GELU(), nn.Dropout(0.30), nn.Linear(320, 160), nn.GELU())
            self.head = nn.Sequential(nn.Linear(160 * 3 + cdim, 320), nn.GELU(), nn.Dropout(0.30), nn.Linear(320, NR - 1))

    def pool_ms(self, h, M):
        hf = h.float(); mf = M.unsqueeze(-1).float(); cnt = mf.sum(1).clamp(min=1.0)
        mu = (hf * mf).sum(1) / cnt
        sd = (((hf - mu.unsqueeze(1)) ** 2) * mf).sum(1).div(cnt).clamp(min=1e-6).sqrt()
        return mu, sd

    def trim_pool(self, h, M, mu):
        hf = h.float(); mf = M.unsqueeze(-1).bool(); cnt = mf.sum(1)
        h_min = hf.masked_fill(~mf, 1e9).min(1).values
        h_max = hf.masked_fill(~mf, -1e9).max(1).values
        mu_tr = ((hf * mf.float()).sum(1) - h_min - h_max) / (cnt.float() - 2.0).clamp(min=1.0)
        return torch.where(cnt >= 5, mu_tr, mu)

    def forward(self, X, Mw, M, Cpa, Cbq):
        cx = torch.cat([Cpa.float(), self.bq_bot(Cbq.float())], dim=1)
        if self.arch == "DualStreamWide_B5":
            h = torch.cat([self.enc_own(X.index_select(2, self.idx_own)), self.enc_opp(X.index_select(2, self.idx_opp))], dim=-1)
            mu, sd = self.pool_ms(h, M)
            wm = (Mw.float() * M.float()).unsqueeze(-1)
            mu_w = (h.float() * wm).sum(1) / wm.sum(1).clamp(min=1e-6)
            return self.head(torch.cat([mu, sd, mu_w, cx], dim=1))
        elif self.arch == "SetAttnDualMIL_B5":
            B, G, _ = X.shape
            hs = torch.cat([self.enc_own(X.index_select(2, self.idx_own)), self.enc_opp(X.index_select(2, self.idx_opp))], dim=-1)
            zn = self.ln_attn(hs).float()
            qkv = self.qkv(zn).view(B, G, 3, 4, 56).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            att = (q @ k.transpose(-2, -1)) * (56.0 ** -0.5)
            att = F.softmax(att.masked_fill((~M).unsqueeze(1).unsqueeze(2), -1e4), dim=-1)
            out_att = (self.drop_attn(att) @ v).transpose(1, 2).contiguous().view(B, G, 224)
            hs2 = (hs.float() + self.proj_attn(out_att)) * M.unsqueeze(-1).float()
            mu, sd = self.pool_ms(hs2, M)
            wm = (Mw.float() * M.float()).unsqueeze(-1)
            mu_w = (hs2 * wm).sum(1) / wm.sum(1).clamp(min=1e-6)
            return self.head(torch.cat([mu, sd, mu_w, cx], dim=1))
        elif self.arch == "GatedAttnPoolMIL_B5":
            B, G, _ = X.shape
            ho = self.enc_own(X.index_select(2, self.idx_own))
            hp = self.enc_opp(X.index_select(2, self.idx_opp))
            hc = torch.cat([ho * torch.sigmoid(self.go(hp)), hp * torch.sigmoid(self.gp(ho))], dim=-1).float()
            mu, sd = self.pool_ms(hc, M)
            mu_tr = self.trim_pool(hc, M, mu)
            a_lg = self.attn_pool(hc).masked_fill(~M.unsqueeze(-1), -1e4)
            a_w = F.softmax(a_lg, dim=1)
            mu_attn = torch.einsum("bgk,bgd->bkd", a_w, hc).reshape(B, 2 * hc.shape[-1])
            return self.head(torch.cat([mu, sd, mu_tr, mu_attn, cx], dim=1))
        elif self.arch == "DualHeadOrdCE_B5":
            ho = self.enc_own(X.index_select(2, self.idx_own))
            hp = self.enc_opp(X.index_select(2, self.idx_opp))
            ho = ho * (1.0 + 0.5 * torch.tanh(self.fg(hp))) + 0.5 * self.fb(hp)
            mu, sd = self.pool_ms(torch.cat([ho, hp], dim=-1), M)
            ht = self.trunk(torch.cat([mu, sd, cx], dim=1))
            return self.head_ord(ht), self.head_ce(ht)
        elif self.arch == "ResFusedWide_B5":
            h = F.gelu(self.enc(X) + self.proj(X))
            mu, sd = self.pool_ms(h, M)
            mu_tr = self.trim_pool(h, M, mu)
            return self.head(torch.cat([mu, sd, mu_tr, cx], dim=1))
        else:
            h = self.enc(X)
            mu, sd = self.pool_ms(h, M)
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


if os.path.exists(B452_NPZ):
    log(f"偵測到既有 B452 快取：{B452_NPZ}")
    z452 = load_npz(B452_NPZ)
    oof_b452_avg = z452["oof"].astype(np.float32); P_b452_avg = z452["P"].astype(np.float32)
    oof_b452_archs = {a: z452[f"oof_{a}"].astype(np.float32) for a in B452_ARCHS}
    P_b452_archs   = {a: z452[f"P_{a}"].astype(np.float32)   for a in B452_ARCHS}
    eval_full(oof_b452_avg, y, nq, hd2_q_tr, label="B452 Cached 54-MIL")
    del z452
else:
    oof_b452_archs = {a: np.zeros((N_Q, NR), dtype=np.float32) for a in B452_ARCHS}
    P_b452_archs   = {a: np.zeros((N_QT, NR), dtype=np.float32) for a in B452_ARCHS}
    thr_g = torch.arange(NR - 1, device=DEV)
    y_g = torch.from_numpy(y).to(DEV)
    w_hd40_g = torch.from_numpy(np.where(hd2_q_tr, 0.40, 1.0).astype(np.float32)).to(DEV)
    w_hd35_g = torch.from_numpy(np.where(hd2_q_tr, 0.35, 1.0).astype(np.float32)).to(DEV)

    z_b3sub = load_npz(B3_SUBSET_NPZ)
    z_b3te  = load_npz(B3_TEST_NPZ)
    mv_tr = np.log1p(fa_cnts_v30[0, 0] + fa_cnts_v30[1, 0] + z_b3sub["cnts"][0, 0] + z_b3sub["cnts"][1, 0]).astype(np.float32)
    mv_mean = max(float(mv_tr.mean()), 1e-6)
    mv_tr = np.clip(mv_tr / mv_mean, 0.10, 3.0).astype(np.float16)
    mv_te = np.log1p(fa_cnts_te[0, 0] + fa_cnts_te[1, 0] + z_b3te["cnts"][0, 0] + z_b3te["cnts"][1, 0]).astype(np.float32)
    mv_te = np.clip(mv_te / mv_mean, 0.10, 3.0).astype(np.float16)
    Mw_tr_d = torch.from_numpy(np.concatenate([mv_tr, np.zeros(1, np.float16)])).to(DEV)
    Mw_te_d = torch.from_numpy(np.concatenate([mv_te, np.zeros(1, np.float16)])).to(DEV)
    del z_b3sub, z_b3te

    mbq, sbq = fit_norm(BQ_v5_tr)
    Cbq_d = torch.from_numpy(apply_norm_f32(BQ_v5_tr, mbq, sbq, clip=8.0)).to(DEV)
    Ctbq_d = torch.from_numpy(apply_norm_f32(BQ_v5_te, mbq, sbq, clip=8.0)).to(DEV)

    for dtag, dpath in [("v30", PG_V30), ("v31", PG_V31), ("v40", PG_V40)]:
        need_a = [a for a in B452_ARCHS if not os.path.exists(os.path.join(B452_PARTS_DIR, f"{dtag}_{a}.npz"))]
        if not need_a:
            for arch in B452_ARCHS:
                pz = load_npz(os.path.join(B452_PARTS_DIR, f"{dtag}_{arch}.npz"))
                oof_b452_archs[arch] += pz["oof"].astype(np.float32) / 3.0
                P_b452_archs[arch]   += pz["P"].astype(np.float32) / 3.0
                log(f"  [B452 載入分片] {dtag}_{arch}: eq4={eq4(pz['oof'], y, nq)[0]:.4f}")
            continue

        Z_cur = Z30 if dtag == "v30" else load_npz(dpath)
        assert (Z_cur["y"].astype(np.int64) == y).all() and (Z_cur["cvf"].astype(np.int64) == cvf).all()
        assert Z_cur["FTH"].shape == Z30["FTH"].shape and np.allclose(Z_cur["FTH"], Z30["FTH"], atol=1e-5, equal_nan=True)

        Xo_c, Xp_c, Xm_c, _, _, _    = build_b45_pergame(Z_cur, test=False)
        Xo_ct, Xp_ct, Xm_ct, _, _, _ = build_b45_pergame(Z_cur, test=True)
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

        log(f"  [B452 {dtag}] D={D_mil} (Own={len(idx_own)}, OppMat={len(idx_opp)}, PA={Cpa_d.shape[1]}, BQ_v5={Cbq_d.shape[1]})...")
        for arch in B452_ARCHS:
            part_a = os.path.join(B452_PARTS_DIR, f"{dtag}_{arch}.npz")
            if os.path.exists(part_a):
                pz = load_npz(part_a)
                oof_b452_archs[arch] += pz["oof"].astype(np.float32) / 3.0
                P_b452_archs[arch]   += pz["P"].astype(np.float32) / 3.0
                log(f"  [B452 載入分片] {dtag}_{arch}: eq4={eq4(pz['oof'], y, nq)[0]:.4f}")
                continue

            ep_cnt = B452_EPOCHS[arch]
            oofs_sd, Ps_sd = [], []
            is_dual_head = (arch == "DualHeadOrdCE_B5")
            w_sample = w_hd40_g if arch == "ResFusedWide_B5" else (w_hd35_g if arch == "MoveWeightedHD01_B5" else None)

            for sd in MIL_SEEDS_B5:
                OOF_s = np.zeros((N_Q, NR), dtype=np.float32)
                PT_s  = np.zeros((N_QT, NR), dtype=np.float32)
                for k in range(5):
                    torch.manual_seed(sd * 100 + k + sum(ord(c) for c in arch))
                    rng_b = np.random.default_rng(sd * 100 + k)
                    tr = np.where(cvf != k)[0]; va = np.where(cvf == k)[0]
                    model = B5MILNet(arch, D_mil, idx_own, idx_opp, Cpa_d.shape[1], Cbq_d.shape[1]).to(DEV)
                    opt = torch.optim.AdamW(model.parameters(), lr=MIL_LR, weight_decay=MIL_WD)
                    steps_per_ep = math.ceil(len(tr) / MIL_BATCH)
                    tot_steps = ep_cnt * steps_per_ep
                    ema_start = int(0.40 * tot_steps)
                    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=MIL_MAX_LR, total_steps=tot_steps, pct_start=0.15)
                    scaler = torch.amp.GradScaler("cuda")

                    params_list = [p for p in model.parameters() if p.requires_grad]
                    ema_buf = [p.detach().clone() for p in params_list]
                    ema_active = False
                    g_step = 0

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
                                out_m = model(X, Mw_tr_d[It], keep, Cpa_d[bi], Cbq_d[bi])
                                if is_dual_head:
                                    lg_ord, lg_ce = out_m[0].float(), out_m[1].float()
                                    loss = F.binary_cross_entropy_with_logits(lg_ord, T) + 0.25 * F.cross_entropy(lg_ce, y_g[bi])
                                else:
                                    lg = out_m.float()
                                    if w_sample is not None:
                                        loss = (F.binary_cross_entropy_with_logits(lg, T, reduction="none").mean(1) * w_sample[bi]).mean()
                                    else:
                                        loss = F.binary_cross_entropy_with_logits(lg, T)

                            opt.zero_grad(set_to_none=True)
                            scaler.scale(loss).backward()
                            scaler.unscale_(opt)
                            torch.nn.utils.clip_grad_norm_(params_list, 2.0)
                            scaler.step(opt); scaler.update(); sch.step()

                            if g_step == ema_start:
                                with torch.no_grad():
                                    for ep_t, p_t in zip(ema_buf, params_list):
                                        ep_t.copy_(p_t.detach())
                                ema_active = True
                            elif g_step > ema_start:
                                with torch.no_grad():
                                    torch._foreach_mul_(ema_buf, EMA_DECAY)
                                    torch._foreach_add_(ema_buf, [p.detach() for p in params_list], alpha=1.0 - EMA_DECAY)
                            g_step += 1

                    # 套用 Weight EMA 推論
                    if ema_active:
                        with torch.no_grad():
                            for p_t, ep_t in zip(params_list, ema_buf):
                                p_t.copy_(ep_t)

                    model.eval()
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                        va_d = torch.from_numpy(va).to(DEV)
                        out_v = []
                        for s in range(0, len(va_d), 4096):
                            bi = va_d[s:s + 4096]; It = QI_d[bi]
                            om = model(Gd[It].float(), Mw_tr_d[It], It != (len(Gd) - 1), Cpa_d[bi], Cbq_d[bi])
                            if is_dual_head:
                                po_ = cum_to_probs(torch.sigmoid(om[0].float()).cpu().numpy())
                                pc_ = torch.softmax(om[1].float(), dim=-1).cpu().numpy()
                                out_v.append((0.55 * po_ + 0.45 * pc_).astype(np.float32))
                            else:
                                out_v.append(cum_to_probs(torch.sigmoid(om.float()).cpu().numpy()))
                        OOF_s[va] = np.vstack(out_v)

                        out_t = []
                        for s in range(0, N_QT, 4096):
                            It = TI_d[s:s + 4096]
                            om = model(Gtd[It].float(), Mw_te_d[It], It != (len(Gtd) - 1), Ctpa_d[s:s + 4096], Ctbq_d[s:s + 4096])
                            if is_dual_head:
                                po_ = cum_to_probs(torch.sigmoid(om[0].float()).cpu().numpy())
                                pc_ = torch.softmax(om[1].float(), dim=-1).cpu().numpy()
                                out_t.append((0.55 * po_ + 0.45 * pc_).astype(np.float32))
                            else:
                                out_t.append(cum_to_probs(torch.sigmoid(om.float()).cpu().numpy()))
                        PT_s += np.vstack(out_t) / 5.0

                    del model, opt, sch, ema_buf, params_list

                oofs_sd.append(OOF_s); Ps_sd.append(PT_s)
                log(f"    B452 [{dtag}_{arch}_s{sd}] eq4={eq4(OOF_s, y, nq)[0]:.4f}")

            oof_a = np.mean(oofs_sd, axis=0).astype(np.float32)
            P_a   = np.mean(Ps_sd, axis=0).astype(np.float32)
            save_npz_atomic(part_a, oof=oof_a, P=P_a)
            oof_b452_archs[arch] += oof_a / 3.0
            P_b452_archs[arch]   += P_a / 3.0
            eval_full(oof_a, y, nq, hd2_q_tr, label=f"B452 {dtag}_{arch}")

        del Gd, Gtd, QI_d, TI_d, Cpa_d, Ctpa_d
        if dtag != "v30":
            del Z_cur
        gc.collect(); torch.cuda.empty_cache()

    del Mw_tr_d, Mw_te_d, Cbq_d, Ctbq_d, y_g, thr_g, w_hd40_g, w_hd35_g
    for arch in B452_ARCHS:
        eval_full(oof_b452_archs[arch], y, nq, hd2_q_tr, label=f"B452 {arch}")
    oof_b452_avg = np.mean([oof_b452_archs[a] for a in B452_ARCHS], axis=0).astype(np.float32)
    P_b452_avg   = np.mean([P_b452_archs[a]   for a in B452_ARCHS], axis=0).astype(np.float32)
    eval_full(oof_b452_avg, y, nq, hd2_q_tr, label="B452 ALL 54-MIL AVG")
    save_npz_atomic(B452_NPZ, oof=oof_b452_avg, P=P_b452_avg,
                    **{f"oof_{a}": oof_b452_archs[a] for a in B452_ARCHS},
                    **{f"P_{a}": P_b452_archs[a] for a in B452_ARCHS},
                    y=y, n=nq, cvf=cvf, question_id=qid)

gc.collect(); torch.cuda.empty_cache()


# =============================================================================
# Step 3 (B453): 顯式零截斷題目級特徵矩陣 + 7 家族 GBDT (含 HD<=1 加權與零洩漏 HGB)
# =============================================================================
log("\n" + "=" * 76)
log("Step 3 (B453): 零截斷特徵選擇 + q50(中位數) + 7 家族 GBDT...")

B453_FAMILIES = [
    "CB_Multi_d6",
    "CB_Multi_d8",
    "CB_Multi_d7_HD01",
    "CB_Ord_d6",
    "CB_Ord_d8",
    "CB_Ord_d7_HD01",
    "HGB_Multi",
]


def fast_question_stats_b5(flat_idx, off_idx, n_q, mat_list, sum_scalars):
    """極速純向量化題內 mean / std + 標量組 q25 / q50(中位數) / q75 / trimmed_mean。"""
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

        q25 = get_q(0.25); q50 = get_q(0.50); q75 = get_q(0.75)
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


if os.path.exists(B453_NPZ):
    log(f"偵測到既有 B453 快取：{B453_NPZ}")
    z453 = load_npz(B453_NPZ)
    oof_b453_avg = z453["oof"].astype(np.float32); P_b453_avg = z453["P"].astype(np.float32)
    oof_b453 = {k: z453[f"oof_{k}"].astype(np.float32) for k in B453_FAMILIES}
    P_b453   = {k: z453[f"P_{k}"].astype(np.float32)   for k in B453_FAMILIES}
    eval_full(oof_b453_avg, y, nq, hd2_q_tr, label="B453 Cached 7-Family")
    del z453
else:
    z310_b = load_npz(B310_BAYES_NPZ); z310_p = load_npz(B310_PG_NPZ)
    oof_b310 = z310_b["oof"].astype(np.float32); P_b310 = z310_b["P"].astype(np.float32)
    cb310_j, cb310_jt = z310_p["cb_jnt_oof"].astype(np.float32), z310_p["cb_jnt_te"].astype(np.float32)
    del z310_b, z310_p

    z410_b = load_npz(B410_BAYES_NPZ); z410_p = load_npz(B410_PG_NPZ)
    oof_b410 = z410_b["oof"].astype(np.float32); P_b410 = z410_b["P"].astype(np.float32)
    cb410_o, cb410_p, cb410_j   = z410_p["cb_own_oof"].astype(np.float32), z410_p["cb_opp_oof"].astype(np.float32), z410_p["cb_jnt_oof"].astype(np.float32)
    cb410_ot, cb410_pt, cb410_jt = z410_p["cb_own_te"].astype(np.float32),  z410_p["cb_opp_te"].astype(np.float32),  z410_p["cb_jnt_te"].astype(np.float32)
    del z410_b, z410_p

    Z31 = load_npz(PG_V31); Z40 = load_npz(PG_V40)
    Xo30, Xp30, Xm30, no30, np30, nm30 = build_b45_pergame(Z30, test=False)
    Xo30_t, Xp30_t, Xm30_t, _, _, _    = build_b45_pergame(Z30, test=True)

    # 顯式無截斷分源精選
    fa96_keep_idx = list(range(12)) + [22, 23, 34, 35, 46, 47]
    fa96_o_keep = {f"fa96_o_{k}" for k in fa96_keep_idx}
    fa96_p_keep = {f"fa96_p_{k}" for k in fa96_keep_idx}
    dhs_own_set, dhs_opp_set, dhs_mat_set = set(dhs_own_cols), set(dhs_opp_cols), set(dhs_mat_cols)

    sel_o_groups = {
        "kg_t_":     [i for i, c in enumerate(no30) if c.startswith("kg_t_")],
        "hs_":       [i for i, c in enumerate(no30) if c.startswith("hs_")],
        "se_own":    [i for i, c in enumerate(no30) if c.startswith("se_own_")],
        "fth_own":   [i for i, c in enumerate(no30) if c.startswith("fth_own") or c == "fth_eown"],
        "fa96_o":    [i for i, c in enumerate(no30) if c in fa96_o_keep],
        "faB_own":   [i for i, c in enumerate(no30) if c.startswith("faB_own")],
        "dhs_o":     [i for i, c in enumerate(no30) if c in dhs_own_set],
        "b3_own":    [i for i, c in enumerate(no30) if c.startswith("b3_own_") or c == "b3_1m_e"],
    }
    sel_p_groups = {
        "kg_o_":     [i for i, c in enumerate(np30) if c.startswith("kg_o_")],
        "hso_":      [i for i, c in enumerate(np30) if c.startswith("hso_")],
        "se_opp":    [i for i, c in enumerate(np30) if c.startswith("se_opp_")],
        "fth_fto":   [i for i, c in enumerate(np30) if c.startswith("fth_opp") or c.startswith("fto_opp") or c in ("fth_eopp", "fto_eopp")],
        "fa96_p":    [i for i, c in enumerate(np30) if c in fa96_p_keep],
        "faB_opp":   [i for i, c in enumerate(np30) if c.startswith("faB_opp")],
        "dhs_p":     [i for i, c in enumerate(np30) if c in dhs_opp_set],
        "b3_opp":    [i for i, c in enumerate(np30) if c.startswith("b3_opp_")],
    }
    m_exact = {"hs_sgn", "wr_hs_sgn", "is_hd1", "is_hd2", "kg_final_wr_t", "kg_final_sl_t", "wr_diff_fa3", "sl_diff_fa3", "wr_diff_b3_e3"}
    sel_m_groups = {
        "faB_m":     [i for i, c in enumerate(nm30) if c.startswith("faB_")],
        "dhs_m":     [i for i, c in enumerate(nm30) if c in dhs_mat_set],
        "b3_m":      [i for i, c in enumerate(nm30) if c.startswith("b3_diff_") or c.startswith("b3_cos_")],
        "diff_core": [i for i, c in enumerate(nm30) if c.startswith("diff_") or c in m_exact],
        "int_opp":   [i for i, c in enumerate(nm30) if c.startswith("int_opp")],
    }

    for gname, gdict in [("sel_o", sel_o_groups), ("sel_p", sel_p_groups), ("sel_m", sel_m_groups)]:
        summary_g = {k: len(v) for k, v in gdict.items()}
        log(f"  [B453 無截斷 {gname}] 各來源欄數 = {summary_g} (合計 {sum(summary_g.values())} 欄)")
        for k, v in gdict.items():
            assert len(v) > 0, f"B453 {gname}.{k} 欄數為 0！"

    sel_o = sorted(set(i for v in sel_o_groups.values() for i in v))
    sel_p = sorted(set(i for v in sel_p_groups.values() for i in v))
    sel_m = sorted(set(i for v in sel_m_groups.values() for i in v))

    nn30_tr, nn30_te = Z30["X_v1nn"][:, 129:149].astype(np.float32), Z30["Xt_v1nn"][:, 129:149].astype(np.float32)
    nn31_tr, nn31_te = Z31["X_v1nn"][:, 129:149].astype(np.float32), Z31["Xt_v1nn"][:, 129:149].astype(np.float32)
    nn40_tr, nn40_te = Z40["X_v1nn"][:, 129:149].astype(np.float32), Z40["Xt_v1nn"][:, 129:149].astype(np.float32)

    pa30_tr = np.hstack([np.log(np.clip(Z30["PA"], 1e-6, 1.0)) / 5.0, ((Z30["PA"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pa31_tr = np.hstack([np.log(np.clip(Z31["PA"], 1e-6, 1.0)) / 5.0, ((Z31["PA"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pa40_tr = np.hstack([np.log(np.clip(Z40["PA"], 1e-6, 1.0)) / 5.0, ((Z40["PA"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pab3_tr = np.hstack([np.log(np.clip(pa_b3_tr, 1e-6, 1.0)) / 5.0, ((pa_b3_tr * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pa30_te = np.hstack([np.log(np.clip(Z30["PAt"], 1e-6, 1.0)) / 5.0, ((Z30["PAt"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pa31_te = np.hstack([np.log(np.clip(Z31["PAt"], 1e-6, 1.0)) / 5.0, ((Z31["PAt"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pa40_te = np.hstack([np.log(np.clip(Z40["PAt"], 1e-6, 1.0)) / 5.0, ((Z40["PAt"] * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    pab3_te = np.hstack([np.log(np.clip(pa_b3_te, 1e-6, 1.0)) / 5.0, ((pa_b3_te * np.arange(NR)).sum(1, keepdims=True)) / 9.0]).astype(np.float32)
    del Z31, Z40

    def sc_b5(cbo, cbp, cbj4, cbj3, lp_1m, f96, b3o, b3p, b3m, wr_, sl_, hd_, isb_):
        wrs = np.where(np.isfinite(wr_), wr_, 0.5).astype(np.float32)
        sls = np.tanh(np.where(np.isfinite(sl_), sl_, 0.0) / 20.0).astype(np.float32)
        hsg = ((2.0 * isb_ - 1.0) * hd_).astype(np.float32)
        so = expected_from_lp(cbo); sp = expected_from_lp(cbp); sj4 = expected_from_lp(cbj4)
        sj3 = expected_from_lp(cbj3); s1m = expected_from_lp(lp_1m)
        bt = sp + 0.60 * (wrs - 0.5) + 0.45 * sls - 0.55 * hsg
        return np.stack([
            sj4, so, sp, sj3, s1m, bt, f96[:, 10], f96[:, 58],
            b3o[:, 24], b3p[:, 13], b3m[:, 1], wrs, sls, hsg,
        ], axis=1).astype(np.float32)

    sc_tr = sc_b5(cb410_o, cb410_p, cb410_j, cb310_j, b3_1m_sub_lp, fa96_tr, b3r_o_tr, b3r_p_tr, b3r_m_tr, wr_tr, sl_tr, hd_tr, isb_tr)
    sc_te = sc_b5(cb410_ot, cb410_pt, cb410_jt, cb310_jt, b3_1m_te_lp, fa96_te, b3r_o_te, b3r_p_te, b3r_m_te, wr_te, sl_te, hd_te, isb_te)
    assert sc_tr.shape[1] == 14

    tr_mats = [cb310_j, cb410_o, cb410_p, cb410_j, b3_1m_sub_lp, nn30_tr, nn31_tr, nn40_tr, Xo30[:, sel_o], Xp30[:, sel_p], Xm30[:, sel_m]]
    te_mats = [cb310_jt, cb410_ot, cb410_pt, cb410_jt, b3_1m_te_lp, nn30_te, nn31_te, nn40_te, Xo30_t[:, sel_o], Xp30_t[:, sel_p], Xm30_t[:, sel_m]]
    log(f"  [B453] mat_list 逐盤維度={[m.shape[1] for m in tr_mats]} (合計 {sum(m.shape[1] for m in tr_mats)} -> 2× + 4×14 = {2*sum(m.shape[1] for m in tr_mats)+56} 題目統計欄)")

    agg_tr = fast_question_stats_b5(qf, qo, N_Q, tr_mats, sc_tr)
    agg_te = fast_question_stats_b5(tf, to, N_QT, te_mats, sc_te)
    del Xo30, Xp30, Xm30, Xo30_t, Xp30_t, Xm30_t, tr_mats, te_mats, sc_tr, sc_te
    del nn30_tr, nn31_tr, nn40_tr, nn30_te, nn31_te, nn40_te, cb310_j, cb310_jt, cb410_o, cb410_p, cb410_j, cb410_ot, cb410_pt, cb410_jt

    # 題目級精煉 qmw_b3 (排除 gap/t1r/ord 冗餘)
    qmw_b3_lean_idx = [i for i, c in enumerate(qmw410_cols) if c.startswith("qmw_b3_") and ("_gap" not in c) and ("_t1r" not in c) and ("_ord" not in c)]
    lp_b310_tr = np.log(np.clip(oof_b310, 1e-6, 1.0)) / 5.0
    lp_b410_tr = np.log(np.clip(oof_b410, 1e-6, 1.0)) / 5.0
    lp_b310_te = np.log(np.clip(P_b310, 1e-6, 1.0)) / 5.0
    lp_b410_te = np.log(np.clip(P_b410, 1e-6, 1.0)) / 5.0
    oh_tr = np.stack([(nq == k) for k in NS], axis=1).astype(np.float32)
    oh_te = np.stack([(nt == k) for k in NS], axis=1).astype(np.float32)

    X_gbdt_tr = np.nan_to_num(np.hstack([
        qmw_fa_tr, qmw410_tr[:, qmw_b3_lean_idx], lp_b310_tr, lp_b410_tr,
        pa30_tr, pa31_tr, pa40_tr, pab3_tr, oh_tr, nq[:, None].astype(np.float32),
        hd1_frac_tr[:, None], hd2_frac_tr[:, None], agg_tr,
    ]), nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32)
    X_gbdt_te = np.nan_to_num(np.hstack([
        qmw_fa_te, qmw410_te[:, qmw_b3_lean_idx], lp_b310_te, lp_b410_te,
        pa30_te, pa31_te, pa40_te, pab3_te, oh_te, nt[:, None].astype(np.float32),
        hd1_frac_te[:, None], hd2_frac_te[:, None], agg_te,
    ]), nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32)
    del agg_tr, agg_te, pa30_tr, pa31_tr, pa40_tr, pab3_tr, pa30_te, pa31_te, pa40_te, pab3_te, qmw410_tr, qmw410_te, qmw_fa_tr, qmw_fa_te
    gc.collect()
    log(f"B453 零截斷題目級 GBDT 特徵維度 = {X_gbdt_tr.shape[1]} 欄 (RAM {X_gbdt_tr.nbytes/1e9:.2f} GB)")

    pids_q = Z30["pid"].astype(str)
    f0_tr = np.where(cvf != 0)[0]
    u_f0 = np.array(sorted(set(pids_q[f0_tr])))
    val_pids = set(np.random.default_rng(SEED + 453).choice(u_f0, size=max(1, int(0.15 * len(u_f0))), replace=False))
    in_va = np.array([p in val_pids for p in pids_q[f0_tr]])
    in_tr = ~in_va
    w_q_hd01 = np.where(hd2_q_tr, 0.35, 1.0).astype(np.float32)

    fixed_iters = {}
    tune_specs = [
        ("CB_Multi_d6", 6, 0.06, 12.0, "MultiClass", False),
        ("CB_Multi_d8", 8, 0.05, 20.0, "MultiClass", False),
        ("CB_Multi_d7_HD01", 7, 0.055, 16.0, "MultiClass", True),
        ("CB_Ord_d6", 6, 0.06, 12.0, "Logloss", False),
        ("CB_Ord_d8", 8, 0.05, 16.0, "Logloss", False),
        ("CB_Ord_d7_HD01", 7, 0.055, 14.0, "Logloss", True),
    ]
    for mkey, depth, lr_cb, l2_cb, loss_fn, use_w in tune_specs:
        cb_p = CatBoostClassifier(
            iterations=1700, depth=depth, learning_rate=lr_cb, l2_leaf_reg=l2_cb,
            loss_function=loss_fn, task_type="GPU", gpu_ram_part=0.55,
            random_seed=SEED, early_stopping_rounds=90, verbose=0,
        )
        yt_ = (y[f0_tr[in_tr]] > 4).astype(int) if loss_fn == "Logloss" else y[f0_tr[in_tr]]
        yv_ = (y[f0_tr[in_va]] > 4).astype(int) if loss_fn == "Logloss" else y[f0_tr[in_va]]
        w_in = w_q_hd01[f0_tr[in_tr]] if use_w else None
        cb_p.fit(X_gbdt_tr[f0_tr[in_tr]], yt_, sample_weight=w_in, eval_set=(X_gbdt_tr[f0_tr[in_va]], yv_))
        bi_ = cb_p.get_best_iteration()
        fixed_iters[mkey] = max(300, min(1500, int((550 if bi_ is None else int(bi_)) * 1.15)))
        del cb_p
    log(f"B453 鎖定迭代次數：{fixed_iters}")

    oof_b453, P_b453 = {}, {}
    torch.cuda.empty_cache()

    for mkey in B453_FAMILIES:
        pp_f = os.path.join(B453_PARTS_DIR, f"{mkey}.npz")
        imp_ok = (mkey != "CB_Multi_d6") or all(os.path.exists(os.path.join(B453_PARTS_DIR, f"imp_fold{k}.npy")) for k in range(5))
        if os.path.exists(pp_f) and imp_ok:
            pz = load_npz(pp_f)
            oof_b453[mkey] = pz["oof"].astype(np.float32); P_b453[mkey] = pz["P"].astype(np.float32)
            eval_full(oof_b453[mkey], y, nq, hd2_q_tr, label=f"B453 {mkey} [Cache]")
            continue

        t_f = time.time()
        if mkey.startswith("CB_Multi"):
            spec = [sp for sp in tune_specs if sp[0] == mkey][0]
            _, depth, lr_cb, l2_cb, _, use_w = spec
            iters = fixed_iters[mkey]
            oof_m = np.zeros((N_Q, NR), dtype=np.float32); P_m = np.zeros((N_QT, NR), dtype=np.float32)
            for k in range(5):
                tr = (cvf != k); va = (cvf == k)
                cb = CatBoostClassifier(
                    iterations=iters, depth=depth, learning_rate=lr_cb, l2_leaf_reg=l2_cb,
                    loss_function="MultiClass", task_type="GPU", gpu_ram_part=0.55,
                    random_seed=SEED + depth * 10 + (1000 if use_w else 0) + k, verbose=0,
                )
                cb.fit(X_gbdt_tr[tr], y[tr], sample_weight=(w_q_hd01[tr] if use_w else None))
                oof_m[va] = cb.predict_proba(X_gbdt_tr[va]).astype(np.float32)
                P_m += cb.predict_proba(X_gbdt_te).astype(np.float32) / 5.0
                if mkey == "CB_Multi_d6":
                    imp_k = np.asarray(cb.get_feature_importance(), dtype=np.float32)
                    imp_p = os.path.join(B453_PARTS_DIR, f"imp_fold{k}.npy")
                    with open(imp_p + ".tmp", "wb") as f_imp:
                        np.save(f_imp, imp_k)
                    os.replace(imp_p + ".tmp", imp_p)
                del cb
        elif mkey.startswith("CB_Ord"):
            spec = [sp for sp in tune_specs if sp[0] == mkey][0]
            _, depth, lr_cb, l2_cb, _, use_w = spec
            iters = fixed_iters[mkey]
            oof_g = np.zeros((N_Q, NR - 1), dtype=np.float32); P_g = np.zeros((N_QT, NR - 1), dtype=np.float32)
            for rt in range(NR - 1):
                yr = (y > rt).astype(int)
                for k in range(5):
                    tr = (cvf != k); va = (cvf == k)
                    cb = CatBoostClassifier(
                        iterations=iters, depth=depth, learning_rate=lr_cb, l2_leaf_reg=l2_cb,
                        loss_function="Logloss", task_type="GPU", gpu_ram_part=0.55,
                        random_seed=SEED + depth * 100 + rt * 10 + (2000 if use_w else 0) + k, verbose=0,
                    )
                    cb.fit(X_gbdt_tr[tr], yr[tr], sample_weight=(w_q_hd01[tr] if use_w else None))
                    oof_g[va, rt] = cb.predict_proba(X_gbdt_tr[va])[:, 1].astype(np.float32)
                    P_g[:, rt] += cb.predict_proba(X_gbdt_te)[:, 1].astype(np.float32) / 5.0
                    del cb
            oof_m = cum_to_probs(oof_g); P_m = cum_to_probs(P_g)
        else:  # HGB_Multi (嚴格折內零洩漏 CB_Multi_d6 重要度前 320 欄)
            oof_m = np.zeros((N_Q, NR), dtype=np.float32); P_m = np.zeros((N_QT, NR), dtype=np.float32)
            for k in range(5):
                tr = (cvf != k); va = (cvf == k)
                with open(os.path.join(B453_PARTS_DIR, f"imp_fold{k}.npy"), "rb") as f_imp:
                    imp_k = np.load(f_imp)
                top320 = np.argsort(-imp_k)[:min(320, X_gbdt_tr.shape[1])]
                hgb = HistGradientBoostingClassifier(
                    max_iter=260, learning_rate=0.05, max_depth=6, max_bins=128,
                    l2_regularization=12.0, min_samples_leaf=50, random_state=SEED + k,
                )
                hgb.fit(X_gbdt_tr[tr][:, top320], y[tr])
                oof_m[va] = hgb.predict_proba(X_gbdt_tr[va][:, top320]).astype(np.float32)
                P_m += hgb.predict_proba(X_gbdt_te[:, top320]).astype(np.float32) / 5.0
                del hgb

        oof_b453[mkey] = oof_m; P_b453[mkey] = P_m
        save_npz_atomic(pp_f, oof=oof_m, P=P_m)
        eval_full(oof_m, y, nq, hd2_q_tr, label=f"B453 {mkey} ({time.time()-t_f:.0f}s)")

    oof_b453_avg = np.mean([oof_b453[m] for m in B453_FAMILIES], axis=0).astype(np.float32)
    P_b453_avg   = np.mean([P_b453[m]   for m in B453_FAMILIES], axis=0).astype(np.float32)
    eval_full(oof_b453_avg, y, nq, hd2_q_tr, label="B453 7-Family AVG")
    save_npz_atomic(B453_NPZ, oof=oof_b453_avg, P=P_b453_avg,
                    **{f"oof_{m}": oof_b453[m] for m in B453_FAMILIES},
                    **{f"P_{m}": P_b453[m] for m in B453_FAMILIES},
                    y=y, n=nq, cvf=cvf, question_id=qid)
    del X_gbdt_tr, X_gbdt_te

gc.collect(); torch.cuda.empty_cache()


# =============================================================================
# Step 4 (B454): 全原始 38+ 模型基底池校準 ＋ 4 路嚴格 5 折外層融合與定案
# =============================================================================
log("\n" + "=" * 76)
log("Step 4 (B454): 載入全部未縮放原始基底池 (Pure38 / Hybrid40) 並執行 M1/M2/M3/M4 嚴格 5 折外層融合...")

B320_ARCHS = ["DualStreamMIL_B3", "DualFiLMMIL_B3", "CrossGatedDual_B3", "ResFusedMIL_B3", "MoveWeightedE1_B3"]
B420_ARCHS = ["DualStreamMIL_B4", "DualStreamHD01_B4", "DualFiLMMIL_B4", "CrossGatedDual_B4", "ResFusedMIL_B4", "MoveWeightedE1_B4"]
OLD_GBDT   = ["CB_Ord_d6", "CB_Ord_d8", "CB_Multi_d6", "CB_Multi_d8", "HGB_Multi"]

z121 = load_npz(B121_NPZ); z130 = load_npz(B130_NPZ)
z310 = load_npz(B310_BAYES_NPZ); z320 = load_npz(B320_NPZ); z330 = load_npz(B330_NPZ)
z410 = load_npz(B410_BAYES_NPZ); z420 = load_npz(B420_NPZ); z430 = load_npz(B430_NPZ)
z300p = load_npz(B300_PURE_NPZ); z400p = load_npz(B400_PURE_NPZ); zm2 = load_npz(MILE2_REF_NPZ)

pr_b300_ref = pick(z300p["P"].astype(np.float32))
eval_full(z300p["oof"].astype(np.float32), y, nq, hd2_q_tr, label="Ref B300_Pure (LB 0.7509)")
eval_full(z400p["oof"].astype(np.float32), y, nq, hd2_q_tr, label="Ref B400_Pure (LB 0.7411)")
eval_full(zm2["oof"].astype(np.float32), y, nq, hd2_q_tr, label="Ref MILE2 (LB 0.7421)")

pure_keys = (
    [f"B452_{a}" for a in B452_ARCHS]
    + [f"B453_{m}" for m in B453_FAMILIES]
    + [f"B320_{a}" for a in B320_ARCHS]
    + [f"B330_{m}" for m in OLD_GBDT]
    + [f"B420_{a}" for a in B420_ARCHS]
    + [f"B430_{m}" for m in OLD_GBDT]
    + ["B310_Bayes", "B410_Bayes", "B121_MIL", "B130_Cat"]
)
pure_oofs = (
    [oof_b452_archs[a] for a in B452_ARCHS]
    + [oof_b453[m] for m in B453_FAMILIES]
    + [z320[f"oof_{a}"].astype(np.float32) for a in B320_ARCHS]
    + [z330[f"oof_{m}"].astype(np.float32) for m in OLD_GBDT]
    + [z420[f"oof_{a}"].astype(np.float32) for a in B420_ARCHS]
    + [z430[f"oof_{m}"].astype(np.float32) for m in OLD_GBDT]
    + [z310["oof"].astype(np.float32), z410["oof"].astype(np.float32), z121["oof"].astype(np.float32), z130["oof"].astype(np.float32)]
)
pure_tes = (
    [P_b452_archs[a] for a in B452_ARCHS]
    + [P_b453[m] for m in B453_FAMILIES]
    + [z320[f"P_{a}"].astype(np.float32) for a in B320_ARCHS]
    + [z330[f"P_{m}"].astype(np.float32) for m in OLD_GBDT]
    + [z420[f"P_{a}"].astype(np.float32) for a in B420_ARCHS]
    + [z430[f"P_{m}"].astype(np.float32) for m in OLD_GBDT]
    + [z310["P"].astype(np.float32), z410["P"].astype(np.float32), z121["P"].astype(np.float32), z130["P"].astype(np.float32)]
)
assert len(pure_keys) == 38

pure_fam_map = [
    ("B452_MIL", [oof_b452_avg], [P_b452_avg]),
    ("B453_GBDT", [oof_b453_avg], [P_b453_avg]),
    ("B320_MIL", [z320["oof"].astype(np.float32)], [z320["P"].astype(np.float32)]),
    ("B330_GBDT", [z330["oof"].astype(np.float32)], [z330["P"].astype(np.float32)]),
    ("B420_MIL", [z420["oof"].astype(np.float32)], [z420["P"].astype(np.float32)]),
    ("B430_GBDT", [z430["oof"].astype(np.float32)], [z430["P"].astype(np.float32)]),
    ("B121_B130", [0.5 * z121["oof"].astype(np.float32) + 0.5 * z130["oof"].astype(np.float32)],
                  [0.5 * z121["P"].astype(np.float32)   + 0.5 * z130["P"].astype(np.float32)]),
    ("B310_B410", [0.5 * z310["oof"].astype(np.float32) + 0.5 * z410["oof"].astype(np.float32)],
                  [0.5 * z310["P"].astype(np.float32)   + 0.5 * z410["P"].astype(np.float32)]),
]

hyb_keys = pure_keys + ["MILE2_45raw", "MILE2"]
hyb_oofs = pure_oofs + [zm2["oof_mil45"].astype(np.float32), zm2["oof"].astype(np.float32)]
hyb_tes  = pure_tes  + [zm2["P_mil45"].astype(np.float32),   zm2["P"].astype(np.float32)]

hyb_fam_map = pure_fam_map + [
    ("MILE2_45raw", [zm2["oof_mil45"].astype(np.float32)], [zm2["P_mil45"].astype(np.float32)]),
    ("MILE2",       [zm2["oof"].astype(np.float32)],       [zm2["P"].astype(np.float32)]),
]


def _pick_metric_obj(P, mask=None):
    if mask is not None:
        P_ = P[mask]; y_ = y[mask]; n_ = nq[mask]
    else:
        P_ = P; y_ = y; n_ = nq
    pr = pick(P_)
    sc = score_arr(pr, y_)
    return float(np.mean([sc[n_ == k].mean() for k in NS]))


def run_m1_global_prob_outer(M_oof_list, M_te_list, keys, reg=1e-4, tag=""):
    K = len(keys)
    Mo = np.stack([norm_probs_mat(m) for m in M_oof_list], axis=0)
    Mt = np.stack([norm_probs_mat(m) for m in M_te_list], axis=0)
    oof_out = np.zeros((N_Q, NR), dtype=np.float32)
    P_out   = np.zeros((N_QT, NR), dtype=np.float32)
    T_cands = [1.0, 1.15, 1.25, 1.35, 1.45, 1.55, 1.65, 1.80]
    w_hist, T_hist = [], []

    for k in range(5):
        va = (cvf == k); tr = (cvf != k)
        y_loc = y[tr]; A_loc = Mo[:, tr, y_loc]
        def obj_grad(theta):
            e = np.exp(theta - theta.max()); w = e / e.sum()
            pm = np.maximum(w @ A_loc, 1e-12)
            loss = -np.log(pm).mean() + reg * float(np.dot(theta, theta))
            gw = -(A_loc / pm[None, :]).mean(axis=1)
            return float(loss), (w * (gw - np.dot(w, gw)) + 2.0 * reg * theta).astype(np.float64)
        res = minimize(obj_grad, np.zeros(K, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 250, "ftol": 1e-9})
        e = np.exp(res.x - res.x.max()); w_opt = e / e.sum(); w_hist.append(w_opt)

        p_tr = np.tensordot(w_opt, Mo[:, tr, :], axes=(0, 0)).astype(np.float32)
        p_va = np.tensordot(w_opt, Mo[:, va, :], axes=(0, 0)).astype(np.float32)
        p_te = np.tensordot(w_opt, Mt, axes=(0, 0)).astype(np.float32)

        tr_01 = (~hd2_q_tr[tr])
        best_T = ( -1.0, 1.0 )
        for Tc in T_cands:
            pt = temper(p_tr, Tc) if Tc != 1.0 else p_tr
            sc_01 = float(np.mean([score_arr(pick(pt[tr_01 & (nq[tr] == g_)]), y[tr][tr_01 & (nq[tr] == g_)]).mean() for g_ in NS]))
            sc_all = float(np.mean([score_arr(pick(pt[nq[tr] == g_]), y[tr][nq[tr] == g_]).mean() for g_ in NS]))
            key_s = sc_01 + 0.05 * sc_all
            if key_s > best_T[0]:
                best_T = (key_s, Tc)
        T_star = best_T[1]; T_hist.append(T_star)
        oof_out[va] = temper(p_va, T_star) if T_star != 1.0 else p_va
        P_out += (temper(p_te, T_star) if T_star != 1.0 else p_te) / 5.0

    wm = np.mean(w_hist, axis=0)
    w_str = ", ".join(f"{keys[i]}:{wm[i]:.3f}" for i in np.argsort(-wm)[:8])
    r_m = eval_full(oof_out, y, nq, hd2_q_tr, label=f"{tag}_M1_GlobProb")
    spub = int((pick(P_out)[pub_mask] == pr_b300_ref[pub_mask]).sum())
    log(f"    [{tag} M1] Ts={T_hist} | Te_H={entropy_mean(P_out):.4f} | Pub==B300: {spub}/400 | Top=[{w_str}]")
    return dict(name=f"{tag}_M1_GlobProb", oof=oof_out, P=P_out, res=r_m, w_str=w_str)


def run_m2_precal_logp_outer(M_oof_list, M_te_list, keys, reg=1e-4, tag=""):
    K = len(keys)
    Lo_raw = [np.log(norm_probs_mat(m)) for m in M_oof_list]
    Lt_raw = [np.log(norm_probs_mat(m)) for m in M_te_list]
    oof_out = np.zeros((N_Q, NR), dtype=np.float32)
    P_out   = np.zeros((N_QT, NR), dtype=np.float32)
    T_cands = [0.90, 1.00, 1.10, 1.20, 1.35, 1.50]
    w_hist, T_hist = [], []

    for k in range(5):
        va = (cvf == k); tr = (cvf != k)
        y_loc = y[tr]; N_loc = len(y_loc); row_loc = np.arange(N_loc)
        tr_01 = (~hd2_q_tr[tr])

        # 嚴格於 cvf != k 為每個基底模型估計 1 維溫度 T_m
        L_tr_cal = np.empty((K, N_loc, NR), dtype=np.float64)
        L_va_cal = np.empty((K, int(va.sum()), NR), dtype=np.float64)
        L_te_cal = np.empty((K, N_QT, NR), dtype=np.float64)
        for m in range(K):
            lm_tr = Lo_raw[m][tr]
            def _nll_1d(T_m):
                z = lm_tr / T_m; z -= z.max(axis=1, keepdims=True)
                lse = np.log(np.exp(z).sum(axis=1))
                return float((lse - z[row_loc, y_loc]).mean())
            rs_m = minimize_scalar(_nll_1d, bounds=(0.4, 3.0), method="bounded", options={"maxiter": 25, "xatol": 1e-2})
            T_m = float(rs_m.x)
            for src_l, dst_arr in [(lm_tr, L_tr_cal[m]), (Lo_raw[m][va], L_va_cal[m]), (Lt_raw[m], L_te_cal[m])]:
                z = src_l / T_m; z -= z.max(axis=1, keepdims=True)
                dst_arr[:] = z - np.log(np.exp(z).sum(axis=1, keepdims=True))

        L_2d = np.ascontiguousarray(L_tr_cal.reshape(K, N_loc * NR))
        def obj_grad(theta):
            e = np.exp(theta - theta.max()); w = e / e.sum()
            S = (w @ L_2d).reshape(N_loc, NR)
            S -= S.max(axis=1, keepdims=True)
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
            sc_01 = float(np.mean([score_arr(pick(pt[tr_01 & (nq[tr] == g_)]), y[tr][tr_01 & (nq[tr] == g_)]).mean() for g_ in NS]))
            sc_all = float(np.mean([score_arr(pick(pt[nq[tr] == g_]), y[tr][nq[tr] == g_]).mean() for g_ in NS]))
            key_s = sc_01 + 0.05 * sc_all
            if key_s > best_T[0]:
                best_T = (key_s, Tc)
        T_star = best_T[1]; T_hist.append(T_star)
        oof_out[va] = softmax_from_lp(s_va / T_star)
        P_out += softmax_from_lp(s_te / T_star) / 5.0

    wm = np.mean(w_hist, axis=0)
    w_str = ", ".join(f"{keys[i]}:{wm[i]:.3f}" for i in np.argsort(-wm)[:8])
    r_m = eval_full(oof_out, y, nq, hd2_q_tr, label=f"{tag}_M2_PreCalLogP")
    spub = int((pick(P_out)[pub_mask] == pr_b300_ref[pub_mask]).sum())
    log(f"    [{tag} M2] Ts={T_hist} | Te_H={entropy_mean(P_out):.4f} | Pub==B300: {spub}/400 | Top=[{w_str}]")
    return dict(name=f"{tag}_M2_PreCalLogP", oof=oof_out, P=P_out, res=r_m, w_str=w_str)


def run_m3_direct_coord_ascent(fam_items, tag=""):
    """對家族聚合同源機率進行折內 1D 溫度預校準 + 直接最大化 HD<=1 eq4 座標上升 (Strict Nested 5-Fold CV)。"""
    fnames = [x[0] for x in fam_items]
    Fo_raw = [norm_probs_mat(x[1][0]) for x in fam_items]
    Ft_raw = [norm_probs_mat(x[2][0]) for x in fam_items]
    F = len(fnames)
    oof_out = np.zeros((N_Q, NR), dtype=np.float32)
    P_out   = np.zeros((N_QT, NR), dtype=np.float32)
    w_hist, cfg_hist = [], []

    for k in range(5):
        va = (cvf == k); tr = (cvf != k)
        y_tr = y[tr]; n_tr = nq[tr]; m01_tr = ~hd2_q_tr[tr]
        ns_masks_01 = [m01_tr & (n_tr == g_) for g_ in NS]
        ns_masks_all = [(n_tr == g_) for g_ in NS]

        # 折內預校準每個家族溫度，確保機率/對數機率尺度一致
        Po_tr = np.empty((F, len(y_tr), NR), dtype=np.float32)
        Po_va = np.empty((F, int(va.sum()), NR), dtype=np.float32)
        Pt_te = np.empty((F, N_QT, NR), dtype=np.float32)
        Lo_tr = np.empty_like(Po_tr); Lo_va = np.empty_like(Po_va); Lt_te = np.empty_like(Pt_te)

        row_tr = np.arange(len(y_tr))
        for j in range(F):
            lj_tr = np.log(Fo_raw[j][tr])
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
            pr = pick(P_tr)
            sc = score_arr(pr, y_tr)
            eq01 = float(np.mean([sc[mk].mean() for mk in ns_masks_01]))
            eqal = float(np.mean([sc[mk].mean() for mk in ns_masks_all]))
            return eq01 + 0.15 * eqal

        # 多起點初始化 (均勻 / 前6主幹 / 隨機 Dirichlet) + 循環座標上升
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
            if T_cur != 1.0:
                res_p = temper(res_p, T_cur)
            if div_f == 1.0:
                dst[va] = res_p.astype(np.float32)
            else:
                dst += res_p.astype(np.float32) / div_f

    wm = np.mean(w_hist, axis=0)
    w_str = ", ".join(f"{fnames[i]}:{wm[i]:.3f}" for i in np.argsort(-wm)[:8])
    r_m = eval_full(oof_out, y, nq, hd2_q_tr, label=f"{tag}_M3_CoordAsc")
    spub = int((pick(P_out)[pub_mask] == pr_b300_ref[pub_mask]).sum())
    log(f"    [{tag} M3] (alpha,T)={cfg_hist} | Te_H={entropy_mean(P_out):.4f} | Pub==B300: {spub}/400 | W=[{w_str}]")
    return dict(name=f"{tag}_M3_CoordAsc", oof=oof_out, P=P_out, res=r_m, w_str=w_str)


class ResidualMetaMLP(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(d_in, 128), nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(128, 64), nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, NR),
        )

    def forward(self, base_lp, x):
        return base_lp + 0.30 * torch.tanh(self.net(x))


def run_m4_meta_mlp_outer(fam_items, tag=""):
    """第 2 層校準殘差 Meta-MLP (嚴格 5 折外層 CV)。"""
    Fo_raw = [norm_probs_mat(x[1][0]) for x in fam_items]
    Ft_raw = [norm_probs_mat(x[2][0]) for x in fam_items]
    F_cnt = len(fam_items)
    ar = np.arange(NR, dtype=np.float32)[None, :]
    oh_tr = np.stack([(nq == k) for k in NS], axis=1).astype(np.float32)
    oh_te = np.stack([(nt == k) for k in NS], axis=1).astype(np.float32)
    ctx_tr = np.hstack([oh_tr, hd1_frac_tr[:, None], hd2_frac_tr[:, None]]).astype(np.float32)
    ctx_te = np.hstack([oh_te, hd1_frac_te[:, None], hd2_frac_te[:, None]]).astype(np.float32)

    oof_out = np.zeros((N_Q, NR), dtype=np.float32)
    P_out   = np.zeros((N_QT, NR), dtype=np.float32)
    thr_g = torch.arange(NR - 1, device=DEV)

    def _build_meta_feats(L_stack, ctx_mat):
        # L_stack: (F_cnt, N, 10)
        P_stack = np.exp(L_stack)
        base_lp = L_stack.mean(axis=0).astype(np.float32)
        base_lp -= base_lp.max(axis=1, keepdims=True)
        base_lp -= np.log(np.exp(base_lp).sum(axis=1, keepdims=True))
        exp_f = (P_stack * ar[None, :, :]).sum(axis=2)          # (F_cnt, N)
        std_exp = exp_f.std(axis=0, keepdims=True).T            # (N, 1)
        ent_f = -(P_stack * np.maximum(L_stack, -15.0)).sum(axis=2).mean(axis=0, keepdims=True).T  # (N, 1)
        P_bar = P_stack.mean(axis=0)                            # (N, 10)
        l_bar = np.log(np.clip(P_bar, 1e-6, 1.0))
        kl_disp = (P_stack * (L_stack - l_bar[None, :, :])).sum(axis=2).mean(axis=0, keepdims=True).T
        X_m = np.hstack([np.transpose(L_stack, (1, 0, 2)).reshape(L_stack.shape[1], F_cnt * NR), std_exp, ent_f, kl_disp, ctx_mat]).astype(np.float32)
        return base_lp.astype(np.float32), X_m

    for k in range(5):
        va = (cvf == k); tr = (cvf != k)
        y_tr = y[tr]; row_tr = np.arange(len(y_tr))
        L_tr = np.empty((F_cnt, len(y_tr), NR), dtype=np.float32)
        L_va = np.empty((F_cnt, int(va.sum()), NR), dtype=np.float32)
        L_te = np.empty((F_cnt, N_QT, NR), dtype=np.float32)
        for j in range(F_cnt):
            lj = np.log(Fo_raw[j][tr])
            T_f = float(minimize_scalar(lambda T_: float((np.log(np.exp((lj/T_) - (lj/T_).max(1, keepdims=True)).sum(1)) - ((lj/T_) - (lj/T_).max(1, keepdims=True))[row_tr, y_tr]).mean()),
                                        bounds=(0.4, 3.0), method="bounded", options={"maxiter": 20, "xatol": 1e-2}).x)
            for src_, dst_ in [(lj, L_tr[j]), (np.log(Fo_raw[j][va]), L_va[j]), (np.log(Ft_raw[j]), L_te[j])]:
                z = src_ / T_f; z -= z.max(1, keepdims=True)
                dst_[:] = (z - np.log(np.exp(z).sum(1, keepdims=True))).astype(np.float32)

        blp_tr, Xm_tr = _build_meta_feats(L_tr, ctx_tr[tr])
        blp_va, Xm_va = _build_meta_feats(L_va, ctx_tr[va])
        blp_te, Xm_te = _build_meta_feats(L_te, ctx_te)

        med_m, sc_m = fit_norm(Xm_tr)
        Ztr_d = torch.from_numpy(apply_norm_f32(Xm_tr, med_m, sc_m, clip=6.0)).to(DEV)
        Zva_d = torch.from_numpy(apply_norm_f32(Xm_va, med_m, sc_m, clip=6.0)).to(DEV)
        Zte_d = torch.from_numpy(apply_norm_f32(Xm_te, med_m, sc_m, clip=6.0)).to(DEV)
        Btr_d = torch.from_numpy(blp_tr).to(DEV)
        Bva_d = torch.from_numpy(blp_va).to(DEV)
        Bte_d = torch.from_numpy(blp_te).to(DEV)
        ytr_d = torch.from_numpy(y_tr).to(DEV)
        wtr_d = torch.from_numpy(np.where(hd2_q_tr[tr], 0.35, 1.0).astype(np.float32)).to(DEV)

        p_va_seeds = np.zeros((int(va.sum()), NR), dtype=np.float32)
        p_te_seeds = np.zeros((N_QT, NR), dtype=np.float32)
        for sd_m in (42, 7):
            torch.manual_seed(SEED + sd_m * 10 + k)
            rng_m = np.random.default_rng(SEED + sd_m * 10 + k)
            meta_net = ResidualMetaMLP(Xm_tr.shape[1]).to(DEV)
            opt_m = torch.optim.AdamW(meta_net.parameters(), lr=5e-4, weight_decay=1e-2)
            ep_m = 2
            steps_m = ep_m * math.ceil(len(y_tr) / 1024)
            sch_m = torch.optim.lr_scheduler.OneCycleLR(opt_m, max_lr=1.0e-3, total_steps=steps_m, pct_start=0.2)
            for _ep in range(ep_m):
                meta_net.train()
                perm_m = rng_m.permutation(len(y_tr))
                for s in range(0, len(perm_m), 1024):
                    bi = torch.from_numpy(perm_m[s:s + 1024]).to(DEV)
                    logits_m = meta_net(Btr_d[bi], Ztr_d[bi])
                    loss_ce = F.cross_entropy(logits_m, ytr_d[bi], reduction="none")
                    # 從 10 類預測機率計算序數累計 BCE 輔項 (P(y>r))
                    ps_m = torch.softmax(logits_m, dim=-1)
                    # cumsum suffix P(y>r) = 1 - cumsum(ps)[:, :-1]
                    cum_gt = (1.0 - torch.cumsum(ps_m, dim=1)[:, :-1]).clamp(1e-5, 1.0 - 1e-5)
                    t_ord = (ytr_d[bi].unsqueeze(1) > thr_g).float()
                    loss_ord = F.binary_cross_entropy(cum_gt, t_ord, reduction="none").mean(1)
                    loss_m = ((loss_ce + 0.35 * loss_ord) * wtr_d[bi]).mean()
                    opt_m.zero_grad(set_to_none=True); loss_m.backward()
                    torch.nn.utils.clip_grad_norm_(meta_net.parameters(), 2.0)
                    opt_m.step(); sch_m.step()

            meta_net.eval()
            with torch.no_grad():
                va_ps, te_ps = [], []
                for s in range(0, len(Zva_d), 8192):
                    va_ps.append(torch.softmax(meta_net(Bva_d[s:s + 8192], Zva_d[s:s + 8192]), dim=-1).cpu().numpy())
                for s in range(0, N_QT, 8192):
                    te_ps.append(torch.softmax(meta_net(Bte_d[s:s + 8192], Zte_d[s:s + 8192]), dim=-1).cpu().numpy())
                p_va_seeds += np.vstack(va_ps) / 2.0
                p_te_seeds += np.vstack(te_ps) / 2.0
            del meta_net, opt_m, sch_m

        oof_out[va] = p_va_seeds
        P_out += p_te_seeds / 5.0
        del Ztr_d, Zva_d, Zte_d, Btr_d, Bva_d, Bte_d, ytr_d, wtr_d

    r_m = eval_full(oof_out, y, nq, hd2_q_tr, label=f"{tag}_M4_MetaMLP")
    spub = int((pick(P_out)[pub_mask] == pr_b300_ref[pub_mask]).sum())
    log(f"    [{tag} M4] Te_H={entropy_mean(P_out):.4f} | Pub==B300: {spub}/400")
    return dict(name=f"{tag}_M4_MetaMLP", oof=oof_out, P=P_out, res=r_m, w_str="ResidualMetaMLP_2ep_EMA_OrdCE")


def blend_m1_to_m4_outer(cands, tag=""):
    """嚴格 5 折外層對 M1/M2/M3/M4 做二次凸混合 + 溫度選擇，防任何過擬合。"""
    K = len(cands)
    Mo = np.stack([norm_probs_mat(c["oof"]) for c in cands], axis=0)
    Mt = np.stack([norm_probs_mat(c["P"])   for c in cands], axis=0)
    oof_out = np.zeros((N_Q, NR), dtype=np.float32)
    P_out   = np.zeros((N_QT, NR), dtype=np.float32)
    w_hist, T_hist = [], []
    for k in range(5):
        va = (cvf == k); tr = (cvf != k)
        y_loc = y[tr]; A_loc = Mo[:, tr, y_loc]
        def obj_grad(theta):
            e = np.exp(theta - theta.max()); w = e / e.sum()
            pm = np.maximum(w @ A_loc, 1e-12)
            loss = -np.log(pm).mean() + 1e-4 * float(np.dot(theta, theta))
            gw = -(A_loc / pm[None, :]).mean(axis=1)
            return float(loss), (w * (gw - np.dot(w, gw)) + 2e-4 * theta).astype(np.float64)
        res = minimize(obj_grad, np.zeros(K, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 200})
        e = np.exp(res.x - res.x.max()); w_opt = e / e.sum(); w_hist.append(w_opt)

        p_tr = np.tensordot(w_opt, Mo[:, tr, :], axes=(0, 0)).astype(np.float32)
        p_va = np.tensordot(w_opt, Mo[:, va, :], axes=(0, 0)).astype(np.float32)
        p_te = np.tensordot(w_opt, Mt, axes=(0, 0)).astype(np.float32)
        tr_01 = (~hd2_q_tr[tr])
        best_T = (-1.0, 1.0)
        for Tc in (1.0, 1.15, 1.25, 1.35, 1.45, 1.55):
            pt = temper(p_tr, Tc) if Tc != 1.0 else p_tr
            sc_01 = float(np.mean([score_arr(pick(pt[tr_01 & (nq[tr] == g_)]), y[tr][tr_01 & (nq[tr] == g_)]).mean() for g_ in NS]))
            if sc_01 > best_T[0]:
                best_T = (sc_01, Tc)
        T_star = best_T[1]; T_hist.append(T_star)
        oof_out[va] = temper(p_va, T_star) if T_star != 1.0 else p_va
        P_out += (temper(p_te, T_star) if T_star != 1.0 else p_te) / 5.0

    wm = np.mean(w_hist, axis=0)
    w_str = ", ".join(f"{cands[i]['name']}:{wm[i]:.3f}" for i in range(K))
    r_m = eval_full(oof_out, y, nq, hd2_q_tr, label=f"{tag}_M1234_Mix")
    spub = int((pick(P_out)[pub_mask] == pr_b300_ref[pub_mask]).sum())
    log(f"    [{tag} M1-4 Mix] Ts={T_hist} | Te_H={entropy_mean(P_out):.4f} | Pub==B300: {spub}/400 | W=[{w_str}]")
    return dict(name=f"{tag}_M1234_Mix", oof=oof_out, P=P_out, res=r_m, w_str=w_str)


def pick_best_candidate(cands):
    # 主準則：嚴格 5 折外層 HD<=1 eq4 (同分看 eq4_all)，並優先選擇 Te_H 在 [0.95, 1.45] 的校準佳選
    ok_ent = [c for c in cands if 0.95 <= entropy_mean(c["P"]) <= 1.45]
    pool_c = ok_ent if ok_ent else cands
    return max(pool_c, key=lambda c: (round(c["res"]["eq4_01"], 6), round(c["res"]["eq4"], 6)))


log("\n--- 4A. 純分支 B 池 (38 條原始模型, 零 MILE / MILE2) ---")
pure_cands = [
    run_m1_global_prob_outer(pure_oofs, pure_tes, pure_keys, tag="Pure"),
    run_m2_precal_logp_outer(pure_oofs, pure_tes, pure_keys, tag="Pure"),
    run_m3_direct_coord_ascent(pure_fam_map, tag="Pure"),
    run_m4_meta_mlp_outer(pure_fam_map, tag="Pure"),
]
pure_cands.append(blend_m1_to_m4_outer(pure_cands, tag="Pure"))
best_pure_c = pick_best_candidate(pure_cands)
oof_b450_pure, P_b450_pure = best_pure_c["oof"], best_pure_c["P"]
res_pure = eval_full(oof_b450_pure, y, nq, hd2_q_tr, label="B450 Pure FINAL")
print_per_rank(oof_b450_pure, y, nq, hd2_q_tr, label="B450 Pure HD<=1")
save_npz_atomic(B450_PURE_NPZ, oof=oof_b450_pure.astype(np.float32), P=P_b450_pure.astype(np.float32),
                y=y, n=nq, question_id=qid, cvf=cvf)

log("\n--- 4B. 混合主線池 (+ MILE2_45raw + MILE2, 共 40 條模型) ---")
hyb_cands = [
    run_m1_global_prob_outer(hyb_oofs, hyb_tes, hyb_keys, tag="Hybrid"),
    run_m2_precal_logp_outer(hyb_oofs, hyb_tes, hyb_keys, tag="Hybrid"),
    run_m3_direct_coord_ascent(hyb_fam_map, tag="Hybrid"),
    run_m4_meta_mlp_outer(hyb_fam_map, tag="Hybrid"),
]
hyb_cands.append(blend_m1_to_m4_outer(hyb_cands, tag="Hybrid"))
best_hyb_c = pick_best_candidate(hyb_cands)

# 另檢驗額外加入 v9.5.2 / v10.3.4 MILE 是否有額外外層增益
extra_txt = ""
if os.path.exists(PREV_NPZ) and os.path.exists(MILE_NPZ):
    zpv = load_npz(PREV_NPZ); zm1 = load_npz(MILE_NPZ)
    assert (zpv["y"] == y).all() and (zm1["y"] == y).all()
    po_tr = (zpv["oof"] / zpv["oof"].sum(1, keepdims=True)).astype(np.float32)
    po_te = (zpv["P"]   / zpv["P"].sum(1, keepdims=True)).astype(np.float32)
    m1_tr = (zm1["oof"] / zm1["oof"].sum(1, keepdims=True)).astype(np.float32)
    m1_te = (zm1["P"]   / zm1["P"].sum(1, keepdims=True)).astype(np.float32)
    hyb_plus = hyb_fam_map + [("v952", [po_tr], [po_te]), ("MILE_v1034", [m1_tr], [m1_te])]
    c_plus = run_m3_direct_coord_ascent(hyb_plus, tag="Hybrid+OldM")
    hyb_cands.append(c_plus)
    best_hyb_c = pick_best_candidate(hyb_cands)
    extra_txt = f"Hybrid+OldM={c_plus['res']['eq4']:.4f}(HD<=1={c_plus['res']['eq4_01']:.4f})"

# 於 Pure FINAL 與 Hybrid FINAL 中依嚴格 5 折外層分數定案最終輸出
final_c = pick_best_candidate([best_pure_c, best_hyb_c])
oof_b450_fin, P_b450_fin = final_c["oof"], final_c["P"]
res_fin = eval_full(oof_b450_fin, y, nq, hd2_q_tr, label="B450 FINAL SELECTED")
print_per_rank(oof_b450_fin, y, nq, hd2_q_tr, label="B450 FINAL HD<=1")

save_npz_atomic(B450_BLEND_NPZ, oof=best_hyb_c["oof"].astype(np.float32), P=best_hyb_c["P"].astype(np.float32),
                oof_pure=oof_b450_pure.astype(np.float32), P_pure=P_b450_pure.astype(np.float32),
                oof_selected=oof_b450_fin.astype(np.float32), P_selected=P_b450_fin.astype(np.float32),
                y=y, n=nq, cvf=cvf, question_id=qid)

# ---------- 驗證並匯出最終提交 CSV ----------
sample_sub = pd.read_csv(SAMPLE_SUB, dtype=str)
assert list(sample_sub["question_id"]) == [str(q) for q in qid], "question_id 順序與官方範例檔不符！"
pred_idx_te = pick(P_b450_fin)
pred_rank_te = [RANKS[int(i)] for i in pred_idx_te]
ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M")
csv_name = f"{TAG}_STK_{ts_str}.csv"
assert "-" not in csv_name, "檔名禁止包含 -"
csv_path = os.path.join(SUBMIT_DIR, csv_name)
sub_df = pd.DataFrame({"question_id": sample_sub["question_id"], "pred_rank": pred_rank_te})
assert len(sub_df) == 800 and sub_df["pred_rank"].isin(RANKS).all() and not sub_df.isna().any().any()
sub_df.to_csv(csv_path, index=False, encoding="utf-8")

pub_same_b300 = int((pred_idx_te[pub_mask] == pr_b300_ref[pub_mask]).sum())
priv_same_b300 = int((pred_idx_te[priv_mask] == pr_b300_ref[priv_mask]).sum())
te_dist = np.round(np.bincount(pred_idx_te, minlength=NR) / len(pred_idx_te), 3)
te_mean_p = np.round(P_b450_fin.mean(axis=0), 3)
m2_sc = float(eval_full(zm2["oof"].astype(np.float32), y, nq, hd2_q_tr, label="MILE2 Check")["eq4"])

summary_lines = [
    f"VERSION={VERSION} ({TAG})",
    f"B452_54MIL_OOF={eq4(oof_b452_avg, y, nq)[0]:.4f}",
    f"B453_7GBDT_OOF={eq4(oof_b453_avg, y, nq)[0]:.4f}",
    f"B450_PURE_OOF={res_pure['eq4']:.4f} (HD<=1={res_pure['eq4_01']:.4f}, Macro={res_pure['macro_01']:.4f}, NLL={res_pure['nll']:.4f}) [{best_pure_c['name']}] weights=[{best_pure_c['w_str']}]",
    f"B450_HYB_OOF={best_hyb_c['res']['eq4']:.4f} (HD<=1={best_hyb_c['res']['eq4_01']:.4f}, NLL={best_hyb_c['res']['nll']:.4f}) [{best_hyb_c['name']}] weights=[{best_hyb_c['w_str']}] {extra_txt}",
    f"B450_FINAL_SELECTED={final_c['name']} | eq4={res_fin['eq4']:.4f} (HD<=1={res_fin['eq4_01']:.4f}, Macro={res_fin['macro_01']:.4f}, NLL={res_fin['nll']:.4f})",
    f"B450_FINAL_BY_N={res_fin['byn']}",
    f"GAIN_VS_MILE2={res_fin['eq4'] - m2_sc:+.4f} | GAIN_VS_B300={res_fin['eq4'] - 0.7440:+.4f}",
    f"SAME_AS_B300: Pub={pub_same_b300}/400, Priv={priv_same_b300}/400",
    f"TEST_PRED_ENTROPY={entropy_mean(P_b450_fin):.4f} | TEST_PRED_DIST={te_dist.tolist()}",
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
