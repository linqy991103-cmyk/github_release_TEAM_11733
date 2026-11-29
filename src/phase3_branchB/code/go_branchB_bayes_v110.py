# =============================================================================
# AI CUP 2026 圍棋棋力預測 — 分支 B：統一特徵庫 + 階層貝氏 / Elo-BT 對局模型
# 程式版本：B-v1.1.0   建立日期：2026-11-19
# 核心概念：
#   1. 融合主線 v3.0 / v3.1 / v4.0 三份逐盤特徵（完全對齊 197,554 訓練盤與 10,000 測試盤），
#      將特徵嚴格拆分為「本人 (Own)」「對手 (Opp)」「對局條件與交互 (Match)」三條語意流。
#   2. 嚴格依玩家 5 折 (cvf) 且僅在 HD<=1 訓練盤上，訓練單盤 Own / Opp / Joint 模型（含內層 4 折 OOF），
#      避免測試集不存在的 HD>=2 讓子棋扭曲 KataGo 勝率與失目估計。
#   3. 階層貝氏 + 條件校準 + Bradley-Terry 勝率模型：
#      - 估計各等級的「玩家間變異 sigma_p^2」與「盤間變異 sigma_g^2」，隨題目盤數 n=5/10/15/20 自動調整
#        Own（sigma_p 大、隨 n 收斂慢）與 Opp（sigma_p 小、隨 n 快速收斂）的貝氏對數似然權重。
#      - 依 (HD in {0,1}, 執色, 勝負區間) 校正對手強度偏移，並以 BT 勝率模型推算每題連續 MLE 與對數似然。
#   4. 依盤數 n 分組（+ 全量平滑）訓練輕量級 L2 邏輯迴歸整合器，輸出 bayes_B110.npz 與 pergame_oof_B110.npz，
#      供後續 Dual-Stream FiLM MIL (B-v1.2.0) 與 GPU CatBoost (B-v1.3.0) 使用。
# 執行環境：Python 3.10+、numpy、pandas、scikit-learn、scipy（純 CPU，約 2~4 分鐘）
# =============================================================================

# ============================== 參數區 =======================================
VERSION    = "B-v1.1.0"
TAG        = "B110"
PG_V30     = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\pergame_v10.3.0.npz"
PG_V31     = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\v31\pergame_v10.3.0.npz"
PG_V40     = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\v40\pergame_v10.3.0.npz"
MILE_NPZ   = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\test_probs_v10.3.4.npz"
TEST_DIR   = r"D:\圍棋\Data_set\棋力預測\test"
WORK_DIR   = r"D:\圍棋\分支B\work"
SUBMIT_DIR = r"D:\圍棋\分支B\summit"

RIDGE_ALPHA = 300.0
LOGREG_C    = 0.15
COMB_C      = 0.30
FTH_TEMP    = 3.0
HS_TEMP     = 20.0
SEED        = 20261119
SAVE_CSV_IF_BETTER = False   # B-v1.1.0 主要產出特徵與機率，通常等 B-v1.4.0 再輸出提交檔
# ============================================================================

import os, sys, math, time, datetime, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize_scalar

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(SUBMIT_DIR, exist_ok=True)

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
NR = len(RANKS)
E1 = 1.0 / math.e
NS = (5, 10, 15, 20)
T0 = time.time()

def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} {time.time() - T0:6.1f}s]", *a, flush=True)

def pick(P):
    S = P.copy()
    S[:, 1:] += P[:, :-1] * E1
    S[:, :-1] += P[:, 1:] * E1
    return S.argmax(1)

def score_arr(pr, y):
    d = np.abs(pr - y)
    return np.where(d == 0, 1.0, np.where(d == 1, E1, 0.0))

def eval_all(P, y, n, hd2_mask=None, label=""):
    pr = pick(P)
    sc = score_arr(pr, y)
    byn = {k: round(float(sc[n == k].mean()), 4) for k in NS}
    eq4 = float(np.mean(list(byn.values())))
    nll = float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-7, 1.0)).mean())
    macro = float(np.mean([np.mean([sc[(y == r) & (n == k)].mean() for k in NS]) for r in range(NR)]))
    msg = f"[{label}] eq4={eq4:.4f} {byn} NLL={nll:.4f} Macro={macro:.4f}"
    if hd2_mask is not None:
        m01 = ~hd2_mask
        eq4_01 = float(np.mean([sc[m01 & (n == k)].mean() for k in NS]))
        msg += f" HD<=1_eq4={eq4_01:.4f}"
    log(msg)
    return eq4, byn, nll

def temper(P, T):
    Q = np.power(np.clip(P, 1e-9, 1.0), 1.0 / T)
    return Q / Q.sum(1, keepdims=True)

def load_npz_dict(path):
    with open(path, "rb") as fh:
        z = np.load(fh, allow_pickle=True)
        return {k: z[k] for k in z.files}

def safe_savez(path, **kwargs):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, **kwargs)
    os.replace(tmp, path)

# =============================================================================
# 1. 載入並驗證三份逐盤資料 (v30 / v31 / v40)
# =============================================================================
log(f"===== {VERSION} 開始 =====")
Z30 = load_npz_dict(PG_V30)
Z31 = load_npz_dict(PG_V31)
Z40 = load_npz_dict(PG_V40)

for tag, Zx in [("v31", Z31), ("v40", Z40)]:
    assert np.array_equal(Z30["q_flat"], Zx["q_flat"]), f"{tag} q_flat 不一致"
    assert np.array_equal(Z30["q_off"], Zx["q_off"]), f"{tag} q_off 不一致"
    assert np.array_equal(Z30["y"], Zx["y"]), f"{tag} y 不一致"
    assert np.array_equal(Z30["cvf"], Zx["cvf"]), f"{tag} cvf 不一致"
    assert np.array_equal(Z30["question_id"], Zx["question_id"]), f"{tag} question_id 不一致"

y = Z30["y"].astype(np.int64)
nq = Z30["n"].astype(np.int64)
cvf = Z30["cvf"].astype(np.int64)
pid = Z30["pid"].astype(str)
qid = Z30["question_id"]
qf, qo = Z30["q_flat"].astype(np.int64), Z30["q_off"].astype(np.int64)
tf, to = Z30["t_flat"].astype(np.int64), Z30["t_off"].astype(np.int64)
nt = np.diff(to).astype(np.int64)

N_G = len(Z30["X_v1nn"])
N_T = len(Z30["Xt_v1nn"])
N_Q = len(y)
N_QT = len(qid)

# 將題目的 (cvf, y, pid) 反推回每一盤訓練盤，並檢查完全無跨折玩家重疊
q_ids = np.repeat(np.arange(N_Q), np.diff(qo))
g_cvf_max = np.full(N_G, -1, np.int64)
g_cvf_min = np.full(N_G, 99, np.int64)
np.maximum.at(g_cvf_max, qf, cvf[q_ids])
np.minimum.at(g_cvf_min, qf, cvf[q_ids])
assert (g_cvf_max >= 0).all() and (g_cvf_max == g_cvf_min).all(), "偵測到跨折玩家重疊或未覆蓋盤"
g_cvf = g_cvf_max

g_y_max = np.full(N_G, -1, np.int64)
g_y_min = np.full(N_G, 99, np.int64)
np.maximum.at(g_y_max, qf, y[q_ids])
np.minimum.at(g_y_min, qf, y[q_ids])
assert (g_y_max == g_y_min).all(), "偵測到盤等級不一致"
g_y = g_y_max

g_pid = np.empty(N_G, dtype=object)
g_pid[qf] = pid[q_ids]
log(f"資料驗證完成：訓練盤 {N_G:,}、測試盤 {N_T:,}、訓練題 {N_Q:,}、測試題 {N_QT}、折數分布 {[int((g_cvf==k).sum()) for k in range(5)]}")

# =============================================================================
# 2. 建構語意拆分之逐盤特徵：Own / Opp / Match
# =============================================================================
def build_split_pergame(is_test: bool):
    p = "t" if is_test else ""
    X30 = Z30["Xt_v1nn" if is_test else "X_v1nn"].astype(np.float32)
    X31 = Z31["Xt_v1nn" if is_test else "X_v1nn"].astype(np.float32)
    X40 = Z40["Xt_v1nn" if is_test else "X_v1nn"].astype(np.float32)
    KG  = Z30["KGt" if is_test else "KG"].astype(np.float32)
    HSs = Z30[f"HS{p}_sum" if is_test else "HS_sum"].astype(np.float32)
    HSc = Z30[f"HS{p}_cnt" if is_test else "HS_cnt"].astype(np.float32)
    OSs = Z30[f"OS{p}_sum" if is_test else "OS_sum"].astype(np.float32)
    OSc = Z30[f"OS{p}_cnt" if is_test else "OS_cnt"].astype(np.float32)
    SE  = Z30["SEt" if is_test else "SE"].astype(np.float32)
    FTH = Z30["FTHt" if is_test else "FTH"].astype(np.float32)
    FTO = Z30["FTOt" if is_test else "FTO"].astype(np.float32)

    c129 = [str(c) for c in Z30["cols_v1nn"][:129]]
    c30_nn = [str(c) for c in Z30["cols_v1nn"][129:]]
    c31_nn = [str(c) for c in Z31["cols_v1nn"][129:]]
    c40_nn = [str(c) for c in Z40["cols_v1nn"][129:]]
    cols_kg = [str(c) for c in Z30["cols_kg"]]

    own_blocks, own_names = [], []
    opp_blocks, opp_names = [], []
    mat_blocks, mat_names = [], []

    # 2a. v1 129 欄拆分
    v1_own_idx, v1_opp_idx, v1_mat_idx = [], [], []
    for i, c in enumerate(c129):
        if c.startswith("t_") or c == "end_stones_t" or "_t_" in c or c.endswith("_t"):
            if c == "last_by_t":
                v1_mat_idx.append(i)
            else:
                v1_own_idx.append(i)
        elif c.startswith("o_") or c == "end_stones_o" or "_o_" in c or c.endswith("_o"):
            v1_opp_idx.append(i)
        else:
            v1_mat_idx.append(i)
    own_blocks.append(X30[:, v1_own_idx]); own_names += [c129[i] for i in v1_own_idx]
    opp_blocks.append(X30[:, v1_opp_idx]); opp_names += [c129[i] for i in v1_opp_idx]
    mat_blocks.append(X30[:, v1_mat_idx]); mat_names += [c129[i] for i in v1_mat_idx]

    # 2b. 三組自訓網路特徵 (v30 / v31 / v40)
    for tag, Xx, cxx in [("v30", X30[:, 129:], c30_nn),
                         ("v31", X31[:, 129:], c31_nn),
                         ("v40", X40[:, 129:], c40_nn)]:
        oi = [i for i, c in enumerate(cxx) if "_t_" in c or c.startswith("nn_t")]
        pi = [i for i, c in enumerate(cxx) if "_o_" in c or c.startswith("nn_o")]
        own_blocks.append(Xx[:, oi]); own_names += [f"{tag}_{cxx[i]}" for i in oi]
        opp_blocks.append(Xx[:, pi]); opp_names += [f"{tag}_{cxx[i]}" for i in pi]

    # 2c. KataGo b18 56 欄拆分
    kg_oi = [i for i, c in enumerate(cols_kg) if c.startswith("kg_t_")]
    kg_pi = [i for i, c in enumerate(cols_kg) if c.startswith("kg_o_")]
    kg_mi = [i for i, c in enumerate(cols_kg) if not c.startswith("kg_t_") and not c.startswith("kg_o_")]
    own_blocks.append(KG[:, kg_oi]); own_names += [cols_kg[i] for i in kg_oi]
    opp_blocks.append(KG[:, kg_pi]); opp_names += [cols_kg[i] for i in kg_pi]
    mat_blocks.append(KG[:, kg_mi]); mat_names += [cols_kg[i] for i in kg_mi]

    # 2d. Human SL (本人 6 profile / 對手 4 profile)
    def hs_feat(S, C, prefix):
        m = S / np.maximum(C, 1.0)[:, None]
        m = m - np.nanmean(m, 1, keepdims=True)
        z = (m - np.nanmax(m, 1, keepdims=True)) * HS_TEMP
        z = np.clip(z, -50, 0)
        p_ = np.exp(z)
        p_ /= np.maximum(np.nansum(p_, 1, keepdims=True), 1e-9)
        exp_ = (p_ * np.arange(m.shape[1])).sum(1, keepdims=True)
        ent_ = -(p_ * np.log(np.clip(p_, 1e-9, 1.0))).sum(1, keepdims=True)
        cnt_ = np.log1p(np.maximum(C, 0.0))[:, None]
        out = np.hstack([m, exp_, ent_, cnt_]).astype(np.float32)
        nms = [f"{prefix}_{i}" for i in range(m.shape[1])] + [f"{prefix}_exp", f"{prefix}_ent", f"{prefix}_cnt"]
        return out, nms

    hs_arr, hs_nms = hs_feat(HSs, HSc, "hs")
    hso_arr, hso_nms = hs_feat(OSs, OSc, "hso")
    own_blocks.append(hs_arr); own_names += hs_nms
    opp_blocks.append(hso_arr); opp_names += hso_nms

    # 2e. SE 強度 (2 模型 × [own, own_std, own_w, early, late] / [opp])
    se = SE.reshape(len(SE), 2, 11)
    se_own_l, se_opp_l, se_diff_l = [], [], []
    se_own_n, se_opp_n, se_diff_n = [], [], []
    for m in range(2):
        x = se[:, m]
        n_ = np.maximum(x[:, 4], 1.0)
        mu = x[:, 0] / n_
        sd = np.sqrt(np.maximum(x[:, 1] / n_ - mu * mu, 0.0))
        wmu = x[:, 2] / np.maximum(x[:, 3], 1e-6)
        ear = x[:, 5] / np.maximum(x[:, 6], 1.0)
        lat = x[:, 7] / np.maximum(x[:, 8], 1.0)
        opp = x[:, 9] / np.maximum(x[:, 10], 1.0)
        se_own_l.append(np.stack([mu, sd, wmu, ear, lat], 1))
        se_own_n += [f"se{m}_own", f"se{m}_own_std", f"se{m}_own_w", f"se{m}_early", f"se{m}_late"]
        se_opp_l.append(opp[:, None])
        se_opp_n += [f"se{m}_opp"]
        se_diff_l.append((opp - mu)[:, None])
        se_diff_n += [f"se{m}_opp_minus_own"]
    own_blocks += se_own_l; own_names += se_own_n
    opp_blocks += se_opp_l; opp_names += se_opp_n
    mat_blocks += se_diff_l; mat_names += se_diff_n

    # 2f. 棋力頭 FTH / FTO (Own 14 欄 + Opp 14 欄)
    fth_exp_dict = {}
    for nm, A in [("fth", FTH), ("fto", FTO)]:
        for side, slc, cidx in [("own", slice(0, NR), NR), ("opp", slice(NR + 1, 2 * NR + 1), 2 * NR + 1)]:
            cnt = A[:, cidx]
            lp = A[:, slc] / np.maximum(cnt, 1.0)[:, None]
            lp = lp - lp.mean(1, keepdims=True)
            def softmax_stats(L, c_arr, temp):
                z = (L * np.maximum(c_arr, 1.0)[:, None]) / temp
                z = z - z.max(1, keepdims=True)
                pr = np.exp(z)
                pr /= pr.sum(1, keepdims=True)
                ex = (pr * np.arange(NR)).sum(1)
                en = -(pr * np.log(np.clip(pr, 1e-9, 1.0))).sum(1)
                return ex, en
            ex_t3, en_t3 = softmax_stats(lp, cnt, FTH_TEMP)
            ex_t1, _ = softmax_stats(lp, cnt, 1.0)
            blk = np.hstack([lp, ex_t3[:, None], ex_t1[:, None], en_t3[:, None], np.log1p(np.maximum(cnt, 0.0))[:, None]]).astype(np.float32)
            nms = [f"{nm}_{side}{k}" for k in range(NR)] + [f"{nm}_{side}_e3", f"{nm}_{side}_e1", f"{nm}_{side}_ent", f"{nm}_{side}_cnt"]
            fth_exp_dict[f"{nm}_{side}"] = ex_t3
            if side == "own":
                own_blocks.append(blk); own_names += nms
            else:
                opp_blocks.append(blk); opp_names += nms

    # 2g. 額外 Match 與對局條件交互特徵
    hd = X30[:, c129.index("hd")]
    isb = X30[:, c129.index("is_black")]
    wr = KG[:, cols_kg.index("kg_final_wr_t")]
    sl = KG[:, cols_kg.index("kg_final_sl_t")]
    wr_c = wr - 0.5
    sl_t = np.tanh(sl / 20.0)
    hs_sgn = (2.0 * isb - 1.0) * hd
    is_hd0 = (hd == 0).astype(np.float32)
    is_hd1 = (hd == 1).astype(np.float32)
    is_hd2p = (hd >= 2).astype(np.float32)

    X_own = np.hstack(own_blocks).astype(np.float32)
    X_opp = np.hstack(opp_blocks).astype(np.float32)

    def get_col(mat, names, cname):
        return mat[:, names.index(cname)]

    opp_str = [
        fth_exp_dict["fth_opp"],
        fth_exp_dict["fto_opp"],
        get_col(X_opp, opp_names, "se0_opp"),
        get_col(X_opp, opp_names, "se1_opp"),
        get_col(X_opp, opp_names, "v31_nn_o_exp"),
        get_col(X_opp, opp_names, "hso_exp"),
    ]
    own_str = [
        fth_exp_dict["fth_own"],
        get_col(X_own, own_names, "se0_own"),
        get_col(X_own, own_names, "v31_nn_t_exp"),
        get_col(X_own, own_names, "hs_exp"),
    ]
    ex_mat, ex_nms = [is_hd0[:, None], is_hd1[:, None], is_hd2p[:, None], wr_c[:, None], sl_t[:, None],
                      (wr_c * hs_sgn)[:, None], (isb * is_hd1)[:, None], ((1.0 - isb) * is_hd1)[:, None]], \
                     ["is_hd0", "is_hd1", "is_hd2p", "wr_c", "sl_tanh", "wr_x_hdsgn", "B_hd1", "W_hd1"]
    for i_o, o in enumerate(opp_str):
        ex_mat.append((o * wr_c)[:, None]); ex_nms.append(f"opp{i_o}_x_wr")
        ex_mat.append((o * sl_t)[:, None]); ex_nms.append(f"opp{i_o}_x_sl")
        ex_mat.append((o * hs_sgn)[:, None]); ex_nms.append(f"opp{i_o}_x_hd")
    for i_t, t_ in enumerate(own_str):
        ex_mat.append((t_ * wr_c)[:, None]); ex_nms.append(f"own{i_t}_x_wr")
        ex_mat.append((t_ * sl_t)[:, None]); ex_nms.append(f"own{i_t}_x_sl")
    # 對手減本人差值
    diffs = [
        ("diff_fth", fth_exp_dict["fth_opp"] - fth_exp_dict["fth_own"]),
        ("diff_fto", fth_exp_dict["fto_opp"] - fth_exp_dict["fto_own"]),
        ("diff_v30_nn", get_col(X_opp, opp_names, "v30_nn_o_exp") - get_col(X_own, own_names, "v30_nn_t_exp")),
        ("diff_v31_nn", get_col(X_opp, opp_names, "v31_nn_o_exp") - get_col(X_own, own_names, "v31_nn_t_exp")),
        ("diff_v40_nn", get_col(X_opp, opp_names, "v40_nn_o_exp") - get_col(X_own, own_names, "v40_nn_t_exp")),
        ("diff_hs", get_col(X_opp, opp_names, "hso_exp") * (9.0 / 3.0) - get_col(X_own, own_names, "hs_exp") * (9.0 / 5.0)),
    ]
    for dnm, darr in diffs:
        ex_mat.append(darr[:, None]); ex_nms.append(dnm)

    mat_blocks += ex_mat
    mat_names += ex_nms
    X_mat = np.hstack(mat_blocks).astype(np.float32)

    raw_aux = dict(
        hd=hd.astype(np.int32),
        is_black=isb.astype(np.int32),
        wr=wr.astype(np.float32),
        sl=sl.astype(np.float32),
        fth_own_lp=(FTH[:, :NR] / np.maximum(FTH[:, NR], 1.0)[:, None] - (FTH[:, :NR] / np.maximum(FTH[:, NR], 1.0)[:, None]).mean(1, keepdims=True)).astype(np.float32),
        fth_opp_lp=(FTH[:, NR + 1:2 * NR + 1] / np.maximum(FTH[:, 2 * NR + 1], 1.0)[:, None] - (FTH[:, NR + 1:2 * NR + 1] / np.maximum(FTH[:, 2 * NR + 1], 1.0)[:, None]).mean(1, keepdims=True)).astype(np.float32),
        fto_opp_lp=(FTO[:, NR + 1:2 * NR + 1] / np.maximum(FTO[:, 2 * NR + 1], 1.0)[:, None] - (FTO[:, NR + 1:2 * NR + 1] / np.maximum(FTO[:, 2 * NR + 1], 1.0)[:, None]).mean(1, keepdims=True)).astype(np.float32),
        fth_own_cnt=FTH[:, NR].astype(np.float32),
        fth_opp_cnt=FTH[:, 2 * NR + 1].astype(np.float32),
        fth_eown=fth_exp_dict["fth_own"].astype(np.float32),
        fth_eopp=fth_exp_dict["fth_opp"].astype(np.float32),
    )
    return X_own, own_names, X_opp, opp_names, X_mat, mat_names, raw_aux

X_own_tr, own_cols, X_opp_tr, opp_cols, X_mat_tr, mat_cols, aux_tr = build_split_pergame(False)
X_own_te, _,        X_opp_te, _,        X_mat_te, _,        aux_te = build_split_pergame(True)
log(f"逐盤語意特徵建構完成：Own={X_own_tr.shape[1]}, Opp={X_opp_tr.shape[1]}, Match={X_mat_tr.shape[1]} (合計 {X_own_tr.shape[1]+X_opp_tr.shape[1]+X_mat_tr.shape[1]} 欄)")

# =============================================================================
# 3. 嚴格 5 折 (含內層 4 折 OOF) 單盤線性/羅吉斯預測器（僅用 HD<=1 訓練）
# =============================================================================
def fit_norm_params(X):
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
    sc = np.where(np.isfinite(q3 - q1) & ((q3 - q1) > 1e-6), q3 - q1, np.nanstd(X, axis=0) + 1e-6)
    sc = np.where(np.isfinite(sc) & (sc > 1e-6), sc, 1.0)
    return med.astype(np.float32), sc.astype(np.float32)

def apply_norm(X, med, sc):
    Z = (X - med) / sc
    Z = np.clip(np.nan_to_num(Z, nan=0.0, posinf=6.0, neginf=-6.0), -6.0, 6.0)
    return Z.astype(np.float32)

def ridge_fit_pred(Xtr, ytr, Xval, alpha=RIDGE_ALPHA):
    # 標準化已在外部做完；加截距欄
    d = Xtr.shape[1]
    mu_y = float(ytr.mean())
    yc = ytr - mu_y
    XtX = Xtr.T @ Xtr
    XtX[np.diag_indices(d)] += alpha
    w = np.linalg.solve(XtX.astype(np.float64), (Xtr.T @ yc).astype(np.float64))
    pred = (Xval @ w.astype(np.float32)) + mu_y
    return np.clip(pred, -1.0, 10.0).astype(np.float32)

def logreg_fit_logp(Xtr, ytr, Xval_list, C=LOGREG_C):
    clf = LogisticRegression(C=C, max_iter=250, tol=1e-3, solver="lbfgs")
    clf.fit(Xtr, ytr)
    outs = []
    for Xv in Xval_list:
        lp = clf.predict_log_proba(Xv)
        lp = lp - lp.mean(axis=1, keepdims=True)
        outs.append(lp.astype(np.float32))
    return outs

X_joint_tr = np.hstack([X_own_tr, X_opp_tr, X_mat_tr])
X_joint_te = np.hstack([X_own_te, X_opp_te, X_mat_te])
hd_tr = aux_tr["hd"]; hd_te = aux_te["hd"]
isb_tr = aux_tr["is_black"]; isb_te = aux_te["is_black"]
wr_tr = aux_tr["wr"]; wr_te = aux_te["wr"]

streams = {
    "own":   (X_own_tr, X_own_te),
    "opp":   (X_opp_tr, X_opp_te),
    "joint": (X_joint_tr, X_joint_te),
}

pg_s_oof  = {k: np.zeros(N_G, np.float32) for k in streams}
pg_s_te   = {k: np.zeros(N_T, np.float32) for k in streams}
pg_lp_oof = {k: np.zeros((N_G, NR), np.float32) for k in streams}
pg_lp_te  = {k: np.zeros((N_T, NR), np.float32) for k in streams}

# 為消除任何間接洩漏，同時為每個折 k 計算該折「訓練盤內層 4 折 OOF」的 s_own / s_opp
# 注意：閉式 Ridge 速度極快 (<0.1s/折)，對 5 折 × 4 內折 × 2 流只需數秒
inner_s_own = [None] * 5
inner_s_opp = [None] * 5

for k in range(5):
    tr_mask = (g_cvf != k) & (hd_tr <= 1)
    va_mask = (g_cvf == k)
    tr_idx = np.where(tr_mask)[0]
    va_idx = np.where(va_mask)[0]
    other_folds = [j for j in range(5) if j != k]

    # 內層 4 折 OOF（供第 k 折估計貝氏參數與 BT 參數，完全看不到第 k 折）
    in_own = np.zeros(len(tr_idx), np.float32)
    in_opp = np.zeros(len(tr_idx), np.float32)
    tr_f = g_cvf[tr_idx]
    for jf in other_folds:
        sub_tr = tr_idx[tr_f != jf]
        sub_va = tr_idx[tr_f == jf]
        sub_va_pos = np.where(tr_f == jf)[0]
        m1, s1 = fit_norm_params(X_own_tr[sub_tr])
        in_own[sub_va_pos] = ridge_fit_pred(apply_norm(X_own_tr[sub_tr], m1, s1), g_y[sub_tr], apply_norm(X_own_tr[sub_va], m1, s1))
        m2, s2 = fit_norm_params(X_opp_tr[sub_tr])
        in_opp[sub_va_pos] = ridge_fit_pred(apply_norm(X_opp_tr[sub_tr], m2, s2), g_y[sub_tr], apply_norm(X_opp_tr[sub_va], m2, s2))
    inner_s_own[k] = (tr_idx, in_own)
    inner_s_opp[k] = (tr_idx, in_opp)

    for nm, (Xtr_s, Xte_s) in streams.items():
        med, sc = fit_norm_params(Xtr_s[tr_idx])
        Z_tr = apply_norm(Xtr_s[tr_idx], med, sc)
        Z_va = apply_norm(Xtr_s[va_idx], med, sc)
        Z_te = apply_norm(Xte_s, med, sc)
        pg_s_oof[nm][va_idx] = ridge_fit_pred(Z_tr, g_y[tr_idx], Z_va)
        pg_s_te[nm] += ridge_fit_pred(Z_tr, g_y[tr_idx], Z_te) / 5.0
        lp_va, lp_te = logreg_fit_logp(Z_tr, g_y[tr_idx], [Z_va, Z_te])
        pg_lp_oof[nm][va_idx] = lp_va
        pg_lp_te[nm] += lp_te / 5.0
    log(f"單盤 OOF Fold {k} 完成 (R2/corr check on HD<=1 va): "
        f"own={np.corrcoef(g_y[va_idx][hd_tr[va_idx]<=1], pg_s_oof['own'][va_idx][hd_tr[va_idx]<=1])[0,1]:.3f}, "
        f"opp={np.corrcoef(g_y[va_idx][hd_tr[va_idx]<=1], pg_s_oof['opp'][va_idx][hd_tr[va_idx]<=1])[0,1]:.3f}, "
        f"joint={np.corrcoef(g_y[va_idx][hd_tr[va_idx]<=1], pg_s_oof['joint'][va_idx][hd_tr[va_idx]<=1])[0,1]:.3f}")

# =============================================================================
# 4. 階層貝氏 + 條件偏移校正 + Bradley-Terry 題組推論 (全向量化)
# =============================================================================
def wr_bin(wr):
    # 0=LOSS(<0.35), 1=CLOSE(0.35..0.65), 2=WIN(>0.65), 3=NAN
    b = np.full(len(wr), 3, np.int32)
    ok = np.isfinite(wr)
    b[ok & (wr < 0.35)] = 0
    b[ok & (wr >= 0.35) & (wr <= 0.65)] = 1
    b[ok & (wr > 0.65)] = 2
    return b

wbin_tr = wr_bin(wr_tr)
wbin_te = wr_bin(wr_te)

def pad_idx(flat, off, fill):
    nq_ = len(off) - 1
    I = np.full((nq_, 20), fill, np.int64)
    for i in range(nq_):
        s, e = off[i], off[i + 1]
        I[i, :e - s] = flat[s:e]
    return I

QI = pad_idx(qf, qo, N_G)
TI = pad_idx(tf, to, N_T)

def decompose_hier(vals, ys, pids):
    """估計各等級的 mean, player_var, game_var"""
    df = pd.DataFrame({"y": ys, "pid": pids, "v": vals})
    mu = np.zeros(NR, np.float64)
    pvar = np.zeros(NR, np.float64)
    gvar = np.zeros(NR, np.float64)
    for r in range(NR):
        sub = df[df["y"] == r]
        mu[r] = float(sub["v"].mean())
        gp = sub.groupby("pid")["v"].agg(["mean", "count", "var"])
        gp2 = gp[gp["count"] >= 3]
        gv = float(np.average(gp2["var"].fillna(0.0), weights=gp2["count"] - 1)) if len(gp2) else float(sub["v"].var())
        gv = max(gv, 0.05)
        pv = float(gp2["mean"].var() - gv * (1.0 / gp2["count"]).mean()) if len(gp2) > 5 else 0.25
        pv = max(pv, 0.02)
        pvar[r] = pv
        gvar[r] = gv
    return mu, pvar, gvar

def q_reduce_mean(arr, mask_valid, I_pad, fallback_arr):
    """對每題依 mask_valid 平均；若整題無有效盤（極少數全 HD>=2 訓練題），改用 fallback_arr 平均"""
    M_pad = (I_pad < len(arr))
    A_ext = np.r_[arr, 0.0]
    V_ext = np.r_[mask_valid, False]
    vals = A_ext[I_pad]
    vm = M_pad & V_ext[I_pad] & np.isfinite(vals)
    cnt = vm.sum(1)
    s = np.where(vm, vals, 0.0).sum(1)
    # fallback
    F_ext = np.r_[fallback_arr, 0.0]
    fvals = F_ext[I_pad]
    fm = M_pad & np.isfinite(fvals)
    fcnt = np.maximum(fm.sum(1), 1)
    fs = np.where(fm, fvals, 0.0).sum(1)
    has = cnt > 0
    out_m = np.where(has, s / np.maximum(cnt, 1), fs / fcnt)
    out_c = np.where(has, cnt, fcnt)
    return out_m.astype(np.float64), out_c.astype(np.float64)

def q_reduce_sum2d(mat, mask_valid, I_pad):
    """對 (N_G, C) 依有效盤加總，若整題無 mask_valid 盤則用該題全部盤加總"""
    N_g, C = mat.shape
    M_pad = (I_pad < N_g)
    A_ext = np.vstack([mat, np.zeros((1, C), mat.dtype)])
    V_ext = np.r_[mask_valid, False]
    vals = A_ext[I_pad]                      # (N_Q, 20, C)
    vm = (M_pad & V_ext[I_pad])[:, :, None]
    cnt = vm.sum(1)[:, 0]
    s = np.where(vm, vals, 0.0).sum(1)
    has = cnt > 0
    if not has.all():
        vm_all = M_pad[:, :, None]
        s_all = np.where(vm_all, vals, 0.0).sum(1)
        s = np.where(has[:, None], s, s_all)
    return s.astype(np.float64)

def compute_bt_question(s_opp_g, hd_g, isb_g, wr_g, I_pad, bt_coef, bt_int):
    """向量化計算每題的 10 級 Bradley-Terry 對數似然、連續 MLE 與 Fisher 資訊量"""
    # bt_coef = [c_r_minus_opp, c_hdsgn, c_isb, c_r]
    b_diff, b_hs, b_isb, b_r = bt_coef
    N_g = len(s_opp_g)
    M_pad = (I_pad < N_g)
    so = np.r_[s_opp_g, 0.0][I_pad]
    hd = np.r_[hd_g, 9][I_pad]
    ib = np.r_[isb_g, 0][I_pad]
    wr = np.r_[wr_g, np.nan][I_pad]
    hs = (2.0 * ib - 1.0) * hd
    valid = M_pad & (hd <= 1) & np.isfinite(wr)
    has_any = valid.any(1)
    # 若整題全是 HD>=2，使用較寬鬆條件避免 NaN（但仍有限）
    use_m = np.where(has_any[:, None], valid, M_pad & np.isfinite(wr))
    w = np.clip(np.where(use_m, wr, 0.5), 0.02, 0.98)

    # 10 級 BT 對數似然 (N_Q, 20, 10)
    rk = np.arange(NR, dtype=np.float64)[None, None, :]
    z = bt_int + b_diff * (rk - so[:, :, None]) + b_hs * hs[:, :, None] + b_isb * ib[:, :, None] + b_r * rk
    # log sigmoid(z) = -softplus(-z), log(1-sigmoid(z)) = -softplus(z)
    lp1 = -np.logaddexp(0.0, -z)
    lp0 = -np.logaddexp(0.0, z)
    ll = np.where(use_m[:, :, None], w[:, :, None] * lp1 + (1.0 - w[:, :, None]) * lp0, 0.0).sum(1)

    # 向量化 Newton-Raphson 求連續 BT MLE r_hat（弱高斯先驗 mu=4.5, sigma=4.0）
    slope = b_diff + b_r
    base = bt_int - b_diff * so + b_hs * hs + b_isb * ib
    r_hat = np.full(len(I_pad), 4.5, np.float64)
    prior_prec = 1.0 / 16.0
    for _ in range(8):
        zz = np.clip(base + slope * r_hat[:, None], -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-zz))
        g = np.where(use_m, slope * (w - p), 0.0).sum(1) - prior_prec * (r_hat - 4.5)
        h = np.where(use_m, (slope * slope) * p * (1.0 - p), 0.0).sum(1) + prior_prec
        r_hat = np.clip(r_hat + g / np.maximum(h, 1e-6), -2.0, 11.0)
    zz = np.clip(base + slope * r_hat[:, None], -20.0, 20.0)
    p = 1.0 / (1.0 + np.exp(-zz))
    prec = np.where(use_m, (slope * slope) * p * (1.0 - p), 0.0).sum(1)
    return ll.astype(np.float32), r_hat.astype(np.float32), np.sqrt(np.maximum(prec, 1e-6)).astype(np.float32)

# 為題目特徵容器配置空間（ strictly OOF across 5 folds ）
ll_own_hier_oof = np.zeros((N_Q, NR), np.float32); ll_own_hier_te = np.zeros((N_QT, NR), np.float32)
ll_opp_hier_oof = np.zeros((N_Q, NR), np.float32); ll_opp_hier_te = np.zeros((N_QT, NR), np.float32)
ll_jnt_hier_oof = np.zeros((N_Q, NR), np.float32); ll_jnt_hier_te = np.zeros((N_QT, NR), np.float32)
ll_bt_oof       = np.zeros((N_Q, NR), np.float32); ll_bt_te       = np.zeros((N_QT, NR), np.float32)
ll_hd_oof       = np.zeros((N_Q, NR), np.float32); ll_hd_te       = np.zeros((N_QT, NR), np.float32)
r_bt_oof        = np.zeros(N_Q, np.float32);       r_bt_te        = np.zeros(N_QT, np.float32)
prec_bt_oof     = np.zeros(N_Q, np.float32);       prec_bt_te     = np.zeros(N_QT, np.float32)
s_opp_corr_oof  = np.zeros(N_G, np.float32);       s_opp_corr_te  = np.zeros(N_T, np.float32)

# 也計算 FTH / FTO / Ridge OOF log-prob 的題組加總（與盤無洩漏）
valid01_tr = (hd_tr <= 1)
valid01_te = (hd_te <= 1)

for k in range(5):
    tr_idx, in_own = inner_s_own[k]
    _,      in_opp = inner_s_opp[k]
    va_q = np.where(cvf == k)[0]
    QI_va = QI[va_q]

    # 4a. 條件偏移表 delta_opp(hd in {0,1}, is_black, wr_bin)
    cell_tr = hd_tr[tr_idx] * 8 + isb_tr[tr_idx] * 4 + wbin_tr[tr_idx]
    glob_shift = float((in_opp - g_y[tr_idx]).mean())
    delta_tbl = np.full(16, glob_shift, np.float64)
    for c in range(16):
        mc = cell_tr == c
        if mc.sum() >= 30:
            delta_tbl[c] = float((in_opp[mc] - g_y[tr_idx][mc]).mean())

    in_opp_corr = in_opp - delta_tbl[cell_tr]
    cell_all_tr = np.clip(hd_tr, 0, 1) * 8 + isb_tr * 4 + wbin_tr
    cell_all_te = np.clip(hd_te, 0, 1) * 8 + isb_te * 4 + wbin_te
    va_g_mask = (g_cvf == k)
    s_opp_corr_oof[va_g_mask] = pg_s_oof["opp"][va_g_mask] - delta_tbl[cell_all_tr[va_g_mask]]
    s_opp_corr_te += (pg_s_te["opp"] - delta_tbl[cell_all_te]) / 5.0

    # 4b. 階層變異拆解
    mu_ow, pv_ow, gv_ow = decompose_hier(in_own, g_y[tr_idx], g_pid[tr_idx])
    mu_op, pv_op, gv_op = decompose_hier(in_opp_corr, g_y[tr_idx], g_pid[tr_idx])

    # 注意：對 Joint 使用 s_joint 內層近似直接取 tr_idx 上 pg_s_oof (或簡單用 0.5*in_own+0.5*in_opp_corr，這裡用內層線性組合近似避免洩漏)
    # 計算驗證折 va_q 與測試集之階層高斯對數似然
    def hier_ll(mean_q, cnt_q, mu_r, pv_r, gv_r):
        var = pv_r[None, :] + gv_r[None, :] / np.maximum(cnt_q[:, None], 1.0)
        ll = -0.5 * (np.log(var) + ((mean_q[:, None] - mu_r[None, :]) ** 2) / var)
        ll = ll - ll.mean(1, keepdims=True)
        return ll.astype(np.float32)

    m_ow_va, c_ow_va = q_reduce_mean(pg_s_oof["own"], np.ones(N_G, bool), QI_va, pg_s_oof["own"])
    m_op_va, c_op_va = q_reduce_mean(s_opp_corr_oof, valid01_tr, QI_va, s_opp_corr_oof)
    ll_own_hier_oof[va_q] = hier_ll(m_ow_va, c_ow_va, mu_ow, pv_ow, gv_ow)
    ll_opp_hier_oof[va_q] = hier_ll(m_op_va, c_op_va, mu_op, pv_op, gv_op)

    m_ow_te, c_ow_te = q_reduce_mean(pg_s_te["own"], np.ones(N_T, bool), TI, pg_s_te["own"])
    m_op_te, c_op_te = q_reduce_mean(s_opp_corr_te, valid01_te, TI, s_opp_corr_te)
    ll_own_hier_te += hier_ll(m_ow_te, c_ow_te, mu_ow, pv_ow, gv_ow) / 5.0
    ll_opp_hier_te += hier_ll(m_op_te, c_op_te, mu_op, pv_op, gv_op) / 5.0

    # Joint 階層（用 inner OOF 的 0.4*own + 0.6*opp_corr，或直接於 tr_idx 再算一次簡化 Joint；這裡直接用 Joint 的 pg_s_oof 僅計算在 va_q 上，而 mu/var 用 inner）
    in_jnt = 0.35 * in_own + 0.65 * in_opp_corr
    mu_jn, pv_jn, gv_jn = decompose_hier(in_jnt, g_y[tr_idx], g_pid[tr_idx])
    jnt_va_arr = 0.35 * pg_s_oof["own"] + 0.65 * s_opp_corr_oof
    jnt_te_arr = 0.35 * pg_s_te["own"] + 0.65 * s_opp_corr_te
    m_jn_va, c_jn_va = q_reduce_mean(jnt_va_arr, valid01_tr, QI_va, jnt_va_arr)
    m_jn_te, c_jn_te = q_reduce_mean(jnt_te_arr, valid01_te, TI, jnt_te_arr)
    ll_jnt_hier_oof[va_q] = hier_ll(m_jn_va, c_jn_va, mu_jn, pv_jn, gv_jn)
    ll_jnt_hier_te += hier_ll(m_jn_te, c_jn_te, mu_jn, pv_jn, gv_jn) / 5.0

    # 4c. Bradley-Terry 勝率模型 (只用明確勝負之 HD<=1 訓練盤)
    ok_bt = np.isfinite(wr_tr[tr_idx]) & ((wr_tr[tr_idx] > 0.65) | (wr_tr[tr_idx] < 0.35))
    bt_i = tr_idx[ok_bt]
    bt_y = (wr_tr[bt_i] > 0.5).astype(np.int32)
    bt_X = np.column_stack([
        g_y[bt_i] - in_opp[ok_bt],
        (2.0 * isb_tr[bt_i] - 1.0) * hd_tr[bt_i],
        isb_tr[bt_i].astype(np.float64),
        g_y[bt_i].astype(np.float64),
    ])
    bt_clf = LogisticRegression(C=1.0, max_iter=300)
    bt_clf.fit(bt_X, bt_y)
    bt_c = bt_clf.coef_[0]
    bt_b = float(bt_clf.intercept_[0])
    if k == 0:
        log(f"BT 勝率係數 (fold 0): intercept={bt_b:+.3f}, (r-opp)={bt_c[0]:+.3f}, hd_sgn={bt_c[1]:+.3f}, is_black={bt_c[2]:+.3f}, r={bt_c[3]:+.3f}")

    llbt_va, rbt_va, prbt_va = compute_bt_question(pg_s_oof["opp"], hd_tr, isb_tr, wr_tr, QI_va, bt_c, bt_b)
    ll_bt_oof[va_q] = llbt_va - llbt_va.mean(1, keepdims=True)
    r_bt_oof[va_q] = rbt_va
    prec_bt_oof[va_q] = prbt_va

    llbt_te, rbt_te, prbt_te = compute_bt_question(pg_s_te["opp"], hd_te, isb_te, wr_te, TI, bt_c, bt_b)
    ll_bt_te += (llbt_te - llbt_te.mean(1, keepdims=True)) / 5.0
    r_bt_te += rbt_te / 5.0
    prec_bt_te += prbt_te / 5.0

    # 4d. 讓子機率 P(hd=1 | r, color)（僅限 HD<=1 條件下，並去中心避免訓練/測試整體 hd1 率差異）
    p_hd1 = np.zeros((NR, 2), np.float64)
    for r in range(NR):
        for c in (0, 1):
            m_rc = (g_y[tr_idx] == r) & (isb_tr[tr_idx] == c)
            p_hd1[r, c] = (hd_tr[tr_idx][m_rc] == 1).mean() if m_rc.any() else 0.18
    # 將 log P(hd=h | r, c) 相對於該 (h, c) 下 10 級平均去中心，消除測試集整體 HD1 率較高造成的位移
    lp_hd1 = np.log(np.clip(p_hd1, 0.01, 0.99))
    lp_hd0 = np.log(np.clip(1.0 - p_hd1, 0.01, 0.99))
    lp_hd1 -= lp_hd1.mean(0, keepdims=True)
    lp_hd0 -= lp_hd0.mean(0, keepdims=True)

    def calc_hd_ll(hd_g, isb_g, I_pad):
        N_g_ = len(hd_g)
        M_p = I_pad < N_g_
        h_ = np.r_[hd_g, 9][I_pad]
        c_ = np.r_[isb_g, 0][I_pad]
        v1 = M_p & (h_ == 1)
        v0 = M_p & (h_ == 0)
        # 對每題統計 c=0/1 下的 hd=0/1 盤數
        ll = np.zeros((len(I_pad), NR), np.float64)
        for col in (0, 1):
            n1 = (v1 & (c_ == col)).sum(1)[:, None]
            n0 = (v0 & (c_ == col)).sum(1)[:, None]
            ll += n1 * lp_hd1[:, col][None, :] + n0 * lp_hd0[:, col][None, :]
        return ll.astype(np.float32)

    ll_hd_oof[va_q] = calc_hd_ll(hd_tr, isb_tr, QI_va)
    ll_hd_te += calc_hd_ll(hd_te, isb_te, TI) / 5.0

# 計算單盤對數似然題組加總
q_fth_own_tr = q_reduce_sum2d(aux_tr["fth_own_lp"], valid01_tr, QI)
q_fth_opp_tr = q_reduce_sum2d(aux_tr["fth_opp_lp"], valid01_tr, QI)
q_fto_opp_tr = q_reduce_sum2d(aux_tr["fto_opp_lp"], valid01_tr, QI)
q_lp_own_tr  = q_reduce_sum2d(pg_lp_oof["own"],   valid01_tr, QI)
q_lp_opp_tr  = q_reduce_sum2d(pg_lp_oof["opp"],   valid01_tr, QI)
q_lp_jnt_tr  = q_reduce_sum2d(pg_lp_oof["joint"], valid01_tr, QI)

q_fth_own_te = q_reduce_sum2d(aux_te["fth_own_lp"], valid01_te, TI)
q_fth_opp_te = q_reduce_sum2d(aux_te["fth_opp_lp"], valid01_te, TI)
q_fto_opp_te = q_reduce_sum2d(aux_te["fto_opp_lp"], valid01_te, TI)
q_lp_own_te  = q_reduce_sum2d(pg_lp_te["own"],    valid01_te, TI)
q_lp_opp_te  = q_reduce_sum2d(pg_lp_te["opp"],    valid01_te, TI)
q_lp_jnt_te  = q_reduce_sum2d(pg_lp_te["joint"],  valid01_te, TI)

# 勝負區間對手強度 (Win opp vs Loss opp) 與 HD0/HD1 統計
def q_regime_stats(s_own_g, s_opp_g, s_jnt_g, wr_g, hd_g, isb_g, I_pad):
    N_g_ = len(s_own_g)
    m01 = (hd_g <= 1)
    m_win = m01 & np.isfinite(wr_g) & (wr_g > 0.5)
    m_los = m01 & np.isfinite(wr_g) & (wr_g <= 0.5)
    m_hd0 = (hd_g == 0)
    m_hd1 = (hd_g == 1)
    ow_m, _ = q_reduce_mean(s_own_g, np.ones(N_g_, bool), I_pad, s_own_g)
    op_m, _ = q_reduce_mean(s_opp_g, m01, I_pad, s_opp_g)
    jn_m, _ = q_reduce_mean(s_jnt_g, m01, I_pad, s_jnt_g)
    op_w, _ = q_reduce_mean(s_opp_g, m_win, I_pad, s_opp_g)
    op_l, _ = q_reduce_mean(s_opp_g, m_los, I_pad, s_opp_g)
    wr_m, _ = q_reduce_mean(np.where(np.isfinite(wr_g), wr_g, 0.5), m01, I_pad, np.full(N_g_, 0.5))
    hd1_m, _ = q_reduce_mean((hd_g == 1).astype(np.float32), m01, I_pad, (hd_g == 1).astype(np.float32))
    hd2_m, _ = q_reduce_mean((hd_g >= 2).astype(np.float32), np.ones(N_g_, bool), I_pad, (hd_g >= 2).astype(np.float32))
    isb_m, _ = q_reduce_mean(isb_g.astype(np.float32), np.ones(N_g_, bool), I_pad, isb_g.astype(np.float32))
    return np.column_stack([ow_m, op_m, jn_m, op_w, op_l, 0.5 * (op_w + op_l), op_w - op_l,
                            op_m - ow_m, wr_m, hd1_m, hd2_m, isb_m]).astype(np.float32)

reg_tr = q_regime_stats(pg_s_oof["own"], s_opp_corr_oof, pg_s_oof["joint"], wr_tr, hd_tr, isb_tr, QI)
reg_te = q_regime_stats(pg_s_te["own"],  s_opp_corr_te,  pg_s_te["joint"],  wr_te, hd_te, isb_te, TI)

# 彙整所有題組級貝氏與 BT 特徵矩陣 BQ (供本步驟整合器及後續 MIL / CatBoost 共用)
def log_pa(PA):
    lp = np.log(np.clip(PA, 1e-6, 1.0))
    return (lp - lp.mean(1, keepdims=True)).astype(np.float32)

BQ_tr = np.hstack([
    ll_own_hier_oof, ll_opp_hier_oof, ll_jnt_hier_oof, ll_bt_oof, ll_hd_oof,
    q_fth_own_tr, q_fth_opp_tr, q_fto_opp_tr,
    q_lp_own_tr, q_lp_opp_tr, q_lp_jnt_tr,
    r_bt_oof[:, None], prec_bt_oof[:, None], reg_tr,
    log_pa(Z30["PA"]), log_pa(Z31["PA"]), log_pa(Z40["PA"]),
]).astype(np.float32)

BQ_te = np.hstack([
    ll_own_hier_te, ll_opp_hier_te, ll_jnt_hier_te, ll_bt_te, ll_hd_te,
    q_fth_own_te, q_fth_opp_te, q_fto_opp_te,
    q_lp_own_te, q_lp_opp_te, q_lp_jnt_te,
    r_bt_te[:, None], prec_bt_te[:, None], reg_te,
    log_pa(Z30["PAt"]), log_pa(Z31["PAt"]), log_pa(Z40["PAt"]),
]).astype(np.float32)

bq_cols = (
    [f"ll_own_hier_{r}" for r in RANKS] + [f"ll_opp_hier_{r}" for r in RANKS] +
    [f"ll_jnt_hier_{r}" for r in RANKS] + [f"ll_bt_{r}" for r in RANKS] + [f"ll_hd_{r}" for r in RANKS] +
    [f"q_fth_own_{r}" for r in RANKS] + [f"q_fth_opp_{r}" for r in RANKS] + [f"q_fto_opp_{r}" for r in RANKS] +
    [f"q_lp_own_{r}" for r in RANKS] + [f"q_lp_opp_{r}" for r in RANKS] + [f"q_lp_jnt_{r}" for r in RANKS] +
    ["r_bt_mle", "prec_bt", "s_own_m", "s_opp_corr_m", "s_jnt_m", "opp_win_m", "opp_los_m",
     "opp_wl_mid", "opp_wl_diff", "opp_minus_own", "wr_m", "hd1_rate", "hd2_rate", "is_black_m"] +
    [f"pa30_lp_{r}" for r in RANKS] + [f"pa31_lp_{r}" for r in RANKS] + [f"pa40_lp_{r}" for r in RANKS]
)
assert BQ_tr.shape[1] == len(bq_cols) and BQ_te.shape[1] == len(bq_cols)
assert np.isfinite(BQ_tr).all() and np.isfinite(BQ_te).all(), "BQ 出現 NaN/Inf"
log(f"題組級貝氏特徵矩陣 BQ：{BQ_tr.shape}，測試 {BQ_te.shape}，無 NaN")

# 評估個別純貝氏似然分量（無須訓練，直接 softmax）之基準能力
for nm, L in [("純 Own 階層高斯", ll_own_hier_oof),
              ("純 Opp 階層高斯", ll_opp_hier_oof),
              ("純 Joint 階層高斯", ll_jnt_hier_oof),
              ("Own + Opp 階層相加", ll_own_hier_oof + ll_opp_hier_oof),
              ("Own + Opp + BT 相加", ll_own_hier_oof + ll_opp_hier_oof + ll_bt_oof)]:
    z = L - L.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    eval_all(p, y, nq, reg_tr[:, 10] > 0, label=nm)

# =============================================================================
# 5. B-v1.1.0 依盤數分組 + 全量 L2 邏輯迴歸整合器 (嚴格 5 折 OOF)
# =============================================================================
oof_b110 = np.zeros((N_Q, NR), np.float32)
P_b110   = np.zeros((N_QT, NR), np.float32)
n_oh_tr = np.stack([(nq == k) for k in NS], 1).astype(np.float32)
n_oh_te = np.stack([(nt == k) for k in NS], 1).astype(np.float32)
X_comb_tr = np.hstack([BQ_tr, n_oh_tr])
X_comb_te = np.hstack([BQ_te, n_oh_te])

for k in range(5):
    tr_idx = np.where(cvf != k)[0]
    va_idx = np.where(cvf == k)[0]
    med_c, sc_c = fit_norm_params(X_comb_tr[tr_idx])
    Zc_tr = apply_norm(X_comb_tr[tr_idx], med_c, sc_c)
    Zc_va = apply_norm(X_comb_tr[va_idx], med_c, sc_c)
    Zc_te = apply_norm(X_comb_te, med_c, sc_c)

    # 全量模型
    clf_g = LogisticRegression(C=COMB_C, max_iter=350, tol=1e-3, solver="lbfgs")
    clf_g.fit(Zc_tr, y[tr_idx])
    p_va_g = clf_g.predict_proba(Zc_va)
    p_te_g = clf_g.predict_proba(Zc_te)

    # 各盤數專屬模型（自動依盤數 n 調整 Own/Opp/BT 權重）
    p_va_n = np.zeros_like(p_va_g)
    p_te_n = np.zeros_like(p_te_g)
    for ng in NS:
        mtr = (nq[tr_idx] == ng)
        mva = (nq[va_idx] == ng)
        mte = (nt == ng)
        clf_n = LogisticRegression(C=COMB_C * 0.7, max_iter=350, tol=1e-3, solver="lbfgs")
        clf_n.fit(Zc_tr[mtr], y[tr_idx][mtr])
        if mva.any():
            p_va_n[mva] = clf_n.predict_proba(Zc_va[mva])
        if mte.any():
            p_te_n[mte] = clf_n.predict_proba(Zc_te[mte])

    oof_b110[va_idx] = 0.4 * p_va_g + 0.6 * p_va_n
    P_b110 += (0.4 * p_te_g + 0.6 * p_te_n) / 5.0

hd2_q_tr = reg_tr[:, 10] > 0
eq4_b110, _, _ = eval_all(oof_b110, y, nq, hd2_q_tr, label=f"{VERSION} 貝氏整合器 (OOF)")

# 檢查殘差相關是否已經大幅降低
exp_b110 = (oof_b110 * np.arange(NR)).sum(1)
m20_01 = (nq == 20) & (~hd2_q_tr)
q_fth_diff = np.array([(aux_tr["fth_eopp"][qf[qo[i]:qo[i + 1]]] - aux_tr["fth_eown"][qf[qo[i]:qo[i + 1]]]).mean()
                       for i in np.where(m20_01)[0]])
res_b110 = y[m20_01] - exp_b110[m20_01]
log(f"殘差診斷 (n=20, HD<=1) corr(y - E[y], q_fth_opp - q_fth_own)：{np.corrcoef(res_b110, q_fth_diff)[0, 1]:+.4f}（MILE 原為 +0.1177）")

# 與主線 MILE 混合評估
if os.path.exists(MILE_NPZ):
    mz = load_npz_dict(MILE_NPZ)
    assert (mz["y"] == y).all()
    eval_all(mz["oof"], y, nq, hd2_q_tr, label="主線 MILE v10.3.4 基準")
    best = (-1.0, 0.0, 1.0)
    for w in [0.1, 0.2, 0.3, 0.4, 0.5]:
        for T in [1.0, 1.2, 1.5]:
            Pmix = temper((1 - w) * mz["oof"] + w * oof_b110, T)
            sc_m = float(np.mean([score_arr(pick(Pmix), y)[nq == k].mean() for k in NS]))
            if sc_m > best[0]:
                best = (sc_m, w, T)
    log(f"MILE + {TAG} 簡易混合最佳：w_B110={best[1]}, T={best[2]} -> eq4={best[0]:.4f} (差值 {best[0] - eval_all(mz['oof'], y, nq, label='ref')[0]:+.4f})")

# =============================================================================
# 6. 存檔供 Step 2 / Step 3 / Step 4 使用
# =============================================================================
safe_savez(
    os.path.join(WORK_DIR, f"bayes_{TAG}.npz"),
    oof=oof_b110.astype(np.float32),
    P=P_b110.astype(np.float32),
    y=y,
    n=nq,
    cvf=cvf,
    question_id=qid,
    BQ_tr=BQ_tr,
    BQ_te=BQ_te,
    bq_cols=np.array(bq_cols),
    hd2_q_tr=hd2_q_tr,
)
safe_savez(
    os.path.join(WORK_DIR, f"pergame_oof_{TAG}.npz"),
    X_own_tr=X_own_tr, X_own_te=X_own_te, own_cols=np.array(own_cols),
    X_opp_tr=X_opp_tr, X_opp_te=X_opp_te, opp_cols=np.array(opp_cols),
    X_mat_tr=X_mat_tr, X_mat_te=X_mat_te, mat_cols=np.array(mat_cols),
    s_own_oof=pg_s_oof["own"],     s_own_te=pg_s_te["own"],
    s_opp_oof=pg_s_oof["opp"],     s_opp_te=pg_s_te["opp"],
    s_opp_corr_oof=s_opp_corr_oof, s_opp_corr_te=s_opp_corr_te,
    s_joint_oof=pg_s_oof["joint"], s_joint_te=pg_s_te["joint"],
    lp_own_oof=pg_lp_oof["own"],   lp_own_te=pg_lp_te["own"],
    lp_opp_oof=pg_lp_oof["opp"],   lp_opp_te=pg_lp_te["opp"],
    lp_jnt_oof=pg_lp_oof["joint"], lp_jnt_te=pg_lp_te["joint"],
    g_cvf=g_cvf, g_y=g_y,
    hd_tr=hd_tr, hd_te=hd_te,
    isb_tr=isb_tr, isb_te=isb_te,
    wr_tr=wr_tr, wr_te=wr_te,
    sl_tr=aux_tr["sl"], sl_te=aux_te["sl"],
    fth_own_cnt_tr=aux_tr["fth_own_cnt"], fth_own_cnt_te=aux_te["fth_own_cnt"],
    fth_opp_cnt_tr=aux_tr["fth_opp_cnt"], fth_opp_cnt_te=aux_te["fth_opp_cnt"],
)
log(f"已存檔至 {WORK_DIR}：bayes_{TAG}.npz 與 pergame_oof_{TAG}.npz")
log(f"===== {VERSION} 完成，總耗時 {time.time() - T0:.1f}s =====")
