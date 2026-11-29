# =============================================================================
# AI CUP 2026 圍棋棋力預測 — 分支 B：政體拆分題組特徵 + GPU CatBoost 序數與多類別模型
# 程式版本：B-v1.3.0   建立日期：2026-11-19
# 核心概念：
#   1. 從 B-v1.1.0 純淨逐盤特徵中精選 44 個高訊號特徵（含 s_own / s_opp_corr / FTH / FTO /
#      SE / HS / OS / v30+v31+v40 NN / KataGo），依 HD<=1 盤計算穩健統計量：
#      Mean, Std, Median, 20% 截尾平均, Q25, Q75（抗極端單局雜訊）。
#   2. 構造樹模型最擅長的「政體拆分與勝負包夾特徵」：
#      - 勝局 (wr>0.5) 對手強度 vs 敗局 (wr<=0.5) 對手強度（中點與差距）
#      - HD=0 vs HD=1 分層均值、n 與 1/sqrt(n) 尺度交互
#      - 併入全部 154 維階層貝氏 / BT 特徵 (BQ)
#   3. GPU CatBoost 三種異質族（嚴格依 cvf 5 折、allow_writing_files=False 避開中文路徑）：
#      - CB_Ord_d6   : 9 個二元序數分類器 (depth=6, l2=15)
#      - CB_Ord_d8   : 9 個二元序數分類器 (depth=8, l2=30)
#      - CB_Multi_d6 : 10 類 MultiClass 分類器 (depth=6, l2=15)
#      先於 Fold 0 訓練集內部切 85/15 玩家驗證確定固定迭代數，5 折完全不偷看驗證集！
# 執行環境：RTX 3060 Ti 8GB、catboost 1.2+ CUDA（支援單族斷點續跑）
# =============================================================================

# ============================== 參數區 =======================================
VERSION    = "B-v1.3.0"
TAG        = "B130"
WORK_DIR   = r"D:\圍棋\分支B\work"
PG_B110    = WORK_DIR + r"\pergame_oof_B110.npz"
BAYES_B110 = WORK_DIR + r"\bayes_B110.npz"
PG_V30     = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\pergame_v10.3.0.npz"
MILE_NPZ   = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\test_probs_v10.3.4.npz"
MILB_NPZ   = WORK_DIR + r"\milB_B121.npz"
PARTS_DIR  = WORK_DIR + r"\catB_B130_parts"

BORDER_CNT = 64
GPU_RAM    = 0.70
HD2_Q_W    = 0.50
SEED       = 20261119
# ============================================================================

import os, sys, math, time, warnings
import numpy as np
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(PARTS_DIR, exist_ok=True)

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
NR = len(RANKS)
E1 = 1.0 / math.e
NS = (5, 10, 15, 20)
MAXG = 20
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
    msg = f"[{label}] eq4={eq4:.4f} {byn} NLL={nll:.4f}"
    if hd2_mask is not None:
        m01 = ~hd2_mask
        eq4_01 = float(np.mean([sc[m01 & (n == k)].mean() for k in NS]))
        msg += f" HD<=1_eq4={eq4_01:.4f}"
    log(msg)
    return eq4, byn, nll

def cum_to_probs(Q):
    Q = np.minimum.accumulate(np.clip(Q, 0.0, 1.0), axis=1)
    C = np.hstack([np.ones((len(Q), 1)), Q, np.zeros((len(Q), 1))])
    P = np.clip(C[:, :-1] - C[:, 1:], 1e-7, None)
    return P / P.sum(1, keepdims=True)

def temper(P, T):
    q = np.power(np.clip(P, 1e-9, 1.0), 1.0 / T)
    return q / q.sum(1, keepdims=True)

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
# 1. 建構高品質題組級樹模型特徵矩陣（分塊向量化計算）
# =============================================================================
log(f"===== {VERSION} 開始 =====")
P11 = load_npz_dict(PG_B110)
B11 = load_npz_dict(BAYES_B110)
Z30 = load_npz_dict(PG_V30)

y = B11["y"].astype(np.int64)
nq = B11["n"].astype(np.int64)
cvf = B11["cvf"].astype(np.int64)
pid = Z30["pid"].astype(str)
qid = B11["question_id"]
hd2_q_tr = B11["hd2_q_tr"].astype(bool)
BQ_tr = B11["BQ_tr"].astype(np.float32)
BQ_te = B11["BQ_te"].astype(np.float32)
bq_cols = [str(c) for c in B11["bq_cols"]]

qf, qo = Z30["q_flat"].astype(np.int64), Z30["q_off"].astype(np.int64)
tf, to = Z30["t_flat"].astype(np.int64), Z30["t_off"].astype(np.int64)
nt = np.diff(to).astype(np.int64)
N_G = len(P11["X_own_tr"]); N_T = len(P11["X_own_te"])
N_Q = len(y); N_QT = len(qid)

def pad_idx(flat, off, fill):
    I = np.full((len(off) - 1, MAXG), fill, np.int64)
    for i in range(len(off) - 1):
        s, e = off[i], off[i + 1]
        I[i, :e - s] = flat[s:e]
    return I

QI = pad_idx(qf, qo, N_G)
TI = pad_idx(tf, to, N_T)
del Z30

# 從 P11 抽取 44 個核心逐盤欄位
own_cols = [str(c) for c in P11["own_cols"]]
opp_cols = [str(c) for c in P11["opp_cols"]]
mat_cols = [str(c) for c in P11["mat_cols"]]

SEL_OWN = ["fth_own_e3", "fth_own_e1", "fto_own_e3", "se0_own", "se0_own_w", "se1_own",
           "hs_exp", "v30_nn_t_exp", "v31_nn_t_exp", "v40_nn_t_exp",
           "kg_t_loss", "kg_t_loss_med", "kg_t_top1", "kg_t_logp", "kg_t_rank"]
SEL_OPP = ["fth_opp_e3", "fth_opp_e1", "fto_opp_e3", "se0_opp", "se1_opp",
           "hso_exp", "v30_nn_o_exp", "v31_nn_o_exp", "v31_nn_o_op_exp", "v31_nn_o_mid_exp",
           "v40_nn_o_exp", "v40_nn_o_mid_exp",
           "kg_o_loss", "kg_o_loss_med", "kg_o_top1", "kg_o_logp", "kg_o_rank"]
SEL_MAT = ["kg_final_wr_t", "sl_tanh", "kg_loss_diff", "kg_top1_diff",
           "diff_fth", "diff_fto", "diff_v31_nn", "n_moves"]

def pick_cols(is_test):
    Xo = P11["X_own_te" if is_test else "X_own_tr"]
    Xp = P11["X_opp_te" if is_test else "X_opp_tr"]
    Xm = P11["X_mat_te" if is_test else "X_mat_tr"]
    parts = [
        (P11["s_own_te" if is_test else "s_own_oof"])[:, None],
        (P11["s_opp_te" if is_test else "s_opp_oof"])[:, None],
        (P11["s_opp_corr_te" if is_test else "s_opp_corr_oof"])[:, None],
        (P11["s_joint_te" if is_test else "s_joint_oof"])[:, None],
        Xo[:, [own_cols.index(c) for c in SEL_OWN]],
        Xp[:, [opp_cols.index(c) for c in SEL_OPP]],
        Xm[:, [mat_cols.index(c) for c in SEL_MAT]],
    ]
    return np.hstack(parts).astype(np.float32)

SEL_NAMES = ["s_own", "s_opp", "s_opp_corr", "s_joint"] + SEL_OWN + SEL_OPP + SEL_MAT
G44_tr = pick_cols(False)
G44_te = pick_cols(True)
hd_tr, hd_te = P11["hd_tr"].astype(np.int32), P11["hd_te"].astype(np.int32)
wr_tr, wr_te = P11["wr_tr"].astype(np.float32), P11["wr_te"].astype(np.float32)
del P11, B11

def aggregate_robust_chunked(G_g, hd_g, wr_g, I_pad, chunk=40000):
    """對每題計算 44 欄的 [Mean, Std, Median, Trim20, Q25, Q75] + 政體拆分特徵"""
    n_q, _, n_f = len(I_pad), MAXG, G_g.shape[1]
    N_g = len(G_g)
    G_ext = np.vstack([G_g, np.full((1, n_f), np.nan, np.float32)])
    hd_ext = np.r_[hd_g, 9]
    wr_ext = np.r_[wr_g, np.nan]

    # 預先計算特殊索引 (for regime split)
    reg_cols = ["s_opp_corr", "fth_opp_e3", "hso_exp", "v31_nn_o_exp", "se0_opp", "s_own"]
    r_idx = [SEL_NAMES.index(c) for c in reg_cols]
    i_sown = SEL_NAMES.index("s_own")
    i_sopp = SEL_NAMES.index("s_opp_corr")

    out_main = np.empty((n_q, n_f * 6), np.float32)
    out_reg  = np.empty((n_q, 32), np.float32)

    for s in range(0, n_q, chunk):
        e = min(s + chunk, n_q)
        Ic = I_pad[s:e]
        B = len(Ic)
        M = Ic < N_g
        hc = hd_ext[Ic]
        wc = wr_ext[Ic]
        m01 = M & (hc <= 1)
        has01 = m01.any(1, keepdims=True)
        M_use = np.where(has01, m01, M)                   # 優先僅用 HD<=1 盤

        V = G_ext[Ic]                                     # (B, 20, 44)
        vm = M_use[:, :, None] & np.isfinite(V)           # (B, 20, 44)
        cnt = vm.sum(1)                                   # (B, 44)
        cnt_f = np.maximum(cnt, 1).astype(np.float32)
        V0 = np.where(vm, V, 0.0)
        mu = V0.sum(1) / cnt_f
        sd = np.sqrt(np.maximum(((np.where(vm, V - mu[:, None, :], 0.0)) ** 2).sum(1) / cnt_f, 0.0))
        mu = np.where(cnt > 0, mu, np.nan)
        sd = np.where(cnt > 1, sd, 0.0)

        # 向量化排序求 Median / Q25 / Q75 / 20% 截尾平均
        Vs = np.sort(np.where(vm, V, np.inf), axis=1)     # 有效元素全部集中在前 cnt 個位置
        bi = np.arange(B)[:, None]
        fi = np.arange(n_f)[None, :]
        c_safe = np.maximum(cnt, 1)
        i_med_lo = (c_safe - 1) // 2
        i_med_hi = c_safe // 2
        med = 0.5 * (Vs[bi, i_med_lo, fi] + Vs[bi, i_med_hi, fi])
        i_q25 = np.clip((0.25 * (c_safe - 1)).astype(np.int64), 0, MAXG - 1)
        i_q75 = np.clip((0.75 * (c_safe - 1)).astype(np.int64), 0, MAXG - 1)
        q25 = Vs[bi, i_q25, fi]
        q75 = Vs[bi, i_q75, fi]
        med = np.where(cnt > 0, med, np.nan)
        q25 = np.where(cnt > 0, q25, np.nan)
        q75 = np.where(cnt > 0, q75, np.nan)

        # 20% 截尾平均（前後各截掉 floor(0.2 * cnt) 局，保留中間約 60%）
        pos = np.arange(MAXG)[None, :, None]
        k_trim = (0.20 * cnt).astype(np.int64)[:, None, :]
        keep_trim = (pos >= k_trim) & (pos < (cnt[:, None, :] - k_trim))
        t_cnt = keep_trim.sum(1)
        t_mu = np.where(keep_trim, np.where(np.isfinite(Vs), Vs, 0.0), 0.0).sum(1) / np.maximum(t_cnt, 1)
        t_mu = np.where(t_cnt > 0, t_mu, med)

        out_main[s:e] = np.hstack([mu, sd, med, t_mu, q25, q75]).astype(np.float32)

        # 政體拆分特徵：勝局對手 vs 敗局對手 / HD=0 vs HD=1
        def sub_mean(mask2d, col_ids):
            sub_v = V[:, :, col_ids]
            m_ok = mask2d[:, :, None] & np.isfinite(sub_v)
            cc = m_ok.sum(1)
            return np.where(cc > 0, np.where(m_ok, sub_v, 0.0).sum(1) / np.maximum(cc, 1), np.nan)

        m_win = M_use & np.isfinite(wc) & (wc > 0.5)
        m_los = M_use & np.isfinite(wc) & (wc <= 0.5)
        ow_v = sub_mean(m_win, r_idx)                     # (B, 6)
        ol_v = sub_mean(m_los, r_idx)                     # (B, 6)
        mid_v = 0.5 * (ow_v + ol_v)
        dif_v = ow_v - ol_v

        m_hd0 = M & (hc == 0)
        m_hd1 = M & (hc == 1)
        hd_idx = [i_sopp, i_sown, SEL_NAMES.index("kg_final_wr_t")]
        h0_v = sub_mean(m_hd0, hd_idx)                    # (B, 3)
        h1_v = sub_mean(m_hd1, hd_idx)                    # (B, 3)

        n_eff = M.sum(1).astype(np.float32)
        diff_op_ow = mu[:, i_sopp] - mu[:, i_sown]
        inter_v = np.column_stack([
            diff_op_ow,
            diff_op_ow / np.sqrt(np.maximum(n_eff, 1.0)),
        ])
        out_reg[s:e] = np.hstack([ow_v, ol_v, mid_v, dif_v, h0_v, h1_v, inter_v]).astype(np.float32)

    return out_main, out_reg

log("建構訓練與測試題組穩健特徵...")
M_tr, R_tr = aggregate_robust_chunked(G44_tr, hd_tr, wr_tr, QI)
M_te, R_te = aggregate_robust_chunked(G44_te, hd_te, wr_te, TI)

# 組合全部特徵並加入 BQ + n_games + 1/sqrt(n_games)
X_tr = np.hstack([M_tr, R_tr, BQ_tr, nq[:, None].astype(np.float32), (1.0 / np.sqrt(nq))[:, None].astype(np.float32)]).astype(np.float32)
X_te = np.hstack([M_te, R_te, BQ_te, nt[:, None].astype(np.float32), (1.0 / np.sqrt(nt))[:, None].astype(np.float32)]).astype(np.float32)
del M_tr, R_tr, M_te, R_te, G44_tr, G44_te, BQ_tr, BQ_te
log(f"CatBoost 特徵矩陣完成：X_tr={X_tr.shape}, X_te={X_te.shape} ({X_tr.nbytes / 2**20:.0f} MB)")

# =============================================================================
# 2. 樣本權重與 Fold-0 內部 85/15 玩家驗證 (僅用於鎖定保守固定迭代數)
# =============================================================================
cnt_n = {m: (nq == m).sum() for m in NS}
W_q = np.array([len(nq) / 4.0 / cnt_n[m] for m in nq], np.float32) * np.where(hd2_q_tr, HD2_Q_W, 1.0).astype(np.float32)
W_q = (W_q / W_q.mean()).astype(np.float32)

def find_fixed_iters():
    """只在 Fold 0 訓練折 (cvf != 0) 內切出 85% / 15% 不重疊玩家，尋找固定迭代數"""
    cache_it = os.path.join(PARTS_DIR, "fixed_iters.npz")
    if os.path.exists(cache_it):
        z = load_npz_dict(cache_it)
        its = {k: int(z[k]) for k in z.files}
        log("讀取已快取之固定迭代數：", its)
        return its

    tr0 = np.where(cvf != 0)[0]
    pids0 = np.array(sorted(set(pid[tr0])))
    rng = np.random.default_rng(SEED)
    va_pids = set(rng.choice(pids0, size=max(1, int(0.15 * len(pids0))), replace=False))
    is_in_va = np.array([p in va_pids for p in pid[tr0]])
    itr = tr0[~is_in_va]
    iva = tr0[is_in_va]
    log(f"內層迭代校正 (Fold 0 內部)：in_tr={len(itr):,}, in_va={len(iva):,}")

    # 1. Ord d6 (以最難的門檻 y>4 即 1D vs 2D 探測)
    t4_tr, t4_va = (y[itr] > 4).astype(np.int32), (y[iva] > 4).astype(np.int32)
    m1 = CatBoostClassifier(
        iterations=2400, learning_rate=0.04, depth=6, l2_leaf_reg=15.0,
        loss_function="Logloss", eval_metric="Logloss", border_count=BORDER_CNT,
        task_type="GPU", gpu_ram_part=GPU_RAM, random_seed=SEED, allow_writing_files=False, verbose=0
    )
    m1.fit(X_tr[itr], t4_tr, sample_weight=W_q[itr], eval_set=(X_tr[iva], t4_va), early_stopping_rounds=120, verbose=False)
    it_d6 = int(np.clip(m1.get_best_iteration() * 1.05, 800, 1800))

    # 2. Ord d8
    m2 = CatBoostClassifier(
        iterations=1800, learning_rate=0.035, depth=8, l2_leaf_reg=30.0,
        loss_function="Logloss", eval_metric="Logloss", border_count=BORDER_CNT,
        task_type="GPU", gpu_ram_part=GPU_RAM, random_seed=SEED + 1, allow_writing_files=False, verbose=0
    )
    m2.fit(X_tr[itr], t4_tr, sample_weight=W_q[itr], eval_set=(X_tr[iva], t4_va), early_stopping_rounds=100, verbose=False)
    it_d8 = int(np.clip(m2.get_best_iteration() * 1.05, 600, 1200))

    # 3. MultiClass d6
    m3 = CatBoostClassifier(
        iterations=2500, learning_rate=0.045, depth=6, l2_leaf_reg=15.0,
        loss_function="MultiClass", eval_metric="MultiClass", border_count=BORDER_CNT,
        task_type="GPU", gpu_ram_part=GPU_RAM, random_seed=SEED + 2, allow_writing_files=False, verbose=0
    )
    m3.fit(X_tr[itr], y[itr], sample_weight=W_q[itr], eval_set=(X_tr[iva], y[iva]), early_stopping_rounds=120, verbose=False)
    it_mc = int(np.clip(m3.get_best_iteration() * 1.05, 800, 2000))

    its = dict(d6=it_d6, d8=it_d8, mc=it_mc)
    log(f"內層確定固定迭代數（不觸碰任何外層驗證折）：{its}")
    safe_savez(cache_it, **its)
    return its

FIXED_IT = find_fixed_iters()

# =============================================================================
# 3. 嚴格 5 折外層交叉訓練三大 GPU CatBoost 家族（支援斷點續跑）
# =============================================================================
def run_ordinal_family(name, depth, l2, lr, iters, seed_base):
    part_fn = os.path.join(PARTS_DIR, f"{name}.npz")
    if os.path.exists(part_fn):
        z = load_npz_dict(part_fn)
        eval_all(z["oof"], y, nq, hd2_q_tr, label=f"已快取 {name}")
        return z["oof"], z["P"]

    Qo = np.zeros((N_Q, NR - 1), np.float32)
    Qt = np.zeros((N_QT, NR - 1), np.float32)
    for j in range(NR - 1):
        tj = (y > j).astype(np.int32)
        t_j0 = time.time()
        for k in range(5):
            tr_idx = cvf != k
            va_idx = cvf == k
            clf = CatBoostClassifier(
                iterations=iters, learning_rate=lr, depth=depth, l2_leaf_reg=l2,
                loss_function="Logloss", border_count=BORDER_CNT,
                task_type="GPU", gpu_ram_part=GPU_RAM,
                random_seed=seed_base + j * 10 + k, allow_writing_files=False, verbose=0
            )
            clf.fit(X_tr[tr_idx], tj[tr_idx], sample_weight=W_q[tr_idx])
            Qo[va_idx, j] = clf.predict_proba(X_tr[va_idx])[:, 1].astype(np.float32)
            Qt[:, j] += clf.predict_proba(X_te)[:, 1].astype(np.float32) / 5.0
        log(f"[{name}] 門檻 y>{RANKS[j]} (j={j}/8) 5 折完成，耗時 {time.time() - t_j0:.1f}s")

    Po = cum_to_probs(Qo).astype(np.float32)
    Pt = cum_to_probs(Qt).astype(np.float32)
    eval_all(Po, y, nq, hd2_q_tr, label=name)
    safe_savez(part_fn, oof=Po, P=Pt)
    return Po, Pt

def run_multiclass_family(name, depth, l2, lr, iters, seed_base):
    part_fn = os.path.join(PARTS_DIR, f"{name}.npz")
    if os.path.exists(part_fn):
        z = load_npz_dict(part_fn)
        eval_all(z["oof"], y, nq, hd2_q_tr, label=f"已快取 {name}")
        return z["oof"], z["P"]

    Po = np.zeros((N_Q, NR), np.float32)
    Pt = np.zeros((N_QT, NR), np.float32)
    for k in range(5):
        t_k0 = time.time()
        tr_idx = cvf != k
        va_idx = cvf == k
        clf = CatBoostClassifier(
            iterations=iters, learning_rate=lr, depth=depth, l2_leaf_reg=l2,
            loss_function="MultiClass", border_count=BORDER_CNT,
            task_type="GPU", gpu_ram_part=GPU_RAM,
            random_seed=seed_base + k, allow_writing_files=False, verbose=0
        )
        clf.fit(X_tr[tr_idx], y[tr_idx], sample_weight=W_q[tr_idx])
        Po[va_idx] = clf.predict_proba(X_tr[va_idx]).astype(np.float32)
        Pt += clf.predict_proba(X_te).astype(np.float32) / 5.0
        log(f"[{name}] Fold {k} 完成，耗時 {time.time() - t_k0:.1f}s")

    eval_all(Po, y, nq, hd2_q_tr, label=name)
    safe_savez(part_fn, oof=Po, P=Pt)
    return Po, Pt

o_d6, p_d6 = run_ordinal_family("CB_Ord_d6", depth=6, l2=15.0, lr=0.04,  iters=FIXED_IT["d6"], seed_base=SEED + 100)
o_d8, p_d8 = run_ordinal_family("CB_Ord_d8", depth=8, l2=30.0, lr=0.035, iters=FIXED_IT["d8"], seed_base=SEED + 200)
o_mc, p_mc = run_multiclass_family("CB_Multi_d6", depth=6, l2=15.0, lr=0.045, iters=FIXED_IT["mc"], seed_base=SEED + 300)

FAM_NAMES = np.array(["CB_Ord_d6", "CB_Ord_d8", "CB_Multi_d6"])
FAM_OOF = np.stack([o_d6, o_d8, o_mc]).astype(np.float32)
FAM_P   = np.stack([p_d6, p_d8, p_mc]).astype(np.float32)

oof_b130 = (0.40 * o_d6 + 0.35 * o_d8 + 0.25 * o_mc).astype(np.float32)
P_b130   = (0.40 * p_d6 + 0.35 * p_d8 + 0.25 * p_mc).astype(np.float32)
eval_all(oof_b130, y, nq, hd2_q_tr, label=f"{VERSION} 三族 GPU CatBoost 集成")

if os.path.exists(MILE_NPZ):
    mz = load_npz_dict(MILE_NPZ)
    ref_s, _, _ = eval_all(mz["oof"], y, nq, hd2_q_tr, label="主線 MILE v10.3.4 基準")
    for w in [0.1, 0.2, 0.3, 0.4, 0.5]:
        eval_all((1 - w) * mz["oof"] + w * oof_b130, y, nq, hd2_q_tr, label=f"MILE + {TAG} (w={w})")

if os.path.exists(MILB_NPZ):
    mb = load_npz_dict(MILB_NPZ)
    eval_all(mb["oof"], y, nq, hd2_q_tr, label="分支 B MIL (B121)")
    for w in [0.15, 0.25, 0.35]:
        eval_all((1 - w) * mb["oof"] + w * oof_b130, y, nq, hd2_q_tr, label=f"B121 + {TAG} (w={w})")

safe_savez(
    os.path.join(WORK_DIR, f"catB_{TAG}.npz"),
    names=FAM_NAMES,
    oof_all=FAM_OOF,
    P_all=FAM_P,
    oof=oof_b130,
    P=P_b130,
    y=y,
    n=nq,
    cvf=cvf,
    question_id=qid,
)
log(f"已存檔至 {WORK_DIR}\\catB_{TAG}.npz")
log(f"===== {VERSION} 完成，總耗時 {time.time() - T0:.1f}s =====")
