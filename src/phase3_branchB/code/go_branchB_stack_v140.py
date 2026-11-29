# =============================================================================
# AI CUP 2026 圍棋棋力預測 — 分支 B：嚴格 OOF 盤數感知集成 (Meta-Stacker) 與完整稽核
# 程式版本：B-v1.4.0   建立日期：2026-11-19
# 核心功能：
#   1. 彙整主線 (MILE v10.3.4 / v9.5.2 / v30+v31+v40 MIL) 與分支 B 全家族模型：
#      - B110: 階層貝氏 + Elo-BT 對局模型
#      - B121: FusedMIL_BQnolp / FusedMIL_BQfull / DualFiLM_PA3 / DualLite_BQnolp / SetTrans_BQnolp
#      - B130: CB_Ord_d6 / CB_Ord_d8 / CB_Multi_d6 (GPU CatBoost)
#   2. 嚴格依玩家 5 折 (cvf) 做折外集成（所有權重、溫度、Meta-MLP 皆只看 cvf!=k）：
#      - Method 1 (PerN_Simplex) : 依盤數 n=5/10/15/20 分組求解軟max單純形權重 + 溫度校正
#      - Method 2 (Meta_OrdMLP)  : 淺層強正則序數 Meta-MLP（3 種子，固定 3 輪）
#      - Method 3 (Meta_Blend)   : 折內校準融合 Method 1 + Method 2
#      同時分別驗證「純分支 B（完全不用主線）」與「分支 B + 主線聯軍」兩條路線。
#   3. 印出完整稽核報表（eq4, 5/10/15/20, HD<=1, Macro, NLL, 各等級分數, 混淆矩陣, 殘差檢定, 測試分布），
#      僅當本機嚴格 OOF eq4 勝過 MILE (0.7279) 時，才輸出符合格式之提交檔（檔名絕不含「-」）。
# 執行環境：Python 3.10+、PyTorch CUDA、scipy、pandas（約 1~2 分鐘）
# =============================================================================

# ============================== 參數區 =======================================
VERSION    = "B-v1.4.0"
TAG        = "B140"
WORK_DIR   = r"D:\圍棋\分支B\work"
SUBMIT_DIR = r"D:\圍棋\分支B\summit"
SAMPLE_CSV = r"D:\圍棋\Data_set\棋力預測\test\sample_submission_rank.csv"
PG_V30     = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\pergame_v10.3.0.npz"

# 主線產物（唯讀）
MILE_NPZ   = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\test_probs_v10.3.4.npz"
V952_NPZ   = r"D:\圍棋\Claude\棋力預測\程式\work_v9.5.0\test_probs_v9.5.2.npz"
MILALL_NPZ = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\mil_v10.3.4_all.npz"

# 分支 B 產物
B110_NPZ   = WORK_DIR + r"\bayes_B110.npz"
B121_NPZ   = WORK_DIR + r"\milB_B121.npz"
B130_NPZ   = WORK_DIR + r"\catB_B130.npz"

META_SEEDS  = [42, 7, 11]
META_EPOCHS = 3
META_BATCH  = 2048
META_LR     = 1e-3
META_WD     = 5e-3
META_DROP   = 0.35
SEED        = 20261119
# ============================================================================

import os, sys, math, time, datetime, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize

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
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()

W_NP = np.zeros((NR, NR), np.float64)
for i in range(NR):
    W_NP[i, i] = 1.0
    if i > 0: W_NP[i, i - 1] = E1
    if i + 1 < NR: W_NP[i, i + 1] = E1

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

def eval_full(P, y, n, hd2_mask=None, label=""):
    pr = pick(P)
    sc = score_arr(pr, y)
    byn = {k: round(float(sc[n == k].mean()), 4) for k in NS}
    eq4 = float(np.mean(list(byn.values())))
    nll = float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-7, 1.0)).mean())
    macro = float(np.mean([np.mean([sc[(y == r) & (n == k)].mean() for k in NS]) for r in range(NR)]))
    msg = f"[{label:28s}] eq4={eq4:.4f} {byn} NLL={nll:.4f} Macro={macro:.4f}"
    if hd2_mask is not None:
        m01 = ~hd2_mask
        eq4_01 = float(np.mean([sc[m01 & (n == k)].mean() for k in NS]))
        msg += f" HD<=1={eq4_01:.4f}"
    log(msg)
    return eq4, byn, nll, macro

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
# 1. 載入所有模型 OOF / Test 機率並強制驗證順序一致
# =============================================================================
log(f"===== {VERSION} 開始 =====")
B11 = load_npz_dict(B110_NPZ)
B12 = load_npz_dict(B121_NPZ)
B13 = load_npz_dict(B130_NPZ)

y = B11["y"].astype(np.int64)
nq = B11["n"].astype(np.int64)
cvf = B11["cvf"].astype(np.int64)
qid = B11["question_id"]
hd2_q_tr = B11["hd2_q_tr"].astype(bool)
BQ_tr, BQ_te = B11["BQ_tr"].astype(np.float32), B11["BQ_te"].astype(np.float32)
bq_cols = [str(c) for c in B11["bq_cols"]]

for nm_z, Zx in [("B121", B12), ("B130", B13)]:
    assert (Zx["y"] == y).all() and (Zx["n"] == nq).all() and (Zx["question_id"] == qid).all(), f"{nm_z} 題目不一致"

models_B = []
models_B.append(("B110_Bayes", B11["oof"].astype(np.float32), B11["P"].astype(np.float32)))
for i, nm in enumerate(B12["arch_names"]):
    models_B.append((f"B121_{str(nm)}", B12["arch_oof"][i].astype(np.float32), B12["arch_P"][i].astype(np.float32)))
for i, nm in enumerate(B13["names"]):
    models_B.append((f"B130_{str(nm)}", B13["oof_all"][i].astype(np.float32), B13["P_all"][i].astype(np.float32)))

models_M = []
mz_mile = load_npz_dict(MILE_NPZ)
assert (mz_mile["y"] == y).all() and (mz_mile["question_id"] == qid).all(), "MILE 不一致"
mz_v952 = load_npz_dict(V952_NPZ)
assert (mz_v952["y"] == y).all() and (mz_v952["question_id"] == qid).all(), "v952 不一致"
models_M.append(("ML_v952", (mz_v952["oof"] / mz_v952["oof"].sum(1, keepdims=True)).astype(np.float32),
                            (mz_v952["P"]   / mz_v952["P"].sum(1, keepdims=True)).astype(np.float32)))

mz_all = load_npz_dict(MILALL_NPZ)
assert (mz_all["y"] == y).all()
ml_names = [str(x) for x in mz_all["names"]]
for pref in ("v30", "v31", "v40"):
    idx = [i for i, s in enumerate(ml_names) if s.startswith(pref)]
    models_M.append((f"ML_MIL_{pref}", mz_all["oof"][idx].mean(0).astype(np.float32), mz_all["P"][idx].mean(0).astype(np.float32)))

log("--- 各候選家族獨立表現 (OOF 465,560 題) ---")
eval_full(mz_mile["oof"], y, nq, hd2_q_tr, label="主線基準 MILE v10.3.4")
for nm, po, _ in models_M + models_B:
    eval_full(po, y, nq, hd2_q_tr, label=nm)

# =============================================================================
# 2. Method 1: 依盤數 n 分組之嚴格 OOF 單純形權重 + 溫度校正 (PerN_Simplex)
# =============================================================================
def optimize_weights_and_temp(Ps_tr, y_tr, reg=2e-3):
    """在訓練折內最小化 (0.65 * NLL + 0.35 * (-log E[W])) + 微弱均勻先驗正則"""
    M = len(Ps_tr)
    # Ps_tr: (M, N, 10)
    w_y = W_NP[y_tr]  # (N, 10)
    # 用於加速最佳化：隨機抽樣最多 60,000 題或全量？372,448 / 4 ≈ 93,000 題極快，全量計算僅 ~0.005s/iter
    Ps_f64 = np.asarray(Ps_tr, dtype=np.float64)
    idx_ar = np.arange(len(y_tr))

    def loss_fn(params):
        a = params[:M]
        a = a - a.max()
        w = np.exp(a); w /= w.sum()
        T = math.exp(np.clip(params[M], -0.8, 0.8))
        Pmix = np.tensordot(w, Ps_f64, axes=(0, 0))
        Pcal = np.power(np.clip(Pmix, 1e-8, 1.0), 1.0 / T)
        Pcal /= Pcal.sum(1, keepdims=True)
        nll = -np.log(np.clip(Pcal[idx_ar, y_tr], 1e-8, 1.0)).mean()
        exp_sc = (w_y * Pcal).sum(1)
        nlexp = -np.log(np.clip(exp_sc, 1e-8, 1.0)).mean()
        return 0.65 * nll + 0.35 * nlexp + reg * float(np.sum(a * a))

    x0 = np.zeros(M + 1, np.float64)
    res = minimize(loss_fn, x0, method="L-BFGS-B", options=dict(maxiter=120, ftol=1e-7))
    a = res.x[:M]; a -= a.max()
    w = np.exp(a); w /= w.sum()
    T = math.exp(np.clip(res.x[M], -0.8, 0.8))
    return w, T

def run_pern_simplex(model_list, tag_name):
    names = [m[0] for m in model_list]
    Ps_tr_all = np.stack([m[1] for m in model_list], axis=0)   # (M, N_Q, 10)
    Ps_te_all = np.stack([m[2] for m in model_list], axis=0)   # (M, N_QT, 10)
    # 測試集盤數
    # 從 B110 已知順序：與 sample_submission 相同，我們可從 test_probs_v10.3.4 / pergame_v10.3.0 取 nt
    z30 = load_npz_dict(PG_V30)
    nt = np.diff(z30["t_off"]).astype(np.int64)
    del z30

    oof = np.zeros((len(y), NR), np.float32)
    pt  = np.zeros((len(qid), NR), np.float32)
    w_summary = {ng: np.zeros(len(names), np.float64) for ng in NS}
    t_summary = {ng: 0.0 for ng in NS}

    for k in range(5):
        tr_m = (cvf != k)
        va_m = (cvf == k)
        for ng in NS:
            m_tr = tr_m & (nq == ng)
            m_va = va_m & (nq == ng)
            m_te = (nt == ng)
            w, T = optimize_weights_and_temp(Ps_tr_all[:, m_tr, :], y[m_tr])
            w_summary[ng] += w / 5.0
            t_summary[ng] += T / 5.0
            if m_va.any():
                pm = np.tensordot(w, Ps_tr_all[:, m_va, :], axes=(0, 0))
                oof[m_va] = temper(pm, T).astype(np.float32)
            if m_te.any():
                pm_t = np.tensordot(w, Ps_te_all[:, m_te, :], axes=(0, 0))
                pt[m_te] += temper(pm_t, T).astype(np.float32) / 5.0

    log(f"[{tag_name}] PerN_Simplex 5 折平均權重與溫度：")
    for ng in NS:
        top_w = ", ".join(f"{nm}:{wt:.2f}" for nm, wt in sorted(zip(names, w_summary[ng]), key=lambda x: -x[1]) if wt >= 0.02)
        log(f"  n={ng:2d} (T={t_summary[ng]:.3f}): {top_w}")
    eval_full(oof, y, nq, hd2_q_tr, label=f"{tag_name}_Simplex")
    return oof, pt

# =============================================================================
# 3. Method 2: 嚴格 OOF 淺層強正則序數 Meta-MLP (Meta_OrdMLP)
# =============================================================================
class MetaOrdMLP(nn.Module):
    def __init__(self, d_in, drop=META_DROP):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(drop * 0.4),
            nn.Linear(d_in, 128), nn.GELU(), nn.Dropout(drop),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(drop),
            nn.Linear(64, NR - 1),
        )
    def forward(self, x):
        return self.net(x)

def build_meta_features(model_list):
    z30 = load_npz_dict(PG_V30)
    nt = np.diff(z30["t_off"]).astype(np.int64)
    del z30
    ranks = np.arange(NR, dtype=np.float32)
    def feat_one(Ps):
        # Ps: list of (N, 10)
        blocks = []
        for P in Ps:
            lp = np.log(np.clip(P, 1e-6, 1.0))
            lp = lp - lp.mean(1, keepdims=True)
            ex = (P * ranks).sum(1, keepdims=True)
            en = -(P * np.log(np.clip(P, 1e-6, 1.0))).sum(1, keepdims=True)
            blocks += [lp, ex, en]
        return np.hstack(blocks).astype(np.float32)

    F_tr = feat_one([m[1] for m in model_list])
    F_te = feat_one([m[2] for m in model_list])

    ctx_cols = ["hd1_rate", "is_black_m", "opp_minus_own", "r_bt_mle", "prec_bt", "wr_m"]
    cidx = [bq_cols.index(c) for c in ctx_cols]
    C_tr = np.hstack([BQ_tr[:, cidx], (1.0 / np.sqrt(nq))[:, None]]).astype(np.float32)
    C_te = np.hstack([BQ_te[:, cidx], (1.0 / np.sqrt(nt))[:, None]]).astype(np.float32)
    n_oh_tr = np.stack([(nq == m) for m in NS], 1).astype(np.float32)
    n_oh_te = np.stack([(nt == m) for m in NS], 1).astype(np.float32)
    return np.hstack([F_tr, C_tr]), np.hstack([F_te, C_te]), n_oh_tr, n_oh_te

def run_meta_ord_mlp(model_list, tag_name):
    X_raw_tr, X_raw_te, noh_tr, noh_te = build_meta_features(model_list)
    thr_t = torch.arange(NR - 1, device=DEV, dtype=torch.float32)
    oof_seeds, pt_seeds = [], []

    for seed in META_SEEDS:
        Qo = np.zeros((len(y), NR - 1), np.float32)
        Qt = np.zeros((len(qid), NR - 1), np.float32)
        for k in range(5):
            tr_idx = np.where(cvf != k)[0]
            va_idx = np.where(cvf == k)[0]
            med = np.nanmedian(X_raw_tr[tr_idx], 0)
            q1, q3 = np.nanpercentile(X_raw_tr[tr_idx], [25, 75], 0)
            sc = np.where((q3 - q1) > 1e-6, q3 - q1, np.nanstd(X_raw_tr[tr_idx], 0) + 1e-6)
            sc = np.where(sc > 1e-6, sc, 1.0)
            Ztr = np.hstack([np.clip(np.nan_to_num((X_raw_tr - med) / sc, nan=0.0), -6, 6), noh_tr]).astype(np.float32)
            Zte = np.hstack([np.clip(np.nan_to_num((X_raw_te - med) / sc, nan=0.0), -6, 6), noh_te]).astype(np.float32)

            torch.manual_seed(seed * 10 + k)
            rng = np.random.default_rng(seed * 10 + k)
            model = MetaOrdMLP(Ztr.shape[1]).to(DEV)
            opt = torch.optim.AdamW(model.parameters(), lr=META_LR, weight_decay=META_WD)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=META_LR * 2.0, total_steps=META_EPOCHS * math.ceil(len(tr_idx) / META_BATCH), pct_start=0.2)
            for ep in range(META_EPOCHS):
                model.train()
                perm = rng.permutation(tr_idx)
                for s in range(0, len(perm), META_BATCH):
                    b = perm[s:s + META_BATCH]
                    xb = torch.tensor(Ztr[b], device=DEV)
                    T = (torch.tensor(y[b], device=DEV).unsqueeze(1) > thr_t).float()
                    loss = F.binary_cross_entropy_with_logits(model(xb), T)
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
            model.eval()
            with torch.no_grad():
                for s in range(0, len(va_idx), 8192):
                    b = va_idx[s:s + 8192]
                    Qo[b] = torch.sigmoid(model(torch.tensor(Ztr[b], device=DEV))).cpu().numpy()
                Qt += torch.sigmoid(model(torch.tensor(Zte, device=DEV))).cpu().numpy() / 5.0
            del model, opt

        P_s = cum_to_probs(Qo).astype(np.float32)
        T_s = cum_to_probs(Qt).astype(np.float32)
        oof_seeds.append(P_s)
        pt_seeds.append(T_s)

    oof = np.mean(oof_seeds, 0).astype(np.float32)
    pt  = np.mean(pt_seeds, 0).astype(np.float32)
    eval_full(oof, y, nq, hd2_q_tr, label=f"{tag_name}_MetaMLP")
    return oof, pt

# =============================================================================
# 4. 折內無洩漏融合 Method 1 + Method 2，比較「純分支 B」vs「分支 B + 主線」
# =============================================================================
def blend_methods_cv(oof1, pt1, oof2, pt2, tag_name):
    oof = np.zeros_like(oof1)
    pt  = np.zeros_like(pt1)
    ws, ts = [], []
    for k in range(5):
        tr_m = (cvf != k); va_m = (cvf == k)
        best = (-1.0, 0.5, 1.0)
        for w in [0.0, 0.3, 0.5, 0.7, 1.0]:
            for T in [1.0, 1.15, 1.3]:
                pm = temper((1.0 - w) * oof1[tr_m] + w * oof2[tr_m], T)
                sc_ = float(np.mean([score_arr(pick(pm), y[tr_m])[nq[tr_m] == ng].mean() for ng in NS]))
                if sc_ > best[0]:
                    best = (sc_, w, T)
        _, w, T = best
        ws.append(w); ts.append(T)
        oof[va_m] = temper((1.0 - w) * oof1[va_m] + w * oof2[va_m], T)
        pt += temper((1.0 - w) * pt1 + w * pt2, T) / 5.0
    log(f"[{tag_name}] 折內選權重 w_MLP={ws}, T={ts}")
    eq4, byn, nll, macro = eval_full(oof, y, nq, hd2_q_tr, label=tag_name)
    return oof, pt, eq4

log("\n=== 路線 1：純分支 B (完全不依賴主線 MILE / v952) ===")
oof_B_s, pt_B_s = run_pern_simplex(models_B, "BranchB_Only")
oof_B_m, pt_B_m = run_meta_ord_mlp(models_B, "BranchB_Only")
oof_B_fin, pt_B_fin, eq4_B = blend_methods_cv(oof_B_s, pt_B_s, oof_B_m, pt_B_m, "純分支B_集成")

log("\n=== 路線 2：分支 B + 主線全家族聯軍 ===")
models_ALL = models_M + models_B
oof_F_s, pt_F_s = run_pern_simplex(models_ALL, "Full_Stack")
oof_F_m, pt_F_m = run_meta_ord_mlp(models_ALL, "Full_Stack")
oof_F_fin, pt_F_fin, eq4_F = blend_methods_cv(oof_F_s, pt_F_s, oof_F_m, pt_F_m, "分支B+主線_集成")

# 檢查直接與 MILE 線性混合會不會更穩
oof_mile, pt_mile = mz_mile["oof"].astype(np.float32), mz_mile["P"].astype(np.float32)
eq4_mile = eval_full(oof_mile, y, nq, hd2_q_tr, label="MILE_Ref")[0]

# 在 5 折外層再做一次保守檢驗：比較 Full_Stack 與 0.5*MILE + 0.5*Full_Stack
oof_cons = np.zeros_like(oof_F_fin)
pt_cons  = np.zeros_like(pt_F_fin)
for k in range(5):
    tr_m = (cvf != k); va_m = (cvf == k)
    best = (-1.0, 1.0)
    for alpha in [0.5, 0.7, 0.85, 1.0]:
        pm = (1.0 - alpha) * oof_mile[tr_m] + alpha * oof_F_fin[tr_m]
        sc_ = float(np.mean([score_arr(pick(pm), y[tr_m])[nq[tr_m] == ng].mean() for ng in NS]))
        if sc_ > best[0]:
            best = (sc_, alpha)
    alpha = best[1]
    oof_cons[va_m] = (1.0 - alpha) * oof_mile[va_m] + alpha * oof_F_fin[va_m]
    pt_cons += ((1.0 - alpha) * pt_mile + alpha * pt_F_fin) / 5.0
eq4_cons, _, _, _ = eval_full(oof_cons, y, nq, hd2_q_tr, label="最終穩健集成")

use_final = (oof_cons, pt_cons, eq4_cons) if eq4_cons >= eq4_F else (oof_F_fin, pt_F_fin, eq4_F)
OOF_FIN, PT_FIN, EQ4_FIN = use_final

# =============================================================================
# 5. 完整稽核與測試提交檢查
# =============================================================================
pr_m = pick(oof_mile); sc_m = score_arr(pr_m, y)
pr_b = pick(oof_B_fin); sc_b = score_arr(pr_b, y)
pr_f = pick(OOF_FIN); sc_f = score_arr(pr_f, y)

log("\n=== 各等級得分比較 (D ~ 6D) ===")
for r in range(NR):
    mr = (y == r)
    log(f"  {RANKS[r]:2s}: MILE={sc_m[mr].mean():.4f} | 純分支B={sc_b[mr].mean():.4f} | 最終集成={sc_f[mr].mean():.4f} (差值 {sc_f[mr].mean()-sc_m[mr].mean():+.4f})")

cm = np.zeros((NR, NR), int)
np.add.at(cm, (y, pr_f), 1)
cm_p = np.round(100.0 * cm / cm.sum(1, keepdims=True), 1)
log("\n=== 最終集成混淆矩陣 (%) ===\n" + pd.DataFrame(cm_p, index=RANKS, columns=RANKS).to_string())

# 殘差相關診斷 (n=20, HD<=1)
z30 = load_npz_dict(PG_V30)
qf, qo = z30["q_flat"].astype(np.int64), z30["q_off"].astype(np.int64)
FTH = z30["FTH"].astype(np.float32)
def _fth_exp(slc, cnt):
    lp = slc / np.maximum(cnt, 1.0)[:, None]; lp -= lp.mean(1, keepdims=True)
    z = (lp * np.maximum(cnt, 1.0)[:, None]) / 3.0; z -= z.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    return (p * np.arange(NR)).sum(1)
fth_diff_g = _fth_exp(FTH[:, NR + 1:2 * NR + 1], FTH[:, 2 * NR + 1]) - _fth_exp(FTH[:, :NR], FTH[:, NR])
m20_01 = (nq == 20) & (~hd2_q_tr)
q_fth_diff = np.array([fth_diff_g[qf[qo[i]:qo[i + 1]]].mean() for i in np.where(m20_01)[0]])
exp_fin = (OOF_FIN * np.arange(NR)).sum(1)
log(f"殘差診斷 (n=20, HD<=1) corr(y - E[y], q_fth_opp - q_fth_own)：{np.corrcoef(y[m20_01] - exp_fin[m20_01], q_fth_diff)[0, 1]:+.4f}（MILE 原為 +0.1177）")

# 測試集預測分布比較
t_pr_m = [RANKS[i] for i in pick(pt_mile)]
t_pr_b = [RANKS[i] for i in pick(pt_B_fin)]
t_pr_f = [RANKS[i] for i in pick(PT_FIN)]
log("\n=== 測試集 800 題分布檢查 ===")
log("MILE  800:", dict(pd.Series(t_pr_m).value_counts().reindex(RANKS, fill_value=0)))
log("純分支B800:", dict(pd.Series(t_pr_b).value_counts().reindex(RANKS, fill_value=0)))
log("最終  800:", dict(pd.Series(t_pr_f).value_counts().reindex(RANKS, fill_value=0)))
log("最終 Public 400 :", dict(pd.Series(t_pr_f[:400]).value_counts().reindex(RANKS, fill_value=0)))
log("最終 Private 400:", dict(pd.Series(t_pr_f[400:]).value_counts().reindex(RANKS, fill_value=0)))
log(f"與主線 MILE 答案一致率：純分支B={np.mean(np.array(t_pr_b)==np.array(t_pr_m)):.3f}, 最終集成={np.mean(np.array(t_pr_f)==np.array(t_pr_m)):.3f}")

# 存檔
safe_savez(
    os.path.join(WORK_DIR, f"branchB_{TAG}.npz"),
    oof=OOF_FIN.astype(np.float32),
    P=PT_FIN.astype(np.float32),
    oof_Bonly=oof_B_fin.astype(np.float32),
    P_Bonly=pt_B_fin.astype(np.float32),
    y=y,
    n=nq,
    cvf=cvf,
    question_id=qid,
)
log(f"已存主相容機率檔：{WORK_DIR}\\branchB_{TAG}.npz")

# 提交檔驗證與儲存（僅在嚴格勝過 MILE 時產生）
if EQ4_FIN > eq4_mile:
    samp = pd.read_csv(SAMPLE_CSV, dtype=str)
    sub = pd.DataFrame({"question_id": qid, "pred_rank": t_pr_f})
    assert list(sub.columns) == ["question_id", "pred_rank"], "欄位名稱不符"
    assert len(sub) == 800, f"列數應為 800，實際 {len(sub)}"
    assert (sub["question_id"].values == samp["question_id"].values).all(), "question_id 順序與官方範例不符"
    assert sub["pred_rank"].isin(RANKS).all(), "出現非法等級字串"
    assert not sub.isna().any().any(), "出現 NaN"
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    csv_fn = os.path.join(SUBMIT_DIR, f"{TAG}_STK_{stamp}.csv")
    assert "-" not in os.path.basename(csv_fn), "檔名不可包含 -"
    sub.to_csv(csv_fn, index=False, encoding="utf-8")
    log(f"已通過全項格式驗證並輸出提交檔：{csv_fn} (OOF eq4={EQ4_FIN:.4f}, 提升 {EQ4_FIN - eq4_mile:+.4f})")
else:
    log(f"未超越主線 MILE ({EQ4_FIN:.4f} <= {eq4_mile:.4f})，依規範不輸出提交檔。")

log(f"===== {VERSION} 完成，總耗時 {time.time() - T0:.1f}s =====")
