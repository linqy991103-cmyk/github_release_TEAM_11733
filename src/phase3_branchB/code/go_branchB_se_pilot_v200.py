# =============================================================================
# AI CUP 2026 圍棋棋力預測 — 分支 B Pilot 2A：特徵瀑布消融 + 4 個官方 SE 模型全盤推論驗證
# 程式版本：B-v2.0.0   建立日期：2026-11-19
# 核心目標：
#   1. Feature-Family Ablation Waterfall：於 197,554 訓練盤 (HD<=1) 用嚴格玩家 5 折 (g_cvf)
#      拆解 v1 / v30_nn / v31_nn / v40_nn / KG / HS+OS / SE_old / FTH+FTO 單盤貢獻與邊際增量。
#   2. 透過 FTH bytes 精確對齊 pergame_v10.3.0.npz <-> fth_train.npz <-> train_{r}.csv，
#      自 Fold-0 (g_cvf==0, HD<=1) 抽取 3,000 盤 (每段位 300 盤) 建立無洩漏試點並以 player_id 切內層 5 折。
#   3. Numba 高速棋盤重播 + 驗證 se_infty_go.pt 輸入方向 (flip=True vs flip=False) 與 SE_old 相關性。
#   4. 單次遍歷全盤狀態 [0..T]，於 3,000 盤上同時跑完 4 個官方 SE TorchScript 模型：
#      se_go.pt / se_infty_go.pt / se_infty_go_2rank.pt / se_infty_go_3rank.pt，
#      提取 score/weight/value/wloss/policy_logp/top1/top3/rank/entropy/logit_gap + 早中尾盤分段，
#      並實測 RTX 3060 Ti 吞吐量 (pos/sec) 與 207,554 盤預估總耗時。
#   5. 於 3,000 盤試點做同場內層 5 折頭對頭消融，驗證全盤 4 模型 SE 對現有 546 特徵的邊際增益。
# =============================================================================

# ============================== 參數區 =======================================
VERSION          = "B-v2.0.0"
TAG              = "B200"
PG_V30           = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\pergame_v10.3.0.npz"
PG_V31           = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\v31\pergame_v10.3.0.npz"
PG_V40           = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\v40\pergame_v10.3.0.npz"
PG_B110          = r"D:\圍棋\分支B\work\pergame_oof_B110.npz"
FTH_TRAIN        = r"D:\圍棋\Claude\棋力預測\程式\work_v9.1.0\fth_train.npz"
TRAIN_DIR        = r"D:\圍棋\Data_set\棋力預測\train"
SE_DIR           = r"D:\圍棋\ChatGPT\棋力預測\程式\artifacts_v6.0.0\external"
SE_MODELS        = ["se_go.pt", "se_infty_go.pt", "se_infty_go_2rank.pt", "se_infty_go_3rank.pt"]
WORK_DIR         = r"D:\圍棋\分支B\work"
PILOT_IDX_PATH   = r"D:\圍棋\分支B\work\pilot3k_fold0_idx.npz"
FORCE_REBUILD_PART12 = False

N_PILOT_PER_RANK = 300       # Fold-0 每段位抽樣數 (合計 3,000 盤)
BATCH_GAMES      = 96        # 每次組裝並送 GPU 跑 4 模型的局數塊大小
BATCH_POS        = 1024      # GPU 前向 batch size (FP16)
RIDGE_ALPHA      = 300.0
HS_TEMP          = 20.0
FTH_TEMP         = 3.0
SEED             = 20261119
# ============================================================================

import os, re, sys, time, math, warnings
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from numba import njit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

os.makedirs(WORK_DIR, exist_ok=True)
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
RANK_TO_IDX = {r: i for i, r in enumerate(RANKS)}
NR = len(RANKS)
E1 = 1.0 / math.e
T0 = time.time()


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} {time.time() - T0:6.1f}s]", *a, flush=True)


def load_npz_dict(path):
    with open(path, "rb") as fh:
        z = np.load(fh, allow_pickle=True)
        return {k: z[k] for k in z.files}


def safe_savez(path, **kwargs):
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


def fit_norm_clip(X, clip=6.0):
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
    sc = np.where(np.isfinite(q3 - q1) & ((q3 - q1) > 1e-6), q3 - q1, np.nanstd(X, axis=0) + 1e-6)
    sc = np.where(np.isfinite(sc) & (sc > 1e-6), sc, 1.0)
    return med.astype(np.float32), sc.astype(np.float32)


def apply_norm_clip(X, med, sc, clip=6.0):
    Z = (X - med) / sc
    return np.clip(np.nan_to_num(Z, nan=0.0, posinf=clip, neginf=-clip), -clip, clip).astype(np.float32)


def ridge_pred(Xtr, ytr, Xva, alpha=RIDGE_ALPHA):
    d = Xtr.shape[1]
    mu = float(ytr.mean())
    yc = ytr - mu
    XtX = Xtr.T @ Xtr
    XtX[np.diag_indices(d)] += alpha
    w = np.linalg.solve(XtX.astype(np.float64), (Xtr.T @ yc).astype(np.float64))
    return (Xva @ w.astype(np.float32)) + mu


# =============================================================================
# Part 1: Feature-Family Ablation Waterfall (HD <= 1, 嚴格玩家 5 折 g_cvf)
# =============================================================================
log(f"===== {VERSION} 開始 (PyTorch {torch.__version__}, CUDA={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) =====")
log("Part 1: 載入 pergame_v10.3.0 (v30/v31/v40) 與 pergame_oof_B110.npz...")
Z30 = load_npz_dict(PG_V30)
Z31 = load_npz_dict(PG_V31)
Z40 = load_npz_dict(PG_V40)
B110 = load_npz_dict(PG_B110)

g_cvf = B110["g_cvf"].astype(np.int64)
g_y   = B110["g_y"].astype(np.int64)
hd_tr = B110["hd_tr"].astype(np.int64)
m01   = (hd_tr <= 1)
idx01 = np.where(m01)[0]
y01   = g_y[m01]
cvf01 = g_cvf[m01]
log(f"全訓練盤 {len(g_y):,}，其中 HD<=1 共 {len(idx01):,} 盤 (排除 HD>=2 {(~m01).sum():,} 盤)")


def build_hs_os_block(S, C):
    m = S / np.maximum(C, 1.0)[:, None]
    mc = m - np.nanmean(m, 1, keepdims=True)
    z = np.clip((mc - np.nanmax(mc, 1, keepdims=True)) * HS_TEMP, -50, 0)
    p = np.exp(z)
    p /= np.maximum(np.nansum(p, 1, keepdims=True), 1e-9)
    exp_ = (p * np.arange(m.shape[1])).sum(1, keepdims=True)
    ent_ = -(p * np.log(np.clip(p, 1e-9, 1.0))).sum(1, keepdims=True)
    cnt_ = np.log1p(np.maximum(C, 0.0))[:, None]
    return np.hstack([mc, exp_, ent_, cnt_]).astype(np.float32)


def build_se_old_block(SE):
    se = SE.reshape(len(SE), 2, 11)
    cols = []
    for m in range(2):
        x = se[:, m]
        n_ = np.maximum(x[:, 4], 1.0)
        mu = x[:, 0] / n_
        sd = np.sqrt(np.maximum(x[:, 1] / n_ - mu * mu, 0.0))
        wmu = x[:, 2] / np.maximum(x[:, 3], 1e-6)
        ear = x[:, 5] / np.maximum(x[:, 6], 1.0)
        lat = x[:, 7] / np.maximum(x[:, 8], 1.0)
        opp = x[:, 9] / np.maximum(x[:, 10], 1.0)
        cols.append(np.stack([mu, sd, wmu, ear, lat, opp, opp - mu], 1))
    return np.hstack(cols).astype(np.float32)


def build_fth_block(FTH, FTO):
    blks = []
    for A in [FTH, FTO]:
        for slc, cidx in [(slice(0, NR), NR), (slice(NR + 1, 2 * NR + 1), 2 * NR + 1)]:
            cnt = A[:, cidx]
            lp = A[:, slc] / np.maximum(cnt, 1.0)[:, None]
            lp = lp - lp.mean(1, keepdims=True)
            for T in [FTH_TEMP, 1.0]:
                z = (lp * np.maximum(cnt, 1.0)[:, None]) / T
                z = z - z.max(1, keepdims=True)
                pr = np.exp(z)
                pr /= pr.sum(1, keepdims=True)
                ex = (pr * np.arange(NR)).sum(1, keepdims=True)
                en = -(pr * np.log(np.clip(pr, 1e-9, 1.0))).sum(1, keepdims=True)
                if T == FTH_TEMP:
                    ex3, en3 = ex, en
                else:
                    ex1 = ex
            blks.append(np.hstack([lp, ex3, ex1, en3, np.log1p(np.maximum(cnt, 0.0))[:, None]]).astype(np.float32))
    return np.hstack(blks).astype(np.float32)


fam = {
    "v1":          Z30["X_v1nn"][:, :129].astype(np.float32),
    "v30_nn":      Z30["X_v1nn"][:, 129:].astype(np.float32),
    "v31_nn":      Z31["X_v1nn"][:, 129:].astype(np.float32),
    "v40_nn":      Z40["X_v1nn"][:, 129:].astype(np.float32),
    "KG":          Z30["KG"].astype(np.float32),
    "HS+OS":       np.hstack([build_hs_os_block(Z30["HS_sum"], Z30["HS_cnt"]),
                              build_hs_os_block(Z30["OS_sum"], Z30["OS_cnt"])]).astype(np.float32),
    "SE_old":      build_se_old_block(Z30["SE"]),
    "FTH24+FTO24": build_fth_block(Z30["FTH"], Z30["FTO"]),
    "Full_546":    np.hstack([B110["X_own_tr"], B110["X_opp_tr"], B110["X_mat_tr"]]).astype(np.float32),
}


def eval_family_5fold(X_full, logreg_C=0.15, max_iter=150):
    X01 = X_full[m01]
    oof_r = np.zeros(len(X01), np.float32)
    oof_p = np.zeros((len(X01), NR), np.float32)
    for k in range(5):
        tr = (cvf01 != k)
        va = (cvf01 == k)
        med, sc = fit_norm_clip(X01[tr])
        Ztr = apply_norm_clip(X01[tr], med, sc)
        Zva = apply_norm_clip(X01[va], med, sc)
        oof_r[va] = ridge_pred(Ztr, y01[tr].astype(np.float32), Zva, alpha=RIDGE_ALPHA)
        clf = LogisticRegression(C=logreg_C, max_iter=max_iter, tol=2e-3, solver="lbfgs")
        clf.fit(Ztr, y01[tr])
        oof_p[va] = clf.predict_proba(Zva).astype(np.float32)
    pr_r = np.clip(np.rint(oof_r), 0, NR - 1).astype(np.int64)
    sc_r = float(score_arr(pr_r, y01).mean())
    pr_l = pick(oof_p)
    sc_l = float(score_arr(pr_l, y01).mean())
    acc_l = float((pr_l == y01).mean())
    nll_l = float(-np.log(np.clip(oof_p[np.arange(len(y01)), y01], 1e-7, 1.0)).mean())
    return dict(dim=X01.shape[1], ridge_1g=sc_r, logreg_1g=sc_l, acc=acc_l, nll=nll_l)


single_specs = [
    ("v1", fam["v1"]),
    ("KG", fam["KG"]),
    ("HS+OS", fam["HS+OS"]),
    ("v30_nn", fam["v30_nn"]),
    ("v31_nn", fam["v31_nn"]),
    ("v40_nn", fam["v40_nn"]),
    ("SE_old", fam["SE_old"]),
    ("FTH24+FTO24", fam["FTH24+FTO24"]),
    ("All_NN(v30+31+40)", np.hstack([fam["v30_nn"], fam["v31_nn"], fam["v40_nn"]])),
]
cum_specs = [
    ("C1: v1", fam["v1"]),
    ("C2: +KG", np.hstack([fam["v1"], fam["KG"]])),
    ("C3: +HS+OS", np.hstack([fam["v1"], fam["KG"], fam["HS+OS"]])),
    ("C4: +v30_nn", np.hstack([fam["v1"], fam["KG"], fam["HS+OS"], fam["v30_nn"]])),
    ("C5: +v31_nn+v40_nn", np.hstack([fam["v1"], fam["KG"], fam["HS+OS"], fam["v30_nn"], fam["v31_nn"], fam["v40_nn"]])),
    ("C6: +SE_old", np.hstack([fam["v1"], fam["KG"], fam["HS+OS"], fam["v30_nn"], fam["v31_nn"], fam["v40_nn"], fam["SE_old"]])),
    ("C7: +FTH24+FTO24", np.hstack([fam["v1"], fam["KG"], fam["HS+OS"], fam["v30_nn"], fam["v31_nn"], fam["v40_nn"], fam["SE_old"], fam["FTH24+FTO24"]])),
    ("C8: Full_546(B110)", fam["Full_546"]),
]

if FORCE_REBUILD_PART12 or not os.path.exists(PILOT_IDX_PATH):
    log("\n--- [Part 1A] 單一特徵家族 1-Game Score (HD<=1, N={:,}, 嚴格 5 折 g_cvf) ---".format(len(idx01)))
    log(f"{'家族名稱':22s} | {'Dim':>4s} | {'Ridge_1g':>8s} | {'LogReg_1g':>9s} | {'ExactAcc':>8s} | {'NLL':>7s}")
    waterfall_results = {}
    for name, mat in single_specs:
        res = eval_family_5fold(mat)
        waterfall_results[name] = res
        log(f"{name:22s} | {res['dim']:4d} | {res['ridge_1g']:8.4f} | {res['logreg_1g']:9.4f} | {res['acc']:8.4f} | {res['nll']:7.4f}")

    log("\n--- [Part 1B] 累積瀑布消融 (Cumulative Waterfall, HD<=1, 1-Game Score) ---")
    log(f"{'累積階段':22s} | {'Dim':>4s} | {'Ridge_1g':>8s} | {'LogReg_1g':>9s} | {'Delta':>7s} | {'NLL':>7s}")
    prev = None
    for name, mat in cum_specs:
        res = eval_family_5fold(mat)
        waterfall_results[name] = res
        delta_s = f"{res['logreg_1g'] - prev:+.4f}" if prev is not None else "  base "
        prev = res["logreg_1g"]
        log(f"{name:22s} | {res['dim']:4d} | {res['ridge_1g']:8.4f} | {res['logreg_1g']:9.4f} | {delta_s:>7s} | {res['nll']:7.4f}")

    # =============================================================================
    # Part 2: 精確對齊 pergame_v10.3.0 <-> fth_train.npz <-> train_{r}.csv & 抽樣 3,000 盤 Fold-0
    # =============================================================================
    log("\nPart 2: 透過 FTH bytes 精確對齊 pergame_v10.3.0 與 fth_train.npz...")
    FZ = load_npz_dict(FTH_TRAIN)
    fth_keys = np.asarray([str(x) for x in FZ["key"]])
    fth_src_mat = np.hstack([
        FZ["own_sum"], FZ["own_cnt"][:, None],
        FZ["opp_sum"], FZ["opp_cnt"][:, None]
    ]).astype(np.float32)

    bytes_to_fidx = defaultdict(list)
    for idx_f, row in enumerate(fth_src_mat):
        bytes_to_fidx[row.tobytes()].append(idx_f)

    pg_fth = Z30["FTH"].astype(np.float32)
    matched_fidx = np.full(len(pg_fth), -1, np.int64)
    exact_match_cnt = 0
    ambig_cnt = 0
    for i, row in enumerate(pg_fth):
        cand = bytes_to_fidx.get(row.tobytes())
        if cand is not None:
            if len(cand) == 1:
                matched_fidx[i] = cand[0]
                exact_match_cnt += 1
            else:
                r_expect = RANKS[int(g_y[i])]
                chosen = cand[0]
                for c_i in cand:
                    if fth_keys[c_i].split("|", 1)[0] == r_expect:
                        chosen = c_i
                        break
                matched_fidx[i] = chosen
                exact_match_cnt += 1
                ambig_cnt += 1

    match_rate = exact_match_cnt / len(pg_fth)
    assert match_rate >= 0.99, f"FTH 對齊率過低: {match_rate:.4f}"
    matched_mask = matched_fidx >= 0
    matched_ranks = np.array([RANK_TO_IDX[fth_keys[j].split("|", 1)[0]] if j >= 0 else -1 for j in matched_fidx])
    rank_agree = float((matched_ranks[matched_mask] == g_y[matched_mask]).mean())
    log(f"FTH 對齊完成：{exact_match_cnt:,} / {len(pg_fth):,} ({match_rate*100:.4f}%), 數值碰撞={ambig_cnt}, rank 一致率={rank_agree*100:.4f}%")
    assert rank_agree > 0.9999, f"對齊後 rank 不一致率異常: {rank_agree:.6f}"

    rng = np.random.default_rng(SEED)
    pilot_pg_list = []
    for r in range(NR):
        pool = np.where((g_cvf == 0) & (hd_tr <= 1) & (g_y == r) & matched_mask)[0]
        assert len(pool) >= N_PILOT_PER_RANK, f"Fold-0 段位 {RANKS[r]} 盤數不足: {len(pool)}"
        chosen = rng.choice(pool, size=N_PILOT_PER_RANK, replace=False)
        pilot_pg_list.append(np.sort(chosen))
    pilot_pg_idx = np.concatenate(pilot_pg_list)
    pilot_keys = [fth_keys[matched_fidx[i]] for i in pilot_pg_idx]
    pilot_key_to_pos = {k: pos for pos, k in enumerate(pilot_keys)}
    assert len(pilot_key_to_pos) == len(pilot_keys), "pilot_keys 出現重複"

    N_PILOT = len(pilot_pg_idx)
    p_rank = np.empty(N_PILOT, dtype=object)
    p_gid  = np.empty(N_PILOT, dtype=object)
    p_pid  = np.empty(N_PILOT, dtype=object)
    p_col  = np.empty(N_PILOT, dtype=object)
    p_sgf  = np.empty(N_PILOT, dtype=object)
    found_cnt = 0

    need_by_rank = defaultdict(set)
    for k in pilot_keys:
        rk, gid = k.split("|", 1)
        need_by_rank[rk].add(gid)

    for rk in RANKS:
        want = need_by_rank[rk]
        if not want:
            continue
        csv_path = os.path.join(TRAIN_DIR, f"train_{rk}.csv")
        df = pd.read_csv(csv_path, usecols=["player_id", "game_id", "rank", "color", "sgf_content"], dtype=str)
        sub = df[df["game_id"].isin(want)]
        for _, row in sub.iterrows():
            key = f"{rk}|{row['game_id']}"
            pos = pilot_key_to_pos.get(key)
            if pos is not None and p_sgf[pos] is None:
                p_rank[pos] = rk
                p_gid[pos]  = str(row["game_id"])
                p_pid[pos]  = str(row["player_id"])
                p_col[pos]  = str(row["color"]).strip().upper()
                p_sgf[pos]  = str(row["sgf_content"])
                found_cnt += 1

    assert found_cnt == N_PILOT, f"僅找到 {found_cnt}/{N_PILOT} 盤 SGF"
    q_ids_all = np.repeat(np.arange(len(Z30["y"])), np.diff(Z30["q_off"].astype(np.int64)))
    g_pid_z30 = np.empty(len(Z30["FTH"]), dtype=object)
    g_pid_z30[Z30["q_flat"].astype(np.int64)] = Z30["pid"].astype(str)[q_ids_all]
    pid_match = float((p_pid == g_pid_z30[pilot_pg_idx]).mean())
    log(f"已撈取 {N_PILOT} 盤 SGF，獨立玩家數={len(set(p_pid))}, player_id 與 Z30 一致率={pid_match*100:.4f}%")
    assert pid_match > 0.9999, "CSV player_id 與 pergame Z30 不一致"

    pilot_y  = g_y[pilot_pg_idx].astype(np.int64)
    pilot_hd = hd_tr[pilot_pg_idx].astype(np.int64)
    sgkf = StratifiedGroupKFold(n_splits=5)
    inner_fold = np.empty(N_PILOT, dtype=np.int64)
    for fk, (_, va_i) in enumerate(sgkf.split(pilot_pg_idx, pilot_y, groups=p_pid)):
        inner_fold[va_i] = fk
    for fk in range(5):
        s_tr = set(p_pid[inner_fold != fk])
        s_va = set(p_pid[inner_fold == fk])
        assert len(s_tr & s_va) == 0, f"inner fold {fk} 玩家重疊"
    log(f"內層 5 折玩家分組完成：每折盤數={[int((inner_fold==k).sum()) for k in range(5)]} (零玩家重疊)")

    safe_savez(
        PILOT_IDX_PATH,
        pg_idx=pilot_pg_idx,
        rank=np.array(p_rank, dtype=str),
        game_id=np.array(p_gid, dtype=str),
        player_id=np.array(p_pid, dtype=str),
        color=np.array(p_col, dtype=str),
        hd=pilot_hd,
        sgf=np.array(p_sgf, dtype=str),
        inner_fold=inner_fold,
        y=pilot_y,
    )
    log(f"已存試點索引：{PILOT_IDX_PATH}")
else:
    log(f"偵測到既有試點索引 {PILOT_IDX_PATH} 且 FORCE_REBUILD_PART12=False，直接載入 (跳過 Part 1/2 耗時運算)...")
    PZX = load_npz_dict(PILOT_IDX_PATH)
    pilot_pg_idx = PZX["pg_idx"].astype(np.int64)
    p_rank       = PZX["rank"].astype(str)
    p_gid        = PZX["game_id"].astype(str)
    p_pid        = PZX["player_id"].astype(str)
    p_col        = PZX["color"].astype(str)
    pilot_hd     = PZX["hd"].astype(np.int64)
    p_sgf        = PZX["sgf"].astype(str)
    inner_fold   = PZX["inner_fold"].astype(np.int64)
    pilot_y      = PZX["y"].astype(np.int64)
    N_PILOT      = len(pilot_pg_idx)
    log(f"已載入試點：{N_PILOT:,} 盤 (Fold-0 HD<=1，獨立玩家={len(set(p_pid))}，內層折數={[int((inner_fold==k).sum()) for k in range(5)]})")


# =============================================================================
# Part 3: Numba SGF 解析與棋盤重播 + SE 輸入格式翻轉 (flip=True vs False) 驗證
# =============================================================================
RE_AB = re.compile(r"AB((?:\[[a-zA-Z]{2}\])+)")
RE_AW = re.compile(r"AW((?:\[[a-zA-Z]{2}\])+)")
RE_MV = re.compile(r";([BW])\[([a-zA-Z]*)\]")
RE_PT = re.compile(r"\[([a-zA-Z]{2})\]")


def parse_sgf_game(sgf_str):
    initial = np.zeros(361, dtype=np.uint8)
    head = sgf_str.split(";B[", 1)[0].split(";W[", 1)[0]
    for regex, val in [(RE_AB, 1), (RE_AW, 2)]:
        for grp in regex.findall(head):
            for pt in RE_PT.findall(grp):
                x = ord(pt[0].lower()) - 97
                y = ord(pt[1].lower()) - 97
                if 0 <= x < 19 and 0 <= y < 19:
                    initial[y * 19 + x] = val
    moves = []
    for c_ch, coord in RE_MV.findall(sgf_str):
        c_id = 1 if c_ch == "B" else 2
        if len(coord) == 2:
            x = ord(coord[0].lower()) - 97
            y = ord(coord[1].lower()) - 97
            pt = (y * 19 + x) if (0 <= x < 19 and 0 <= y < 19) else 361
        else:
            pt = 361
        moves.append((c_id, pt))
    if not moves:
        return np.zeros((0, 2), dtype=np.int16), initial
    return np.asarray(moves, dtype=np.int16), initial


@njit(cache=True)
def _group_libs(board, start_pt, visited, queue, stones):
    color = board[start_pt]
    n_vis = 0
    n_sto = 0
    q_head = 0
    q_tail = 0
    queue[q_tail] = start_pt
    q_tail += 1
    visited[start_pt] = 1
    n_vis += 1
    libs = 0
    while q_head < q_tail:
        p = queue[q_head]
        q_head += 1
        stones[n_sto] = p
        n_sto += 1
        r = p // 19
        c = p % 19
        if r > 0:
            np_ = p - 19
            v = board[np_]
            if v == 0:
                if visited[np_] == 0:
                    visited[np_] = 2
                    libs += 1
            elif v == color and visited[np_] == 0:
                visited[np_] = 1
                queue[q_tail] = np_
                q_tail += 1
        if r < 18:
            np_ = p + 19
            v = board[np_]
            if v == 0:
                if visited[np_] == 0:
                    visited[np_] = 2
                    libs += 1
            elif v == color and visited[np_] == 0:
                visited[np_] = 1
                queue[q_tail] = np_
                q_tail += 1
        if c > 0:
            np_ = p - 1
            v = board[np_]
            if v == 0:
                if visited[np_] == 0:
                    visited[np_] = 2
                    libs += 1
            elif v == color and visited[np_] == 0:
                visited[np_] = 1
                queue[q_tail] = np_
                q_tail += 1
        if c < 18:
            np_ = p + 1
            v = board[np_]
            if v == 0:
                if visited[np_] == 0:
                    visited[np_] = 2
                    libs += 1
            elif v == color and visited[np_] == 0:
                visited[np_] = 1
                queue[q_tail] = np_
                q_tail += 1
    # 清空 visited 標記（重掃僅會覆蓋已標記者太麻煩，改用全陣列清零因 N<=361）
    for i in range(361):
        visited[i] = 0
    return libs, n_sto


@njit(cache=True)
def replay_game_numba(moves, initial):
    T = len(moves)
    states = np.empty((T + 1, 361), dtype=np.uint8)
    board = initial.copy()
    visited = np.zeros(361, dtype=np.uint8)
    queue = np.empty(361, dtype=np.int16)
    stones = np.empty(361, dtype=np.int16)
    states[0] = board
    anomalies = 0
    for t in range(T):
        c = moves[t, 0]
        pt = moves[t, 1]
        if 0 <= pt < 361:
            if board[pt] != 0:
                anomalies += 1
            else:
                board[pt] = c
                opp = 3 - c
                r = pt // 19
                col = pt % 19
                if r > 0 and board[pt - 19] == opp:
                    libs, ns = _group_libs(board, pt - 19, visited, queue, stones)
                    if libs == 0:
                        for j in range(ns):
                            board[stones[j]] = 0
                if r < 18 and board[pt + 19] == opp:
                    libs, ns = _group_libs(board, pt + 19, visited, queue, stones)
                    if libs == 0:
                        for j in range(ns):
                            board[stones[j]] = 0
                if col > 0 and board[pt - 1] == opp:
                    libs, ns = _group_libs(board, pt - 1, visited, queue, stones)
                    if libs == 0:
                        for j in range(ns):
                            board[stones[j]] = 0
                if col < 18 and board[pt + 1] == opp:
                    libs, ns = _group_libs(board, pt + 1, visited, queue, stones)
                    if libs == 0:
                        for j in range(ns):
                            board[stones[j]] = 0
                libs, ns = _group_libs(board, pt, visited, queue, stones)
                if libs == 0:
                    anomalies += 1
                    for j in range(ns):
                        board[stones[j]] = 0
        states[t + 1] = board
    return states, anomalies


def build_se_planes(states, turns, flip=True):
    """將 (T+1, 361) 轉為 (T+1, 18, 19, 19) SE 輸入平面。"""
    N = len(states)
    hist = np.zeros((N, 8, 361), dtype=np.uint8)
    hist[:, 0] = states
    for k in range(1, 8):
        if N > k:
            hist[k:, k] = states[:-k]
    t_arr = turns[:, None, None]
    own = (hist == t_arr)
    opp = (hist == (3 - t_arr))
    val = np.stack((own, opp), axis=2).reshape(N, 16, 361)
    flg = np.stack((turns == 1, turns == 2), axis=1)[:, :, None].repeat(361, axis=2)
    out = np.concatenate((val, flg), axis=1).astype(np.float32).reshape(N, 18, 19, 19)
    if flip:
        out = out[:, :, ::-1, :].copy()
    return out


# 預先解析跨全 10 段位 30 盤試點，暖身 Numba 並比較 flip=True vs flip=False
diag_idx = np.arange(0, N_PILOT, max(1, N_PILOT // 30))[:30]
log(f"\nPart 3: 檢查跨全 10 段位 {len(diag_idx)} 盤 SGF 重播與 se_infty_go.pt 輸入方向 (flip=True vs False)...")
with open(os.path.join(SE_DIR, "se_infty_go.pt"), "rb") as fh:
    m_check = torch.jit.load(fh, map_location="cuda").eval()

diag_moves = []
diag_states = []
diag_turns = []
diag_anom = 0
for g in diag_idx:
    mv, ini = parse_sgf_game(p_sgf[g])
    st, anom = replay_game_numba(mv, ini)
    diag_anom += anom
    diag_moves.append(mv)
    diag_states.append(st)
    tr = np.empty(len(st), dtype=np.int64)
    tr[:-1] = mv[:, 0]
    tr[-1] = 3 - mv[-1, 0] if len(mv) > 0 else 1
    diag_turns.append(tr)

log(f"跨全段位 {len(diag_idx)} 盤解析與重播完成：平均手數={np.mean([len(m) for m in diag_moves]):.1f}, 異常着手數={diag_anom}")

se_old_raw = Z30["SE"][pilot_pg_idx[diag_idx]].reshape(len(diag_idx), 2, 11)
se0_old_own = se_old_raw[:, 0, 0] / np.maximum(se_old_raw[:, 0, 4], 1.0)
se1_old_own = se_old_raw[:, 1, 0] / np.maximum(se_old_raw[:, 1, 4], 1.0)
diag_y = pilot_y[diag_idx].astype(np.float32)

flip_metrics = {}
for flip in [True, False]:
    top1s, top3s, logps = [], [], []
    vals_pre, vals_post = [], []
    mean_scores = []
    for k_d, g in enumerate(diag_idx):
        mv = diag_moves[k_d]
        st = diag_states[k_d]
        tr = diag_turns[k_d]
        own_c = 1 if p_col[g] == "B" else 2
        x_np = build_se_planes(st, tr, flip=flip)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            outs_sc, outs_val, outs_lg = [], [], []
            for s in range(0, len(x_np), BATCH_POS):
                xb = torch.from_numpy(x_np[s:s + BATCH_POS]).cuda()
                res = m_check(xb)
                outs_sc.append(res["score"].flatten().float().cpu())
                outs_val.append(res["value"].flatten().float().cpu())
                outs_lg.append(res["policy_logit"].float().cpu())
        sc_g = torch.cat(outs_sc).numpy()
        vl_g = torch.cat(outs_val).numpy()
        lg_g = torch.cat(outs_lg)

        pts = mv[:, 1]
        if flip:
            acts = np.where(pts == 361, 361, (18 - pts // 19) * 19 + (pts % 19))
        else:
            acts = pts
        act_t = torch.from_numpy(acts.astype(np.int64))
        lg_mv = lg_g[:-1]
        lp_mv = F.log_softmax(lg_mv, dim=-1)
        pl_lp = lp_mv[torch.arange(len(act_t)), act_t].numpy()
        pl_lg = lg_mv[torch.arange(len(act_t)), act_t]
        rk_mv = (lg_mv > pl_lg[:, None]).sum(dim=-1).numpy()
        top1s.extend((rk_mv == 0).tolist())
        top3s.extend((rk_mv < 3).tolist())
        logps.extend(pl_lp.tolist())

        if len(vl_g) > 42:
            vals_pre.extend(vl_g[10:40].tolist())
            vals_post.extend(vl_g[11:41].tolist())
        own_mask = (mv[:, 0] == own_c)
        mean_scores.append(float(sc_g[1:][own_mask].mean()))

    corr_se0 = float(np.corrcoef(mean_scores, se0_old_own)[0, 1])
    corr_se1 = float(np.corrcoef(mean_scores, se1_old_own)[0, 1])
    corr_y   = float(np.corrcoef(mean_scores, diag_y)[0, 1])
    vpre_arr = np.asarray(vals_pre)
    vpost_arr = np.asarray(vals_post)
    flip_metrics[flip] = dict(
        top1=float(np.mean(top1s)),
        top3=float(np.mean(top3s)),
        logp=float(np.mean(logps)),
        corr_se0=corr_se0,
        corr_se1=corr_se1,
        corr_y=corr_y,
        val_min=float(vpre_arr.min()),
        val_max=float(vpre_arr.max()),
        val_sum_mean=float((vpre_arr + vpost_arr).mean()),
    )
    log(f"  flip={str(flip):5s} -> top1={flip_metrics[flip]['top1']:.4f}, top3={flip_metrics[flip]['top3']:.4f}, "
        f"logp={flip_metrics[flip]['logp']:.4f}, corr_se0={corr_se0:+.4f}, corr_se1={corr_se1:+.4f}, corr_y={corr_y:+.4f}, "
        f"val_range=[{flip_metrics[flip]['val_min']:+.3f},{flip_metrics[flip]['val_max']:+.3f}], "
        f"mean(v_t+v_{{t+1}})={flip_metrics[flip]['val_sum_mean']:+.4f}")

score_corr = {f: max(abs(flip_metrics[f]["corr_se0"]), abs(flip_metrics[f]["corr_se1"])) for f in [True, False]}
BEST_FLIP = False if score_corr[False] >= score_corr[True] else True
BEST_TOP1 = flip_metrics[BEST_FLIP]["top1"]
BEST_CORR = score_corr[BEST_FLIP]
# 判斷 value 符號慣例：若 mean(v_pre + v_post_raw) 更接近 0 而非 1，代表 (-1, 1) 對稱勝負價值，mover_post = -v_post_raw
VAL_IS_SYMMETRIC = abs(flip_metrics[BEST_FLIP]["val_sum_mean"]) < abs(flip_metrics[BEST_FLIP]["val_sum_mean"] - 1.0)
log(f"選定 BEST_FLIP={BEST_FLIP} (top1={BEST_TOP1:.4f}, max|corr_SE_old|={BEST_CORR:.4f}, VAL_IS_SYMMETRIC={VAL_IS_SYMMETRIC})")
assert BEST_TOP1 > 0.30, f"se_infty_go.pt top1 異常過低: {BEST_TOP1:.4f}"
assert BEST_CORR > 0.98, f"se_infty_go.pt 與 SE_old 相關性不足: {BEST_CORR:.4f}"
del m_check
torch.cuda.empty_cache()


# =============================================================================
# Part 4: 全盤單次遍歷 x 4 官方 SE 模型抽取 (3,000 盤試點)
# =============================================================================
log("\nPart 4: 載入全部 4 個官方 SE 模型並執行全盤單次 GPU 推論...")
models = []
model_tags = []
for mname in SE_MODELS:
    mpath = os.path.join(SE_DIR, mname)
    with open(mpath, "rb") as fh:
        mod = torch.jit.load(fh, map_location="cuda").eval()
    models.append(mod)
    model_tags.append(mname.replace(".pt", ""))

STAT_PER_SIDE = [
    "sc_wmean", "sc_mean", "sc_std", "sc_med", "sc_q10", "sc_q90",
    "wt_mean", "wt_std",
    "op_sc", "op_logp", "op_top1", "op_wloss",
    "mid_sc", "mid_logp", "mid_top1", "mid_wloss",
    "end_sc", "end_logp", "end_top1", "end_wloss",
    "logp_mean", "logp_std", "logp_q25", "logp_q75",
    "top1_mean", "top3_mean", "logrk_mean", "ent_mean", "lgap_mean", "lgap_q75",
    "val_mean", "wloss_mean", "wloss_std", "wloss_q90",
    "sc_wt_corr", "hiwt_sc", "lowt_sc",
]
DIFF_STATS = ["sc_wmean", "sc_mean", "op_sc", "mid_sc", "end_sc", "logp_mean", "top1_mean", "top3_mean", "wloss_mean", "hiwt_sc"]
D_SIDE = len(STAT_PER_SIDE)  # 37


def aggregate_side_feats(sc, wt, vl, wloss, logp, top1, top3, logrk, ent, lgap, plies):
    if len(sc) == 0:
        return np.zeros(D_SIDE, dtype=np.float32)
    wsum = float(wt.sum())
    sc_wmean = float((sc * wt).sum() / wsum) if wsum > 1e-6 else float(sc.mean())
    sc_mean = float(sc.mean())
    sc_std = float(sc.std())
    sc_med = float(np.median(sc))
    sc_q10, sc_q90 = np.quantile(sc, [0.10, 0.90])

    wt_mean = float(wt.mean())
    wt_std = float(wt.std())

    phase_vals = []
    for m_ph in [plies < 60, (plies >= 60) & (plies < 150), plies >= 150]:
        if m_ph.any():
            w_p = wt[m_ph]
            ws_p = float(w_p.sum())
            p_sc = float((sc[m_ph] * w_p).sum() / ws_p) if ws_p > 1e-6 else float(sc[m_ph].mean())
            phase_vals.extend([p_sc, float(logp[m_ph].mean()), float(top1[m_ph].mean()), float(wloss[m_ph].mean())])
        else:
            phase_vals.extend([sc_wmean, float(logp.mean()), float(top1.mean()), float(wloss.mean())])

    lp_mean = float(logp.mean())
    lp_std = float(logp.std())
    lp_q25, lp_q75 = np.quantile(logp, [0.25, 0.75])

    hi_m = wt >= np.median(wt)
    lo_m = ~hi_m
    hiwt_sc = float(sc[hi_m].mean()) if hi_m.any() else sc_mean
    lowt_sc = float(sc[lo_m].mean()) if lo_m.any() else sc_mean
    if len(sc) >= 4 and sc_std > 1e-6 and wt_std > 1e-6:
        sc_wt_corr = float(np.corrcoef(sc, wt)[0, 1])
        if not np.isfinite(sc_wt_corr):
            sc_wt_corr = 0.0
    else:
        sc_wt_corr = 0.0

    return np.asarray([
        sc_wmean, sc_mean, sc_std, sc_med, float(sc_q10), float(sc_q90),
        wt_mean, wt_std,
        *phase_vals,
        lp_mean, lp_std, float(lp_q25), float(lp_q75),
        float(top1.mean()), float(top3.mean()), float(logrk.mean()), float(ent.mean()),
        float(lgap.mean()), float(np.quantile(lgap, 0.75)),
        float(vl.mean()), float(wloss.mean()), float(wloss.std()), float(np.quantile(wloss, 0.90)),
        sc_wt_corr, hiwt_sc, lowt_sc,
    ], dtype=np.float32)


per_model_feats = np.zeros((N_PILOT, len(SE_MODELS), 2 * D_SIDE + len(DIFF_STATS)), dtype=np.float32)
total_positions = 0
total_moves_eval = 0
total_anom = 0
t_prep = 0.0
t_gpu_per_model = np.zeros(len(SE_MODELS), dtype=np.float64)

IDX_DIFF = [STAT_PER_SIDE.index(c) for c in DIFF_STATS]
t_loop_start = time.time()

for start_g in range(0, N_PILOT, BATCH_GAMES):
    end_g = min(N_PILOT, start_g + BATCH_GAMES)
    t0_p = time.time()
    chunk_planes = []
    chunk_meta = []  # (g_idx, n_states, moves_arr)
    for g in range(start_g, end_g):
        mv, ini = parse_sgf_game(p_sgf[g])
        st, anom = replay_game_numba(mv, ini)
        total_anom += anom
        tr = np.empty(len(st), dtype=np.int64)
        if len(mv) > 0:
            tr[:-1] = mv[:, 0]
            tr[-1] = 3 - mv[-1, 0]
        else:
            tr[:] = 1
        x_np = build_se_planes(st, tr, flip=BEST_FLIP)
        chunk_planes.append(x_np)
        chunk_meta.append((g, len(st), mv))

    X_chunk = np.concatenate(chunk_planes, axis=0)
    N_pos = len(X_chunk)
    total_positions += N_pos
    t_prep += time.time() - t0_p

    # 為此 chunk 每手棋算出目標動作編號
    act_chunk = np.empty(N_pos, dtype=np.int64)
    offsets = []
    cur = 0
    for g, n_st, mv in chunk_meta:
        offsets.append((g, cur, cur + n_st, mv))
        if len(mv) > 0:
            pts = mv[:, 1]
            if BEST_FLIP:
                acts = np.where(pts == 361, 361, (18 - pts // 19) * 19 + (pts % 19))
            else:
                acts = pts
            act_chunk[cur:cur + len(mv)] = acts
        act_chunk[cur + n_st - 1] = 361
        cur += n_st
    assert cur == N_pos

    for m_idx, mod in enumerate(models):
        t0_m = time.time()
        sc_l, wt_l, vl_l = [], [], []
        plp_l, top1_l, top3_l, lrk_l, ent_l, lgap_l = [], [], [], [], [], []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for s in range(0, N_pos, BATCH_POS):
                e = min(N_pos, s + BATCH_POS)
                xb = torch.from_numpy(X_chunk[s:e]).cuda(non_blocking=True)
                ab = torch.from_numpy(act_chunk[s:e]).cuda(non_blocking=True)
                res = mod(xb)
                sc_b = res["score"].flatten().float()
                wt_b = res["weight"].flatten().float()
                vl_b = res["value"].flatten().float()
                lg_b = res["policy_logit"].float()

                lp_b = F.log_softmax(lg_b, dim=-1)
                pr_b = lp_b.exp()
                row_i = torch.arange(e - s, device="cuda")
                pl_lp = lp_b[row_i, ab]
                pl_lg = lg_b[row_i, ab]
                max_lg = lg_b.max(dim=-1).values
                rk_b = (lg_b > pl_lg[:, None]).sum(dim=-1).float()
                ent_b = -(pr_b * lp_b).sum(dim=-1)

                sc_l.append(sc_b.cpu())
                wt_l.append(wt_b.cpu())
                vl_l.append(vl_b.cpu())
                plp_l.append(pl_lp.cpu())
                top1_l.append((rk_b == 0).float().cpu())
                top3_l.append((rk_b < 3).float().cpu())
                lrk_l.append(torch.log1p(rk_b).cpu())
                ent_l.append(ent_b.cpu())
                lgap_l.append((max_lg - pl_lg).cpu())

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_gpu_per_model[m_idx] += time.time() - t0_m

        sc_all   = torch.cat(sc_l).numpy()
        wt_all   = torch.cat(wt_l).numpy()
        vl_all   = torch.cat(vl_l).numpy()
        plp_all  = torch.cat(plp_l).numpy()
        top1_all = torch.cat(top1_l).numpy()
        top3_all = torch.cat(top3_l).numpy()
        lrk_all  = torch.cat(lrk_l).numpy()
        ent_all  = torch.cat(ent_l).numpy()
        lgap_all = torch.cat(lgap_l).numpy()

        for g, s0, s1, mv in offsets:
            T = len(mv)
            if T == 0:
                continue
            if m_idx == 0:
                total_moves_eval += T
            own_c = 1 if p_col[g] == "B" else 2
            plies = np.arange(T, dtype=np.int64)
            is_own = (mv[:, 0] == own_c)
            is_opp = ~is_own

            sc_g   = sc_all[s0 + 1:s0 + T + 1]
            wt_g   = wt_all[s0 + 1:s0 + T + 1]
            vl_pre = vl_all[s0:s0 + T]
            vl_nxt = vl_all[s0 + 1:s0 + T + 1]
            # 確認輪流下棋時下一手價值換視角，若連續同色 (極罕見讓子/異常) 不翻號
            alt = np.ones(T, dtype=bool)
            if T > 1:
                alt[:-1] = (mv[1:, 0] != mv[:-1, 0])
            if VAL_IS_SYMMETRIC:
                v_after = np.where(alt, -vl_nxt, vl_nxt)
            else:
                v_after = np.where(alt, 1.0 - vl_nxt, vl_nxt)
            wloss_g = np.maximum(0.0, vl_pre - v_after)

            plp_g  = plp_all[s0:s0 + T]
            t1_g   = top1_all[s0:s0 + T]
            t3_g   = top3_all[s0:s0 + T]
            lrk_g  = lrk_all[s0:s0 + T]
            ent_g  = ent_all[s0:s0 + T]
            lgap_g = lgap_all[s0:s0 + T]

            f_own = aggregate_side_feats(
                sc_g[is_own], wt_g[is_own], vl_pre[is_own], wloss_g[is_own],
                plp_g[is_own], t1_g[is_own], t3_g[is_own], lrk_g[is_own],
                ent_g[is_own], lgap_g[is_own], plies[is_own]
            )
            f_opp = aggregate_side_feats(
                sc_g[is_opp], wt_g[is_opp], vl_pre[is_opp], wloss_g[is_opp],
                plp_g[is_opp], t1_g[is_opp], t3_g[is_opp], lrk_g[is_opp],
                ent_g[is_opp], lgap_g[is_opp], plies[is_opp]
            )
            f_dif = (f_opp[IDX_DIFF] - f_own[IDX_DIFF]).astype(np.float32)
            per_model_feats[g, m_idx] = np.concatenate([f_own, f_opp, f_dif])

    if (end_g % (BATCH_GAMES * 6) == 0) or (end_g == N_PILOT):
        el = time.time() - t_loop_start
        log(f"  SE 進度 {end_g}/{N_PILOT} 盤 | 累計狀態={total_positions:,} | 已耗時={el:.1f}s ({total_positions/max(el,1):.0f} state/s)")

t_total_se = time.time() - t_loop_start
pos_per_game = total_positions / N_PILOT
all4_pos_sec = total_positions / t_total_se
gpu_only_sec = total_positions / float(t_gpu_per_model.sum())
eta_207k_min = (207554.0 / N_PILOT) * t_total_se / 60.0
eta_1m_hr    = (1000000.0 / N_PILOT) * t_total_se / 3600.0

log("\n--- [Part 4 吞吐量與耗時基準] ---")
log(f"總重播異常着手數={total_anom}, 總狀態數={total_positions:,} (平均 {pos_per_game:.1f} 狀態/盤), 平均手數={total_moves_eval/N_PILOT:.1f}")
log(f"準備+Numba總耗時={t_prep:.1f}s | 4 模型純 GPU 耗時={[round(float(x),1) for x in t_gpu_per_model]}s (合計 {t_gpu_per_model.sum():.1f}s)")
log(f"4 模型合計端到端吞吐={all4_pos_sec:.0f} pos/sec (純 GPU={gpu_only_sec:.0f} pos/sec)")
log(f"預估全量 207,554 盤 (197.5k+10k) 4 模型全盤推論 ETA = {eta_207k_min:.1f} 分鐘 ({eta_207k_min/60:.2f} 小時)")
log(f"預估若跑 1,010,000 盤 4 模型全盤推論 ETA = {eta_1m_hr:.2f} 小時")

# 整理命名特徵矩陣：各模型 + 跨模型平均/標準差
se_names = []
for mname in model_tags:
    se_names += [f"{mname}__own_{c}" for c in STAT_PER_SIDE]
    se_names += [f"{mname}__opp_{c}" for c in STAT_PER_SIDE]
    se_names += [f"{mname}__dif_{c}" for c in DIFF_STATS]

X_se_4m = per_model_feats.reshape(N_PILOT, -1).astype(np.float32)

# 跨 4 模型整合統計 (mean / std)：own_sc_wmean, opp_sc_wmean, own_logp, opp_logp, own_top1, opp_top1, own_wloss, opp_wloss
CROSS_COLS = ["own_sc_wmean", "opp_sc_wmean", "dif_sc_wmean", "own_logp_mean", "opp_logp_mean",
              "own_top1_mean", "opp_top1_mean", "own_wloss_mean", "opp_wloss_mean"]
CROSS_IDX = [STAT_PER_SIDE.index("sc_wmean"), D_SIDE + STAT_PER_SIDE.index("sc_wmean"),
             2 * D_SIDE + DIFF_STATS.index("sc_wmean"),
             STAT_PER_SIDE.index("logp_mean"), D_SIDE + STAT_PER_SIDE.index("logp_mean"),
             STAT_PER_SIDE.index("top1_mean"), D_SIDE + STAT_PER_SIDE.index("top1_mean"),
             STAT_PER_SIDE.index("wloss_mean"), D_SIDE + STAT_PER_SIDE.index("wloss_mean")]
cross_feats, cross_names = [], []
for cname, ci in zip(CROSS_COLS, CROSS_IDX):
    vals = per_model_feats[:, :, ci]  # (3000, 4)
    cross_feats.append(vals.mean(axis=1, keepdims=True))
    cross_names.append(f"cross4__mean_{cname}")
    cross_feats.append(vals.std(axis=1, keepdims=True))
    cross_names.append(f"cross4__std_{cname}")
X_se_full = np.hstack([X_se_4m] + cross_feats).astype(np.float32)
se_full_names = se_names + cross_names
assert X_se_full.shape[1] == len(se_full_names)
log(f"4 模型全盤 SE 特徵維度 = {X_se_full.shape[1]} 欄 (零 NaN 檢查: {np.isnan(X_se_full).sum()})")

# 與現有 SE_old 做相關性稽核
se_old_p = fam["SE_old"][pilot_pg_idx]
inf_own_idx = se_full_names.index("se_infty_go__own_sc_mean")
inf_opp_idx = se_full_names.index("se_infty_go__opp_sc_mean")
go_own_idx  = se_full_names.index("se_go__own_sc_mean")
go_opp_idx  = se_full_names.index("se_go__opp_sc_mean")
log(f"全 3,000 盤 SE 相關性稽核：se_go own={np.corrcoef(se_old_p[:,0], X_se_full[:,go_own_idx])[0,1]:+.4f}, "
    f"se_infty own={np.corrcoef(se_old_p[:,7], X_se_full[:,inf_own_idx])[0,1]:+.4f}, "
    f"se_infty opp={np.corrcoef(se_old_p[:,12], X_se_full[:,inf_opp_idx])[0,1]:+.4f}")


# =============================================================================
# Part 5: 3,000 盤試點嚴格內層 5 折頭對頭消融 (1-Game Score)
# =============================================================================
log("\nPart 5: 3,000 盤試點內層 5 折頭對頭評測...")


def eval_pilot_inner5(X, ridge_alphas=(100.0, 300.0, 1000.0, 3000.0), lr_Cs=(0.01, 0.03, 0.1, 0.3)):
    best_r = (-1.0, None)
    for al in ridge_alphas:
        oof = np.zeros(N_PILOT, np.float32)
        for k in range(5):
            tr, va = (inner_fold != k), (inner_fold == k)
            med, sc = fit_norm_clip(X[tr])
            oof[va] = ridge_pred(apply_norm_clip(X[tr], med, sc), pilot_y[tr].astype(np.float32),
                                 apply_norm_clip(X[va], med, sc), alpha=al)
        sc_ = float(score_arr(np.clip(np.rint(oof), 0, NR - 1).astype(np.int64), pilot_y).mean())
        if sc_ > best_r[0]:
            best_r = (sc_, al)

    best_l = (-1.0, None, None, None)
    for C in lr_Cs:
        oof_p = np.zeros((N_PILOT, NR), np.float32)
        for k in range(5):
            tr, va = (inner_fold != k), (inner_fold == k)
            med, sc = fit_norm_clip(X[tr])
            clf = LogisticRegression(C=C, max_iter=200, tol=2e-3, solver="lbfgs")
            clf.fit(apply_norm_clip(X[tr], med, sc), pilot_y[tr])
            oof_p[va] = clf.predict_proba(apply_norm_clip(X[va], med, sc)).astype(np.float32)
        pr = pick(oof_p)
        sc_ = float(score_arr(pr, pilot_y).mean())
        nll_ = float(-np.log(np.clip(oof_p[np.arange(N_PILOT), pilot_y], 1e-7, 1.0)).mean())
        acc_ = float((pr == pilot_y).mean())
        if sc_ > best_l[0]:
            best_l = (sc_, C, nll_, acc_)
    return dict(dim=X.shape[1], ridge_1g=best_r[0], r_alpha=best_r[1],
                logreg_1g=best_l[0], lr_C=best_l[1], nll=best_l[2], acc=best_l[3])


def cols_by_prefix(prefixes, keys=None):
    idxs = []
    for i, nm in enumerate(se_full_names):
        if any(nm.startswith(pf) for pf in prefixes):
            if keys is None or any(nm.endswith(k) for k in keys):
                idxs.append(i)
    return idxs


SW_KEYS = ["sc_wmean", "sc_mean", "sc_std", "wt_mean", "op_sc", "mid_sc", "end_sc"]
idx_2m_sw   = cols_by_prefix(["se_go__", "se_infty_go__"], SW_KEYS)
idx_2m_full = cols_by_prefix(["se_go__", "se_infty_go__"])
idx_4m_sw   = cols_by_prefix([f"{t}__" for t in model_tags], SW_KEYS)
idx_4m_own  = cols_by_prefix([f"{t}__own_" for t in model_tags])
idx_4m_opp  = cols_by_prefix([f"{t}__opp_" for t in model_tags])

X_546_p     = fam["Full_546"][pilot_pg_idx]
X_546_own_p = B110["X_own_tr"][pilot_pg_idx]
X_546_opp_p = B110["X_opp_tr"][pilot_pg_idx]

bench_specs = [
    ("1. SE_old (14)",                      se_old_p),
    ("2. SE_new 2m score+weight",           X_se_full[:, idx_2m_sw]),
    ("3. SE_new 2m full",                   X_se_full[:, idx_2m_full]),
    ("4. SE_new 4m score+weight",           X_se_full[:, idx_4m_sw]),
    ("5. SE_new 4m Own only",               X_se_full[:, idx_4m_own]),
    ("6. SE_new 4m Opp only",               X_se_full[:, idx_4m_opp]),
    ("7. SE_new 4m full",                   X_se_full),
    ("8. Existing 546",                     X_546_p),
    ("9. Existing 546 + SE_new 2m full",    np.hstack([X_546_p, X_se_full[:, idx_2m_full]])),
    ("10. Existing 546 + SE_new 4m full",   np.hstack([X_546_p, X_se_full])),
]

log(f"{'方案名稱':34s} | {'Dim':>4s} | {'Ridge_1g':>8s} | {'LogReg_1g':>9s} | {'Acc':>6s} | {'NLL':>7s} | {'BestC':>5s}")
pilot_table = {}
for bname, mat in bench_specs:
    res = eval_pilot_inner5(mat)
    pilot_table[bname] = res
    log(f"{bname:34s} | {res['dim']:4d} | {res['ridge_1g']:8.4f} | {res['logreg_1g']:9.4f} | {res['acc']:6.4f} | {res['nll']:7.4f} | {res['lr_C']:5.2f}")

base_546 = pilot_table["8. Existing 546"]["logreg_1g"]
gain_4m  = pilot_table["10. Existing 546 + SE_new 4m full"]["logreg_1g"] - base_546
gain_se  = pilot_table["7. SE_new 4m full"]["logreg_1g"] - pilot_table["1. SE_old (14)"]["logreg_1g"]
log(f"\n[Pilot 2A 結論] SE_new 4m 單獨勝 SE_old: {gain_se:+.4f} | 疊加 Existing 546 增益: {gain_4m:+.4f}")

safe_savez(
    os.path.join(WORK_DIR, "pilot3k_se_v200.npz"),
    pg_idx=pilot_pg_idx,
    inner_fold=inner_fold,
    y=pilot_y,
    X_se_full=X_se_full,
    se_full_names=np.array(se_full_names),
    idx_2m_sw=np.array(idx_2m_sw),
    idx_2m_full=np.array(idx_2m_full),
    idx_4m_sw=np.array(idx_4m_sw),
    all4_pos_sec=np.float64(all4_pos_sec),
    eta_207k_min=np.float64(eta_207k_min),
)
log(f"已存 Pilot 2A 特徵庫：{os.path.join(WORK_DIR, 'pilot3k_se_v200.npz')}")
log(f"===== {VERSION} 完成，總耗時 {time.time() - T0:.1f}s =====")
