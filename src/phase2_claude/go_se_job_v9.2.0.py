# =============================================================================
# AI CUP 2026 圍棋棋力預測 — SE 強度分數特徵（Claude 版）
# 程式版本：v9.2.0   建立日期：2026-11-17
#
# 來源（研究）：Chen, Shih, Wu, "Strength Estimation and Human-Like Strength Adjustment in Games",
#   ICLR 2025（中研院）。Bradley-Terry 強度估計器：20 blocks × 256 channels，在野狐 49.5 萬盤
#   （5 級～9 段，11 組）上訓練，每一手給一個強度分數 β；玩家的強度 = β 的平均。
#   官方模型 https://rlg.iis.sinica.edu.tw/papers/strength-estimator/assets/models/go.tar.gz
#   （放在 程式\se_model：se_go.pt、se_infty_go.pt）。
#   Kuboki 等人（2025, arXiv 2505.00279）：SE 分數 + KataGo HumanSL 各級機率 + 失目，用 LightGBM
#   組合；同一玩家 15 盤時，拿掉 SE 分數準確率 63.2% → 57.8%（SE 是最重要的特徵之一）。
# 本機檢查（每級 40 位玩家 × 3 盤）：β 平均 D −1.37、C −0.69、B 0.01、A 0.76、1D 1.12、2D 1.65、
#   3D 1.98、4D 2.85、5D 3.01、6D 4.10（10 級完全單調）；單盤邏輯迴歸 0.35～0.37。
#
# 輸入（MiniZero Go 18 頻道）：第 t 手下完之後的局面，8 手歷史 × (下一手方的子, 另一方的子)
#   + 黑番 / 白番；β 評的是「最後下的那一手」。
# 每盤取本人最多 K_OWN 手、對手最多 K_OPP 手（隨機，固定 seed），兩個模型各算：
#   本人 β 總和 / 平方和 / 加權（weight head）總和 / 權重和 / 手數、前 60 手與 60 手後的 β 總和與手數、
#   對手 β 總和 / 手數
# 輸出：work_v9.2.0\se_train.npz（key = rank|game_id，子集 A～F 全部盤）、se_test.npz（主程式 test_sg 順序）
# 可續跑（每 PART 盤存一個 part 檔）。背景執行：python go_se_job_v9.2.0.py   進度：work_v9.2.0\se_job.log
# =============================================================================

# ============================== 參數區 =======================================
VERSION      = "9.2.0"
TRAIN_DIR    = r"D:\圍棋\Data_set\棋力預測\train"
TEST_DIR     = r"D:\圍棋\Data_set\棋力預測\test"
CODE_DIR     = r"D:\圍棋\Claude\棋力預測\程式"
SE_DIR       = CODE_DIR + r"\se_model"
SE_MODELS    = ["se_go", "se_infty_go"]
SUBSETS      = [CODE_DIR + r"\work_v2.0.0\train_subset.csv", CODE_DIR + r"\work_v4.2.0\train_subset_C.csv",
                CODE_DIR + r"\work_v4.4.0\train_subset_D.csv", CODE_DIR + r"\work_v7.0.0\train_subset_E.csv",
                CODE_DIR + r"\work_v7.3.0\train_subset_F.csv"]
WORK_DIR     = CODE_DIR + r"\work_v9.2.0"
K_OWN        = 64
K_OPP        = 32
EARLY        = 60            # 前 EARLY 手算「前段」
PART         = 2000          # 每個 part 幾盤
GPU_BATCH    = 1024
SEED         = 9200
# ============================================================================

import os, sys, time, glob, datetime
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, CODE_DIR)
import se_lib

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
FEATS = ["own_sum", "own_sq", "own_wsum", "own_w", "own_n", "early_sum", "early_n", "late_sum", "late_n", "opp_sum", "opp_n"]
os.makedirs(os.path.join(WORK_DIR, "parts"), exist_ok=True)
LOGF = os.path.join(WORK_DIR, "se_job.log")


def log(*a):
    s = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOGF, "a", encoding="utf-8") as f:
        f.write(s + "\n")


T0 = time.time()
log(f"===== v{VERSION} 開始 =====")
models = {}
for nm in SE_MODELS:
    with open(os.path.join(SE_DIR, nm + ".pt"), "rb") as f:      # torch.jit.load 不吃中文路徑 → 用 Python 開檔
        models[nm] = torch.jit.load(f, map_location="cuda").eval()

# ---- 盤清單 ----
sub = pd.concat([pd.read_csv(f, dtype=str) for f in SUBSETS], ignore_index=True)
sub = sub.drop_duplicates(["rank", "game_id"]).reset_index(drop=True)
sgf = np.empty(len(sub), dtype=object)
for r in RANKS:
    d = pd.read_csv(os.path.join(TRAIN_DIR, f"train_{r}.csv"), usecols=["game_id", "sgf_content"], dtype=str)
    m = dict(zip(d.game_id.values, d.sgf_content.values))
    ix = np.where(sub["rank"].values == r)[0]
    sgf[ix] = [m[g] for g in sub.game_id.values[ix]]
    del d, m
test_sg, test_cl = [], []
for fn in ("rank_prediction_test_public.csv", "rank_prediction_test_private.csv"):
    q = pd.read_csv(os.path.join(TEST_DIR, fn), dtype=str, keep_default_na=False)
    for i in range(len(q)):
        for j in range(1, int(q.loc[i, "num_games"]) + 1):
            test_sg.append(q.loc[i, f"sgf_{j}"])
            test_cl.append(q.loc[i, f"color_{j}"])
log(f"子集盤 {len(sub):,}、測試盤 {len(test_sg):,}")


def run_part(sgfs, colors, seeds):
    """回傳 [n_games, len(SE_MODELS), len(FEATS)]"""
    n = len(sgfs)
    out = np.zeros((n, len(SE_MODELS), len(FEATS)), np.float64)
    Xs, meta = [], []          # meta: (game, is_own, is_early)
    for g in range(n):
        try:
            cols, locs, hs = se_lib.parse(sgfs[g])
            if len(cols) < 2:
                continue
            bds = se_lib.replay(cols, locs, hs)
        except Exception:
            continue
        tc = 1 if colors[g] == "B" else 2
        own = np.where(cols == tc)[0]
        opp = np.where(cols != tc)[0]
        rs = np.random.RandomState(seeds[g])
        if len(own) > K_OWN:
            own = np.sort(rs.choice(own, K_OWN, replace=False))
        if len(opp) > K_OPP:
            opp = np.sort(rs.choice(opp, K_OPP, replace=False))
        sel = np.concatenate([own, opp])
        if len(sel) == 0:
            continue
        Xs.append(se_lib.se_inputs(bds, cols, sel))
        meta.append(np.stack([np.full(len(sel), g), np.r_[np.ones(len(own)), np.zeros(len(opp))], (sel < EARLY).astype(float)], 1))
    if not Xs:
        return out
    X = np.concatenate(Xs)
    M = np.concatenate(meta)
    S = np.zeros((len(X), len(SE_MODELS)), np.float32)
    W = np.zeros((len(X), len(SE_MODELS)), np.float32)
    with torch.no_grad():
        for i in range(0, len(X), GPU_BATCH):
            xt = torch.from_numpy(X[i:i + GPU_BATCH]).cuda().float()
            for k, nm in enumerate(SE_MODELS):
                with torch.autocast("cuda", dtype=torch.float16):
                    o = models[nm](xt)
                S[i:i + GPU_BATCH, k] = o["score"].float().view(-1).cpu().numpy()
                W[i:i + GPU_BATCH, k] = o["weight"].float().view(-1).cpu().numpy()
    g = M[:, 0].astype(int)
    own = M[:, 1] > 0.5
    early = M[:, 2] > 0.5
    for k in range(len(SE_MODELS)):
        s, w = S[:, k], W[:, k]
        for fi, (msk, val) in enumerate([(own, s), (own, s * s), (own, s * w), (own, w), (own, np.ones_like(s)),
                                         (own & early, s), (own & early, np.ones_like(s)),
                                         (own & ~early, s), (own & ~early, np.ones_like(s)),
                                         (~own, s), (~own, np.ones_like(s))]):
            np.add.at(out[:, k, fi], g[msk], val[msk])
    return out


def run_all(tag, sgfs, colors, seed0):
    n = len(sgfs)
    nparts = (n + PART - 1) // PART
    res = []
    t0 = time.time()
    done_new = 0
    for p in range(nparts):
        fn = os.path.join(WORK_DIR, "parts", f"{tag}_{p:04d}.npy")
        if os.path.exists(fn):
            with open(fn, "rb") as fh:
                res.append(np.load(fh))
            continue
        a, b = p * PART, min((p + 1) * PART, n)
        o = run_part(sgfs[a:b], colors[a:b], [seed0 + 7 * i for i in range(a, b)])
        with open(fn + ".tmp", "wb") as fh:
            np.save(fh, o)
        os.replace(fn + ".tmp", fn)
        res.append(o)
        done_new += 1
        el = time.time() - t0
        left = nparts - p - 1
        log(f"[{tag}] part {p + 1}/{nparts}  {el / 60:.1f} 分  預估剩 {el / done_new * left / 60:.1f} 分")
    return np.concatenate(res)


O = run_all("test", test_sg, test_cl, SEED)
with open(os.path.join(WORK_DIR, "se_test.npz"), "wb") as fh:
    np.savez(fh, F=O, models=np.array(SE_MODELS), feats=np.array(FEATS))
log("測試集完成", int((O[:, 0, 4] > 0).sum()), "/", len(test_sg))

O = run_all("train", list(sgf), list(sub.color.values), SEED + 1)
key = (sub["rank"].astype(str) + "|" + sub["game_id"].astype(str)).values
with open(os.path.join(WORK_DIR, "se_train.npz"), "wb") as fh:
    np.savez(fh, key=key.astype(str), F=O, models=np.array(SE_MODELS), feats=np.array(FEATS))
log("子集完成", int((O[:, 0, 4] > 0).sum()), "/", len(sub))

# ---- 檢查：每級 β 平均、單盤分數 ----
y = sub["rank"].map({r: i for i, r in enumerate(RANKS)}).values
ok = O[:, 0, 4] > 0
for k, nm in enumerate(SE_MODELS):
    mo = O[:, k, 0] / np.maximum(O[:, k, 4], 1)
    log(nm, "本人 β 平均（依級）", {r: round(float(mo[ok & (y == i)].mean()), 3) for i, r in enumerate(RANKS)})
log(f"全部完成，耗時 {(time.time() - T0) / 3600:.2f} 小時")
