# v10.3.0（2026-11-18）：由 go_make_pergame_v10.3.0.py 從 v3.0.11 產生；只做到階段 B 組題，
#   存「每盤特徵 + 每題的盤 index + 階段 A 機率」到 work_v10.3\pergame_v10.3.0.npz 後結束（給逐盤 MIL 用）。
# v3.0.11：由 go_make_v93_mains_v9.3.0.py 從 v3.0.7 產生，加入外部特徵 ['se', 'fth', 'fto']（SE 強度分數 / 棋力頭）。
# v3.0.7（2026-11-15）：由 v3.0.6 產生；加入子集 F（方案 B），見 go_make_v73_mains_v7.3.1.py。
# v3.0.6（2026-11-15）：由 v3.0.5 產生；只跑一組對照、存階段 B 資料給 lab（方案 A），
#   見 go_make_v71_mains_v7.1.0.py。
# v3.0.5（2026-11-14）：由 v3.0.4 產生；加入子集 E（組補到 20 盤），階段 B 模擬題盤數改為 5/10/15/20，
#   見 go_make_v7_mains_v7.0.0.py。
# v3.0.4（2026-11-13）：由 v3.0.2 產生；加上對手落子的 human SL 題組特徵（hso_*），
#   見 go_make_v61_mains_v6.1.0.py。
# =============================================================================
# AI CUP 2026 圍棋棋力預測（競賽二）— Claude 版
# 程式版本：v3.0.2   建立日期：2026-11-13
# v3.0.2 變更：階段 B 再加入第二輪擴大的子集 D（go_expand_job_v4.4.0.py）。
# （前一版 v3.0.1 建立日期：2026-11-12
# v3.0.1 變更：階段 B 加入擴大的訓練子集 C（go_expand_job_v4.2.0.py，每級再 300 組玩家），
#   human SL 改用 C 也有的 6 個 profile；測試集機率存成 test_probs_v3.0.1.npz。
# （原始建立日期：2026-11-10
#
# v3.0.0 新增：自己用 100 萬盤訓練的「依棋力落子網路」特徵（go_nn_job_v3.0.0.py 產生，3 折 out-of-fold），
#   併入階段 A 的每盤特徵 → 所有訓練玩家都有這類特徵；並和 v1-only 的階段 A 在同一批大樣本題目上比較。
#
# v2.1.0 新增：KataGo human SL 模型特徵（目標玩家第 10～150 手在 20 級～9 段 10 個 profile 下的對數機率）。
#   階段 B 同時比較：A+KataGo、A+human SL、A+KataGo+human SL，取本機分數最高的組合出 submission。
#
# v2.0.0 新增：KataGo 分析特徵（外部開源資源：KataGo v1.18.2 + kata1-b18c384nbt 權重）
#   每手的「失幾目」「勝率掉多少」「是不是 KataGo 推薦的手、排第幾」等，彙整成每盤 / 每題特徵。
#
# 架構（兩階段）
#   階段 A：v1.1 題組模型（落子型態 NB + 統計特徵），依玩家 3 折交叉訓練，
#           對每一題給出 10 級機率（訓練題目用 out-of-fold，不洩漏）。
#   階段 B：只在「有 KataGo 分析」的訓練子集（每級最多 150 組玩家×執色、每組 ≤16 盤）上，
#           以「階段 A 機率 + KataGo 題組特徵」訓練小型 LightGBM；依玩家 GroupKFold 評估。
#           同一批題目也算「只用階段 A」的分數，直接量出 KataGo 的貢獻。
#   最後依官方計分（中 1 分、差一級 1/e 分）選期望得分最高的棋力。
#
# 前置：
#   1. 先跑過 go_rank_claude_v1.1.1.py（會產生 work_v1.1.1\train_features.npz 與 nb_counts_all.npz）
#   2. 先跑過 go_katago_job_v2.0.0.py（KataGo 分析，結果在 work_v2.0.0\katago）
#   3. 先跑過 go_humansl_job_v2.1.0.py（human SL 分析，結果在 work_v2.1.0\humansl）
#   4. 先跑過 go_nn_job_v3.0.0.py（自訓網路特徵，結果在 work_v3.0.0）
# 使用方式：整份貼到 Jupyter 單一 cell 執行。
# =============================================================================

# ============================== 參數區 =======================================
VERSION      = "10.3.0"
TRAIN_DIR    = r"D:\圍棋\Data_set\棋力預測\train"
TEST_DIR     = r"D:\圍棋\Data_set\棋力預測\test"
CODE_DIR     = r"D:\圍棋\Claude\棋力預測\程式"
SUBMIT_DIR   = r"D:\圍棋\Claude\棋力預測\程式\work_v7.1.0"   # v7.1：中間結果不放 summit
V1_WORK_DIR  = CODE_DIR + r"\work_v1.1.1"            # v1.1.1 的特徵快取與 NB 表
KG_WORK      = CODE_DIR + r"\work_v2.0.0"            # KataGo 結果、訓練子集、階段 A 模型（與 v2.0.0 共用）
KG_OUT       = KG_WORK + r"\katago"
HS_OUT       = CODE_DIR + r"\work_v2.1.0\humansl"     # human SL 結果
WORK_DIR     = CODE_DIR + r"\work_v3.0.0"            # 自訓網路特徵、v3 模型
HS_PROFILES  = ["rank_20k", "rank_15k", "rank_10k", "rank_6k", "rank_3k", "rank_1k",
                "rank_2d", "rank_4d", "rank_6d", "rank_9d"]
HS_SHUFFLE_SEED = 11        # 必須與 go_humansl_job_v2.1.0.py 相同
SUBSET_C_CSV = CODE_DIR + r"\work_v4.2.0\train_subset_C.csv"   # 擴大的子集 C（有多少用多少）
KG_OUT_C     = CODE_DIR + r"\work_v4.2.0\katago"
HS_OUT_C     = CODE_DIR + r"\work_v4.2.0\humansl"
SUBSET_D_CSV = CODE_DIR + r"\work_v4.4.0\train_subset_D.csv"   # 第二輪擴大的子集 D（有多少用多少）
KG_OUT_D     = CODE_DIR + r"\work_v4.4.0\katago"
HS_OUT_D     = CODE_DIR + r"\work_v4.4.0\humansl"
SUBSET_E_CSV = CODE_DIR + r"\work_v7.0.0\train_subset_E.csv"   # 子集 E：既有組補到 20 盤（有多少用多少）
KG_OUT_E     = CODE_DIR + r"\work_v7.0.0\katago"
HS_OUT_E     = CODE_DIR + r"\work_v7.0.0\humansl"
OPP_OUT_E    = CODE_DIR + r"\work_v7.0.0\humansl_opp"
SUBSET_F_CSV = CODE_DIR + r"\work_v7.3.0\train_subset_F.csv"   # 子集 F：新的組（有多少用多少）
KG_OUT_F     = CODE_DIR + r"\work_v7.3.0\katago"
HS_OUT_F     = CODE_DIR + r"\work_v7.3.0\humansl"
OPP_OUT_F    = CODE_DIR + r"\work_v7.3.0\humansl_opp"
HS_PROFILES  = ["rank_15k", "rank_10k", "rank_6k", "rank_3k", "rank_6d", "rank_9d"]   # 子集 C 只有這 6 個
REQUIRE_TRAIN_B = False     # True：子集 B 沒分析完就停；False：有多少用多少

N_FOLDS        = 3
SEED           = 2026
Q_MIN_GAMES    = 5
Q_MAX_GAMES    = 20
QA_PER_RANK    = 15_000     # 階段 A 每折每級模擬訓練題數
QA_ROUNDS      = 320        # 階段 A 回合數（v1.1 驗證最佳 301）
QB_PER_GROUP   = 40         # 階段 B 每組（玩家+執色）抽幾題
QB_CV          = 5          # 階段 B 依玩家分幾折
LGB_THREADS    = 0
NB_ALPHA       = 20.0       # 必須與 v1.1.1 相同
# ============================================================================

import os, glob, time, json, math, datetime, gc
import numpy as np
import pandas as pd
import numba as nb
from numba import njit, prange

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]   # 弱 → 強
R2I = {r: i for i, r in enumerate(RANKS)}
NR = len(RANKS)
INV_E = 1.0 / math.e

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(SUBMIT_DIR, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ----------------------------------------------------------------------------
# 1. SGF 解析：每手固定 6 字元 ";B[xy]"
# ----------------------------------------------------------------------------
PASS = 361


def parse_sgfs(sgfs):
    """回傳 pts(int16, 0..360, 361=pass), cols(int8 1=B 2=W), offsets, hd"""
    n = len(sgfs)
    offs = np.zeros(n + 1, np.int64)
    hd = np.zeros(n, np.int8)
    chunks_p, chunks_c = [], []
    import re
    rx = re.compile(r";([BW])\[([a-s]{2})?\]")
    for i, s in enumerate(sgfs):
        j = s.find("HD[")
        if j >= 0:
            k = s.index("]", j)
            hd[i] = int(s[j + 3:k])
            body = s[k + 1:].rstrip(")")
        else:
            body = s[s.index(";", 1):].rstrip(")")
        if len(body) % 6 == 0:
            b = np.frombuffer(body.encode("ascii"), np.uint8).reshape(-1, 6)
            c = np.where(b[:, 1] == ord("B"), 1, 2).astype(np.int8)
            x = b[:, 3].astype(np.int16) - 97
            y = b[:, 4].astype(np.int16) - 97
            p = np.where((x >= 0) & (x < 19) & (y >= 0) & (y < 19), y * 19 + x, PASS).astype(np.int16)
        else:  # 罕見格式（含 pass 空括號）
            mv = rx.findall(body)
            c = np.array([1 if a == "B" else 2 for a, _ in mv], np.int8)
            p = np.array([(ord(q[1]) - 97) * 19 + (ord(q[0]) - 97) if q and q != "tt" else PASS
                          for _, q in mv], np.int16)
        chunks_p.append(p)
        chunks_c.append(c)
        offs[i + 1] = offs[i] + len(p)
    pts = np.concatenate(chunks_p) if n else np.zeros(0, np.int16)
    cols = np.concatenate(chunks_c) if n else np.zeros(0, np.int8)
    return pts, cols, offs, hd


# ----------------------------------------------------------------------------
# 2. numba 棋盤模擬 + token 抽取
# ----------------------------------------------------------------------------
BW = 23                       # 19 + 2*2 邊界
NB_STATS = 36                 # 每盤統計特徵數
V_PAT = 65536 * 32
V_DIA = 1 << 21
V_CTX = 8 * 8 * 5 * 6
V_OPN = 4 * 361
VOCABS = {"pat": V_PAT, "dia": V_DIA, "ctx": V_CTX, "opn": V_OPN}
TOK_NAMES = ["pat", "dia", "ctx", "opn"]


@njit
def _libs(board, p, ms, ml, st, stack):
    col = board[p]
    st[0] += 1
    s = st[0]
    top = 0
    stack[top] = p
    top += 1
    ms[p] = s
    nl = 0
    size = 0
    while top > 0:
        top -= 1
        q = stack[top]
        size += 1
        for d in (-1, 1, -BW, BW):
            r = q + d
            v = board[r]
            if v == 0:
                if ml[r] != s:
                    ml[r] = s
                    nl += 1
            elif v == col and ms[r] != s:
                ms[r] = s
                stack[top] = r
                top += 1
    return nl, size


@njit
def _remove(board, p, stack):
    col = board[p]
    top = 0
    stack[top] = p
    top += 1
    board[p] = 0
    n = 0
    while top > 0:
        top -= 1
        q = stack[top]
        n += 1
        for d in (-1, 1, -BW, BW):
            r = q + d
            if board[r] == col:
                board[r] = 0
                stack[top] = r
                top += 1
    return n


@njit
def _dbin(d):
    if d <= 1:
        return 1
    if d == 2:
        return 2
    if d == 3:
        return 3
    if d <= 5:
        return 4
    if d <= 8:
        return 5
    if d <= 12:
        return 6
    return 7


@njit
def _phase(i):
    if i < 10:
        return 0
    if i < 30:
        return 1
    if i < 60:
        return 2
    if i < 120:
        return 3
    if i < 200:
        return 4
    return 5


@njit(parallel=True)
def simulate(pts, cols, offs, hd, tcol, tok, is_t, stats):
    """tok: (4, nmoves) int32，-1 表略過；is_t: 該手是否為目標玩家；stats: (ngames, 36)"""
    ng = len(offs) - 1
    n8 = np.array([-BW - 1, -BW, -BW + 1, -1, 1, BW - 1, BW, BW + 1])
    n12 = np.array([-BW, -1, 1, BW, -BW - 1, -BW + 1, BW - 1, BW + 1, -2 * BW, -2, 2, 2 * BW])
    hoshi = np.array([3, 9, 15])
    for g in prange(ng):
        board = np.full(BW * BW, 3, np.int8)
        for y in range(19):
            for x in range(19):
                board[(y + 2) * BW + x + 2] = 0
        # 讓子：標準星位（SGF 中未列出讓子石）
        h = hd[g]
        if h >= 2:
            pl = []
            pl.append((15, 3)); pl.append((3, 15))
            if h >= 3: pl.append((15, 15))
            if h >= 4: pl.append((3, 3))
            if h == 5 or h == 7 or h == 9: pl.append((9, 9))
            if h >= 6: pl.append((9, 3)); pl.append((9, 15))
            if h >= 8: pl.append((3, 9)); pl.append((15, 9))
            for k in range(len(pl)):
                board[(pl[k][1] + 2) * BW + pl[k][0] + 2] = 1
        ms = np.zeros(BW * BW, np.int32)
        ml = np.zeros(BW * BW, np.int32)
        st = np.zeros(1, np.int32)
        stack = np.zeros(BW * BW, np.int32)
        last = np.full(3, -1, np.int32)        # 各色上一手 (0..360)
        sx = np.zeros(32, np.float64)
        tc = tcol[g]
        n_mv = offs[g + 1] - offs[g]
        for i in range(n_mv):
            m = offs[g] + i
            c = cols[m]
            o = 3 - c
            pt = pts[m]
            side = 0 if c == tc else 1
            is_t[m] = (side == 0)
            for t in range(4):
                tok[t, m] = -1
            if pt == PASS:
                last[c] = -1
                continue
            x = pt % 19
            y = pt // 19
            p = (y + 2) * BW + x + 2
            if board[p] != 0:          # 讓子位置衝突等異常：直接覆蓋
                board[p] = 0
            # 3x3 / 菱形周圍型（相對色：0 空 1 己 2 敵 3 邊）
            code8 = 0
            for k in range(8):
                v = board[p + n8[k]]
                r = 3 if v == 3 else (0 if v == 0 else (1 if v == c else 2))
                code8 = code8 * 4 + r
            code12 = 0
            for k in range(12):
                v = board[p + n12[k]]
                r = 3 if v == 3 else (0 if v == 0 else (1 if v == c else 2))
                code12 = code12 * 4 + r
            # 救打吃：鄰接己方一氣棋塊
            esc = 0
            for d in (-1, 1, -BW, BW):
                q = p + d
                if board[q] == c:
                    nl, sz = _libs(board, q, ms, ml, st, stack)
                    if nl == 1:
                        esc = 1
            board[p] = c
            cap = 0
            atari = 0
            for d in (-1, 1, -BW, BW):
                q = p + d
                if board[q] == o:
                    nl, sz = _libs(board, q, ms, ml, st, stack)
                    if nl == 0:
                        cap += _remove(board, q, stack)
                    elif nl == 1:
                        atari = 1
            nl, sz = _libs(board, p, ms, ml, st, stack)
            if nl == 0:
                _remove(board, p, stack)
            lb = nl if nl < 4 else 4
            if lb < 1:
                lb = 1
            # 距離
            dp = 0
            if last[o] >= 0:
                dp = _dbin(max(abs(x - last[o] % 19), abs(y - last[o] // 19)))
            do_ = 0
            if last[c] >= 0:
                do_ = _dbin(max(abs(x - last[c] % 19), abs(y - last[c] // 19)))
            line = min(min(x, y), min(18 - x, 18 - y))
            ln = line if line < 4 else 4
            ph = _phase(i)
            tok[0, m] = code8 * 32 + (lb - 1) * 8 + (1 if cap > 0 else 0) * 4 + esc * 2 + atari
            hsh = (np.uint64(code12) * np.uint64(2654435761) + np.uint64(lb)) % np.uint64(V_DIA)
            tok[1, m] = np.int32(hsh)
            tok[2, m] = ((dp * 8 + do_) * 5 + ln) * 6 + ph
            if i < 40:
                tok[3, m] = (i // 10) * 361 + pt
            # 統計（side 0 目標 / 1 對手，各 16 欄）
            b = side * 16
            sx[b + 0] += 1
            sx[b + 1] += cap
            sx[b + 2] += 1 if cap > 0 else 0
            sx[b + 3] += atari
            sx[b + 4] += 1 if (nl == 1 and cap == 0) else 0
            sx[b + 5] += esc
            if dp > 0:
                sx[b + 6] += dp
                sx[b + 7] += 1
                sx[b + 8] += 1 if dp <= 2 else 0
                sx[b + 9] += 1 if dp >= 5 else 0
            if ln < 4:
                sx[b + 10 + ln] += 1
            if ln == 0 and i < 60:
                sx[b + 14] += 1
            sx[b + 15] += lb
            last[c] = pt
        for k in range(32):
            stats[g, k] = sx[k]
        # 終局盤面子數
        nt = 0
        no = 0
        for q in range(BW * BW):
            if board[q] == tc:
                nt += 1
            elif board[q] == 3 - tc:
                no += 1
        stats[g, 32] = nt
        stats[g, 33] = no
        stats[g, 34] = n_mv
        stats[g, 35] = 1 if (n_mv > 0 and cols[offs[g + 1] - 1] == tc) else 0


@njit
def count_tokens(tok_row, is_t, offs, gfold, cnt, rank_of_game):
    """cnt: (nfold, V, 10) int32；只計目標玩家的手"""
    ng = len(offs) - 1
    for g in range(ng):
        f = gfold[g]
        r = rank_of_game[g]
        for m in range(offs[g], offs[g + 1]):
            t = tok_row[m]
            if t >= 0 and is_t[m]:
                cnt[f, t, r] += 1


@njit(parallel=True)
def nb_features(tok_row, is_t, offs, gfold, L, out, col0):
    """L: (nfold, V, 10) float32（每折用『其他折』估出的 log 機率）；
    out[g, col0 + side*10 + r] = 該 side 所有手的平均 log P(tok|r)（已扣掉 10 級平均）"""
    ng = len(offs) - 1
    for g in prange(ng):
        f = gfold[g]
        acc = np.zeros((2, 10), np.float64)
        n = np.zeros(2, np.float64)
        for m in range(offs[g], offs[g + 1]):
            t = tok_row[m]
            if t >= 0:
                s = 0 if is_t[m] else 1
                n[s] += 1
                for r in range(10):
                    acc[s, r] += L[f, t, r]
        for s in range(2):
            if n[s] > 0:
                mu = 0.0
                for r in range(10):
                    mu += acc[s, r] / n[s]
                mu /= 10
                for r in range(10):
                    out[g, col0 + s * 10 + r] = acc[s, r] / n[s] - mu


def make_logp(cnt_sum, alpha):
    """cnt_sum: (V,10) → log P(tok|r)，平滑到背景分布"""
    c = cnt_sum.astype(np.float64)
    tot_r = c.sum(0)                           # (10,)
    bg = (c.sum(1) + 0.5) / (c.sum() + 0.5 * c.shape[0])   # (V,)
    lp = np.log((c + alpha * bg[:, None]) / (tot_r[None, :] + alpha))
    return lp.astype(np.float32)


# ----------------------------------------------------------------------------
# 3. 遊戲集合處理
# ----------------------------------------------------------------------------
def process_games(sgfs, tcolor):
    pts, cols, offs, hd = parse_sgfs(sgfs)
    tcol = np.where(np.asarray(tcolor) == "B", 1, 2).astype(np.int8)
    nm = len(pts)
    tok = np.empty((4, nm), np.int32)
    is_t = np.zeros(nm, np.bool_)
    stats = np.zeros((len(sgfs), NB_STATS), np.float32)
    simulate(pts, cols, offs, hd, tcol, tok, is_t, stats)
    return dict(tok=tok, is_t=is_t, offs=offs, hd=hd, tcol=tcol, stats=stats)


def stat_features(G):
    s = G["stats"].astype(np.float64)
    F = {}
    for side, nm in ((0, "t"), (1, "o")):
        b = side * 16
        n = np.maximum(s[:, b], 1)
        nd = np.maximum(s[:, b + 7], 1)
        F[f"{nm}_moves"] = s[:, b]
        F[f"{nm}_cap_stones"] = s[:, b + 1] / n
        F[f"{nm}_cap_moves"] = s[:, b + 2] / n
        F[f"{nm}_atari"] = s[:, b + 3] / n
        F[f"{nm}_selfatari"] = s[:, b + 4] / n
        F[f"{nm}_escape"] = s[:, b + 5] / n
        F[f"{nm}_dprev"] = s[:, b + 6] / nd
        F[f"{nm}_near"] = s[:, b + 8] / nd
        F[f"{nm}_tenuki"] = s[:, b + 9] / nd
        for k in range(4):
            F[f"{nm}_line{k + 1}"] = s[:, b + 10 + k] / n
        F[f"{nm}_line1_early"] = s[:, b + 14]
        F[f"{nm}_libs"] = s[:, b + 15] / n
        F[f"{nm}_cap_total"] = s[:, b + 1]
    F["end_stones_t"] = s[:, 32]
    F["end_stones_o"] = s[:, 33]
    F["end_stone_diff"] = s[:, 32] - s[:, 33]
    F["n_moves"] = s[:, 34]
    F["last_by_t"] = s[:, 35]
    F["hd"] = G["hd"].astype(np.float64)
    F["is_black"] = (G["tcol"] == 1).astype(np.float64)
    F["hd_signed"] = F["hd"] * np.where(F["is_black"] > 0, 1, -1)
    F["cap_diff"] = s[:, 1] - s[:, 17]
    return pd.DataFrame(F).astype(np.float32)


def nb_block(G, L_by_tok, gfold):
    ng = len(G["offs"]) - 1
    out = np.zeros((ng, 20 * len(TOK_NAMES)), np.float32)
    for ti, tn in enumerate(TOK_NAMES):
        nb_features(G["tok"][ti], G["is_t"], G["offs"], gfold, L_by_tok[tn], out, ti * 20)
    cols = [f"nb_{tn}_{s}_{r}" for tn in TOK_NAMES for s in ("t", "o") for r in RANKS]
    df = pd.DataFrame(out, columns=cols)
    # 期望棋力（NB 後驗的加權平均）
    for tn in TOK_NAMES:
        for s in ("t", "o"):
            v = df[[f"nb_{tn}_{s}_{r}" for r in RANKS]].values.astype(np.float64)
            w = np.exp(v * 50 - (v * 50).max(1, keepdims=True))
            w /= w.sum(1, keepdims=True)
            df[f"nbexp_{tn}_{s}"] = (w * np.arange(NR)).sum(1).astype(np.float32)
    return df


def expected_score_pick(P):
    """P: (n,10) 機率 → 期望得分最高的棋力 index"""
    S = P.copy()
    S[:, 1:] += INV_E * P[:, :-1]
    S[:, :-1] += INV_E * P[:, 1:]
    return S.argmax(1)


def score_fn(pred, true):
    d = np.abs(np.asarray(pred) - np.asarray(true))
    return np.where(d == 0, 1.0, np.where(d == 1, INV_E, 0.0)).mean()


def aggregate(logp_games, qidx, nq, tau):
    """logp_games: 每盤 log 機率；qidx: 每盤所屬題號"""
    S = np.zeros((nq, NR))
    np.add.at(S, qidx, logp_games)
    S = S * tau
    S -= S.max(1, keepdims=True)
    P = np.exp(S)
    return P / P.sum(1, keepdims=True)

# ---- v1.1 題組函式 ----
import lightgbm as lgb

def sim_queries(meta_df, game_idx, per_rank, rng):
    """從 game_idx 這些盤中，依『玩家+執色』組題；每級 per_rank 題，玩家等機率抽"""
    sub = meta_df.iloc[game_idx]
    grp = {}
    for k, v in sub.groupby(["player_id", "color"]).indices.items():
        if len(v) >= Q_MIN_GAMES:
            grp[k] = game_idx[v]
    by_rank = {}
    for k, v in grp.items():
        by_rank.setdefault(meta_df["rank"].values[v[0]], []).append(v)
    qs, ys = [], []
    for r in RANKS:
        lst = by_rank[r]
        for _ in range(per_rank):
            v = lst[rng.randint(len(lst))]
            n = min(rng.randint(Q_MIN_GAMES, Q_MAX_GAMES + 1), len(v))
            qs.append(rng.choice(v, n, replace=False))
            ys.append(R2I[r])
    return qs, np.array(ys, np.int32)


def query_features(Xv, qs):
    """Xv: (ngames, F) float32；qs: list of game index arrays → (nq, 2F+1)"""
    from scipy import sparse
    lens = np.array([len(q) for q in qs])
    rows = np.repeat(np.arange(len(qs)), lens)
    cols = np.concatenate(qs)
    w = np.repeat(1.0 / lens, lens).astype(np.float32)
    A = sparse.csr_matrix((w, (rows, cols)), shape=(len(qs), Xv.shape[0]))
    mu = A @ Xv
    sq = A @ (Xv * Xv)
    sd = np.sqrt(np.maximum(sq - mu * mu, 0))
    return np.hstack([mu, sd, lens[:, None].astype(np.float32)]).astype(np.float32)



# ----------------------------------------------------------------------------
# 5. KataGo 特徵
# ----------------------------------------------------------------------------
def kg_parse_colors(s):
    """回傳每手顏色（1=B, 2=W）"""
    j = s.find("HD[")
    body = s[s.index("]", j) + 1:] if j >= 0 else s[s.index(";", 1):]
    return np.array([1 if body[i + 1] == "B" else 2 for i in range(len(body) - 1)
                     if body[i] == ";" and body[i + 1] in "BW"], np.int8)


KG_SIDE_COLS = None


def kg_game_features(A, o0, o1, cols, tcol):
    """A: 一個 chunk 的 dict；o0:o1 為這盤的 turn 範圍（n 手 + 終局 1 個）"""
    wr = A["wr"][o0:o1].astype(np.float64)
    sl = A["sl"][o0:o1].astype(np.float64)
    pp = A["pp"][o0:o1 - 1].astype(np.float64)
    pr = A["prank"][o0:o1 - 1].astype(np.float64)
    pmx = A["pmax"][o0:o1 - 1].astype(np.float64)
    pen = A["pent"][o0:o1 - 1].astype(np.float64)
    n = o1 - o0 - 1
    cols = cols[:n]
    loss = np.clip(sl[:-1] + sl[1:], -5, 40)            # 該手失目（下棋方角度）
    wloss = np.clip(wr[:-1] - (1 - wr[1:]), -0.2, 1.0)  # 該手勝率損失
    close = np.abs(sl[:-1]) < 15
    idx = np.arange(n)
    F = {}
    for side, nm in ((0, "t"), (1, "o")):
        m = (cols == tcol) if side == 0 else (cols != tcol)
        m &= np.isfinite(loss)
        k = max(m.sum(), 1)
        L = loss[m]
        F[f"kg_{nm}_n"] = m.sum()
        F[f"kg_{nm}_loss"] = L.mean() if m.any() else np.nan
        F[f"kg_{nm}_loss_med"] = np.median(L) if m.any() else np.nan
        mc = m & close
        F[f"kg_{nm}_loss_close"] = loss[mc].mean() if mc.any() else np.nan
        for th in (1, 3, 6, 12):
            F[f"kg_{nm}_loss_gt{th}"] = (L > th).sum() / k
        F[f"kg_{nm}_wloss"] = wloss[m].mean() if m.any() else np.nan
        F[f"kg_{nm}_wloss_gt10"] = (wloss[m] > 0.10).sum() / k
        F[f"kg_{nm}_wloss_gt20"] = (wloss[m] > 0.20).sum() / k
        F[f"kg_{nm}_logp"] = np.log(np.clip(pp[m], 1e-6, 1)).mean() if m.any() else np.nan
        F[f"kg_{nm}_pp"] = pp[m].mean() if m.any() else np.nan
        F[f"kg_{nm}_top1"] = (pr[m] == 0).sum() / k
        F[f"kg_{nm}_top3"] = (pr[m] < 3).sum() / k
        F[f"kg_{nm}_top10"] = (pr[m] < 10).sum() / k
        F[f"kg_{nm}_rank"] = np.clip(pr[m], 0, 50).mean() if m.any() else np.nan
        F[f"kg_{nm}_pmax"] = pmx[m].mean() if m.any() else np.nan
        F[f"kg_{nm}_pent"] = pen[m].mean() if m.any() else np.nan
        F[f"kg_{nm}_maxloss"] = L.max() if m.any() else np.nan
        for lo, hi, ph in ((0, 50, "op"), (50, 150, "mid"), (150, 10000, "end")):
            mp = m & (idx >= lo) & (idx < hi)
            F[f"kg_{nm}_loss_{ph}"] = loss[mp].mean() if mp.any() else np.nan
            F[f"kg_{nm}_top1_{ph}"] = (pr[mp] == 0).mean() if mp.any() else np.nan
    # 終局形勢（目標玩家角度）：最後局面輪到誰下
    last_mover = cols[-1] if n > 0 else 1
    stm = 3 - last_mover
    sgn = 1 if stm == tcol else -1
    F["kg_final_sl_t"] = sgn * sl[-1] if np.isfinite(sl[-1]) else np.nan
    F["kg_final_wr_t"] = (wr[-1] if sgn > 0 else 1 - wr[-1]) if np.isfinite(wr[-1]) else np.nan
    F["kg_loss_diff"] = F["kg_t_loss"] - F["kg_o_loss"]
    F["kg_top1_diff"] = F["kg_t_top1"] - F["kg_o_top1"]
    return F


def kg_features_for(tag, sgfs, tcolors, out_dir=None):
    """讀 tag 的所有 chunk，回傳 DataFrame（列順序 = sgfs 順序）"""
    fs = sorted(glob.glob(os.path.join(out_dir or KG_OUT, f"kg_{tag}_*.npz")))
    rows = {}
    for f in fs:
        A = dict(np.load(f, allow_pickle=False))
        offs = A["offs"]
        for j, g in enumerate(A["game_idx"]):
            g = int(g)
            cols = kg_parse_colors(sgfs[g])
            tcol = 1 if tcolors[g] == "B" else 2
            rows[g] = kg_game_features(A, offs[j], offs[j + 1], cols, tcol)
    if not rows:
        return None
    df = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    return df.astype(np.float32)


def expected_pick(P):
    S = P.copy()
    S[:, 1:] += INV_E * P[:, :-1]
    S[:, :-1] += INV_E * P[:, 1:]
    return S.argmax(1)


def qscore(pred, true):
    d = np.abs(np.asarray(pred) - np.asarray(true))
    return float(np.where(d == 0, 1.0, np.where(d == 1, INV_E, 0.0)).mean())


# ----------------------------------------------------------------------------
# 6. 主流程
# ----------------------------------------------------------------------------
import lightgbm as lgb

# ---- 6.1 v1.1.1 每盤特徵（訓練 100 萬盤）----
z = np.load(os.path.join(V1_WORK_DIR, "train_features.npz"), allow_pickle=True)   # 自己產生的快取檔
Xv = z["X"].astype(np.float32)
feat_cols = list(z["cols"])
meta = pd.DataFrame({"player_id": z["pid"], "rank": z["rank"], "color": z["color"]})
gfold = z["gfold"].astype(np.int32)
del z
log("v1 特徵", Xv.shape)
N_V1 = Xv.shape[1]


def nn_derive(X):
    """自訓網路每盤 50 欄 → 減掉 10 級平均（相對對數機率）+ 每組軟性期望棋力"""
    X = X.astype(np.float64)
    out, names = [], []
    for gi, grp in enumerate(("t", "o", "t_op", "t_mid", "t_end")):
        b = X[:, gi * 10:(gi + 1) * 10]
        c = b - b.mean(1, keepdims=True)
        out.append(c)
        names += [f"nn_{grp}_{r}" for r in RANKS]
        w = np.exp((c - np.nanmax(c, 1, keepdims=True)) * 30)
        e = (w * np.arange(NR)).sum(1) / w.sum(1)
        out.append(e[:, None])
        names.append(f"nn_{grp}_exp")
    return np.hstack(out).astype(np.float32), names


nn_parts = []
for r in [os.path.basename(f)[6:-4] for f in sorted(glob.glob(os.path.join(TRAIN_DIR, "train_*.csv")))]:
    with np.load(os.path.join(WORK_DIR, f"nn_features_train_{r}.npz"), allow_pickle=False) as zz:
        nn_parts.append(zz["X"])
Xnn, nn_cols = nn_derive(np.concatenate(nn_parts))
assert len(Xnn) == len(Xv)
Xv = np.hstack([Xv, Xnn])
feat_cols_v1 = list(feat_cols)
feat_cols = feat_cols + nn_cols
del nn_parts
log("加上自訓網路特徵", Xv.shape)
FILE_ORDER = [os.path.basename(f)[6:-4] for f in sorted(glob.glob(os.path.join(TRAIN_DIR, "train_*.csv")))]
assert len(FILE_ORDER) == 10
FILE_BASE = {r: i * 100000 for i, r in enumerate(FILE_ORDER)}

# ---- 6.2 KataGo：訓練子集與測試集 ----
sub = pd.read_csv(os.path.join(KG_WORK, "train_subset.csv"), dtype={"row": int})
if os.path.exists(SUBSET_C_CSV):
    sub = pd.concat([sub, pd.read_csv(SUBSET_C_CSV, dtype={"row": int})], ignore_index=True)
if os.path.exists(SUBSET_D_CSV):
    sub = pd.concat([sub, pd.read_csv(SUBSET_D_CSV, dtype={"row": int})], ignore_index=True)
if os.path.exists(SUBSET_E_CSV):
    sub = pd.concat([sub, pd.read_csv(SUBSET_E_CSV, dtype={"row": int}).drop(columns=["gorder"])], ignore_index=True)
if os.path.exists(SUBSET_F_CSV):
    sub = pd.concat([sub, pd.read_csv(SUBSET_F_CSV, dtype={"row": int}).drop(columns=["gorder"])], ignore_index=True)
sub["gidx"] = [FILE_BASE[r] + w for r, w in zip(sub["rank"], sub["row"])]
assert (meta["player_id"].values[sub.gidx] == sub.player_id.values).all(), "子集與 v1 快取的列順序不一致"
sgf_by_rank = {}
for r in RANKS:
    need = sub[sub["rank"] == r]
    d = pd.read_csv(os.path.join(TRAIN_DIR, f"train_{r}.csv"), usecols=["sgf_content"], dtype=str)
    for i, w in zip(need.index, need.row):
        sgf_by_rank[i] = d.sgf_content.values[w]
    del d
kg_parts = []
for part in ("A", "B", "C", "D", "E", "F"):
    ss = sub[sub.part == part]
    if len(ss) == 0:
        continue
    sg = [sgf_by_rank[i] for i in ss.index]
    df = kg_features_for("train" + part, sg, ss.color.values, {"C": KG_OUT_C, "D": KG_OUT_D, "E": KG_OUT_E, "F": KG_OUT_F}.get(part))
    if df is None and part in ("C", "D", "E", "F"):
        log(f"子集 {part} 尚未有 KataGo 結果")
        continue
    if df is None:
        if part == "B" and not REQUIRE_TRAIN_B:
            log("子集 B 尚未分析，先只用子集 A")
            continue
        raise RuntimeError(f"找不到 KataGo 子集 {part} 的分析結果：{KG_OUT}")
    df.index = ss.index[df.index]
    kg_parts.append(df)
    log("KataGo 子集", part, "完成盤數", len(df), "/", len(ss))
KGtr = pd.concat(kg_parts).sort_index()
kg_cols = list(KGtr.columns)
sub_k = sub.loc[KGtr.index].copy()

# 測試集
test_q, test_sg, test_cl, test_qi = [], [], [], []
for fn in ("rank_prediction_test_public.csv", "rank_prediction_test_private.csv"):
    q = pd.read_csv(os.path.join(TEST_DIR, fn), dtype=str, keep_default_na=False)
    for i in range(len(q)):
        for j in range(1, int(q.loc[i, "num_games"]) + 1):
            test_sg.append(q.loc[i, f"sgf_{j}"])
            test_cl.append(q.loc[i, f"color_{j}"])
            test_qi.append(len(test_q) + i)
    test_q += list(q.question_id)
test_qi = np.array(test_qi)
KGte = kg_features_for("test", test_sg, np.array(test_cl))
assert KGte is not None and len(KGte) == len(test_sg), "測試集 KataGo 分析未完成"
KGte = KGte[kg_cols]
log("KataGo 測試集", KGte.shape)


# ---- 6.2b human SL ----
def hs_load(tag, n, out_dir=None):
    S = np.full((n, len(HS_PROFILES)), np.nan)
    C = np.zeros(n)
    for f in sorted(glob.glob(os.path.join(out_dir or HS_OUT, f"kg_{tag}_*.npz"))):
        with np.load(f, allow_pickle=False) as A:
            offs, hpp = A["offs"], A["hpp"]
            prof = [str(p) for p in A["profiles"]]
            ci = [prof.index(p) for p in HS_PROFILES]          # 只取共同的 profile
            for j, g in enumerate(A["game_idx"]):
                x = hpp[offs[j]:offs[j + 1]][:, ci]
                ok = np.isfinite(x).all(1)
                if ok.any():
                    S[g] = np.log(np.clip(x[ok], 1e-6, 1)).sum(0)
                    C[g] = ok.sum()
    return S, C


HS_sum = pd.DataFrame(np.nan, index=sub.index, columns=HS_PROFILES)
HS_cnt = pd.Series(0.0, index=sub.index)
for part in ("A", "B", "C", "D", "E", "F"):
    if part in ("C", "D", "E", "F"):
        order = sub[sub.part == part].index                   # 子集 C / D 的分析順序 = 檔案列順序
        if len(order) == 0:
            continue
        S, C = hs_load("train" + part, len(order), {"C": HS_OUT_C, "D": HS_OUT_D, "E": HS_OUT_E, "F": HS_OUT_F}[part])
    else:
        order = sub[sub.part == part].sample(frac=1.0, random_state=HS_SHUFFLE_SEED).index
        S, C = hs_load("train" + part, len(order))
    HS_sum.loc[order] = S
    HS_cnt.loc[order] = C
    log("human SL 子集", part, "完成盤數", int((C > 0).sum()), "/", len(order))
HSt_sum, HSt_cnt = hs_load("test", len(test_sg))

# ---- v6.1：對手落子的 human SL（go_humansl_opp_job_v6.1.0.py）----
OPP_DIR      = CODE_DIR + r"\work_v6.1.0\humansl_opp"
OPP_ORDER    = CODE_DIR + r"\work_v6.0.0\dense_order.csv"
OPP_PROFILES = ["rank_10k", "rank_3k", "rank_1d", "rank_6d"]
_HP_OLD = list(HS_PROFILES)
HS_PROFILES = OPP_PROFILES
_oord = pd.read_csv(OPP_ORDER, dtype=str)
_So, _Co = hs_load("train", len(_oord), OPP_DIR)
_pos = pd.Series(np.arange(len(_oord), dtype=float), index=(_oord["rank"] + "|" + _oord["game_id"]).values)
_ix = _pos.reindex((sub["rank"].astype(str) + "|" + sub["game_id"].astype(str)).values).values
_Osum = np.full((len(sub), len(OPP_PROFILES)), np.nan)
_Ocnt = np.zeros(len(sub))
_ok = ~np.isnan(_ix)
_Osum[_ok] = _So[_ix[_ok].astype(int)]
_Ocnt[_ok] = _Co[_ix[_ok].astype(int)]
_eix = np.where(sub.part.values == "E")[0]
if len(_eix):
    _Se, _Ce = hs_load("trainE", len(_eix), OPP_OUT_E)
    _Osum[_eix] = _Se
    _Ocnt[_eix] = _Ce
_fix = np.where(sub.part.values == "F")[0]
if len(_fix):
    _Sf, _Cf = hs_load("trainF", len(_fix), OPP_OUT_F)
    _Osum[_fix] = _Sf
    _Ocnt[_fix] = _Cf
OS_sum = pd.DataFrame(_Osum, index=HS_sum.index, columns=OPP_PROFILES)
OS_cnt = pd.Series(_Ocnt, index=HS_cnt.index)
OSt_sum, OSt_cnt = hs_load("test", len(test_sg), OPP_DIR)
HS_PROFILES = _HP_OLD
HS_cnt = HS_cnt.where(OS_cnt > 0, 0.0)          # 階段 B 只用對手分析已完成的盤
log("對手 human SL：訓練盤完成", int((_Ocnt > 0).sum()), "/", len(sub),
    "；測試盤完成", int((OSt_cnt > 0).sum()), "/", len(test_sg))
assert (OSt_cnt > 0).mean() > 0.99, "測試集對手分析尚未完成"
assert (HSt_cnt > 0).mean() > 0.99, "測試集 human SL 分析未完成"
# 只保留同時有 KataGo 與 human SL 的訓練盤
keep = HS_cnt.loc[KGtr.index].values > 0
KGtr = KGtr[keep]
sub_k = sub.loc[KGtr.index].copy()
HStr_sum = HS_sum.loc[KGtr.index].values
HStr_cnt = HS_cnt.loc[KGtr.index].values
OStr_sum = OS_sum.loc[KGtr.index].values
OStr_cnt = OS_cnt.loc[KGtr.index].values
log("訓練盤（KataGo + human SL 都有）", len(KGtr))

# ---- v9.3：外部每盤特徵（SE 強度分數 / 棋力頭），由 go_make_v93_mains_v9.3.0.py 加入 ----
EXT_INCLUDE = ['se', 'fth', 'fto']
_kgkey = (sub.loc[KGtr.index, "rank"].astype(str) + "|" + sub.loc[KGtr.index, "game_id"].astype(str)).values
EXT_tr, EXT_te, colsX = [], [], []


def _align(keys):
    _p = pd.Series(np.arange(len(keys)), index=keys)
    _ix = _p.reindex(_kgkey).values
    return _ix


if "se" in EXT_INCLUDE:
    with open(r"D:\圍棋\Claude\棋力預測\程式\work_v9.2.0\se_train.npz", "rb") as _fh:
        _z = np.load(_fh, allow_pickle=True)
        _key, _F = _z["key"], _z["F"]
    with open(r"D:\圍棋\Claude\棋力預測\程式\work_v9.2.0\se_test.npz", "rb") as _fh:
        _Ft = np.load(_fh, allow_pickle=True)["F"]
    assert len(_Ft) == len(test_sg), "SE 測試集盤數不符"
    _ix = _align(_key)
    _G = np.full((len(_kgkey),) + _F.shape[1:], np.nan)
    _ok = ~np.isnan(_ix)
    _G[_ok] = _F[_ix[_ok].astype(int)]
    log("SE 特徵：訓練盤對到", int(_ok.sum()), "/", len(_kgkey))
    EXT_tr.append(("se", _G.reshape(len(_G), -1)))
    EXT_te.append(("se", _Ft.reshape(len(_Ft), -1)))
    SE_NM = 2
    for _m in range(SE_NM):
        colsX += [f"se{_m}_{c}" for c in ("own", "own_std", "own_w", "early", "late", "opp", "gstd", "n")]
if "fth" in EXT_INCLUDE:
    with open(r"D:\圍棋\Claude\棋力預測\程式\work_v9.1.0\fth_train.npz", "rb") as _fh:
        _z = np.load(_fh, allow_pickle=True)
        _key = _z["key"]
        _A = np.hstack([_z["own_sum"], _z["own_cnt"][:, None], _z["opp_sum"], _z["opp_cnt"][:, None]])
    with open(r"D:\圍棋\Claude\棋力預測\程式\work_v9.1.0\fth_test.npz", "rb") as _fh:
        _z = np.load(_fh, allow_pickle=True)
        _At = np.hstack([_z["own_sum"], _z["own_cnt"][:, None], _z["opp_sum"], _z["opp_cnt"][:, None]])
    assert len(_At) == len(test_sg), "棋力頭測試集盤數不符"
    _ix = _align(_key)
    _G = np.full((len(_kgkey), _A.shape[1]), np.nan)
    _ok = ~np.isnan(_ix)
    _G[_ok] = _A[_ix[_ok].astype(int)]
    log("棋力頭特徵：訓練盤對到", int(_ok.sum()), "/", len(_kgkey))
    EXT_tr.append(("fth", _G))
    EXT_te.append(("fth", _At))
    colsX += [f"fth_own{k}" for k in range(NR)] + [f"fth_opp{k}" for k in range(NR)] + ["fth_expect", "fth_pmax"]
if "fto" in EXT_INCLUDE:
    with open(r"D:\圍棋\Claude\棋力預測\程式\work_v9.4.0\fth_train.npz", "rb") as _fh:
        _z = np.load(_fh, allow_pickle=True)
        _key = _z["key"]
        _A = np.hstack([_z["own_sum"], _z["own_cnt"][:, None], _z["opp_sum"], _z["opp_cnt"][:, None]])
    with open(r"D:\圍棋\Claude\棋力預測\程式\work_v9.4.0\fth_test.npz", "rb") as _fh:
        _z = np.load(_fh, allow_pickle=True)
        _At = np.hstack([_z["own_sum"], _z["own_cnt"][:, None], _z["opp_sum"], _z["opp_cnt"][:, None]])
    assert len(_At) == len(test_sg), "對手棋力頭測試集盤數不符"
    _ix = _align(_key)
    _G = np.full((len(_kgkey), _A.shape[1]), np.nan)
    _ok = ~np.isnan(_ix)
    _G[_ok] = _A[_ix[_ok].astype(int)]
    log("對手棋力頭特徵：訓練盤對到", int(_ok.sum()), "/", len(_kgkey))
    EXT_tr.append(("fto", _G))
    EXT_te.append(("fto", _At))
    colsX += [f"fto_own{k}" for k in range(NR)] + [f"fto_opp{k}" for k in range(NR)] + ["fto_expect", "fto_pmax"]


def ext_query(EXT, qs):
    """EXT: [(name, per-game array)]；qs: 每題的盤 index → 題組特徵"""
    outs = []
    for nm, A in EXT:
        if nm == "se":
            F = A.reshape(len(A), 2, 11)     # own_sum, own_sq, own_wsum, own_w, own_n, early_sum, early_n, late_sum, late_n, opp_sum, opp_n
            o = np.full((len(qs), 2 * 8), np.nan, np.float32)
            for i, q in enumerate(qs):
                x = F[q]
                for m in range(2):
                    s = np.nansum(x[:, m], 0)
                    n = max(s[4], 1)
                    mu = s[0] / n
                    gm = x[:, m, 0] / np.maximum(x[:, m, 4], 1)
                    o[i, m * 8:(m + 1) * 8] = [mu, np.sqrt(max(s[1] / n - mu * mu, 0)), s[2] / max(s[3], 1e-6),
                                               s[5] / max(s[6], 1), s[7] / max(s[8], 1), s[9] / max(s[10], 1),
                                               np.nanstd(gm), s[4]]
            outs.append(o)
        else:
            o = np.full((len(qs), 2 * NR + 2), np.nan, np.float32)
            for i, q in enumerate(qs):
                x = np.nansum(A[q], 0)
                own = x[:NR] / max(x[NR], 1)
                opp = x[NR + 1:2 * NR + 1] / max(x[2 * NR + 1], 1)
                z = x[:NR] - x[:NR].max()
                p = np.exp(z); p /= p.sum()
                o[i, :NR] = own - own.mean()
                o[i, NR:2 * NR] = opp - opp.mean()
                o[i, 2 * NR] = (p * np.arange(NR)).sum()
                o[i, 2 * NR + 1] = p.max()
            outs.append(o)
    return np.hstack(outs)


EXT_tr_k = [(nm, A) for nm, A in EXT_tr]
log("外部特徵欄位", len(colsX))

# ---- 6.3 階段 A：v1.1 題組模型，依玩家 3 折交叉 ----
paramsA = dict(objective="multiclass", num_class=NR, learning_rate=0.05, num_leaves=31,
               min_data_in_leaf=50, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1,
               lambda_l2=1.0, num_threads=LGB_THREADS, verbose=-1, seed=SEED)
models_A = []
for k in range(N_FOLDS):
    fA = os.path.join(WORK_DIR, f"lgb_stageA_fold{k}.txt")
    if os.path.exists(fA):                       # 已訓練過就直接讀
        with open(fA, encoding="utf-8") as fi:
            models_A.append(lgb.Booster(model_str=fi.read()))
        log("階段 A 模型", k, "讀取快取")
        continue
    rng = np.random.RandomState(SEED + 10 + k)
    q_tr, y_tr = sim_queries(meta, np.where(gfold != k)[0], QA_PER_RANK, rng)
    mA = lgb.train(paramsA, lgb.Dataset(query_features(Xv, q_tr), y_tr), QA_ROUNDS)
    with open(fA, "w", encoding="utf-8") as fo:
        fo.write(mA.model_to_string())
    models_A.append(mA)
    log("階段 A 模型", k, "完成")

# 測試集 v1 每盤特徵
cnts = np.load(os.path.join(V1_WORK_DIR, "nb_counts_all.npz"))
L_test = {tn: make_logp(cnts[tn] * ((N_FOLDS - 1) / N_FOLDS), NB_ALPHA)[None] for tn in TOK_NAMES}
Gt = process_games(test_sg, np.array(test_cl))
Xt = pd.concat([stat_features(Gt), nb_block(Gt, L_test, np.zeros(len(test_sg), np.int32))], axis=1)[feat_cols_v1]
with np.load(os.path.join(WORK_DIR, "nn_features_test.npz"), allow_pickle=False) as zz:
    Xt_nn, _ = nn_derive(zz["X"])
Xt = np.hstack([Xt.values.astype(np.float32), Xt_nn])
qs_test = [np.where(test_qi == i)[0] for i in range(len(test_q))]
QAt = query_features(Xt, qs_test)
PA_test = np.mean([m.predict(QAt) for m in models_A], axis=0)

# ---- 6.3b 大樣本比較：v1-only 階段 A（v2 用的）vs v1+自訓網路 階段 A ----
old_A = []
for k in range(N_FOLDS):
    fo_ = os.path.join(KG_WORK, f"lgb_stageA_fold{k}.txt")
    if os.path.exists(fo_):
        with open(fo_, encoding="utf-8") as fi:
            old_A.append(lgb.Booster(model_str=fi.read()))
cmp_new, cmp_old, cmp_y = [], [], []
for k in range(N_FOLDS):
    q_v, y_v = sim_queries(meta, np.where(gfold == k)[0], 1000, np.random.RandomState(SEED + 50 + k))
    Qv = query_features(Xv, q_v)
    cmp_new.append(models_A[k].predict(Qv)); cmp_y.append(y_v)
    if len(old_A) == N_FOLDS:
        cmp_old.append(old_A[k].predict(query_features(np.ascontiguousarray(Xv[:, :N_V1]), q_v)))
cmp_y = np.concatenate(cmp_y)
s_new = qscore(expected_pick(np.concatenate(cmp_new)), cmp_y)
s_old = qscore(expected_pick(np.concatenate(cmp_old)), cmp_y) if cmp_old else float("nan")
log("階段 A 大樣本（3 萬題，全部玩家 OOF）：v1-only = %.4f   v1+自訓網路 = %.4f   提升 %+.4f" % (s_old, s_new, s_new - s_old))

# ---- 6.4 階段 B 題目：從有 KataGo 的子集組題 ----
rng = np.random.RandomState(SEED + 99)
KGtr_v = KGtr.values.astype(np.float32)
pos_in_kg = {ix: p for p, ix in enumerate(KGtr.index)}
groups = list(sub_k.groupby(["player_id", "color"]).groups.items())
qB_g, qB_kg, qB_y, qB_pid, qB_fold = [], [], [], [], []
for (pid, col), ixs in groups:
    ixs = np.array(list(ixs))
    if len(ixs) < Q_MIN_GAMES:
        continue
    gi = sub_k.loc[ixs, "gidx"].values
    kp = np.array([pos_in_kg[i] for i in ixs])
    y = R2I[sub_k.loc[ixs[0], "rank"]]
    f = gfold[gi[0]]
    for _ in range(QB_PER_GROUP):
        _opts = [k for k in (5, 10, 15, 20) if k <= len(ixs)]          # 與測試集相同的盤數
        n = _opts[rng.randint(len(_opts))]
        sel = rng.choice(len(ixs), n, replace=False)
        qB_g.append(gi[sel]); qB_kg.append(kp[sel]); qB_y.append(y); qB_pid.append(pid); qB_fold.append(f)
qB_y = np.array(qB_y); qB_fold = np.array(qB_fold); qB_pid = np.array(qB_pid)
log("階段 B 題數", len(qB_y), "組數", len(set(qB_pid)))

# 階段 A 的 OOF 機率（用沒看過該玩家的那折模型）
QA_B = query_features(Xv, qB_g)
PA_B = np.zeros((len(qB_y), NR))
for k in range(N_FOLDS):
    m = qB_fold == k
    if m.any():
        PA_B[m] = models_A[k].predict(QA_B[m])


def kg_query(KGv, qs):
    """KataGo 題組特徵：平均 + 標準差（NaN 以題內平均處理）"""
    out = np.zeros((len(qs), KGv.shape[1] * 2), np.float32)
    for i, q in enumerate(qs):
        x = KGv[q]
        out[i, :KGv.shape[1]] = np.nanmean(x, 0)
        out[i, KGv.shape[1]:] = np.nanstd(x, 0)
    return out


def hs_query(Hs, Hc, qs):
    """human SL 題組特徵：各 profile 每手平均對數機率（減掉 profile 平均）、軟性期望 profile、盤間標準差、總手數"""
    P = len(HS_PROFILES)
    out = np.zeros((len(qs), P * 2 + 2), np.float32)
    for i, q in enumerate(qs):
        s = np.nansum(Hs[q], 0)
        c = Hc[q].sum()
        m = s / max(c, 1)
        m = m - m.mean()
        w = np.exp((m - m.max()) * max(c, 1) / 20)
        w /= w.sum()
        g = Hs[q] / np.maximum(Hc[q], 1)[:, None]
        g = g - np.nanmean(g, 1, keepdims=True)
        out[i, :P] = m
        out[i, P:2 * P] = np.nanstd(g, 0)
        out[i, 2 * P] = (w * np.arange(P)).sum()
        out[i, 2 * P + 1] = c
    return out


def stageB_matrix(PA, KQ, n, HQ=None):
    ev = (PA * np.arange(NR)).sum(1, keepdims=True)
    parts = [np.log(np.clip(PA, 1e-6, 1)), ev, KQ, n[:, None]]
    if HQ is not None:
        parts.append(HQ)
    return np.hstack(parts).astype(np.float32)


import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
KQ_B = kg_query(KGtr_v, qB_kg)
nB = np.array([len(q) for q in qB_g], np.float32)
HQ_B = hs_query(HStr_sum, HStr_cnt, qB_kg)
HS_PROFILES = OPP_PROFILES
HQo_B = hs_query(OStr_sum, OStr_cnt, qB_kg)
HS_PROFILES = _HP_OLD
colsO = [f"hso_{p}" for p in OPP_PROFILES] + [f"hso_std_{p}" for p in OPP_PROFILES] + ["hso_expect", "hso_moves"]
colsA = [f"A_logp_{r}" for r in RANKS] + ["A_expect"]
colsK = [f"mean_{c}" for c in kg_cols] + [f"std_{c}" for c in kg_cols]
colsH = [f"hs_{p}" for p in HS_PROFILES] + [f"hs_std_{p}" for p in HS_PROFILES] + ["hs_expect", "hs_moves"]
NNQ_B = np.array([Xv[q][:, N_V1:].mean(0) for q in qB_g], np.float32)       # 自訓網路特徵題組平均
colsN = [f"q{c}" for c in nn_cols]
EXQ_B = ext_query(EXT_tr_k, qB_kg)
XB = np.hstack([stageB_matrix(PA_B, KQ_B, nB, HQ_B), HQo_B, NNQ_B, EXQ_B])
colsB = colsA + colsK + ["n_games"] + colsH + colsO + colsN + colsX
VARIANTS = {"A(v3)": colsA + ["n_games"],
            "A+KataGo+humanSL": colsA + colsK + ["n_games"] + colsH,
            "A+KataGo+humanSL+對手": colsA + colsK + ["n_games"] + colsH + colsO,
            "A+KataGo+humanSL+NN(無對手)": colsA + colsK + ["n_games"] + colsH + colsN,
            "A+KataGo+humanSL+NN": colsB}
VARIANTS = {"A+KataGo+humanSL+對手": colsA + colsK + ["n_games"] + colsH + colsO,
            "A+KataGo+humanSL+對手+外部": colsA + colsK + ["n_games"] + colsH + colsO + colsX}   # v9.3：有 / 無外部特徵對照


# ---- v10.3.0：逐盤資料匯出（給逐盤 MIL），存完就結束 ----
upid = np.array(sorted(set(qB_pid)))
pf = {p: i % QB_CV for i, p in enumerate(np.random.RandomState(SEED).permutation(upid))}
cvf = np.array([pf[p] for p in qB_pid])
_OUT = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3"
os.makedirs(_OUT, exist_ok=True)


def _flat(qs):
    off = np.zeros(len(qs) + 1, np.int64)
    off[1:] = np.cumsum([len(q) for q in qs])
    return np.concatenate(qs).astype(np.int32), off


_gi_tr = sub_k["gidx"].values                                  # KataGo 列 → 100 萬盤的列
_ext_tr = {nm: A.astype(np.float32) for nm, A in EXT_tr}
_ext_te = {nm: A.astype(np.float32) for nm, A in EXT_te}
_qf, _qo = _flat(qB_kg)
_tf, _to = _flat(qs_test)
np.savez(os.path.join(_OUT, "pergame_v10.3.0.npz"),
         # 訓練：每盤（KataGo 子集的列順序）
         X_v1nn=Xv[_gi_tr].astype(np.float32), cols_v1nn=np.array(list(feat_cols_v1) + list(nn_cols)),
         KG=KGtr_v, cols_kg=np.array(kg_cols),
         HS_sum=HStr_sum.astype(np.float32), HS_cnt=HStr_cnt.astype(np.float32), hs_prof=np.array(_HP_OLD),
         OS_sum=OStr_sum.astype(np.float32), OS_cnt=OStr_cnt.astype(np.float32), os_prof=np.array(OPP_PROFILES),
         SE=_ext_tr["se"], FTH=_ext_tr["fth"], FTO=_ext_tr["fto"],
         # 訓練：題目（順序 = stageB_dump_v3.0.11）
         q_flat=_qf, q_off=_qo, y=qB_y, cvf=cvf, n=np.array([len(q) for q in qB_g]), pid=np.array(qB_pid, dtype=str),
         PA=PA_B.astype(np.float32),
         # 測試
         Xt_v1nn=Xt.astype(np.float32), KGt=KGte.values.astype(np.float32),
         HSt_sum=HSt_sum.astype(np.float32), HSt_cnt=HSt_cnt.astype(np.float32),
         OSt_sum=OSt_sum.astype(np.float32), OSt_cnt=OSt_cnt.astype(np.float32),
         SEt=_ext_te["se"], FTHt=_ext_te["fth"], FTOt=_ext_te["fto"],
         t_flat=_tf, t_off=_to, PAt=PA_test.astype(np.float32), question_id=np.array(test_q))
log("v10.3.0 逐盤資料已存", os.path.join(_OUT, "pergame_v10.3.0.npz"), "訓練盤", len(KGtr_v), "題", len(qB_y), "測試盤", len(Xt))
raise SystemExit(0)

# ---- 6.5 階段 B：依玩家 GroupKFold ----
paramsB = dict(objective="multiclass", num_class=NR, learning_rate=0.03, num_leaves=15,
               min_data_in_leaf=100, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
               lambda_l2=5.0, num_threads=LGB_THREADS, verbose=-1, seed=SEED)
upid = np.array(sorted(set(qB_pid)))
pf = {p: i % QB_CV for i, p in enumerate(np.random.RandomState(SEED).permutation(upid))}
cvf = np.array([pf[p] for p in qB_pid])


def run_cv(cols):
    ci = [colsB.index(c) for c in cols]
    X = XB[:, ci]
    OOF = np.zeros((len(qB_y), NR))
    its = []
    for k in range(QB_CV):
        tr, va = cvf != k, cvf == k
        m = lgb.train(paramsB, lgb.Dataset(X[tr], qB_y[tr]), 3000, valid_sets=[lgb.Dataset(X[va], qB_y[va])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        OOF[va] = m.predict(X[va], num_iteration=m.best_iteration)
        its.append(m.best_iteration)
    return OOF, its


sA = qscore(expected_pick(PA_B), qB_y)
log("同一批題目：只用階段 A（v1.1 + 自訓網路）= %.4f" % sA)
res = {}
for nm, cols in VARIANTS.items():
    OOF, its = run_cv(cols)
    res[nm] = (qscore(expected_pick(OOF), qB_y), its, OOF)
    log("  %-18s = %.4f   提升 %+.4f" % (nm, res[nm][0], res[nm][0] - sA))
best = max(res, key=lambda k: res[k][0])
sB, its, OOF = res[best]
use_cols = VARIANTS[best]
log("採用", best)
by_r = {r: round(qscore(expected_pick(OOF[qB_y == i]), qB_y[qB_y == i]), 4) for i, r in enumerate(RANKS)}
by_rA = {r: round(qscore(expected_pick(PA_B[qB_y == i]), qB_y[qB_y == i]), 4) for i, r in enumerate(RANKS)}
log("v3 依棋力", by_r)
log("階段A 依棋力", by_rA)
_nB = np.array([len(q) for q in qB_g])
by_n = {int(k): round(qscore(expected_pick(OOF[_nB == k]), qB_y[_nB == k]), 4) for k in (5, 10, 15, 20) if (_nB == k).any()}
by_nA = {int(k): round(qscore(expected_pick(PA_B[_nB == k]), qB_y[_nB == k]), 4) for k in (5, 10, 15, 20) if (_nB == k).any()}
log("依盤數", by_n, "（題數", {int(k): int((_nB == k).sum()) for k in (5, 10, 15, 20)}, "）四種等權平均 %.4f" % np.mean(list(by_n.values())))
log("階段A 依盤數", by_nA)

# ---- 6.6 最終模型 + 測試預測 ----
final_it = int(np.mean(its) * 1.1) + 1
ciU = [colsB.index(c) for c in use_cols]
mB = lgb.train(paramsB, lgb.Dataset(XB[:, ciU], qB_y), final_it)
imp = pd.Series(mB.feature_importance("gain"), index=use_cols).sort_values(ascending=False)
log("重要特徵 Top20\n" + imp.head(20).to_string())
KQ_t = kg_query(KGte.values.astype(np.float32), qs_test)
nT = np.array([len(q) for q in qs_test], np.float32)
HQ_t = hs_query(HSt_sum, HSt_cnt, qs_test)
HS_PROFILES = OPP_PROFILES
HQo_t = hs_query(OSt_sum, OSt_cnt, qs_test)
HS_PROFILES = _HP_OLD
NNQ_t = np.array([Xt[q][:, N_V1:].mean(0) for q in qs_test], np.float32)
EXQ_t = ext_query(EXT_te, qs_test)
_XT = np.hstack([stageB_matrix(PA_test, KQ_t, nT, HQ_t), HQo_t, NNQ_t, EXQ_t]).astype(np.float32)
np.savez(os.path.join(WORK_DIR, f"stageB_dump_v{VERSION}.npz"), XB=XB.astype(np.float32), cols=np.array(colsB),
         y=qB_y, cvf=cvf, n=np.array([len(q) for q in qB_g]), pid=np.array(qB_pid, dtype=str),
         XT=_XT, question_id=np.array(test_q))
log("已存階段 B 資料", os.path.join(WORK_DIR, f"stageB_dump_v{VERSION}.npz"), XB.shape, _XT.shape)
PB_test = mB.predict(_XT[:, ciU])
pk = expected_pick(PB_test)
sub_df = pd.DataFrame({"question_id": test_q, "pred_rank": [RANKS[k] for k in pk]})
samp = pd.read_csv(os.path.join(TEST_DIR, "sample_submission_rank.csv"), dtype=str)
assert list(sub_df.columns) == list(samp.columns) and len(sub_df) == 800
assert (sub_df.question_id.values == samp.question_id.values).all() and sub_df.pred_rank.isin(RANKS).all()
stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
out_fn = os.path.join(SUBMIT_DIR, f"submission_rank_claude_v{VERSION}_{stamp}.csv")
sub_df.to_csv(out_fn, index=False)
with open(os.path.join(WORK_DIR, "lgb_stageB.txt"), "w", encoding="utf-8") as fo:
    fo.write(mB.model_to_string())
np.savez(os.path.join(WORK_DIR, f"test_probs_v{VERSION}.npz"), P=PB_test, question_id=np.array(test_q), oof=OOF, y=qB_y)
with open(os.path.join(WORK_DIR, "meta_v3.json"), "w", encoding="utf-8") as fo:
    json.dump(dict(version=VERSION, stageA_big_v1only=s_old, stageA_big_v3=s_new, score_stageA_only=sA, score_best=sB, best_variant=best,
                   variant_scores={k: v[0] for k, v in res.items()}, by_rank_v2=by_r, by_rank_v1=by_rA,
                   n_queries_B=int(len(qB_y)), n_groups_B=int(len(upid)), final_iter=final_it,
                   kg_cols=kg_cols, created=datetime.datetime.now().isoformat()), fo, ensure_ascii=False, indent=2)
log("輸出", out_fn)
print(sub_df.pred_rank.value_counts().reindex(RANKS))
v11 = sorted(glob.glob(os.path.join(SUBMIT_DIR, "submission_rank_claude_v1.1.1_*.csv")))
if v11:
    o = pd.read_csv(v11[-1])
    print("與 v1.1.1 相同答案比例: %.3f" % (o.pred_rank.values == sub_df.pred_rank.values).mean())
