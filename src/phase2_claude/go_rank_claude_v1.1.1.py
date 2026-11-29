# =============================================================================
# AI CUP 2026 圍棋棋力預測（競賽二）— Claude 版
# 程式版本：v1.1.1   建立日期：2026-11-09
# v1.1.1 修正：LightGBM 在 Windows 無法直接讀寫中文路徑的模型檔，改用 Python 讀寫模型字串。
# v1.1.0 變更：第二階段改成「題組層級」LightGBM（同題 5~20 盤特徵取平均/標準差），
#              取代 v1.0.0 的每盤機率相乘；新增特徵快取。
#
# 方法摘要
#   1. numba 棋盤模擬（提子、氣、打吃），每一手抽出四種「落子 token」：
#        pat : 3x3 周圍型 × 落子後氣數 × 是否提子 × 是否救打吃 × 是否打吃對方
#        dia : 曼哈頓距離 ≤2 的 12 點菱形型（hash）
#        ctx : 與對手上一手距離 × 與自己上一手距離 × 第幾線 × 對局階段
#        opn : 前 40 手的落點 × 手數區間
#   2. 依玩家分 3 折，用「其他折」的資料估各棋力 token 機率（Naive Bayes 表），
#      每盤棋取目標玩家與對手的平均 log-likelihood（各 10 級）當特徵（無洩漏）。
#   3. 加上每盤統計特徵（提子、打吃、自緊氣、脫先率、各線比例、讓子、執色…）。
#   4. 從訓練玩家模擬題組（同玩家同執色 5~20 盤），題組內每個特徵取平均與標準差，
#      訓練題組層級 LightGBM 10 類分類；驗證用另一折玩家。
#   5. 依官方計分（中 1 分、差一級 1/e 分）選期望得分最高的棋力。
#
# 使用方式：整份貼到 Jupyter 單一 cell 執行。參數集中在下方「參數區」。
#   RUN_MODE = "full"     ：解析 → 特徵 → 訓練 → 驗證 → 產出 submission
#   RUN_MODE = "predict"  ：載入 WORK_DIR 內已存模型與 NB 表，只對測試集預測
# 需要套件：numpy, pandas, numba, lightgbm（沒有的話：pip install lightgbm）
# =============================================================================

# ============================== 參數區 =======================================
VERSION      = "1.1.1"
TRAIN_DIR    = r"D:\圍棋\Data_set\棋力預測\train"     # train_D.csv ... train_6D.csv
TEST_DIR     = r"D:\圍棋\Data_set\棋力預測\test"      # rank_prediction_test_public/private.csv
CODE_DIR     = r"D:\圍棋\Claude\棋力預測\程式"
SUBMIT_DIR   = r"D:\圍棋\Claude\棋力預測\summit"
WORK_DIR     = CODE_DIR + r"\work_v1.1.1"            # 快取 / 模型 / NB 表 / 特徵快取
RUN_MODE     = "full"                                 # "full" 或 "predict"

N_FOLDS        = 3          # 依玩家分折（NB 表 out-of-fold）
VALID_FOLD     = 2          # 這一折當本機驗證（LightGBM early stopping + 題組調參）
NB_ALPHA       = 20.0       # NB 平滑強度（Dirichlet，背景為全體 token 分布）
Q_TRAIN_PER_RANK = 20_000  # 每級模擬訓練題組數
Q_VALID_PER_RANK = 1_000   # 每級模擬驗證題組數（驗證折玩家）
Q_MIN_GAMES    = 5
Q_MAX_GAMES    = 20
LGB_ROUNDS     = 3000
LGB_LR         = 0.05
LGB_LEAVES     = 31
LGB_MIN_LEAF   = 50
LGB_THREADS    = 0          # 0 = 全部核心
USE_FEAT_CACHE = True       # WORK_DIR 內已有特徵快取就直接讀（省 3 分鐘）
SEED           = 2026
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


# ----------------------------------------------------------------------------
# 4. 主流程
# ----------------------------------------------------------------------------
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


art_meta = os.path.join(WORK_DIR, "meta.json")
art_model = os.path.join(WORK_DIR, "lgb_query_model.txt")
art_feat = os.path.join(WORK_DIR, "train_features.npz")
art_tables = os.path.join(WORK_DIR, "nb_counts_all.npz")

if RUN_MODE == "full":
    # ---- 4.1 讀訓練資料、依玩家分折 ----
    # 模擬很快（每 10 萬盤約數秒），所以分兩輪：第 1 輪計數 NB 表、第 2 輪算特徵，不必存 token
    import zlib
    files = sorted(glob.glob(os.path.join(TRAIN_DIR, "train_*.csv")))
    assert len(files) == 10, f"找不到 10 個訓練檔：{TRAIN_DIR}"

    def fold_of(pids):
        return np.array([zlib.crc32((pid + str(SEED)).encode()) % N_FOLDS for pid in pids], np.int32)

    def load_file(f):
        d = pd.read_csv(f, usecols=["player_id", "rank", "color", "sgf_content"], dtype=str)
        G = process_games(d["sgf_content"].tolist(), d["color"].values)
        gfold = fold_of(d["player_id"].values)
        rank_i = d["rank"].map(R2I).values.astype(np.int32)
        return d[["player_id", "rank", "color"]].copy(), G, gfold, rank_i

    if USE_FEAT_CACHE and os.path.exists(art_feat) and os.path.exists(art_tables):
        z = np.load(art_feat, allow_pickle=False)
        X = pd.DataFrame(z["X"], columns=list(z["cols"]))
        meta = pd.DataFrame({"player_id": z["pid"], "rank": z["rank"], "color": z["color"]})
        gfold = z["gfold"]
        rank_i = meta["rank"].map(R2I).values.astype(np.int32)
        feat_cols = list(X.columns)
        log("讀取特徵快取", X.shape)
    else:
        # ---- 4.2 第 1 輪：NB token 計數表（每折分開計）----
        cnts = {tn: np.zeros((N_FOLDS, VOCABS[tn], NR), np.int32) for tn in TOK_NAMES}
        for f in files:
            m, G, gfold, rank_i = load_file(f)
            for ti, tn in enumerate(TOK_NAMES):
                count_tokens(G["tok"][ti], G["is_t"], G["offs"], gfold, cnts[tn], rank_i)
            log("計數", os.path.basename(f), len(m), "盤", G["offs"][-1], "手", "各折盤數", np.bincount(gfold, minlength=N_FOLDS))
            del G
            gc.collect()
        counts_all = {tn: cnts[tn].sum(0) for tn in TOK_NAMES}
        np.savez_compressed(art_tables, **counts_all)
        L_oof = {}
        for tn in TOK_NAMES:
            L = np.zeros((N_FOLDS, VOCABS[tn], NR), np.float32)
            for k in range(N_FOLDS):
                L[k] = make_logp(counts_all[tn] - cnts[tn][k], NB_ALPHA)
            L_oof[tn] = L
        del cnts
        gc.collect()
        log("NB 表完成")

        # ---- 4.3 第 2 輪：特徵 ----
        Xs, metas, folds, ranks = [], [], [], []
        for f in files:
            m, G, gfold, rank_i = load_file(f)
            Xs.append(pd.concat([stat_features(G), nb_block(G, L_oof, gfold)], axis=1))
            metas.append(m); folds.append(gfold); ranks.append(rank_i)
            del G
            gc.collect()
            log("特徵", os.path.basename(f))
        X = pd.concat(Xs, ignore_index=True)
        meta = pd.concat(metas, ignore_index=True)
        gfold = np.concatenate(folds)
        rank_i = np.concatenate(ranks)
        del Xs, L_oof
        gc.collect()
        feat_cols = list(X.columns)
        np.savez(art_feat, X=X.values.astype(np.float32), cols=np.array(feat_cols), pid=meta.player_id.values.astype(str),
                 rank=meta["rank"].values.astype(str), color=meta.color.values.astype(str), gfold=gfold)
        log("特徵快取已存", art_feat)
        log("特徵完成", X.shape)

    # ---- 4.4 模擬題組 + 題組層級特徵 ----
    Xv = X.values.astype(np.float32)
    del X
    gc.collect()
    tr_games = np.where(gfold != VALID_FOLD)[0]
    va_games = np.where(gfold == VALID_FOLD)[0]
    rng = np.random.RandomState(SEED)
    q_tr, y_tr = sim_queries(meta, tr_games, Q_TRAIN_PER_RANK, rng)
    q_va, y_va = sim_queries(meta, va_games, Q_VALID_PER_RANK, rng)
    Q_tr = query_features(Xv, q_tr)
    Q_va = query_features(Xv, q_va)
    n_va = Q_va[:, -1]
    qcols = [f"mean_{c}" for c in feat_cols] + [f"std_{c}" for c in feat_cols] + ["n_games"]
    log("題組特徵", Q_tr.shape, Q_va.shape)

    # ---- 4.5 題組層級 LightGBM ----
    params = dict(objective="multiclass", num_class=NR, learning_rate=LGB_LR,
                  num_leaves=LGB_LEAVES, min_data_in_leaf=LGB_MIN_LEAF, feature_fraction=0.5,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  num_threads=LGB_THREADS, verbose=-1, seed=SEED)
    dtr = lgb.Dataset(Q_tr, y_tr)
    dva = lgb.Dataset(Q_va, y_va, reference=dtr)
    model = lgb.train(params, dtr, LGB_ROUNDS, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(100)])
    best_it = model.best_iteration
    Pva = model.predict(Q_va, num_iteration=best_it)
    pk = expected_score_pick(Pva)
    local = float(score_fn(pk, y_va))
    by_n = {}
    for lo, hi in ((5, 8), (9, 12), (13, 16), (17, 20)):
        mk = (n_va >= lo) & (n_va <= hi)
        by_n[f"{lo}-{hi}"] = round(float(score_fn(pk[mk], y_va[mk])), 4)
    by_r = {r: round(float(score_fn(pk[y_va == i], y_va[y_va == i])), 4) for i, r in enumerate(RANKS)}
    log("best_iter", best_it, "本機題組官方分 %.4f  exact %.4f" % (local, (Pva.argmax(1) == y_va).mean()))
    log("依盤數", by_n)
    log("依棋力", by_r)
    imp = pd.Series(model.feature_importance("gain"), index=qcols).sort_values(ascending=False)
    log("重要特徵 Top15\n" + imp.head(15).to_string())

    # ---- 4.6 全部折（含驗證折）重訓最終模型 ----
    q_all, y_all = sim_queries(meta, np.arange(len(Xv)), int(Q_TRAIN_PER_RANK * 1.2), np.random.RandomState(SEED + 7))
    Q_all = query_features(Xv, q_all)
    del Q_tr, dtr, dva
    gc.collect()
    final_it = int(best_it * 1.15) + 1
    model_f = lgb.train(params, lgb.Dataset(Q_all, y_all), final_it)
    with open(art_model, "w", encoding="utf-8") as fo:
        fo.write(model_f.model_to_string(num_iteration=-1))
    log("最終模型完成 rounds", final_it)
    with open(art_meta, "w", encoding="utf-8") as fo:
        json.dump(dict(version=VERSION, feat_cols=feat_cols, nb_alpha=NB_ALPHA,
                       n_folds=N_FOLDS, best_iter=best_it, final_iter=final_it,
                       local_query_score=local, local_by_n=by_n, local_by_rank=by_r,
                       created=datetime.datetime.now().isoformat()), fo, ensure_ascii=False, indent=2)
    del Q_all, Xv
    gc.collect()

# ---- 4.7 測試集預測 ----
with open(art_meta, encoding="utf-8") as fi:
    M = json.load(fi)
with open(art_model, encoding="utf-8") as fi:
    model_f = lgb.Booster(model_str=fi.read())
cnts = np.load(art_tables)
scale = (M["n_folds"] - 1) / M["n_folds"]          # 讓計數規模和訓練時 OOF 表一致
L_test = {tn: make_logp(cnts[tn] * scale, M["nb_alpha"])[None] for tn in TOK_NAMES}

sub_parts = []
for fn in ("rank_prediction_test_public.csv", "rank_prediction_test_private.csv"):
    q = pd.read_csv(os.path.join(TEST_DIR, fn), dtype=str, keep_default_na=False)
    sg, cl, qi = [], [], []
    for i, row in q.iterrows():
        n = int(row["num_games"])
        for j in range(1, n + 1):
            sg.append(row[f"sgf_{j}"])
            cl.append(row[f"color_{j}"])
            qi.append(i)
    G = process_games(sg, np.array(cl))
    gf = np.zeros(len(sg), np.int32)
    Xt = pd.concat([stat_features(G), nb_block(G, L_test, gf)], axis=1)[M["feat_cols"]]
    qi = np.array(qi)
    qs_t = [np.where(qi == i)[0] for i in range(len(q))]
    Qt = query_features(Xt.values.astype(np.float32), qs_t)
    P = model_f.predict(Qt)
    pk = expected_score_pick(P)
    sub_parts.append(pd.DataFrame({"question_id": q["question_id"], "pred_rank": [RANKS[k] for k in pk]}))
    log("預測", fn, len(q), "題", len(sg), "盤")

sub = pd.concat(sub_parts, ignore_index=True)
# 格式檢查（對照 sample_submission）
samp = pd.read_csv(os.path.join(TEST_DIR, "sample_submission_rank.csv"), dtype=str)
assert list(sub.columns) == list(samp.columns)
assert len(sub) == len(samp) == 800 and (sub.question_id.values == samp.question_id.values).all()
assert sub.pred_rank.isin(RANKS).all()
stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
out_fn = os.path.join(SUBMIT_DIR, f"submission_rank_claude_v{VERSION}_{stamp}.csv")
sub.to_csv(out_fn, index=False)
log("輸出", out_fn)
print(sub.pred_rank.value_counts().reindex(RANKS))
print("本機題組官方分（驗證折）:", M.get("local_query_score"))
