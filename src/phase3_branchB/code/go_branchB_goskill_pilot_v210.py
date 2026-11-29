# =============================================================================
# AI CUP 2026 圍棋棋力預測 — 分支 B Pilot 2B：GoSkillNet-B (24平面全域池化 ResNet + 聯合 3 頭)
# 程式版本：B-v2.1.0   建立日期：2026-11-19
# 核心概念：
#   1. 嚴格零洩漏訓練集：排除 100% Fold-0 (cvf==0 + pilot3k) 玩家，僅在 HD<=1 訓練盤中
#      每段位抽樣 12,000 盤（合計 120,000 盤 × 16 手 = ~192 萬局面），並精確對齊雙方棋力標籤
#      (HD==1 時讓先方視為 rank，被讓先高段方為 clip(rank±1))。
#   2. Numba 並行 24 平面快速編碼器：己/敵/空(3) + 己氣 1/2/3/4+(4) + 敵氣 1/2/3/4+(4)
#      + 立即提子點(1) + 最近 8 手(8) + 黑先行(1) + HD==1(1) + 手數進度(1) + 邊距(1)，
#      配合訓練期 GPU 8 折 D4 對稱隨機增強與可驗證座標查表。
#   3. GoSkillNet-B 架構 (8-block x 128-ch Global-Pool ResNet)：
#      - Head 1 (10-Rank Policy): 同時最佳化條件生成式 L_gen + 判別式對比 L_disc
#      - Head 2 (Move-Conditioned Rank): 萃取落子特徵 h_act、6D 最佳點特徵 h_best、差值 h_act-h_best、
#        全域池化 g、10 段 logp_centered 與策略熵，聯合預測 MultiClass (10) + Ordinal (9) + BT (beta, weight)
#   4. 在 Pilot 2A 同一批 Fold-0 3,000 盤試點上執行全盤全手 (ALL-MOVES) GPU 推論，
#      統計吞吐量 (pos/sec 與 207k/1M ETA)，並在內層 5 折上與 SE_new / Existing 546 做三方頭對頭比對。
# =============================================================================

# ============================== 參數區 =======================================
VERSION          = "B-v2.1.0"
TAG              = "B210"
PG_V30           = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\pergame_v10.3.0.npz"
PG_V31           = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\v31\pergame_v10.3.0.npz"
PG_V40           = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\v40\pergame_v10.3.0.npz"
PG_B110          = r"D:\圍棋\分支B\work\pergame_oof_B110.npz"
TRAIN_DIR        = r"D:\圍棋\Data_set\棋力預測\train"
WORK_DIR         = r"D:\圍棋\分支B\work"
PILOT_IDX_PATH   = r"D:\圍棋\分支B\work\pilot3k_fold0_idx.npz"
PILOT_SE_PATH    = r"D:\圍棋\分支B\work\pilot3k_se_v200.npz"
CKPT_PATH        = r"D:\圍棋\分支B\work\goskill_B210_pilot.pt"
OUT_NPZ_PATH     = r"D:\圍棋\分支B\work\pilot3k_goskill_v210.npz"

N_TRAIN_PER_RANK = 12000     # 10 段位合計 120,000 盤
SAMPLES_PER_SIDE = 8         # 每盤取 Own 8 手 + Opp 8 手 = 16 局面 (合計 ~192 萬局面)
MIN_PLY          = 4         # 避開開局前 4 手極簡棋型
EPOCHS           = 2
BATCH_TRAIN      = 512
BATCH_INFER      = 1024
LR_MAX           = 2.0e-3
WEIGHT_DECAY     = 1.0e-4
HS_TEMP          = 20.0
FTH_TEMP         = 3.0
SEED             = 20261119
# ============================================================================

import os, re, sys, time, math, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit, prange
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

os.makedirs(WORK_DIR, exist_ok=True)
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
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


# =============================================================================
# 1. SGF 解析 + Numba 快速棋盤重播與位置取樣 / 全手重播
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
def _pack_board(board, out_row):
    for i in range(91):
        out_row[i] = 0
    for i in range(361):
        out_row[i >> 2] |= board[i] << ((i & 3) << 1)


@njit(cache=True)
def _group_libs_fast(board, start_pt, visited, queue, stones, lib_seen, tag_base):
    color = board[start_pt]
    q_h = 0
    q_t = 0
    n_s = 0
    queue[q_t] = start_pt
    q_t += 1
    visited[start_pt] = 1
    libs = 0
    while q_h < q_t:
        p = queue[q_h]
        q_h += 1
        stones[n_s] = p
        n_s += 1
        r = p // 19
        c = p % 19
        if r > 0:
            np_ = p - 19
            v = board[np_]
            if v == 0:
                if lib_seen[np_] != tag_base:
                    lib_seen[np_] = tag_base
                    libs += 1
            elif v == color and visited[np_] == 0:
                visited[np_] = 1
                queue[q_t] = np_
                q_t += 1
        if r < 18:
            np_ = p + 19
            v = board[np_]
            if v == 0:
                if lib_seen[np_] != tag_base:
                    lib_seen[np_] = tag_base
                    libs += 1
            elif v == color and visited[np_] == 0:
                visited[np_] = 1
                queue[q_t] = np_
                q_t += 1
        if c > 0:
            np_ = p - 1
            v = board[np_]
            if v == 0:
                if lib_seen[np_] != tag_base:
                    lib_seen[np_] = tag_base
                    libs += 1
            elif v == color and visited[np_] == 0:
                visited[np_] = 1
                queue[q_t] = np_
                q_t += 1
        if c < 18:
            np_ = p + 1
            v = board[np_]
            if v == 0:
                if lib_seen[np_] != tag_base:
                    lib_seen[np_] = tag_base
                    libs += 1
            elif v == color and visited[np_] == 0:
                visited[np_] = 1
                queue[q_t] = np_
                q_t += 1
    for i in range(n_s):
        visited[stones[i]] = 0
    return libs, n_s


@njit(cache=True)
def replay_and_sample_positions(moves, initial, own_c, y_game, hd_game, min_ply, n_per_side,
                                seed_val, out_packed, out_last8, out_action, out_ply,
                                out_mover, out_hd, out_target, out_is_own, write_ptr):
    T = len(moves)
    if T <= min_ply + 2:
        return 0
    # 統計合法候選手索引 (跳過 pass 與開局過早手數)
    own_cands = np.empty(T, dtype=np.int16)
    opp_cands = np.empty(T, dtype=np.int16)
    n_own = 0
    n_opp = 0
    for t in range(min_ply, T):
        if 0 <= moves[t, 1] < 361:
            if moves[t, 0] == own_c:
                own_cands[n_own] = t
                n_own += 1
            else:
                opp_cands[n_opp] = t
                n_opp += 1

    # 分層均勻取樣 (加微小隨機抖動)
    take_flags = np.zeros(T, dtype=np.uint8)
    s_rng = seed_val & 0x7FFFFFFF
    for side_idx in range(2):
        cands = own_cands if side_idx == 0 else opp_cands
        nc = n_own if side_idx == 0 else n_opp
        if nc == 0:
            continue
        k = n_per_side if nc > n_per_side else nc
        if nc <= n_per_side:
            for j in range(nc):
                take_flags[cands[j]] = 1
        else:
            for j in range(k):
                lo = (j * nc) // k
                hi = ((j + 1) * nc) // k
                if hi <= lo:
                    hi = lo + 1
                s_rng = (1103515245 * s_rng + 12345) & 0x7FFFFFFF
                pick_i = lo + (s_rng % (hi - lo))
                take_flags[cands[pick_i]] = 1

    board = initial.copy()
    visited = np.zeros(361, dtype=np.uint8)
    queue = np.empty(361, dtype=np.int16)
    stones = np.empty(361, dtype=np.int16)
    lib_seen = np.zeros(361, dtype=np.int32)
    tag = 1
    written = 0

    opp_y = y_game
    if hd_game == 1:
        if own_c == 1:
            opp_y = 9 if y_game + 1 > 9 else y_game + 1
        else:
            opp_y = 0 if y_game - 1 < 0 else y_game - 1

    for t in range(T):
        c = moves[t, 0]
        pt = moves[t, 1]
        if take_flags[t] == 1 and 0 <= pt < 361 and board[pt] == 0:
            idx = write_ptr + written
            _pack_board(board, out_packed[idx])
            for k in range(8):
                prev_t = t - 1 - k
                if prev_t >= 0:
                    p_prev = moves[prev_t, 1]
                    out_last8[idx, k] = p_prev if (0 <= p_prev < 361) else 361
                else:
                    out_last8[idx, k] = 361
            out_action[idx] = pt
            out_ply[idx] = t
            out_mover[idx] = c
            out_hd[idx] = hd_game
            if c == own_c:
                out_target[idx] = y_game
                out_is_own[idx] = 1
            else:
                out_target[idx] = opp_y
                out_is_own[idx] = 0
            written += 1

        if 0 <= pt < 361 and board[pt] == 0:
            board[pt] = c
            opp = 3 - c
            r = pt // 19
            col = pt % 19
            if r > 0 and board[pt - 19] == opp:
                tag += 1
                libs, ns = _group_libs_fast(board, pt - 19, visited, queue, stones, lib_seen, tag)
                if libs == 0:
                    for j in range(ns):
                        board[stones[j]] = 0
            if r < 18 and board[pt + 19] == opp:
                tag += 1
                libs, ns = _group_libs_fast(board, pt + 19, visited, queue, stones, lib_seen, tag)
                if libs == 0:
                    for j in range(ns):
                        board[stones[j]] = 0
            if col > 0 and board[pt - 1] == opp:
                tag += 1
                libs, ns = _group_libs_fast(board, pt - 1, visited, queue, stones, lib_seen, tag)
                if libs == 0:
                    for j in range(ns):
                        board[stones[j]] = 0
            if col < 18 and board[pt + 1] == opp:
                tag += 1
                libs, ns = _group_libs_fast(board, pt + 1, visited, queue, stones, lib_seen, tag)
                if libs == 0:
                    for j in range(ns):
                        board[stones[j]] = 0
            tag += 1
            libs, ns = _group_libs_fast(board, pt, visited, queue, stones, lib_seen, tag)
            if libs == 0:
                for j in range(ns):
                    board[stones[j]] = 0
    return written


@njit(cache=True)
def replay_all_moves_packed(moves, initial, hd_game):
    T = len(moves)
    packed = np.empty((T, 91), dtype=np.uint8)
    last8  = np.empty((T, 8), dtype=np.uint16)
    action = np.empty(T, dtype=np.int16)
    ply    = np.empty(T, dtype=np.uint16)
    mover  = np.empty(T, dtype=np.uint8)
    hd_a   = np.full(T, hd_game, dtype=np.uint8)

    board = initial.copy()
    visited = np.zeros(361, dtype=np.uint8)
    queue = np.empty(361, dtype=np.int16)
    stones = np.empty(361, dtype=np.int16)
    lib_seen = np.zeros(361, dtype=np.int32)
    tag = 1

    for t in range(T):
        c = moves[t, 0]
        pt = moves[t, 1]
        _pack_board(board, packed[t])
        for k in range(8):
            prev_t = t - 1 - k
            if prev_t >= 0:
                p_prev = moves[prev_t, 1]
                last8[t, k] = p_prev if (0 <= p_prev < 361) else 361
            else:
                last8[t, k] = 361
        action[t] = pt if (0 <= pt < 361) else 361
        ply[t] = t
        mover[t] = c

        if 0 <= pt < 361 and board[pt] == 0:
            board[pt] = c
            opp = 3 - c
            r = pt // 19
            col = pt % 19
            if r > 0 and board[pt - 19] == opp:
                tag += 1
                libs, ns = _group_libs_fast(board, pt - 19, visited, queue, stones, lib_seen, tag)
                if libs == 0:
                    for j in range(ns):
                        board[stones[j]] = 0
            if r < 18 and board[pt + 19] == opp:
                tag += 1
                libs, ns = _group_libs_fast(board, pt + 19, visited, queue, stones, lib_seen, tag)
                if libs == 0:
                    for j in range(ns):
                        board[stones[j]] = 0
            if col > 0 and board[pt - 1] == opp:
                tag += 1
                libs, ns = _group_libs_fast(board, pt - 1, visited, queue, stones, lib_seen, tag)
                if libs == 0:
                    for j in range(ns):
                        board[stones[j]] = 0
            if col < 18 and board[pt + 1] == opp:
                tag += 1
                libs, ns = _group_libs_fast(board, pt + 1, visited, queue, stones, lib_seen, tag)
                if libs == 0:
                    for j in range(ns):
                        board[stones[j]] = 0
            tag += 1
            libs, ns = _group_libs_fast(board, pt, visited, queue, stones, lib_seen, tag)
            if libs == 0:
                for j in range(ns):
                    board[stones[j]] = 0
    return packed, last8, action, ply, mover, hd_a


# =============================================================================
# 2. Numba 並行 24 平面快速編碼器 (@njit(parallel=True))
# =============================================================================
EDGE_DIST_2D = np.empty((19, 19), dtype=np.float32)
for _r in range(19):
    for _c in range(19):
        EDGE_DIST_2D[_r, _c] = min(_r, 18 - _r, _c, 18 - _c) / 9.0


@njit(parallel=True, cache=True)
def encode_batch_24planes(packed_board, last8, ply_arr, mover_arr, hd_arr, idx_arr, out_buf, edge_2d):
    B = len(idx_arr)
    for bi in prange(B):
        idx = idx_arr[bi]
        # 清零此樣本平面
        for ch in range(24):
            for r in range(19):
                for col in range(19):
                    out_buf[bi, ch, r, col] = 0.0

        board = np.empty(361, dtype=np.uint8)
        for p in range(361):
            board[p] = (packed_board[idx, p >> 2] >> ((p & 3) << 1)) & 3

        own_c = mover_arr[idx]
        opp_c = 3 - own_c

        # ch 0..2: 己 / 敵 / 空
        for p in range(361):
            v = board[p]
            r = p // 19
            col = p % 19
            if v == own_c:
                out_buf[bi, 0, r, col] = 1.0
            elif v == opp_c:
                out_buf[bi, 1, r, col] = 1.0
            else:
                out_buf[bi, 2, r, col] = 1.0

        # ch 3..6 (己氣 1/2/3/4+), ch 7..10 (敵氣 1/2/3/4+), ch 11 (立即提敵 1 氣點)
        comp_done = np.zeros(361, dtype=np.uint8)
        lib_mark  = np.zeros(361, dtype=np.int32)
        queue     = np.empty(361, dtype=np.int16)
        stones    = np.empty(361, dtype=np.int16)
        cid = 0
        for p0 in range(361):
            vc = board[p0]
            if vc == 0 or comp_done[p0] == 1:
                continue
            cid += 1
            q_h = 0
            q_t = 0
            n_s = 0
            queue[q_t] = p0
            q_t += 1
            comp_done[p0] = 1
            libs = 0
            only_lib = -1
            while q_h < q_t:
                p = queue[q_h]
                q_h += 1
                stones[n_s] = p
                n_s += 1
                r = p // 19
                col = p % 19
                if r > 0:
                    np_ = p - 19
                    nv = board[np_]
                    if nv == 0:
                        if lib_mark[np_] != cid:
                            lib_mark[np_] = cid
                            libs += 1
                            only_lib = np_
                    elif nv == vc and comp_done[np_] == 0:
                        comp_done[np_] = 1
                        queue[q_t] = np_
                        q_t += 1
                if r < 18:
                    np_ = p + 19
                    nv = board[np_]
                    if nv == 0:
                        if lib_mark[np_] != cid:
                            lib_mark[np_] = cid
                            libs += 1
                            only_lib = np_
                    elif nv == vc and comp_done[np_] == 0:
                        comp_done[np_] = 1
                        queue[q_t] = np_
                        q_t += 1
                if col > 0:
                    np_ = p - 1
                    nv = board[np_]
                    if nv == 0:
                        if lib_mark[np_] != cid:
                            lib_mark[np_] = cid
                            libs += 1
                            only_lib = np_
                    elif nv == vc and comp_done[np_] == 0:
                        comp_done[np_] = 1
                        queue[q_t] = np_
                        q_t += 1
                if col < 18:
                    np_ = p + 1
                    nv = board[np_]
                    if nv == 0:
                        if lib_mark[np_] != cid:
                            lib_mark[np_] = cid
                            libs += 1
                            only_lib = np_
                    elif nv == vc and comp_done[np_] == 0:
                        comp_done[np_] = 1
                        queue[q_t] = np_
                        q_t += 1

            lb = 0 if libs <= 1 else (1 if libs == 2 else (2 if libs == 3 else 3))
            ch_lib = (3 + lb) if vc == own_c else (7 + lb)
            for j in range(n_s):
                sp = stones[j]
                out_buf[bi, ch_lib, sp // 19, sp % 19] = 1.0
            if vc == opp_c and libs == 1 and only_lib >= 0:
                out_buf[bi, 11, only_lib // 19, only_lib % 19] = 1.0

        # ch 12..19: 最近 8 手
        for k in range(8):
            lp = last8[idx, k]
            if lp < 361:
                out_buf[bi, 12 + k, lp // 19, lp % 19] = 1.0

        # ch 20..23: is_black, is_hd1, ply/300, edge_dist
        if own_c == 1:
            for r in range(19):
                for col in range(19):
                    out_buf[bi, 20, r, col] = 1.0
        if hd_arr[idx] == 1:
            for r in range(19):
                for col in range(19):
                    out_buf[bi, 21, r, col] = 1.0
        t_val = float(ply_arr[idx]) / 300.0
        if t_val > 1.0:
            t_val = 1.0
        for r in range(19):
            for col in range(19):
                out_buf[bi, 22, r, col] = t_val
                out_buf[bi, 23, r, col] = edge_2d[r, col]


# =============================================================================
# 3. GoSkillNet-B 模型定義 + 驗證無誤的 GPU D4 8 折增強查表
# =============================================================================
def build_d4_tables(device):
    base = torch.arange(361, dtype=torch.long).view(19, 19)
    inv_perms = []
    for sym_k in range(8):
        g = base
        rot = sym_k & 3
        if rot > 0:
            g = torch.rot90(g, k=rot, dims=(0, 1))
        if sym_k >= 4:
            g = g.flip(-1)
        flat = g.reshape(-1)
        inv = torch.empty(362, dtype=torch.long)
        inv[flat] = torch.arange(361, dtype=torch.long)
        inv[361] = 361
        inv_perms.append(inv)
    return torch.stack(inv_perms, dim=0).to(device)  # (8, 362)


def apply_d4_batch(x, sym_k):
    rot = sym_k & 3
    if rot > 0:
        x = torch.rot90(x, k=rot, dims=(2, 3))
    if sym_k >= 4:
        x = x.flip(-1)
    return x


class ResBlockGlobal(nn.Module):
    def __init__(self, ch=128, use_gpool=False):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)
        self.use_gpool = use_gpool
        if use_gpool:
            self.gp_c = nn.Conv2d(ch, 32, 1, bias=False)
            self.gp_b = nn.BatchNorm2d(32)
            self.gp_fc = nn.Linear(64, ch)

    def forward(self, x):
        h = F.silu(self.b1(self.c1(x)))
        if self.use_gpool:
            g = F.silu(self.gp_b(self.gp_c(h)))
            gm = g.mean(dim=(2, 3))
            gx = g.amax(dim=(2, 3))
            bias = self.gp_fc(torch.cat([gm, gx], dim=1)).unsqueeze(-1).unsqueeze(-1)
            h = h + bias
        h = self.b2(self.c2(h))
        return F.silu(x + h)


class GoSkillNetB(nn.Module):
    def __init__(self, in_ch=24, ch=128, n_blocks=8, n_ranks=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.SiLU(inplace=True),
        )
        gpool_set = {2, 5, 7}
        self.blocks = nn.ModuleList([ResBlockGlobal(ch, use_gpool=(i in gpool_set)) for i in range(n_blocks)])

        # Head 1: 10-Rank Policy (361 board + 1 pass)
        self.pol_conv = nn.Sequential(
            nn.Conv2d(ch, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, n_ranks, 1, bias=True),
        )
        self.pass_fc = nn.Linear(ch * 2, n_ranks)
        self.log_temp = nn.Parameter(torch.zeros(1))

        # Head 2: Move-Conditioned Direct Rank + Ordinal + BT
        in_h2 = ch * 3 + ch * 2 + n_ranks * 2  # 128*3 + 256 + 10 + 10 = 660
        self.h2_mlp = nn.Sequential(
            nn.Linear(in_h2, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(256, n_ranks + (n_ranks - 1) + 2),  # 10 mc + 9 ord + beta + raw_w = 21
        )

    def forward(self, x, action):
        B = x.shape[0]
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)

        # Global pooling (B, 256)
        gm = h.mean(dim=(2, 3))
        gx = h.amax(dim=(2, 3))
        g = torch.cat([gm, gx], dim=1)

        # Head 1: 10-rank policy logits (B, 10, 362)
        b_logits = self.pol_conv(h).view(B, 10, 361)
        p_logits = self.pass_fc(g).unsqueeze(-1)
        pol_logits = torch.cat([b_logits, p_logits], dim=2)

        lp_all = F.log_softmax(pol_logits, dim=-1)
        row_idx = torch.arange(B, device=x.device)
        lp_played = lp_all[row_idx, :, action]  # (B, 10)

        # Head 2: Move-Conditioned特徵收集
        h_flat = h.view(B, 128, 361)
        is_pass = (action >= 361)
        act_clamped = action.clamp(0, 360)
        h_act = h_flat[row_idx, :, act_clamped]
        if is_pass.any():
            h_act = h_act * (~is_pass).unsqueeze(-1).to(h_act.dtype)

        best_6d = pol_logits[:, 9, :361].detach().argmax(dim=1)
        h_best = h_flat[row_idx, :, best_6d]

        lp_det = lp_played.detach()
        lp_centered = lp_det - lp_det.mean(dim=1, keepdim=True)
        ent_10 = -(lp_all.detach().exp() * lp_all.detach()).sum(dim=-1)

        h2_in = torch.cat([h_act, h_best, h_act - h_best, g, lp_centered, ent_10], dim=1)
        h2_out = self.h2_mlp(h2_in)
        mc_logits = h2_out[:, :10]
        ord_logits = h2_out[:, 10:19]
        bt_beta = h2_out[:, 19]
        bt_w = F.softplus(h2_out[:, 20]) + 0.1
        return pol_logits, lp_played, mc_logits, ord_logits, bt_beta, bt_w


# =============================================================================
# 4. 嚴格零洩漏訓練集組裝與 Numba 壓縮快取 (排除 100% Fold-0 玩家)
# =============================================================================
log(f"===== {VERSION} 開始 (PyTorch {torch.__version__}, CUDA={torch.cuda.get_device_name(0)}) =====")
Z30 = load_npz_dict(PG_V30)
PZX = load_npz_dict(PILOT_IDX_PATH)
fold0_pids = set(str(x).strip() for x in Z30["pid"].astype(str)[Z30["cvf"] == 0]) | \
             set(str(x).strip() for x in PZX["player_id"].astype(str))
log(f"排除 Fold-0 獨立玩家數 = {len(fold0_pids):,}")

rng = np.random.default_rng(SEED)
MAX_TRAIN_POS = 10 * N_TRAIN_PER_RANK * (SAMPLES_PER_SIDE * 2) + 1000
tr_packed  = np.empty((MAX_TRAIN_POS, 91), dtype=np.uint8)
tr_last8   = np.empty((MAX_TRAIN_POS, 8), dtype=np.uint16)
tr_action  = np.empty(MAX_TRAIN_POS, dtype=np.int16)
tr_ply     = np.empty(MAX_TRAIN_POS, dtype=np.uint16)
tr_mover   = np.empty(MAX_TRAIN_POS, dtype=np.uint8)
tr_hd      = np.empty(MAX_TRAIN_POS, dtype=np.uint8)
tr_target  = np.empty(MAX_TRAIN_POS, dtype=np.uint8)
tr_is_own  = np.empty(MAX_TRAIN_POS, dtype=np.uint8)

write_ptr = 0
sampled_train_pids = set()
hd0_games, hd1_games = 0, 0

for r_idx, rk in enumerate(RANKS):
    csv_path = os.path.join(TRAIN_DIR, f"train_{rk}.csv")
    df = pd.read_csv(csv_path, usecols=["player_id", "color", "sgf_content"], dtype=str)
    pids = df["player_id"].str.strip()
    hdr = df["sgf_content"].str.slice(0, 48)
    is_hd0 = hdr.str.contains("HD[0]", regex=False, na=False)
    is_hd1 = hdr.str.contains("HD[1]", regex=False, na=False)
    ok_mask = (~pids.isin(fold0_pids)) & (is_hd0 | is_hd1)
    ok_idx = np.where(ok_mask.values)[0]
    assert len(ok_idx) >= N_TRAIN_PER_RANK, f"段位 {rk} 非 Fold-0 HD<=1 盤數不足: {len(ok_idx)}"
    chosen = np.sort(rng.choice(ok_idx, size=N_TRAIN_PER_RANK, replace=False))

    pids_arr = pids.values[chosen]
    cols_arr = df["color"].str.strip().str.upper().values[chosen]
    sgfs_arr = df["sgf_content"].values[chosen]
    hd_arr_r = np.where(is_hd1.values[chosen], 1, 0).astype(np.uint8)

    sampled_train_pids.update(pids_arr.tolist())
    assert len(set(pids_arr) & fold0_pids) == 0, f"段位 {rk} 洩漏 Fold-0 玩家"

    before_w = write_ptr
    for g_i in range(len(chosen)):
        mv, ini = parse_sgf_game(sgfs_arr[g_i])
        own_c = 1 if cols_arr[g_i] == "B" else 2
        hd_g = int(hd_arr_r[g_i])
        if hd_g == 0:
            hd0_games += 1
        else:
            hd1_games += 1
        n_w = replay_and_sample_positions(
            mv, ini, own_c, r_idx, hd_g, MIN_PLY, SAMPLES_PER_SIDE,
            int(SEED + r_idx * 100003 + g_i),
            tr_packed, tr_last8, tr_action, tr_ply, tr_mover, tr_hd, tr_target, tr_is_own, write_ptr
        )
        write_ptr += n_w
    log(f"  抽樣重播 {rk:2s}: {len(chosen):,} 盤 -> 累積 {write_ptr:,} 局面 (+{write_ptr - before_w:,})")

N_TR_POS = write_ptr
assert len(sampled_train_pids & fold0_pids) == 0, "訓練集出現 Fold-0 玩家重疊!"
tr_packed = tr_packed[:N_TR_POS]
tr_last8  = tr_last8[:N_TR_POS]
tr_action = tr_action[:N_TR_POS]
tr_ply    = tr_ply[:N_TR_POS]
tr_mover  = tr_mover[:N_TR_POS]
tr_hd     = tr_hd[:N_TR_POS]
tr_target = tr_target[:N_TR_POS]
tr_is_own = tr_is_own[:N_TR_POS]
ram_mb = (tr_packed.nbytes + tr_last8.nbytes + tr_action.nbytes + tr_ply.nbytes +
          tr_mover.nbytes + tr_hd.nbytes + tr_target.nbytes + tr_is_own.nbytes) / (1024 ** 2)
log(f"訓練曲面庫準備完成：{N_TR_POS:,} 局面 (HD0={hd0_games:,}, HD1={hd1_games:,}, Own比例={tr_is_own.mean():.3f}, RAM={ram_mb:.1f} MB)")


# =============================================================================
# 5. 訓練 GoSkillNet-B (2 Epochs, D4 增強, FP16 Autocast)
# =============================================================================
device = torch.device("cuda")
D4_INV = build_d4_tables(device)

# D4 查表自我驗證
for sk in range(8):
    test_x = torch.zeros((1, 1, 19, 19), device=device)
    pt0 = 3 * 19 + 15
    test_x[0, 0, pt0 // 19, pt0 % 19] = 1.0
    tx = apply_d4_batch(test_x, sk)
    np_pt = int(D4_INV[sk, pt0].item())
    assert tx[0, 0, np_pt // 19, np_pt % 19].item() == 1.0, f"D4 sym {sk} 驗證失敗"

model = GoSkillNetB(in_ch=24, ch=128, n_blocks=8, n_ranks=NR).to(device)
n_params = sum(p.numel() for p in model.parameters())
log(f"GoSkillNet-B 參數量 = {n_params:,}")

optimizer = torch.optim.AdamW(model.parameters(), lr=LR_MAX * 0.5, weight_decay=WEIGHT_DECAY)
steps_per_epoch = N_TR_POS // BATCH_TRAIN
total_steps = EPOCHS * steps_per_epoch
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=LR_MAX, total_steps=total_steps, pct_start=0.12
)
scaler = torch.amp.GradScaler("cuda")

# 預先暖身 Numba 24 平面編碼器
x_buf = np.empty((BATCH_TRAIN, 24, 19, 19), dtype=np.float32)
encode_batch_24planes(tr_packed, tr_last8, tr_ply, tr_mover, tr_hd,
                      np.arange(BATCH_TRAIN, dtype=np.int64), x_buf, EDGE_DIST_2D)

ord_thresholds = torch.arange(NR - 1, device=device)
t_train_start = time.time()
total_tr_seen = 0

for ep in range(EPOCHS):
    model.train()
    perm = rng.permutation(N_TR_POS)
    ep_loss = ep_gen = ep_disc = ep_mc = ep_ord = ep_bt = 0.0
    ep_pol_t1 = ep_mc_acc = 0.0
    n_steps = N_TR_POS // BATCH_TRAIN
    t_ep = time.time()
    log_every = max(1, n_steps // 6)

    for step in range(n_steps):
        s = step * BATCH_TRAIN
        idx_b = perm[s:s + BATCH_TRAIN]
        encode_batch_24planes(tr_packed, tr_last8, tr_ply, tr_mover, tr_hd, idx_b, x_buf, EDGE_DIST_2D)

        xb = torch.from_numpy(x_buf).to(device, non_blocking=True)
        ab = torch.from_numpy(tr_action[idx_b].astype(np.int64)).to(device, non_blocking=True)
        yb = torch.from_numpy(tr_target[idx_b].astype(np.int64)).to(device, non_blocking=True)

        sym_k = int(rng.integers(0, 8))
        xb = apply_d4_batch(xb, sym_k)
        ab = D4_INV[sym_k, ab]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pol_logits, lp_played, mc_logits, ord_logits, bt_beta, bt_w = model(xb, ab)
            row_i = torch.arange(BATCH_TRAIN, device=device)

            l_gen = F.cross_entropy(pol_logits[row_i, yb], ab)
            temp = torch.exp(model.log_temp.clamp(-3.0, 3.0))
            l_disc = F.cross_entropy(lp_played * temp, yb)

            l_mc = F.cross_entropy(mc_logits, yb)
            y_ord = (yb[:, None] > ord_thresholds[None, :]).float()
            l_ord = F.binary_cross_entropy_with_logits(ord_logits, y_ord)

            elem_huber = F.smooth_l1_loss(bt_beta, yb.float(), reduction="none", beta=1.0)
            w_norm = bt_w / bt_w.mean().clamp(min=0.1)
            l_bt = (w_norm * elem_huber).mean() + 0.02 * (bt_w.mean() - 1.0) ** 2

            loss = 1.0 * l_gen + 0.5 * l_disc + 0.6 * l_mc + 0.6 * l_ord + 0.3 * l_bt

        assert torch.isfinite(loss), f"訓練發散 NaN/Inf at ep={ep} step={step}"
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        with torch.no_grad():
            pol_t1 = (pol_logits[:, 9].argmax(dim=-1) == ab).float().mean().item()
            mc_acc = (mc_logits.argmax(dim=-1) == yb).float().mean().item()

        ep_loss += float(loss.item())
        ep_gen  += float(l_gen.item())
        ep_disc += float(l_disc.item())
        ep_mc   += float(l_mc.item())
        ep_ord  += float(l_ord.item())
        ep_bt   += float(l_bt.item())
        ep_pol_t1 += pol_t1
        ep_mc_acc += mc_acc
        total_tr_seen += BATCH_TRAIN

        if (step + 1) % log_every == 0 or (step + 1) == n_steps:
            k_avg = (step + 1)
            el_ep = time.time() - t_ep
            tps = (k_avg * BATCH_TRAIN) / max(el_ep, 1e-6)
            vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            log(f"  [Ep {ep+1}/{EPOCHS} {step+1:4d}/{n_steps}] loss={ep_loss/k_avg:.4f} "
                f"(gen={ep_gen/k_avg:.3f} disc={ep_disc/k_avg:.3f} mc={ep_mc/k_avg:.3f} ord={ep_ord/k_avg:.3f} bt={ep_bt/k_avg:.3f}) "
                f"6D_top1={ep_pol_t1/k_avg:.4f} mc_acc={ep_mc_acc/k_avg:.4f} | {tps:.0f} pos/s VRAM={vram_gb:.2f}GB")

t_train_sec = time.time() - t_train_start
train_pos_sec = total_tr_seen / t_train_sec
log(f"GoSkillNet-B 訓練完成！總耗時={t_train_sec:.1f}s ({train_pos_sec:.0f} pos/s), 峰值VRAM={torch.cuda.max_memory_allocated()/(1024**3):.2f}GB")

with open(CKPT_PATH, "wb") as fh:
    torch.save({
        "version": VERSION,
        "state_dict": model.state_dict(),
        "train_pos": N_TR_POS,
        "train_sec": t_train_sec,
        "train_pos_sec": train_pos_sec,
    }, fh)
log(f"已存 Pilot 模型權重：{CKPT_PATH}")

# 釋放訓練局面陣列記憶體，準備全盤推論
del tr_packed, tr_last8, tr_action, tr_ply, tr_mover, tr_hd, tr_target, tr_is_own, x_buf


# =============================================================================
# 6. 於 Pilot 3,000 盤 Fold-0 上執行 ALL-MOVES GPU 推論與對稱特徵彙總
# =============================================================================
log("\n開始對 Fold-0 3,000 盤執行全盤全手 (ALL-MOVES) GPU 推論...")
p_sgf      = PZX["sgf"].astype(str)
p_col      = PZX["color"].astype(str)
p_hd       = PZX["hd"].astype(np.int64)
pilot_y    = PZX["y"].astype(np.int64)
inner_fold = PZX["inner_fold"].astype(np.int64)
pilot_pg_idx = PZX["pg_idx"].astype(np.int64)
N_PILOT    = len(p_sgf)

STAT_NAMES = [
    # 10-rank policy logp_centered (All 10 + Op_exp + Mid_exp + End_exp)
    *[f"pol_lp_c{r}" for r in range(NR)],
    "pol_e1_all", "pol_e3_all", "pol_ent_all", "pol_6d_m_d",
    "pol_top1_6d", "pol_top3_6d", "pol_lgap_6d", "pol_lgap_6d_q75",
    "pol_e1_op", "pol_e1_mid", "pol_e1_end",
    "pol_top1_op", "pol_top1_mid", "pol_top1_end",
    # Head 2 MC probs (10) + ord_exp + bt_beta
    *[f"mc_p{r}" for r in range(NR)],
    "mc_exp_all", "mc_wexp_all", "mc_exp_op", "mc_exp_mid", "mc_exp_end",
    "ord_exp_mean", "ord_exp_std", "ord_exp_q25", "ord_exp_q75", "ord_exp_op", "ord_exp_mid", "ord_exp_end",
    "bt_wmean", "bt_mean", "bt_std", "bt_med", "bt_q25", "bt_q75",
    "bt_hiwt", "bt_lowt", "bt_wt_mean", "bt_wt_std",
    "bt_op", "bt_mid", "bt_end",
]
DIFF_COLS = [
    "pol_e1_all", "pol_e3_all", "pol_6d_m_d", "pol_top1_6d", "pol_top3_6d",
    "pol_lgap_6d", "mc_exp_all", "mc_wexp_all", "ord_exp_mean",
    "bt_wmean", "bt_mean", "bt_hiwt", "bt_op", "bt_mid", "bt_end",
]
D_SIDE = len(STAT_NAMES)
IDX_DIFF = [STAT_NAMES.index(c) for c in DIFF_COLS]


def aggregate_gs_side(lp_c, lp_raw, top1, top3, lgap, mc_p, ord_e, bt_b, bt_w, plies):
    if len(bt_b) == 0:
        return np.zeros(D_SIDE, dtype=np.float32)

    ranks_f = np.arange(NR, dtype=np.float32)[None, :]

    def pol_exp(lp_slice, T):
        z = lp_slice.mean(axis=0) * len(lp_slice) / T
        z = z - z.max()
        pr = np.exp(z)
        pr /= pr.sum()
        ex = float((pr * np.arange(NR)).sum())
        en = float(-(pr * np.log(np.clip(pr, 1e-9, 1.0))).sum())
        return ex, en

    pol_c_mean = lp_c.mean(axis=0)
    pol_e1_all, pol_ent_all = pol_exp(lp_raw, 1.0)
    pol_e3_all, _ = pol_exp(lp_raw, 3.0)
    pol_6d_m_d = float((lp_raw[:, 9] - lp_raw[:, 0]).mean())

    m_op  = plies < 60
    m_mid = (plies >= 60) & (plies < 150)
    m_end = plies >= 150

    pol_e1_ph, pol_t1_ph = [], []
    for mph in [m_op, m_mid, m_end]:
        if mph.any():
            ex_ph, _ = pol_exp(lp_raw[mph], 1.0)
            pol_e1_ph.append(ex_ph)
            pol_t1_ph.append(float(top1[mph].mean()))
        else:
            pol_e1_ph.append(pol_e1_all)
            pol_t1_ph.append(float(top1.mean()))

    mc_mean = mc_p.mean(axis=0)
    wsum = float(bt_w.sum())
    mc_exp_move = (mc_p * ranks_f).sum(axis=1)
    mc_exp_all = float(mc_exp_move.mean())
    mc_wexp_all = float((mc_exp_move * bt_w).sum() / wsum) if wsum > 1e-6 else mc_exp_all
    mc_ph = [float(mc_exp_move[mph].mean()) if mph.any() else mc_exp_all for mph in [m_op, m_mid, m_end]]

    ord_mean = float(ord_e.mean())
    ord_std  = float(ord_e.std())
    ord_q25, ord_q75 = np.quantile(ord_e, [0.25, 0.75])
    ord_ph = [float(ord_e[mph].mean()) if mph.any() else ord_mean for mph in [m_op, m_mid, m_end]]

    bt_mean = float(bt_b.mean())
    bt_wmean = float((bt_b * bt_w).sum() / wsum) if wsum > 1e-6 else bt_mean
    bt_std = float(bt_b.std())
    bt_med = float(np.median(bt_b))
    bt_q25, bt_q75 = np.quantile(bt_b, [0.25, 0.75])
    hi_m = bt_w >= np.median(bt_w)
    bt_hiwt = float(bt_b[hi_m].mean()) if hi_m.any() else bt_mean
    bt_lowt = float(bt_b[~hi_m].mean()) if (~hi_m).any() else bt_mean
    bt_ph = [float((bt_b[mph] * bt_w[mph]).sum() / max(float(bt_w[mph].sum()), 1e-6)) if mph.any() else bt_wmean
             for mph in [m_op, m_mid, m_end]]

    return np.asarray([
        *pol_c_mean.tolist(),
        pol_e1_all, pol_e3_all, pol_ent_all, pol_6d_m_d,
        float(top1.mean()), float(top3.mean()), float(lgap.mean()), float(np.quantile(lgap, 0.75)),
        *pol_e1_ph, *pol_t1_ph,
        *mc_mean.tolist(),
        mc_exp_all, mc_wexp_all, *mc_ph,
        ord_mean, ord_std, float(ord_q25), float(ord_q75), *ord_ph,
        bt_wmean, bt_mean, bt_std, bt_med, float(bt_q25), float(bt_q75),
        bt_hiwt, bt_lowt, float(bt_w.mean()), float(bt_w.std()),
        *bt_ph,
    ], dtype=np.float32)


model.eval()
X_gs = np.zeros((N_PILOT, 2 * D_SIDE + len(DIFF_COLS)), dtype=np.float32)
gs_names = [f"gs__own_{c}" for c in STAT_NAMES] + [f"gs__opp_{c}" for c in STAT_NAMES] + [f"gs__dif_{c}" for c in DIFF_COLS]

infer_buf = np.empty((BATCH_INFER, 24, 19, 19), dtype=np.float32)
t_inf_start = time.time()
t_prep_inf = 0.0
t_gpu_inf = 0.0
tot_inf_pos = 0
CHUNK_G = 128

for s_g in range(0, N_PILOT, CHUNK_G):
    e_g = min(N_PILOT, s_g + CHUNK_G)
    t0_p = time.time()
    pk_l, l8_l, ac_l, pl_l, mv_l, hd_l = [], [], [], [], [], []
    game_spans = []
    cur = 0
    for g in range(s_g, e_g):
        mv, ini = parse_sgf_game(p_sgf[g])
        pk, l8, ac, pl, mvc, hda = replay_all_moves_packed(mv, ini, int(p_hd[g]))
        pk_l.append(pk); l8_l.append(l8); ac_l.append(ac)
        pl_l.append(pl); mv_l.append(mvc); hd_l.append(hda)
        game_spans.append((g, cur, cur + len(mv)))
        cur += len(mv)

    pk_c = np.concatenate(pk_l, axis=0)
    l8_c = np.concatenate(l8_l, axis=0)
    ac_c = np.concatenate(ac_l, axis=0)
    pl_c = np.concatenate(pl_l, axis=0)
    mv_c = np.concatenate(mv_l, axis=0)
    hd_c = np.concatenate(hd_l, axis=0)
    N_pos = len(ac_c)
    tot_inf_pos += N_pos
    t_prep_inf += time.time() - t0_p

    lp_raw_out = np.empty((N_pos, NR), dtype=np.float32)
    t1_out     = np.empty(N_pos, dtype=np.float32)
    t3_out     = np.empty(N_pos, dtype=np.float32)
    lgap_out   = np.empty(N_pos, dtype=np.float32)
    mc_out     = np.empty((N_pos, NR), dtype=np.float32)
    ord_out    = np.empty(N_pos, dtype=np.float32)
    bt_b_out   = np.empty(N_pos, dtype=np.float32)
    bt_w_out   = np.empty(N_pos, dtype=np.float32)

    t0_g = time.time()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for s in range(0, N_pos, BATCH_INFER):
            e = min(N_pos, s + BATCH_INFER)
            bs = e - s
            idx_sl = np.arange(s, e, dtype=np.int64)
            encode_batch_24planes(pk_c, l8_c, pl_c, mv_c, hd_c, idx_sl, infer_buf[:bs], EDGE_DIST_2D)
            xb = torch.from_numpy(infer_buf[:bs]).to(device, non_blocking=True)
            ab = torch.from_numpy(ac_c[s:e].astype(np.int64)).to(device, non_blocking=True)

            pol_logits, lp_played, mc_logits, ord_logits, bt_beta, bt_w = model(xb, ab)
            row_i = torch.arange(bs, device=device)
            lg6 = pol_logits[:, 9].float()
            pl_lg6 = lg6[row_i, ab]
            rk6 = (lg6 > pl_lg6[:, None]).sum(dim=-1)

            lp_raw_out[s:e] = lp_played.float().cpu().numpy()
            t1_out[s:e]     = (rk6 == 0).float().cpu().numpy()
            t3_out[s:e]     = (rk6 < 3).float().cpu().numpy()
            lgap_out[s:e]   = (lg6.max(dim=-1).values - pl_lg6).cpu().numpy()
            mc_out[s:e]     = F.softmax(mc_logits.float(), dim=-1).cpu().numpy()
            ord_out[s:e]    = torch.sigmoid(ord_logits.float()).sum(dim=-1).cpu().numpy()
            bt_b_out[s:e]   = bt_beta.float().cpu().numpy()
            bt_w_out[s:e]   = bt_w.float().cpu().numpy()

    torch.cuda.synchronize()
    t_gpu_inf += time.time() - t0_g
    lp_c_out = lp_raw_out - lp_raw_out.mean(axis=1, keepdims=True)

    for g, s0, s1 in game_spans:
        if s1 <= s0:
            continue
        own_c = 1 if p_col[g] == "B" else 2
        mv_g = mv_c[s0:s1]
        is_own = (mv_g == own_c)
        is_opp = ~is_own
        pl_g = pl_c[s0:s1].astype(np.int64)

        f_own = aggregate_gs_side(
            lp_c_out[s0:s1][is_own], lp_raw_out[s0:s1][is_own], t1_out[s0:s1][is_own],
            t3_out[s0:s1][is_own], lgap_out[s0:s1][is_own], mc_out[s0:s1][is_own],
            ord_out[s0:s1][is_own], bt_b_out[s0:s1][is_own], bt_w_out[s0:s1][is_own], pl_g[is_own]
        )
        f_opp = aggregate_gs_side(
            lp_c_out[s0:s1][is_opp], lp_raw_out[s0:s1][is_opp], t1_out[s0:s1][is_opp],
            t3_out[s0:s1][is_opp], lgap_out[s0:s1][is_opp], mc_out[s0:s1][is_opp],
            ord_out[s0:s1][is_opp], bt_b_out[s0:s1][is_opp], bt_w_out[s0:s1][is_opp], pl_g[is_opp]
        )
        f_dif = (f_opp[IDX_DIFF] - f_own[IDX_DIFF]).astype(np.float32)
        X_gs[g] = np.concatenate([f_own, f_opp, f_dif])

t_inf_tot = time.time() - t_inf_start
infer_pos_sec = tot_inf_pos / t_inf_tot
eta_207k_min = (207554.0 / N_PILOT) * t_inf_tot / 60.0
eta_1m_min   = (1000000.0 / N_PILOT) * t_inf_tot / 60.0

log("\n--- [Pilot 2B 推論吞吐量與耗時基準] ---")
log(f"3,000 盤總推論手數={tot_inf_pos:,} | 重播耗時={t_prep_inf:.1f}s | GPU編碼+前向={t_gpu_inf:.1f}s | 端到端={t_inf_tot:.1f}s")
log(f"GoSkillNet-B 全手推論吞吐 = {infer_pos_sec:.0f} pos/sec (訓練 {train_pos_sec:.0f} pos/s)")
log(f"預估全量 207,554 盤推論 ETA = {eta_207k_min:.1f} 分鐘 | 1,000,000 盤 ETA = {eta_1m_min:.1f} 分鐘 ({eta_1m_min/60:.2f} 小時)")
log(f"GoSkillNet-B 特徵維度 = {X_gs.shape[1]} 欄 (零 NaN={np.isnan(X_gs).sum()})")

safe_savez(
    OUT_NPZ_PATH,
    pg_idx=pilot_pg_idx,
    inner_fold=inner_fold,
    y=pilot_y,
    X_gs=X_gs,
    gs_names=np.array(gs_names),
    train_pos_sec=np.float64(train_pos_sec),
    infer_pos_sec=np.float64(infer_pos_sec),
    eta_207k_min=np.float64(eta_207k_min),
)
log(f"已存 Pilot 2B 特徵庫：{OUT_NPZ_PATH}")


# =============================================================================
# 7. 三方頭對頭統一基準比較 (v30/31/40 vs SE_new 4m vs GoSkillNet-B vs 疊加 Existing 546)
# =============================================================================
log("\n開始 3,000 盤 Fold-0 嚴格內層 5 折頭對頭比較...")
Z31 = load_npz_dict(PG_V31)
Z40 = load_npz_dict(PG_V40)
B110 = load_npz_dict(PG_B110)
PSE = load_npz_dict(PILOT_SE_PATH)
assert np.array_equal(PSE["pg_idx"], pilot_pg_idx), "Pilot 2A 與 2B pg_idx 不一致"
X_se_4m = PSE["X_se_full"].astype(np.float32)

# 提取既有的 NN (235), FTH24+FTO24 (56), SE_old (14), Existing 546
X_nn_235 = np.hstack([
    Z30["X_v1nn"][pilot_pg_idx, 129:],
    Z31["X_v1nn"][pilot_pg_idx, 129:],
    Z40["X_v1nn"][pilot_pg_idx, 129:],
]).astype(np.float32)

se_r = Z30["SE"][pilot_pg_idx].reshape(N_PILOT, 2, 11)
se_old_blks = []
for m in range(2):
    x = se_r[:, m]
    n_ = np.maximum(x[:, 4], 1.0)
    mu = x[:, 0] / n_
    sd = np.sqrt(np.maximum(x[:, 1] / n_ - mu * mu, 0.0))
    wmu = x[:, 2] / np.maximum(x[:, 3], 1e-6)
    ear = x[:, 5] / np.maximum(x[:, 6], 1.0)
    lat = x[:, 7] / np.maximum(x[:, 8], 1.0)
    opp = x[:, 9] / np.maximum(x[:, 10], 1.0)
    se_old_blks.append(np.stack([mu, sd, wmu, ear, lat, opp, opp - mu], 1))
X_se_old = np.hstack(se_old_blks).astype(np.float32)

fth_blks = []
for A in [Z30["FTH"][pilot_pg_idx], Z30["FTO"][pilot_pg_idx]]:
    for slc, cidx in [(slice(0, NR), NR), (slice(NR + 1, 2 * NR + 1), 2 * NR + 1)]:
        cnt = A[:, cidx]
        lp = A[:, slc] / np.maximum(cnt, 1.0)[:, None]
        lp = lp - lp.mean(1, keepdims=True)
        for T in [FTH_TEMP, 1.0]:
            z = (lp * np.maximum(cnt, 1.0)[:, None]) / T
            z = z - z.max(1, keepdims=True)
            pr = np.exp(z); pr /= pr.sum(1, keepdims=True)
            ex = (pr * np.arange(NR)).sum(1, keepdims=True)
            en = -(pr * np.log(np.clip(pr, 1e-9, 1.0))).sum(1, keepdims=True)
            if T == FTH_TEMP:
                ex3, en3 = ex, en
            else:
                ex1 = ex
        fth_blks.append(np.hstack([lp, ex3, ex1, en3, np.log1p(np.maximum(cnt, 0.0))[:, None]]).astype(np.float32))
X_fth_56 = np.hstack(fth_blks).astype(np.float32)

X_546 = np.hstack([B110["X_own_tr"][pilot_pg_idx], B110["X_opp_tr"][pilot_pg_idx], B110["X_mat_tr"][pilot_pg_idx]]).astype(np.float32)

idx_gs_own = [i for i, nm in enumerate(gs_names) if nm.startswith("gs__own_")]
idx_gs_opp = [i for i, nm in enumerate(gs_names) if nm.startswith("gs__opp_")]


def eval_pilot_inner5(X, ridge_alphas=(100.0, 300.0, 1000.0, 3000.0), lr_Cs=(0.01, 0.03, 0.1, 0.3)):
    def norm_pair(Xtr, Xva):
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        q1, q3 = np.nanpercentile(Xtr, [25, 75], axis=0)
        sc = np.where(np.isfinite(q3 - q1) & ((q3 - q1) > 1e-6), q3 - q1, np.nanstd(Xtr, axis=0) + 1e-6)
        sc = np.where(np.isfinite(sc) & (sc > 1e-6), sc, 1.0)
        Ztr = np.clip(np.nan_to_num((Xtr - med) / sc, nan=0.0, posinf=6.0, neginf=-6.0), -6.0, 6.0).astype(np.float32)
        Zva = np.clip(np.nan_to_num((Xva - med) / sc, nan=0.0, posinf=6.0, neginf=-6.0), -6.0, 6.0).astype(np.float32)
        return Ztr, Zva

    best_r = (-1.0, None)
    for al in ridge_alphas:
        oof = np.zeros(N_PILOT, np.float32)
        for k in range(5):
            tr, va = (inner_fold != k), (inner_fold == k)
            Ztr, Zva = norm_pair(X[tr], X[va])
            d = Ztr.shape[1]
            mu = float(pilot_y[tr].mean())
            XtX = Ztr.T @ Ztr
            XtX[np.diag_indices(d)] += al
            w = np.linalg.solve(XtX.astype(np.float64), (Ztr.T @ (pilot_y[tr].astype(np.float32) - mu)).astype(np.float64))
            oof[va] = (Zva @ w.astype(np.float32)) + mu
        sc_ = float(score_arr(np.clip(np.rint(oof), 0, NR - 1).astype(np.int64), pilot_y).mean())
        if sc_ > best_r[0]:
            best_r = (sc_, al)

    best_l = (-1.0, None, None, None)
    for C in lr_Cs:
        oof_p = np.zeros((N_PILOT, NR), np.float32)
        for k in range(5):
            tr, va = (inner_fold != k), (inner_fold == k)
            Ztr, Zva = norm_pair(X[tr], X[va])
            clf = LogisticRegression(C=C, max_iter=200, tol=2e-3, solver="lbfgs")
            clf.fit(Ztr, pilot_y[tr])
            oof_p[va] = clf.predict_proba(Zva).astype(np.float32)
        pr = pick(oof_p)
        sc_ = float(score_arr(pr, pilot_y).mean())
        nll_ = float(-np.log(np.clip(oof_p[np.arange(N_PILOT), pilot_y], 1e-7, 1.0)).mean())
        acc_ = float((pr == pilot_y).mean())
        if sc_ > best_l[0]:
            best_l = (sc_, C, nll_, acc_)
    return dict(dim=X.shape[1], ridge_1g=best_r[0], r_alpha=best_r[1],
                logreg_1g=best_l[0], lr_C=best_l[1], nll=best_l[2], acc=best_l[3])


compare_rows = [
    ("1. v30+v31+v40 NN",                   X_nn_235),
    ("2. FTH24+FTO24",                      X_fth_56),
    ("3. SE_old",                           X_se_old),
    ("4. Pilot 2A: SE_new 4m full",         X_se_4m),
    ("5a. Pilot 2B: GoSkillNet-B Own only", X_gs[:, idx_gs_own]),
    ("5b. Pilot 2B: GoSkillNet-B Opp only", X_gs[:, idx_gs_opp]),
    ("5c. Pilot 2B: GoSkillNet-B Full",     X_gs),
    ("6. Pilot 2A + Pilot 2B",              np.hstack([X_se_4m, X_gs])),
    ("7. Existing 546 (B110)",              X_546),
    ("8. Existing 546 + Pilot 2A",          np.hstack([X_546, X_se_4m])),
    ("9. Existing 546 + Pilot 2B",          np.hstack([X_546, X_gs])),
    ("10. Existing 546 + Pilot 2A + 2B",    np.hstack([X_546, X_se_4m, X_gs])),
]

log(f"{'方案名稱':36s} | {'Dim':>4s} | {'Ridge_1g':>8s} | {'LogReg_1g':>9s} | {'Acc':>6s} | {'NLL':>7s} | {'BestC':>5s}")
res_map = {}
for cname, mat in compare_rows:
    res = eval_pilot_inner5(mat)
    res_map[cname] = res
    log(f"{cname:36s} | {res['dim']:4d} | {res['ridge_1g']:8.4f} | {res['logreg_1g']:9.4f} | {res['acc']:6.4f} | {res['nll']:7.4f} | {res['lr_C']:5.2f}")

b546 = res_map["7. Existing 546 (B110)"]["logreg_1g"]
log(f"\n[Pilot 2B 總結] GoSkillNet-B 單獨={res_map['5c. Pilot 2B: GoSkillNet-B Full']['logreg_1g']:.4f} "
    f"(對比 v30+31+40 {res_map['1. v30+v31+v40 NN']['logreg_1g']:.4f}) | "
    f"546+2A 增量={res_map['8. Existing 546 + Pilot 2A']['logreg_1g']-b546:+.4f} | "
    f"546+2B 增量={res_map['9. Existing 546 + Pilot 2B']['logreg_1g']-b546:+.4f} | "
    f"546+2A+2B 增量={res_map['10. Existing 546 + Pilot 2A + 2B']['logreg_1g']-b546:+.4f}")
log(f"===== {VERSION} 完成，總耗時 {time.time() - T0:.1f}s =====")
