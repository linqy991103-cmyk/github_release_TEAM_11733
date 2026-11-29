# =============================================================================
# AI CUP 2026 圍棋棋力預測 — 依棋力的落子網路（Claude 版）
# 程式版本：v3.1.0   建立日期：2026-11-11
# v3.1.0 變更：網路加大（8 塊 × 112）、每盤抽 24 手；每盤改存「各棋力對數機率的總和 + 手數」
#   （目標玩家 / 對手 × 全盤 / 佈局 / 中盤 / 後盤），讓題組可以把所有手數直接加總；
#   測試集分別用 3 個網路各算一份特徵（和訓練時每盤只由一個網路算的分布一致）；抽樣改為逐檔存檔以節省記憶體。
#
# 自己用 100 萬盤訓練「10 個棋力各自會下哪裡」的卷積網路（類似 Maia），
# 再算出每盤棋：目標玩家 / 對手每一手在 10 個棋力下的對數機率 → 當作特徵。
# 為了不洩漏，玩家分 3 折（與 v1 相同的 gfold），每折各訓練一個網路，
# 訓練盤的特徵只用「沒看過該玩家」的那個網路算（out-of-fold）；測試盤取 3 個網路平均。
#
# 背景執行：python go_nn_job_v3.0.0.py      （每個階段做完會存檔，重跑會跳過已完成的部分）
#   階段 1 prep  ：抽訓練局面（每盤目標玩家隨機 SAMPLES_PER_GAME 手）
#   階段 2 train ：訓練 3 個網路
#   階段 3 infer ：全部 100 萬盤 + 測試 1 萬盤逐手推論 → 每盤特徵
# =============================================================================

# ============================== 參數區 =======================================
VERSION      = "3.1.0"
TRAIN_DIR    = r"D:\圍棋\Data_set\棋力預測\train"
TEST_DIR     = r"D:\圍棋\Data_set\棋力預測\test"
CODE_DIR     = r"D:\圍棋\Claude\棋力預測\程式"
V1_WORK_DIR  = CODE_DIR + r"\work_v1.1.1"         # 取 gfold（玩家分折）
WORK_DIR     = CODE_DIR + r"\work_v3.1.0"
SAMPLES_PER_GAME = 24        # 每盤抽幾手（目標玩家的手）當訓練資料
N_FOLDS      = 3
CHANNELS     = 112
BLOCKS       = 8
BATCH        = 1024
EPOCHS       = 1.5           # 以訓練樣本數計的 epoch 數
LR           = 2e-3
WEIGHT_DECAY = 1e-4
MAX_TURN     = 250           # 推論只看前 250 手
INFER_GAMES_PER_CHUNK = 20000
INFER_BATCH  = 4096
SMOKE_TEST   = False         # True：只用很少資料快速檢查流程
SEED         = 2026
# ============================================================================

import os, glob, time, datetime, math, json, gc
import numpy as np
import pandas as pd
import numba as nb
from numba import njit, prange

os.makedirs(WORK_DIR, exist_ok=True)
LOG = open(os.path.join(WORK_DIR, "nn_job.log"), "a", encoding="utf-8")


def log(*a):
    s = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
R2I = {r: i for i, r in enumerate(RANKS)}
PASS = 361
BW = 21                     # 19 + 1*2 邊界
HANDI = {
    2: [(15, 3), (3, 15)], 3: [(15, 3), (3, 15), (3, 3)], 4: [(15, 3), (3, 15), (3, 3), (15, 15)],
    5: [(15, 3), (3, 15), (3, 3), (15, 15), (9, 9)],
    6: [(15, 3), (3, 15), (3, 3), (15, 15), (3, 9), (15, 9)],
    7: [(15, 3), (3, 15), (3, 3), (15, 15), (3, 9), (15, 9), (9, 9)],
    8: [(15, 3), (3, 15), (3, 3), (15, 15), (3, 9), (15, 9), (9, 3), (9, 15)],
    9: [(x, y) for x in (3, 9, 15) for y in (3, 9, 15)],
}
HANDI_ARR = np.full((10, 9), -1, np.int32)
for h, pl in HANDI.items():
    for k, (x, y) in enumerate(pl):
        HANDI_ARR[h, k] = y * 19 + x


# ----------------------------------------------------------------------------
# SGF 解析
# ----------------------------------------------------------------------------
def parse_sgfs(sgfs):
    import re
    rx = re.compile(r";([BW])\[([a-s]{2})?\]")
    n = len(sgfs)
    offs = np.zeros(n + 1, np.int64)
    hd = np.zeros(n, np.int8)
    P, C = [], []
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
        else:
            mv = rx.findall(body)
            c = np.array([1 if a == "B" else 2 for a, _ in mv], np.int8)
            p = np.array([(ord(q[1]) - 97) * 19 + (ord(q[0]) - 97) if q and q != "tt" else PASS for _, q in mv], np.int16)
        P.append(p)
        C.append(c)
        offs[i + 1] = offs[i] + len(p)
    return np.concatenate(P), np.concatenate(C), offs, hd


# ----------------------------------------------------------------------------
# numba：棋盤重播 + 局面編碼
#   state byte：0 空、1/2/3 = 下棋方的子（氣 1/2/3+）、4/5/6 = 對方的子（氣 1/2/3+）
# ----------------------------------------------------------------------------
@njit
def _flood(board, p, ms, st, stack, gl):
    """標記 p 所在棋塊，回傳氣數；gl 收集棋塊的點"""
    col = board[p]
    st[0] += 1
    s = st[0]
    top = 0
    stack[top] = p
    top += 1
    ms[p] = s
    ng = 0
    nl = 0
    while top > 0:
        top -= 1
        q = stack[top]
        gl[ng] = q
        ng += 1
        for d in (-1, 1, -BW, BW):
            r = q + d
            v = board[r]
            if v == 0:
                if ms[r] != -s:
                    ms[r] = -s
                    nl += 1
            elif v == col and ms[r] != s:
                ms[r] = s
                stack[top] = r
                top += 1
    return nl, ng


@njit
def _play(board, p, c, ms, st, stack, gl):
    o = 3 - c
    board[p] = c
    for d in (-1, 1, -BW, BW):
        q = p + d
        if board[q] == o:
            nl, ng = _flood(board, q, ms, st, stack, gl)
            if nl == 0:
                for k in range(ng):
                    board[gl[k]] = 0
    nl, ng = _flood(board, p, ms, st, stack, gl)
    if nl == 0:
        for k in range(ng):
            board[gl[k]] = 0


@njit
def _emit(board, c, ms, st, stack, gl, libmap, out_row):
    # 先算每個子的氣
    for q in range(BW * BW):
        libmap[q] = 0
    for y in range(19):
        for x in range(19):
            q = (y + 1) * BW + x + 1
            if board[q] in (1, 2) and libmap[q] == 0:
                nl, ng = _flood(board, q, ms, st, stack, gl)
                v = nl if nl < 3 else 3
                if v < 1:
                    v = 1
                for k in range(ng):
                    libmap[gl[k]] = v
    for y in range(19):
        for x in range(19):
            q = (y + 1) * BW + x + 1
            b = board[q]
            if b == 0:
                out_row[y * 19 + x] = 0
            elif b == c:
                out_row[y * 19 + x] = libmap[q]
            else:
                out_row[y * 19 + x] = 3 + libmap[q]


@njit(parallel=True)
def encode(pts, cols, offs, hd, tcol, sel_offs, sel_turn, states, lasts, metas, handi):
    """sel_turn[sel_offs[g]:sel_offs[g+1]]：該盤要輸出的 turn（遞增）。
    metas: (N, 6) = 遊戲序號, turn, 是否目標玩家, 下棋方是否黑, 讓子, 實際落子"""
    ng = len(offs) - 1
    for g in prange(ng):
        board = np.full(BW * BW, 3, np.int8)
        for y in range(19):
            for x in range(19):
                board[(y + 1) * BW + x + 1] = 0
        h = hd[g]
        if h >= 2:
            for k in range(9):
                v = handi[min(h, 9), k]
                if v >= 0:
                    board[(v // 19 + 1) * BW + v % 19 + 1] = 1
        ms = np.zeros(BW * BW, np.int32)
        st = np.zeros(1, np.int32)
        stack = np.zeros(BW * BW, np.int32)
        gl = np.zeros(BW * BW, np.int32)
        libmap = np.zeros(BW * BW, np.int8)
        si = sel_offs[g]
        se = sel_offs[g + 1]
        o0 = offs[g]
        n = offs[g + 1] - o0
        for t in range(n):
            if si >= se:
                break
            m = o0 + t
            c = cols[m]
            if sel_turn[si] == t:
                _emit(board, c, ms, st, stack, gl, libmap, states[si])
                for k in range(4):
                    lasts[si, k] = pts[m - 1 - k] if t - 1 - k >= 0 else -1
                metas[si, 0] = g
                metas[si, 1] = t
                metas[si, 2] = 1 if c == tcol[g] else 0
                metas[si, 3] = 1 if c == 1 else 0
                metas[si, 4] = h
                metas[si, 5] = pts[m]
                si += 1
            p = pts[m]
            if p != PASS:
                q = (p // 19 + 1) * BW + p % 19 + 1
                if board[q] != 0:
                    board[q] = 0
                _play(board, q, c, ms, st, stack, gl)


def select_turns(pts, cols, offs, tcol, mode, rng=None, k=SAMPLES_PER_GAME):
    """mode='train'：每盤目標玩家隨機 k 手；mode='all'：每盤前 MAX_TURN 手全部（非 pass）"""
    ng = len(offs) - 1
    sel = []
    so = np.zeros(ng + 1, np.int64)
    for g in range(ng):
        a, b = offs[g], offs[g + 1]
        t = np.arange(b - a)
        ok = pts[a:b] != PASS
        if mode == "train":
            ok &= cols[a:b] == tcol[g]
            cand = t[ok]
            if len(cand) > k:
                cand = np.sort(rng.choice(cand, k, replace=False))
        else:
            cand = t[ok & (t < MAX_TURN)]
        sel.append(cand)
        so[g + 1] = so[g] + len(cand)
    return so, (np.concatenate(sel).astype(np.int32) if sel else np.zeros(0, np.int32))


def encode_games(sgfs, tcolors, mode, rng=None):
    pts, cols, offs, hd = parse_sgfs(sgfs)
    tcol = np.where(np.asarray(tcolors) == "B", 1, 2).astype(np.int8)
    so, st = select_turns(pts, cols, offs, tcol, mode, rng)
    N = len(st)
    states = np.zeros((N, 361), np.uint8)
    lasts = np.zeros((N, 4), np.int16)
    metas = np.zeros((N, 6), np.int32)
    encode(pts, cols, offs, hd, tcol, so, st, states, lasts, metas, HANDI_ARR)
    return states, lasts, metas


# ----------------------------------------------------------------------------
# 網路
# ----------------------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _sym_perms():
    idx = np.arange(361).reshape(19, 19)
    perms = []
    for k in range(4):
        a = np.rot90(idx, k)
        perms.append(a.reshape(-1).copy())
        perms.append(np.fliplr(a).reshape(-1).copy())
    P = np.stack(perms)                       # new[p] = old[P[s, p]]
    inv = np.zeros_like(P)
    for s in range(8):
        inv[s, P[s]] = np.arange(361)         # old 位置 → new 位置
    return torch.tensor(P, dtype=torch.long), torch.tensor(inv, dtype=torch.long)


SYM_P, SYM_INV = _sym_perms()


def build_input(states, lasts, metas, sym=None):
    """states (B,361) uint8；lasts (B,4) int16；metas (B,6) → (B,15,19,19) float"""
    B = states.shape[0]
    s = states.long()
    x = F.one_hot(s, 7).float()                               # (B,361,7)
    L = torch.zeros(B, 4, 362, device=states.device)
    li = lasts.long().clone()
    li[li < 0] = 361
    li[li > 361] = 361
    L.scatter_(2, li.unsqueeze(2), 1.0)
    L = L[:, :, :361]                                          # (B,4,361)
    if sym is not None:
        P = SYM_P.to(states.device)[sym]                       # (B,361)
        x = torch.gather(x, 1, P.unsqueeze(2).expand(-1, -1, 7))
        L = torch.gather(L, 2, P.unsqueeze(1).expand(-1, 4, -1))
    x = x.permute(0, 2, 1)                                     # (B,7,361)
    m = metas.float()
    const = torch.stack([m[:, 3], m[:, 4] / 9.0, torch.clamp(m[:, 1] / 300.0, 0, 1.5),
                         torch.ones(B, device=states.device)], 1)  # (B,4)
    const = const.unsqueeze(2).expand(-1, -1, 361)
    inp = torch.cat([x, L, const], 1)                          # (B,15,361)
    return inp.view(B, 15, 19, 19)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(x + y)


class RankPolicyNet(nn.Module):
    def __init__(self, c=CHANNELS, b=BLOCKS):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(15, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.blocks = nn.Sequential(*[Block(c) for _ in range(b)])
        # 全域資訊（整盤局勢）加到每個點
        self.gfc = nn.Linear(c, c)
        self.head = nn.Conv2d(c, 10, 1)

    def forward(self, x):
        h = self.blocks(self.stem(x))
        g = self.gfc(h.mean((2, 3)))
        h = F.relu(h + g[:, :, None, None])
        return self.head(h).flatten(2)                           # (B,10,361)


def masked_logp(logits, states):
    """非空點不可下 → -inf；回傳 log_softmax (B,10,361)"""
    occ = (states > 0).unsqueeze(1)
    logits = logits.float().masked_fill(occ, -1e4)
    return F.log_softmax(logits, -1)


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
t_start = time.time()
torch.manual_seed(SEED)
z = np.load(os.path.join(V1_WORK_DIR, "train_features.npz"), allow_pickle=True)
GFOLD = z["gfold"].astype(np.int32)
del z
FILES = sorted(glob.glob(os.path.join(TRAIN_DIR, "train_*.csv")))
FILE_ORDER = [os.path.basename(f)[6:-4] for f in FILES]
assert len(FILES) == 10
log(f"v{VERSION} 開始  裝置 {DEV}  {torch.cuda.get_device_name(0) if DEV.type == 'cuda' else ''}")

# ---- 階段 1：抽訓練局面（逐檔存檔）----
rng = np.random.RandomState(SEED)
for fi, f in enumerate(FILES):
    fn = os.path.join(WORK_DIR, f"samples_{FILE_ORDER[fi]}.npz")
    if os.path.exists(fn):
        rng.randint(0, 2**31 - 1)            # 保持亂數序列一致
        continue
    rs = np.random.RandomState(rng.randint(0, 2**31 - 1))
    d = pd.read_csv(f, usecols=["color", "sgf_content"], dtype=str)
    if SMOKE_TEST:
        d = d.iloc[:2000]
    st, la, me = encode_games(d.sgf_content.tolist(), d.color.values, "train", rs)
    gglob = fi * 100000 + me[:, 0]
    np.savez(fn, states=st, lasts=la, metas=me, rank=np.full(len(st), R2I[FILE_ORDER[fi]], np.int8),
             fold=GFOLD[gglob].astype(np.int8))
    log("抽樣", os.path.basename(f), len(st), "手")
    del d, st, la, me
    gc.collect()
parts = {k: [] for k in ("states", "lasts", "metas", "rank", "fold")}
for r in FILE_ORDER:
    with np.load(os.path.join(WORK_DIR, f"samples_{r}.npz")) as D:
        for k in parts:
            parts[k].append(D[k])
STATES = np.concatenate(parts["states"]); parts["states"] = None
LASTS = np.concatenate(parts["lasts"]); METAS = np.concatenate(parts["metas"])
RANKY = np.concatenate(parts["rank"]); FOLDY = np.concatenate(parts["fold"])
del parts
gc.collect()
log("訓練局面", STATES.shape)


# ---- 階段 2：每折訓練一個網路 ----
def train_fold(k):
    fn = os.path.join(WORK_DIR, f"net_fold{k}.pt")
    if os.path.exists(fn):
        return
    tr = np.where(FOLDY != k)[0]
    va = np.where(FOLDY == k)[0]
    rng = np.random.RandomState(SEED + k)
    va = rng.choice(va, min(len(va), 50000), replace=False)
    net = RankPolicyNet().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps = int(len(tr) * EPOCHS / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV.type == "cuda")
    t0 = time.time()

    def batch(ix):
        return (torch.from_numpy(STATES[ix]).to(DEV, non_blocking=True),
                torch.from_numpy(LASTS[ix]).to(DEV, non_blocking=True),
                torch.from_numpy(METAS[ix]).to(DEV, non_blocking=True),
                torch.from_numpy(RANKY[ix].astype(np.int64)).to(DEV, non_blocking=True))

    def evaluate():
        net.eval()
        tot, top1, n, rk = 0.0, 0.0, 0, 0.0
        with torch.no_grad(), torch.autocast(DEV.type, enabled=DEV.type == "cuda"):
            for i in range(0, len(va), 4096):
                s, l, m, r = batch(va[i:i + 4096])
                lp = masked_logp(net(build_input(s, l, m)), s)          # (B,10,361)
                tgt = m[:, 5].long()
                lpt = lp.gather(2, tgt.view(-1, 1, 1).expand(-1, 10, 1)).squeeze(2)   # (B,10)
                own = lpt.gather(1, r.view(-1, 1)).squeeze(1)
                tot += -own.sum().item()
                top1 += (lp.gather(1, r.view(-1, 1, 1).expand(-1, 1, 361)).squeeze(1).argmax(1) == tgt).sum().item()
                rk += (lpt.argmax(1) == r).sum().item()
                n += len(r)
        net.train()
        return tot / n, top1 / n, rk / n

    for step in range(steps):
        ix = rng.randint(0, len(tr), BATCH)
        s, l, m, r = batch(tr[ix])
        sym = torch.randint(0, 8, (len(ix),), device=DEV)
        tgt = m[:, 5].long()
        tgt_s = SYM_INV.to(DEV)[sym, tgt]
        with torch.autocast(DEV.type, enabled=DEV.type == "cuda"):
            x = build_input(s, l, m, sym)
            logits = net(x)                                             # (B,10,361)
        s_sym = torch.gather(s.long(), 1, SYM_P.to(DEV)[sym])
        lp = masked_logp(logits, s_sym)
        lpr = lp.gather(1, r.view(-1, 1, 1).expand(-1, 1, 361)).squeeze(1)  # (B,361)
        loss = F.nll_loss(lpr, tgt_s)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 1000 == 0 or step == steps - 1:
            msg = f"[fold{k}] step {step}/{steps} loss {loss.item():.3f}  {(step + 1) * BATCH / (time.time() - t0):,.0f} 樣本/秒"
            if step % 5000 == 0 or step == steps - 1:
                nll, t1, rk = evaluate()
                msg += f"  | 驗證 nll {nll:.3f} top1 {t1:.3f} 單手猜棋力 {rk:.3f}"
            log(msg)
    torch.save(net.state_dict(), fn)
    log(f"[fold{k}] 完成 {(time.time() - t0) / 60:.1f} 分")


for k in range(N_FOLDS):
    train_fold(k)
del STATES, LASTS, METAS, RANKY, FOLDY
gc.collect()


# ---- 階段 3：逐手推論 → 每盤特徵 ----
# 每盤存 SUM (8,10) 與 CNT (8)：槽位 0 目標全盤、1 對手全盤、2/3/4 目標 佈局<50/中盤50-150/後盤>=150、5/6/7 對手同
def load_nets(ks):
    nets = []
    for k in ks:
        net = RankPolicyNet().to(DEV)
        net.load_state_dict(torch.load(os.path.join(WORK_DIR, f"net_fold{k}.pt"), map_location=DEV, weights_only=True))
        net.eval()
        nets.append(net)
    return nets


def infer_features(sgfs, tcolors, nets_for_game):
    """nets_for_game: list of (net, game_mask)；回傳 SUM (ng,8,10) float32, CNT (ng,8) int32"""
    ng = len(sgfs)
    SUM = np.zeros((ng, 8, 10))
    CNT = np.zeros((ng, 8))
    for c0 in range(0, ng, INFER_GAMES_PER_CHUNK):
        c1 = min(ng, c0 + INFER_GAMES_PER_CHUNK)
        st, la, me = encode_games(sgfs[c0:c1], tcolors[c0:c1], "all")
        gl = me[:, 0] + c0
        for net, gmask in nets_for_game:
            sel = np.where(gmask[gl])[0]
            for i in range(0, len(sel), INFER_BATCH):
                ix = sel[i:i + INFER_BATCH]
                s = torch.from_numpy(st[ix]).to(DEV)
                l = torch.from_numpy(la[ix]).to(DEV)
                m = torch.from_numpy(me[ix]).to(DEV)
                with torch.no_grad(), torch.autocast(DEV.type, enabled=DEV.type == "cuda"):
                    lp = masked_logp(net(build_input(s, l, m)), s)
                    v = lp.gather(2, m[:, 5].long().view(-1, 1, 1).expand(-1, 10, 1)).squeeze(2).float().cpu().numpy()
                mm = me[ix]
                g = gl[ix]
                is_t = mm[:, 2] == 1
                t = mm[:, 1]
                ph = np.where(t < 50, 0, np.where(t < 150, 1, 2))
                s_all = np.where(is_t, 0, 1)
                s_ph = np.where(is_t, 2, 5) + ph
                np.add.at(SUM, (g, s_all), v)
                np.add.at(CNT, (g, s_all), 1.0)
                np.add.at(SUM, (g, s_ph), v)
                np.add.at(CNT, (g, s_ph), 1.0)
        log(f"  推論 {c1}/{ng} 盤  {len(st):,} 手")
    return SUM.astype(np.float32), CNT.astype(np.int32)


test_fn = os.path.join(WORK_DIR, "nn_features_test.npz")
if not os.path.exists(test_fn):
    sg, cl = [], []
    for fn in ("rank_prediction_test_public.csv", "rank_prediction_test_private.csv"):
        q = pd.read_csv(os.path.join(TEST_DIR, fn), dtype=str, keep_default_na=False)
        for i in range(len(q)):
            for j in range(1, int(q.loc[i, "num_games"]) + 1):
                sg.append(q.loc[i, f"sgf_{j}"])
                cl.append(q.loc[i, f"color_{j}"])
    nets = load_nets(range(N_FOLDS))
    out = {}
    for k in range(N_FOLDS):                 # 每個網路各算一份
        S_, C_ = infer_features(sg, np.array(cl), [(nets[k], np.ones(len(sg), bool))])
        out[f"SUM{k}"] = S_
        out[f"CNT{k}"] = C_
    np.savez(test_fn, **out)
    del nets
    log("測試集特徵完成")

for fi, f in enumerate(FILES):
    out = os.path.join(WORK_DIR, f"nn_features_train_{FILE_ORDER[fi]}.npz")
    if os.path.exists(out):
        continue
    d = pd.read_csv(f, usecols=["color", "sgf_content"], dtype=str)
    if SMOKE_TEST:
        d = d.iloc[:2000]
    gf = GFOLD[fi * 100000: fi * 100000 + len(d)]
    nets = load_nets(range(N_FOLDS))
    S_, C_ = infer_features(d.sgf_content.tolist(), d.color.values, [(nets[k], gf == k) for k in range(N_FOLDS)])
    np.savez(out, SUM=S_, CNT=C_)
    del nets, d
    gc.collect()
    log("訓練特徵完成", os.path.basename(f))
log("全部完成，耗時 %.1f 小時" % ((time.time() - t_start) / 3600))
