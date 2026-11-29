# SE（strength estimator）特徵共用函式：numba 棋盤重播 + MiniZero 18 頻道輸入
import re
import numpy as np
from numba import njit

MV_RE = re.compile(r";([BW])\[([a-s]{0,2})\]")
HANDI = {2: [(15, 3), (3, 15)], 3: [(15, 3), (3, 15), (3, 3)], 4: [(15, 3), (3, 15), (3, 3), (15, 15)],
         5: [(15, 3), (3, 15), (3, 3), (15, 15), (9, 9)], 6: [(15, 3), (3, 15), (3, 3), (15, 15), (3, 9), (15, 9)],
         7: [(15, 3), (3, 15), (3, 3), (15, 15), (3, 9), (15, 9), (9, 9)],
         8: [(15, 3), (3, 15), (3, 3), (15, 15), (3, 9), (15, 9), (9, 3), (9, 15)],
         9: [(x, y) for x in (3, 9, 15) for y in (3, 9, 15)]}


def parse(sgf):
    m = re.search(r"HD\[(\d+)\]", sgf)
    hd = int(m.group(1)) if m else 0
    cols, locs = [], []
    for c, s in MV_RE.findall(sgf):
        cols.append(1 if c == "B" else 2)
        locs.append((ord(s[1]) - 97) * 19 + (ord(s[0]) - 97) if len(s) == 2 else -1)
    hs = [y * 19 + x for x, y in HANDI.get(hd, HANDI[9])] if hd >= 2 else []
    return np.array(cols, np.int8), np.array(locs, np.int16), np.array(hs, np.int16)


@njit(cache=True)
def _remove_if_dead(b, start, col, stack, seen, stamp):
    # flood fill group at start; if no liberty → remove; return removed count
    n = 0
    stack[0] = start
    sp = 1
    seen[start] = stamp
    grp_n = 0
    grp = np.empty(361, np.int16)
    lib = False
    while sp > 0:
        sp -= 1
        p = stack[sp]
        grp[grp_n] = p
        grp_n += 1
        r = p // 19
        c = p % 19
        for k in range(4):
            if k == 0:
                if r == 0: continue
                q = p - 19
            elif k == 1:
                if r == 18: continue
                q = p + 19
            elif k == 2:
                if c == 0: continue
                q = p - 1
            else:
                if c == 18: continue
                q = p + 1
            v = b[q]
            if v == 0:
                lib = True
            elif v == col and seen[q] != stamp:
                seen[q] = stamp
                stack[sp] = q
                sp += 1
    if lib:
        return 0
    for i in range(grp_n):
        b[grp[i]] = 0
    return grp_n


@njit(cache=True)
def replay(cols, locs, hs):
    """回傳 boards[n+1, 361]（每手下完之後的盤面，0 空 1 黑 2 白），boards[0] = 開局（含讓子）"""
    n = len(cols)
    out = np.zeros((n + 1, 361), np.int8)
    b = np.zeros(361, np.int8)
    for i in range(len(hs)):
        b[hs[i]] = 1
    out[0] = b
    stack = np.empty(400, np.int16)
    seen = np.zeros(361, np.int32)
    stamp = 0
    for t in range(n):
        p = locs[t]
        col = cols[t]
        if p >= 0 and b[p] == 0:
            b[p] = col
            opp = 3 - col
            r = p // 19
            c = p % 19
            for k in range(4):
                if k == 0:
                    if r == 0: continue
                    q = p - 19
                elif k == 1:
                    if r == 18: continue
                    q = p + 19
                elif k == 2:
                    if c == 0: continue
                    q = p - 1
                else:
                    if c == 18: continue
                    q = p + 1
                if b[q] == opp:
                    stamp += 1
                    _remove_if_dead(b, q, opp, stack, seen, stamp)
            stamp += 1
            _remove_if_dead(b, p, col, stack, seen, stamp)   # 自殺（多子自殺合法）
        out[t + 1] = b
    return out


def se_inputs(boards, cols, sel):
    """sel：要評分的手 index t（0 起）；輸入 = 第 t 手下完後的局面（輪到對方），8 手歷史，own = 下一個要下的人
    回傳 uint8 [len(sel), 18, 19, 19]"""
    X = np.zeros((len(sel), 18, 361), np.uint8)
    for i, t in enumerate(sel):
        pos = t + 1                      # 已下 pos 手
        nxt = 3 - cols[t]                # 下一手的人
        opp = cols[t]
        for h in range(8):
            j = pos - h
            if j < 0:
                break
            bd = boards[j]
            X[i, 2 * h] = bd == nxt
            X[i, 2 * h + 1] = bd == opp
        X[i, 16 if nxt == 1 else 17] = 1
    return X.reshape(len(sel), 18, 19, 19)
