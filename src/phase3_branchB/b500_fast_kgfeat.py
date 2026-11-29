"""Fast Numba @njit KataGo version=14 feature extractor & GPU bit/D4/model helpers."""

import os
import sys
import math
import datetime
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import numba as nb
import torch
from torch.amp import autocast

MODE_ZERO_14_19 = 0
MODE_APPROX_14_19 = 1

MODE_NAME_TO_ID = {
    "zero_14_19": MODE_ZERO_14_19,
    "approx_14_19": MODE_APPROX_14_19,
}

BOARD_SIZE = 19
NUM_CELLS = 361
PASS_POS = 361
NUM_ACTIONS = 362
STRIDE = 21
ARR_SIZE = 441  # 21 * 21 with wall border

EMPTY = 0
BLACK = 1
WHITE = 2
WALL = 3

NUM_BINARY_PLANES = 22
NUM_GLOBAL_FEATURES = 19
BYTEDATA_LEN = (NUM_BINARY_PLANES * NUM_CELLS + 7) // 8  # 993 bytes

ADJ = np.array([-STRIDE, -1, 1, STRIDE], dtype=np.int32)

POS_TO_LOC = np.empty(NUM_CELLS, dtype=np.int32)
LOC_TO_POS = np.full(ARR_SIZE, -1, dtype=np.int32)
for _y in range(BOARD_SIZE):
    for _x in range(BOARD_SIZE):
        _p = _y * BOARD_SIZE + _x
        _l = (_y + 1) * STRIDE + (_x + 1)
        POS_TO_LOC[_p] = _l
        LOC_TO_POS[_l] = _p

BASE_WALL_BOARD = np.full(ARR_SIZE, WALL, dtype=np.uint8)
for _p in range(NUM_CELLS):
    BASE_WALL_BOARD[POS_TO_LOC[_p]] = EMPTY

BIT_BYTE_IDX = np.array([(k // 8) for k in range(NUM_BINARY_PLANES * NUM_CELLS)], dtype=np.int32)
BIT_SHIFT = np.array([(7 - (k % 8)) for k in range(NUM_BINARY_PLANES * NUM_CELLS)], dtype=np.uint8)

# Precompute D4 action permutation map: D4_POS_PERM[sym, old_pos] -> new_pos (0..361)
def _build_d4_pos_perm():
    perm = np.zeros((8, NUM_ACTIONS), dtype=np.int64)
    grid = np.arange(NUM_CELLS, dtype=np.int64).reshape(BOARD_SIZE, BOARD_SIZE)
    for s in range(8):
        k_rot = s & 3
        do_flip = (s >> 2) & 1
        g = np.rot90(grid, k=k_rot)
        if do_flip:
            g = np.fliplr(g)
        flat = g.reshape(-1)
        for new_p in range(NUM_CELLS):
            old_p = int(flat[new_p])
            perm[s, old_p] = new_p
        perm[s, PASS_POS] = PASS_POS
    return perm


D4_POS_PERM = _build_d4_pos_perm()


def parse_sgf_moves_fast(sgf: str):
    """Parse anonymized single-line Fox SGF into (hd, setup_pla, setup_pos, move_pla, move_pos)."""
    hd = 0
    for tag in ("HD[", "HA["):
        idx = sgf.find(tag)
        if idx != -1:
            j = idx + 3
            end = sgf.find("]", j)
            if end != -1:
                val = sgf[j:end].strip()
                if val:
                    try:
                        hd = int(float(val))
                    except ValueError:
                        hd = 0
            break

    setup_pla = []
    setup_pos = []
    move_pla = []
    move_pos = []

    n = len(sgf)
    i = 0
    while i < n:
        ch = sgf[i]
        if ch == ";":
            i += 1
            while i < n and sgf[i] <= " ":
                i += 1
            if i + 1 < n and sgf[i] in ("B", "W") and sgf[i + 1] == "[":
                pla = BLACK if sgf[i] == "B" else WHITE
                i += 2
                end = sgf.find("]", i)
                if end == -1:
                    break
                coord = sgf[i:end]
                i = end + 1
                if len(coord) == 2:
                    x = ord(coord[0]) - 97
                    y = ord(coord[1]) - 97
                    if 0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE:
                        pos = y * BOARD_SIZE + x
                    else:
                        pos = PASS_POS
                else:
                    pos = PASS_POS
                move_pla.append(pla)
                move_pos.append(pos)
                continue
        elif i + 2 < n and sgf[i] == "A" and sgf[i + 1] in ("B", "W") and sgf[i + 2] == "[":
            pla = BLACK if sgf[i + 1] == "B" else WHITE
            i += 2
            while i < n and sgf[i] == "[":
                i += 1
                end = sgf.find("]", i)
                if end == -1:
                    break
                coord = sgf[i:end]
                i = end + 1
                if len(coord) == 2:
                    x = ord(coord[0]) - 97
                    y = ord(coord[1]) - 97
                    if 0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE:
                        setup_pla.append(pla)
                        setup_pos.append(y * BOARD_SIZE + x)
            continue
        i += 1

    return (
        hd,
        np.asarray(setup_pla, dtype=np.int8),
        np.asarray(setup_pos, dtype=np.int16),
        np.asarray(move_pla, dtype=np.int8),
        np.asarray(move_pos, dtype=np.int16),
    )


@nb.njit(cache=True)
def _chain_has_liberty(board, nxt, loc, adj):
    cur = loc
    while True:
        for d in range(4):
            if board[cur + adj[d]] == EMPTY:
                return True
        cur = nxt[cur]
        if cur == loc:
            break
    return False


@nb.njit(cache=True)
def _remove_chain(board, head, nxt, stones, libs, loc):
    h = head[loc]
    cnt = stones[h]
    cur = loc
    while True:
        nx = nxt[cur]
        board[cur] = EMPTY
        head[cur] = 0
        nxt[cur] = 0
        cur = nx
        if cur == loc:
            break
    stones[h] = 0
    libs[h] = 0
    return cnt


@nb.njit(cache=True)
def _merge_chains(head, nxt, stones, h1, h2):
    if h1 == h2:
        return h1
    if stones[h1] < stones[h2]:
        tmp = h1
        h1 = h2
        h2 = tmp
    cur = h2
    while True:
        head[cur] = h1
        cur = nxt[cur]
        if cur == h2:
            break
    n1 = nxt[h1]
    n2 = nxt[h2]
    nxt[h1] = n2
    nxt[h2] = n1
    stones[h1] += stones[h2]
    stones[h2] = 0
    return h1


@nb.njit(cache=True)
def _play_stone_on_board(board, head, nxt, stones, libs, loc, pla, adj):
    opp = 3 - pla
    board[loc] = pla
    head[loc] = loc
    nxt[loc] = loc
    stones[loc] = 1

    h_loc = loc
    for d in range(4):
        nb_loc = loc + adj[d]
        if board[nb_loc] == pla:
            h_nb = head[nb_loc]
            if h_nb != h_loc:
                h_loc = _merge_chains(head, nxt, stones, h_loc, h_nb)

    opp_stones_captured = 0
    cap_loc = -1
    for d in range(4):
        nb_loc = loc + adj[d]
        if board[nb_loc] == opp:
            h_opp = head[nb_loc]
            if not _chain_has_liberty(board, nxt, nb_loc, adj):
                cap_loc = nb_loc
                opp_stones_captured += _remove_chain(board, head, nxt, stones, libs, nb_loc)

    if board[loc] == pla and not _chain_has_liberty(board, nxt, loc, adj):
        _remove_chain(board, head, nxt, stones, libs, loc)

    simple_ko_loc = -1
    if opp_stones_captured == 1 and board[loc] == pla and stones[head[loc]] == 1:
        lib_cnt = 0
        for d in range(4):
            if board[loc + adj[d]] == EMPTY:
                lib_cnt += 1
        if lib_cnt == 1:
            simple_ko_loc = cap_loc

    return simple_ko_loc


@nb.njit(cache=True)
def _recompute_all_chain_libs(board, head, nxt, libs, pos_to_loc, adj, lib_stamp, stamp_id):
    for p in range(NUM_CELLS):
        loc = pos_to_loc[p]
        if board[loc] != EMPTY and head[loc] == loc:
            stamp_id += 1
            cnt = 0
            cur = loc
            while True:
                for d in range(4):
                    nb_loc = cur + adj[d]
                    if board[nb_loc] == EMPTY and lib_stamp[nb_loc] != stamp_id:
                        lib_stamp[nb_loc] = stamp_id
                        cnt += 1
                cur = nxt[cur]
                if cur == loc:
                    break
            libs[loc] = cnt
    return stamp_id


@nb.njit(cache=True)
def _compute_empty_bfs_area(board, pos_to_loc, loc_to_pos, adj, pla, vis, queue, area_pla, area_opp):
    opp = 3 - pla
    for p in range(NUM_CELLS):
        loc = pos_to_loc[p]
        b = board[loc]
        if b == pla:
            area_pla[p] = 1
            area_opp[p] = 0
        elif b == opp:
            area_pla[p] = 0
            area_opp[p] = 1
        else:
            area_pla[p] = 0
            area_opp[p] = 0
        vis[loc] = 0

    for p in range(NUM_CELLS):
        loc = pos_to_loc[p]
        if board[loc] == EMPTY and vis[loc] == 0:
            vis[loc] = 1
            qh = 0
            qt = 1
            queue[0] = loc
            touch_pla = False
            touch_opp = False
            while qh < qt:
                cur = queue[qh]
                qh += 1
                for d in range(4):
                    nb = cur + adj[d]
                    nb_val = board[nb]
                    if nb_val == EMPTY:
                        if vis[nb] == 0:
                            vis[nb] = 1
                            queue[qt] = nb
                            qt += 1
                    elif nb_val == pla:
                        touch_pla = True
                    elif nb_val == opp:
                        touch_opp = True
            if touch_pla and not touch_opp:
                for k in range(qt):
                    area_pla[loc_to_pos[queue[k]]] = 1
            elif touch_opp and not touch_pla:
                for k in range(qt):
                    area_opp[loc_to_pos[queue[k]]] = 1


@nb.njit(cache=True)
def _chain_libs_exact_local(brd, start_loc, adj, q, vis_stone, vis_lib, sid_s, sid_l, out_libs):
    """Compute up to 4 liberties of chain containing start_loc on local scratch board."""
    col = brd[start_loc]
    qh = 0
    qt = 1
    q[0] = start_loc
    vis_stone[start_loc] = sid_s
    nlib = 0
    while qh < qt:
        cur = q[qh]
        qh += 1
        for d in range(4):
            nb = cur + adj[d]
            v = brd[nb]
            if v == EMPTY:
                if vis_lib[nb] != sid_l:
                    vis_lib[nb] = sid_l
                    if nlib < 4:
                        out_libs[nlib] = nb
                    nlib += 1
            elif v == col and vis_stone[nb] != sid_s:
                vis_stone[nb] = sid_s
                q[qt] = nb
                qt += 1
    return nlib


@nb.njit(cache=True)
def _play_local_simple(brd, loc, pla, adj, q, vis):
    """Play move on scratch 441-byte board and capture 0-lib enemy groups. Returns (legal, is_ko_cap, ko_loc)."""
    opp = 3 - pla
    brd[loc] = pla
    opp_cap = 0
    cap_loc = -1
    for d in range(4):
        nb = loc + adj[d]
        if brd[nb] == opp:
            # Check if opp group has any liberty
            qh = 0
            qt = 1
            q[0] = nb
            vis[nb] = 1
            has_lib = False
            while qh < qt:
                cur = q[qh]
                qh += 1
                for dd in range(4):
                    nb2 = cur + adj[dd]
                    vv = brd[nb2]
                    if vv == EMPTY:
                        has_lib = True
                    elif vv == opp and vis[nb2] == 0:
                        vis[nb2] = 1
                        q[qt] = nb2
                        qt += 1
            for k in range(qt):
                vis[q[k]] = 0
            if not has_lib:
                for k in range(qt):
                    brd[q[k]] = EMPTY
                opp_cap += qt
                cap_loc = nb

    # Check suicide for pla (if 0 captures and 0 liberties)
    if opp_cap == 0:
        qh = 0
        qt = 1
        q[0] = loc
        vis[loc] = 1
        has_lib = False
        while qh < qt:
            cur = q[qh]
            qh += 1
            for dd in range(4):
                nb2 = cur + adj[dd]
                vv = brd[nb2]
                if vv == EMPTY:
                    has_lib = True
                elif vv == pla and vis[nb2] == 0:
                    vis[nb2] = 1
                    q[qt] = nb2
                    qt += 1
        for k in range(qt):
            vis[q[k]] = 0
        if not has_lib:
            brd[loc] = EMPTY
            return False, -1

    # Simple ko check: single opp stone captured and newly placed stone has 0 own neighbors and 1 lib
    if opp_cap == 1:
        adj_own = 0
        adj_emp = 0
        for d in range(4):
            v = brd[loc + adj[d]]
            if v == pla:
                adj_own += 1
            elif v == EMPTY:
                adj_emp += 1
        if adj_own == 0 and adj_emp == 1:
            return True, cap_loc
    return True, -1


@nb.njit(cache=True)
def _mini_ladder_search(
    base_board,
    target_loc,
    ko_loc,
    defender_first,
    adj,
    brd_stack,
    ko_stack,
    phase_stack,
    move_stack0,
    move_stack1,
    move_idx_stack,
    q,
    vis_s,
    vis_l,
    vis_p,
    sid_counter,
):
    """Iterative depth-bounded ladder checker matching Go ladder chase dynamics cleanly."""
    def_col = base_board[target_loc]
    atk_col = 3 - def_col
    max_depth = 26
    node_budget = 96

    for i in range(ARR_SIZE):
        brd_stack[0, i] = base_board[i]
    ko_stack[0] = ko_loc if not defender_first else -1
    phase_stack[0] = 1 if defender_first else 0  # 1 = defender turn, 0 = attacker turn
    move_idx_stack[0] = -1

    depth = 0
    nodes = 0
    ret_val = False
    tmp_libs = np.empty(4, dtype=np.int32)
    cap_cands = np.empty(4, dtype=np.int32)
    adj_atk = np.empty(32, dtype=np.int32)

    while depth >= 0:
        if move_idx_stack[depth] == -1:
            nodes += 1
            if nodes > node_budget or depth >= max_depth:
                ret_val = False
                depth -= 1
                continue

            cur_brd = brd_stack[depth]
            if cur_brd[target_loc] != def_col:
                ret_val = True
                depth -= 1
                continue

            sid_counter[0] += 1
            sid_counter[1] += 1
            nlib = _chain_libs_exact_local(
                cur_brd, target_loc, adj, q, vis_s, vis_l, sid_counter[0], sid_counter[1], tmp_libs
            )
            is_def = phase_stack[depth] == 1
            if not is_def and nlib <= 1:
                ret_val = True
                depth -= 1
                continue
            if not is_def and nlib >= 3:
                ret_val = False
                depth -= 1
                continue
            if is_def and nlib >= 2:
                ret_val = False
                depth -= 1
                continue
            if is_def and ko_stack[depth] != -1:
                ret_val = False
                depth -= 1
                continue

            if is_def:
                # Defender has 1 liberty at tmp_libs[0], OR capturing adjacent 1-lib attacker stones
                move_stack0[depth] = tmp_libs[0]
                m1 = -1
                n_atk = 0
                qh = 0
                qt = 1
                sid_counter[0] += 1
                ss = sid_counter[0]
                q[0] = target_loc
                vis_s[target_loc] = ss
                while qh < qt:
                    c = q[qh]
                    qh += 1
                    for d in range(4):
                        nb = c + adj[d]
                        v = cur_brd[nb]
                        if v == def_col and vis_s[nb] != ss:
                            vis_s[nb] = ss
                            q[qt] = nb
                            qt += 1
                        elif v == atk_col and n_atk < 32:
                            adj_atk[n_atk] = nb
                            n_atk += 1
                for ak in range(n_atk):
                    nb = adj_atk[ak]
                    sid_counter[0] += 1
                    sid_counter[1] += 1
                    alibs = _chain_libs_exact_local(
                        cur_brd, nb, adj, q, vis_s, vis_l, sid_counter[0], sid_counter[1], cap_cands
                    )
                    if alibs == 1:
                        m1 = cap_cands[0]
                        break
                # If m1 was found, test liberty and counter-capture
                if m1 != -1 and m1 != tmp_libs[0]:
                    move_stack0[depth] = m1
                    move_stack1[depth] = tmp_libs[0]
                    move_idx_stack[depth] = 0
                    num_cands = 2
                else:
                    move_stack1[depth] = -1
                    move_idx_stack[depth] = 0
                    num_cands = 1
            else:
                # Attacker has 2 liberties
                m0 = tmp_libs[0]
                m1 = tmp_libs[1]
                # Quick pruning: if non-adjacent liberties and >2 surrounding empty around both, impossible? No, check moves cleanly
                move_stack0[depth] = m0
                move_stack1[depth] = m1
                move_idx_stack[depth] = 0
                num_cands = 2

            # Try first candidate immediately
            cand = move_stack0[depth]
            move_idx_stack[depth] = 1
            if cand != ko_stack[depth] and depth + 1 <= max_depth:
                for i in range(ARR_SIZE):
                    brd_stack[depth + 1, i] = brd_stack[depth, i]
                pla_m = def_col if is_def else atk_col
                ok, new_ko = _play_local_simple(brd_stack[depth + 1], cand, pla_m, adj, q, vis_p)
                if ok:
                    ko_stack[depth + 1] = new_ko
                    phase_stack[depth + 1] = 0 if is_def else 1
                    move_idx_stack[depth + 1] = -1
                    depth += 1
                    continue
            # If first cand illegal, synthesize failure so we fall through to second candidate
            ret_val = True if is_def else False
        else:
            # Returned from child at depth+1 with ret_val
            is_def = phase_stack[depth] == 1
            if is_def and not ret_val:
                # Defender found an escape move!
                ret_val = False
                depth -= 1
                continue
            if (not is_def) and ret_val:
                # Attacker found a winning move!
                ret_val = True
                depth -= 1
                continue

            # Try second candidate if exists
            idx = move_idx_stack[depth]
            if idx == 1 and move_stack1[depth] != -1:
                cand = move_stack1[depth]
                move_idx_stack[depth] = 2
                if cand != ko_stack[depth] and depth + 1 <= max_depth:
                    for i in range(ARR_SIZE):
                        brd_stack[depth + 1, i] = brd_stack[depth, i]
                    pla_m = def_col if is_def else atk_col
                    ok, new_ko = _play_local_simple(brd_stack[depth + 1], cand, pla_m, adj, q, vis_p)
                    if ok:
                        ko_stack[depth + 1] = new_ko
                        phase_stack[depth + 1] = 0 if is_def else 1
                        move_idx_stack[depth + 1] = -1
                        depth += 1
                        continue
            # No remaining winning/escaping move
            ret_val = True if is_def else False
            depth -= 1

    return ret_val


@nb.njit(cache=True)
def _compute_ladders_approx(
    board,
    head,
    libs,
    pos_to_loc,
    loc_to_pos,
    adj,
    ko_loc,
    opp,
    lad_out,
    work_out,
    brd_stack,
    ko_stack,
    phase_stack,
    move_s0,
    move_s1,
    move_idx_s,
    q,
    vis_s,
    vis_l,
    vis_p,
    sid_counter,
):
    for p in range(NUM_CELLS):
        lad_out[p] = 0
        work_out[p] = 0

    tmp_libs = np.empty(4, dtype=np.int32)
    head_lad = np.zeros(ARR_SIZE, dtype=np.uint8)

    for p in range(NUM_CELLS):
        loc = pos_to_loc[p]
        v = board[loc]
        if v == EMPTY:
            continue
        h = head[loc]
        if h == loc:
            lc = libs[h]
            if lc == 1:
                if _mini_ladder_search(
                    board, loc, ko_loc, True, adj,
                    brd_stack, ko_stack, phase_stack, move_s0, move_s1, move_idx_s,
                    q, vis_s, vis_l, vis_p, sid_counter
                ):
                    head_lad[h] = 1
            elif lc == 2:
                if _mini_ladder_search(
                    board, loc, ko_loc, False, adj,
                    brd_stack, ko_stack, phase_stack, move_s0, move_s1, move_idx_s,
                    q, vis_s, vis_l, vis_p, sid_counter
                ):
                    head_lad[h] = 1
                    if v == opp:
                        sid_counter[0] += 1
                        sid_counter[1] += 1
                        nl = _chain_libs_exact_local(
                            board, loc, adj, q, vis_s, vis_l, sid_counter[0], sid_counter[1], tmp_libs
                        )
                        for k in range(min(nl, 2)):
                            mloc = tmp_libs[k]
                            for i in range(ARR_SIZE):
                                brd_stack[0, i] = board[i]
                            ok, new_ko = _play_local_simple(brd_stack[0], mloc, 3 - opp, adj, q, vis_p)
                            if ok:
                                if _mini_ladder_search(
                                    brd_stack[0], loc, new_ko, True, adj,
                                    brd_stack[1:], ko_stack[1:], phase_stack[1:], move_s0[1:], move_s1[1:], move_idx_s[1:],
                                    q, vis_s, vis_l, vis_p, sid_counter
                                ):
                                    wpos = loc_to_pos[mloc]
                                    if wpos >= 0:
                                        work_out[wpos] = 1

    for p in range(NUM_CELLS):
        loc = pos_to_loc[p]
        if board[loc] != EMPTY and head_lad[head[loc]] == 1:
            lad_out[p] = 1


@nb.njit(cache=True)
def _pack_bit_into_row(packed_row, c, pos):
    k = c * NUM_CELLS + pos
    b_idx = k >> 3
    sh = 7 - (k & 7)
    packed_row[b_idx] = packed_row[b_idx] | (1 << sh)


@nb.njit(cache=True)
def _wave_komi(self_komi):
    # areaIsEven=False for 19x19 -> komiFloor = floor((self_komi - 1.0) / 2.0) * 2.0 + 1.0
    komi_floor = math.floor((self_komi - 1.0) / 2.0) * 2.0 + 1.0
    delta = self_komi - komi_floor
    if delta < 0.0:
        delta = 0.0
    elif delta > 2.0:
        delta = 2.0
    if delta < 0.5:
        return delta
    elif delta < 1.5:
        return 1.0 - delta
    else:
        return delta - 2.0


@nb.njit(nogil=True, cache=True)
def featurize_games_chunk_njit(
    setup_pla,
    setup_pos,
    setup_off,
    move_pla,
    move_pos,
    move_off,
    game_hds,
    game_eval_color,
    game_ids,
    mode,
    pos_to_loc,
    loc_to_pos,
    base_board,
    adj,
    out_bits,
    out_glob,
    out_tgt,
    out_isb,
    out_isown,
    out_turn,
    out_gidx,
    row_write_offsets,
):
    """Featurize a chunk of games directly into preallocated packed uint8 + float16 buffers."""
    board = np.empty(ARR_SIZE, dtype=np.uint8)
    head = np.empty(ARR_SIZE, dtype=np.int16)
    nxt = np.empty(ARR_SIZE, dtype=np.int16)
    stones = np.empty(ARR_SIZE, dtype=np.int16)
    libs = np.empty(ARR_SIZE, dtype=np.int16)
    lib_stamp = np.zeros(ARR_SIZE, dtype=np.int32)
    stamp_id = 0

    vis = np.empty(ARR_SIZE, dtype=np.uint8)
    queue = np.empty(ARR_SIZE, dtype=np.int32)
    area_pla = np.empty(NUM_CELLS, dtype=np.uint8)
    area_opp = np.empty(NUM_CELLS, dtype=np.uint8)

    lad_cur = np.zeros(NUM_CELLS, dtype=np.uint8)
    lad_prev1 = np.zeros(NUM_CELLS, dtype=np.uint8)
    lad_prev2 = np.zeros(NUM_CELLS, dtype=np.uint8)
    work_cur = np.zeros(NUM_CELLS, dtype=np.uint8)
    brd_stack = np.empty((30, ARR_SIZE), dtype=np.uint8)
    ko_stack = np.empty(30, dtype=np.int32)
    phase_stack = np.empty(30, dtype=np.int8)
    move_s0 = np.empty(30, dtype=np.int32)
    move_s1 = np.empty(30, dtype=np.int32)
    move_idx_s = np.empty(30, dtype=np.int8)
    q_lad = np.empty(ARR_SIZE, dtype=np.int32)
    vis_s = np.zeros(ARR_SIZE, dtype=np.int32)
    vis_l = np.zeros(ARR_SIZE, dtype=np.int32)
    vis_p = np.zeros(ARR_SIZE, dtype=np.uint8)
    sid_counter = np.zeros(2, dtype=np.int32)

    n_games = len(game_hds)
    for gi in range(n_games):
        for i in range(ARR_SIZE):
            board[i] = base_board[i]
            head[i] = 0
            nxt[i] = 0
            stones[i] = 0
            libs[i] = 0

        s0 = setup_off[gi]
        s1 = setup_off[gi + 1]
        for si in range(s0, s1):
            sp = setup_pos[si]
            if 0 <= sp < NUM_CELLS:
                _play_stone_on_board(board, head, nxt, stones, libs, pos_to_loc[sp], setup_pla[si], adj)

        simple_ko_loc = -1
        stamp_id = _recompute_all_chain_libs(board, head, nxt, libs, pos_to_loc, adj, lib_stamp, stamp_id)

        for p in range(NUM_CELLS):
            lad_cur[p] = 0
            lad_prev1[p] = 0
            lad_prev2[p] = 0

        hd = game_hds[gi]
        white_komi = 7.5 if hd == 0 else 0.5
        eval_c = game_eval_color[gi]
        gid = game_ids[gi]

        m0 = move_off[gi]
        m1 = move_off[gi + 1]
        n_moves = m1 - m0
        w_base = row_write_offsets[gi]

        for t in range(n_moves):
            pla = move_pla[m0 + t]
            opp = 3 - pla
            mpos = move_pos[m0 + t]
            row_idx = w_base + t
            packed_row = out_bits[row_idx]
            for b in range(BYTEDATA_LEN):
                packed_row[b] = 0
            glob_row = out_glob[row_idx]
            for g in range(NUM_GLOBAL_FEATURES):
                glob_row[g] = 0.0

            # Binary Planes 0..6
            for p in range(NUM_CELLS):
                _pack_bit_into_row(packed_row, 0, p)
                loc = pos_to_loc[p]
                bv = board[loc]
                if bv == pla:
                    _pack_bit_into_row(packed_row, 1, p)
                    lc = libs[head[loc]]
                    if lc == 1:
                        _pack_bit_into_row(packed_row, 3, p)
                    elif lc == 2:
                        _pack_bit_into_row(packed_row, 4, p)
                    elif lc == 3:
                        _pack_bit_into_row(packed_row, 5, p)
                elif bv == opp:
                    _pack_bit_into_row(packed_row, 2, p)
                    lc = libs[head[loc]]
                    if lc == 1:
                        _pack_bit_into_row(packed_row, 3, p)
                    elif lc == 2:
                        _pack_bit_into_row(packed_row, 4, p)
                    elif lc == 3:
                        _pack_bit_into_row(packed_row, 5, p)
                if loc == simple_ko_loc:
                    _pack_bit_into_row(packed_row, 6, p)

            # History Planes 9..13 & Pass Globals 0..4 (strictly chained opponent/player check)
            if t >= 1 and move_pla[m0 + t - 1] == opp:
                hp = move_pos[m0 + t - 1]
                if hp == PASS_POS:
                    glob_row[0] = 1.0
                else:
                    _pack_bit_into_row(packed_row, 9, hp)
                if t >= 2 and move_pla[m0 + t - 2] == pla:
                    hp = move_pos[m0 + t - 2]
                    if hp == PASS_POS:
                        glob_row[1] = 1.0
                    else:
                        _pack_bit_into_row(packed_row, 10, hp)
                    if t >= 3 and move_pla[m0 + t - 3] == opp:
                        hp = move_pos[m0 + t - 3]
                        if hp == PASS_POS:
                            glob_row[2] = 1.0
                        else:
                            _pack_bit_into_row(packed_row, 11, hp)
                        if t >= 4 and move_pla[m0 + t - 4] == pla:
                            hp = move_pos[m0 + t - 4]
                            if hp == PASS_POS:
                                glob_row[3] = 1.0
                            else:
                                _pack_bit_into_row(packed_row, 12, hp)
                            if t >= 5 and move_pla[m0 + t - 5] == opp:
                                hp = move_pos[m0 + t - 5]
                                if hp == PASS_POS:
                                    glob_row[4] = 1.0
                                else:
                                    _pack_bit_into_row(packed_row, 13, hp)

            # Scalar Rule Globals
            self_komi = white_komi if pla == WHITE else -white_komi
            glob_row[5] = self_komi / 20.0
            glob_row[8] = 1.0
            glob_row[18] = _wave_komi(self_komi)

            # Optional Approx Planes 14..19
            if mode == MODE_APPROX_14_19:
                _compute_ladders_approx(
                    board, head, libs, pos_to_loc, loc_to_pos, adj, simple_ko_loc, opp,
                    lad_cur, work_cur,
                    brd_stack, ko_stack, phase_stack, move_s0, move_s1, move_idx_s,
                    q_lad, vis_s, vis_l, vis_p, sid_counter,
                )
                _compute_empty_bfs_area(board, pos_to_loc, loc_to_pos, adj, pla, vis, queue, area_pla, area_opp)
                for p in range(NUM_CELLS):
                    if lad_cur[p] != 0:
                        _pack_bit_into_row(packed_row, 14, p)
                    v15 = lad_cur[p] if t == 0 else lad_prev1[p]
                    if v15 != 0:
                        _pack_bit_into_row(packed_row, 15, p)
                    v16 = lad_cur[p] if t == 0 else (lad_prev1[p] if t == 1 else lad_prev2[p])
                    if v16 != 0:
                        _pack_bit_into_row(packed_row, 16, p)
                    if work_cur[p] != 0:
                        _pack_bit_into_row(packed_row, 17, p)
                    if area_pla[p] != 0:
                        _pack_bit_into_row(packed_row, 18, p)
                    if area_opp[p] != 0:
                        _pack_bit_into_row(packed_row, 19, p)
                for p in range(NUM_CELLS):
                    lad_prev2[p] = lad_prev1[p]
                    lad_prev1[p] = lad_cur[p]

            out_tgt[row_idx] = mpos
            out_isb[row_idx] = 1 if pla == BLACK else 0
            out_isown[row_idx] = 1 if pla == eval_c else 0
            out_turn[row_idx] = t
            out_gidx[row_idx] = gid

            # Advance board state for move t
            if mpos != PASS_POS and 0 <= mpos < NUM_CELLS:
                mloc = pos_to_loc[mpos]
                if board[mloc] == EMPTY:
                    simple_ko_loc = _play_stone_on_board(board, head, nxt, stones, libs, mloc, pla, adj)
                    stamp_id = _recompute_all_chain_libs(
                        board, head, nxt, libs, pos_to_loc, adj, lib_stamp, stamp_id
                    )
                else:
                    simple_ko_loc = -1
            else:
                simple_ko_loc = -1


def featurize_games_fast(sgfs, eval_colors, mode=MODE_ZERO_14_19, num_threads=12, sample_per_game=0, seed=42):
    """Parse and featurize a list of SGF strings in parallel into packed arrays + metadata.

    If sample_per_game > 0, extracts all positions per game in Numba chunk then subsamples cleanly
    (or returns full positions when sample_per_game == 0).
    """
    n_games = len(sgfs)
    setup_pla_list = []
    setup_pos_list = []
    setup_off = np.zeros(n_games + 1, dtype=np.int64)
    move_pla_list = []
    move_pos_list = []
    move_off = np.zeros(n_games + 1, dtype=np.int64)
    game_hds = np.zeros(n_games, dtype=np.int32)
    game_eval_c = np.zeros(n_games, dtype=np.int8)

    for gi, (sgf, col) in enumerate(zip(sgfs, eval_colors)):
        hd, sp, spos, mp, mpos = parse_sgf_moves_fast(sgf)
        game_hds[gi] = hd
        game_eval_c[gi] = BLACK if str(col).upper().startswith("B") else WHITE
        if len(sp) > 0:
            setup_pla_list.append(sp)
            setup_pos_list.append(spos)
        setup_off[gi + 1] = setup_off[gi] + len(sp)
        if len(mp) > 0:
            move_pla_list.append(mp)
            move_pos_list.append(mpos)
        move_off[gi + 1] = move_off[gi] + len(mp)

    setup_pla = np.concatenate(setup_pla_list) if setup_pla_list else np.zeros(0, dtype=np.int8)
    setup_pos = np.concatenate(setup_pos_list) if setup_pos_list else np.zeros(0, dtype=np.int16)
    move_pla = np.concatenate(move_pla_list) if move_pla_list else np.zeros(0, dtype=np.int8)
    move_pos = np.concatenate(move_pos_list) if move_pos_list else np.zeros(0, dtype=np.int16)

    total_moves = int(move_off[-1])
    out_bits = np.empty((total_moves, BYTEDATA_LEN), dtype=np.uint8)
    out_glob = np.empty((total_moves, NUM_GLOBAL_FEATURES), dtype=np.float32)
    out_tgt = np.empty(total_moves, dtype=np.int16)
    out_isb = np.empty(total_moves, dtype=np.uint8)
    out_isown = np.empty(total_moves, dtype=np.uint8)
    out_turn = np.empty(total_moves, dtype=np.int16)
    out_gidx = np.empty(total_moves, dtype=np.int32)

    game_ids = np.arange(n_games, dtype=np.int32)

    if num_threads <= 1 or n_games <= 16:
        featurize_games_chunk_njit(
            setup_pla, setup_pos, setup_off,
            move_pla, move_pos, move_off,
            game_hds, game_eval_c, game_ids,
            int(mode), POS_TO_LOC, LOC_TO_POS, BASE_WALL_BOARD, ADJ,
            out_bits, out_glob, out_tgt, out_isb, out_isown, out_turn, out_gidx,
            move_off[:-1],
        )
    else:
        n_workers = min(num_threads, n_games)
        bounds = np.linspace(0, n_games, n_workers + 1, dtype=np.int64)

        def _worker(a, b):
            if a >= b:
                return
            s_a, s_b = int(setup_off[a]), int(setup_off[b])
            m_a, m_b = int(move_off[a]), int(move_off[b])
            featurize_games_chunk_njit(
                setup_pla[s_a:s_b],
                setup_pos[s_a:s_b],
                setup_off[a : b + 1] - s_a,
                move_pla[m_a:m_b],
                move_pos[m_a:m_b],
                move_off[a : b + 1] - m_a,
                game_hds[a:b],
                game_eval_c[a:b],
                game_ids[a:b],
                int(mode),
                POS_TO_LOC,
                LOC_TO_POS,
                BASE_WALL_BOARD,
                ADJ,
                out_bits,
                out_glob,
                out_tgt,
                out_isb,
                out_isown,
                out_turn,
                out_gidx,
                move_off[a:b],
            )

        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_worker, int(bounds[k]), int(bounds[k + 1])) for k in range(n_workers)]
            for f in futs:
                f.result()

    if sample_per_game > 0 and n_games > 0:
        rng = np.random.default_rng(seed)
        keep = []
        for gi in range(n_games):
            a = int(move_off[gi])
            b = int(move_off[gi + 1])
            if b <= a:
                continue
            if b - a <= sample_per_game:
                keep.append(np.arange(a, b, dtype=np.int64))
            else:
                sel = rng.choice(b - a, size=sample_per_game, replace=False) + a
                sel.sort()
                keep.append(sel)
        if keep:
            idx = np.concatenate(keep)
            return {
                "bits": out_bits[idx],
                "glob": out_glob[idx].astype(np.float16),
                "tgts": out_tgt[idx],
                "isb": out_isb[idx],
                "isown": out_isown[idx],
                "turns": out_turn[idx],
                "gidx": out_gidx[idx],
                "game_hds": game_hds,
                "game_off": None,
            }

    return {
        "bits": out_bits,
        "glob": out_glob.astype(np.float16),
        "tgts": out_tgt,
        "isb": out_isb,
        "isown": out_isown,
        "turns": out_turn,
        "gidx": out_gidx,
        "game_hds": game_hds,
        "game_off": move_off,
    }


class BitUnpacker(torch.nn.Module):
    """Unpack (B, 993) uint8 packed KataGo bits directly to (B, 22, 19, 19) on GPU."""

    def __init__(self, device="cuda"):
        super().__init__()
        self.register_buffer("byte_idx", torch.from_numpy(BIT_BYTE_IDX.astype(np.int64)).to(device))
        self.register_buffer("shifts", torch.from_numpy(BIT_SHIFT).to(device))
        self.register_buffer("d4_perm", torch.from_numpy(D4_POS_PERM).to(device))

    def unpack(self, packed_u8: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
        b = packed_u8.shape[0]
        bits = (packed_u8[:, self.byte_idx] >> self.shifts) & 1
        return bits.view(b, NUM_BINARY_PLANES, BOARD_SIZE, BOARD_SIZE).to(dtype)

    def apply_d4(self, x_spatial: torch.Tensor, tgts: torch.Tensor, sym: int):
        if sym == 0:
            return x_spatial, tgts.long()
        k_rot = sym & 3
        do_flip = (sym >> 2) & 1
        if k_rot:
            x_spatial = torch.rot90(x_spatial, k=k_rot, dims=(-2, -1))
        if do_flip:
            x_spatial = x_spatial.flip(-1)
        new_tgts = self.d4_perm[sym, tgts.long()]
        return x_spatial.contiguous(), new_tgts

    def apply_d4_per_sample(self, x_spatial: torch.Tensor, tgts: torch.Tensor, syms: torch.Tensor):
        """Apply sample-wise D4 transforms by grouping indices per symmetry (0..7)."""
        out_x = x_spatial.clone()
        out_t = tgts.clone().long()
        for sym in range(1, 8):
            mask = syms == sym
            if mask.any():
                xs, ts = self.apply_d4(x_spatial[mask], out_t[mask], sym)
                out_x[mask] = xs
                out_t[mask] = ts
        return out_x, out_t


def build_fox_metadata_tensor(batch_size: int, device="cuda"):
    """Build standard Fox human metadata row (192-dim) cached across batches."""
    from katago.game.sgfmetadata import SGFMetadata

    meta = SGFMetadata(
        inverseBRank=9,
        inverseWRank=9,
        bIsHuman=True,
        wIsHuman=True,
        gameRatednessIsUnknown=True,
        tcIsUnknown=False,
        tcIsByoYomi=True,
        mainTimeSeconds=600,
        periodTimeSeconds=30,
        byoYomiPeriods=3,
        gameDate=datetime.date(2021, 6, 1),
        source=SGFMetadata.SOURCE_FOX,
    )
    row = meta.get_metadata_row(nextPlayer=BLACK, boardArea=NUM_CELLS)
    t = torch.from_numpy(row).to(device=device, dtype=torch.float32).unsqueeze(0)
    if batch_size > 1:
        t = t.expand(batch_size, -1)
    return t


def katago_split_forward(model, input_spatial, input_global, input_meta, unfreeze_from=14, amp_frozen=True):
    """Run KataGo b18c384nbt Model with frozen prefix blocks (< unfreeze_from) in no_grad + unfrozen tail."""
    mask = input_spatial[:, 0:1, :, :].contiguous()
    mask_sum_hw = torch.sum(mask, dim=(2, 3), keepdim=True)
    mask_sum = torch.sum(mask)
    orig_mask = mask
    orig_mask_sum_hw = mask_sum_hw
    orig_mask_sum = mask_sum
    _, _, orig_H, orig_W = mask.shape

    prefix_ctx = torch.no_grad()
    amp_ctx = autocast("cuda", enabled=amp_frozen, dtype=torch.float16)

    n_blocks = len(model.blocks)
    use_unfreeze = max(0, min(unfreeze_from, n_blocks))

    with prefix_ctx:
        with amp_ctx:
            x_spatial = model.conv_spatial(input_spatial)
            x_global = model.linear_global(input_global).unsqueeze(-1).unsqueeze(-1)
            out = x_spatial + x_global
            if model.metadata_encoder is not None:
                assert input_meta is not None
                x_meta = model.metadata_encoder.forward(input_meta, None)
                out = out + x_meta.unsqueeze(-1).unsqueeze(-1)

            block_shared_data = {}
            backout = torch.sigmoid(model.backout_add_logit_embedding) * out if model.use_trunk_residual_backout else None

            for i in range(use_unfreeze):
                block = model.blocks[i]
                if model.use_trunk_residual_backout:
                    out, backout = model._run_block_with_backout(
                        block, out, backout, i, is_first_block_of_trunk=(i == 0),
                        mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum,
                        extra_outputs=None, block_shared_data=block_shared_data,
                    )
                else:
                    residual = block(out, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum, extra_outputs=None, block_shared_data=block_shared_data)
                    if model.use_trunk_channel_gate:
                        out = model._channel_gated_add(out, residual, i, mask, mask_sum_hw)
                    else:
                        out = out + residual

    # Detach trunk activation before tail if unfrozen blocks require gradients
    if use_unfreeze < n_blocks and torch.is_grad_enabled():
        out = out.detach()
        if backout is not None:
            backout = backout.detach()

    for i in range(use_unfreeze, n_blocks):
        block = model.blocks[i]
        if model.use_trunk_residual_backout:
            out, backout = model._run_block_with_backout(
                block, out, backout, i, is_first_block_of_trunk=(i == 0),
                mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum,
                extra_outputs=None, block_shared_data=block_shared_data,
            )
        else:
            residual = block(out, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum, extra_outputs=None, block_shared_data=block_shared_data)
            if model.use_trunk_channel_gate:
                out = model._channel_gated_add(out, residual, i, mask, mask_sum_hw)
            else:
                out = out + residual

    if model.use_trunk_residual_backout:
        out = out - torch.sigmoid(model.backout_use_logit_final) * backout

    out = model.norm_trunkfinal(out, mask=orig_mask, mask_sum_hw=orig_mask_sum_hw, mask_sum=orig_mask_sum)
    out = model.act_trunkfinal(out)

    with autocast("cuda", enabled=False):
        out_fp32 = out.float()
        mask_fp32 = orig_mask.float()
        mask_sum_hw_fp32 = orig_mask_sum_hw.float()
        mask_sum_fp32 = orig_mask_sum.float() if isinstance(orig_mask_sum, torch.Tensor) else orig_mask_sum
        input_global_fp32 = input_global.float()

        out_policy = model.policy_head(
            out_fp32,
            mask=mask_fp32,
            mask_sum_hw=mask_sum_hw_fp32,
            mask_sum=mask_sum_fp32,
            extra_outputs=None,
        )
        (
            out_value,
            out_miscvalue,
            out_moremiscvalue,
            out_ownership,
            out_scoring,
            _out_futurepos,
            _out_seki,
            _out_scorebelief_logprobs,
        ) = model.value_head(
            out_fp32,
            mask=mask_fp32,
            mask_sum_hw=mask_sum_hw_fp32,
            mask_sum=mask_sum_fp32,
            input_global=input_global_fp32,
            extra_outputs=None,
        )

    return out_fp32, out_policy, out_value, out_miscvalue, out_ownership, out_scoring


def katago_dual_tail_forward(
    model,
    teacher_tail_blocks,
    input_spatial,
    input_global,
    input_meta,
    unfreeze_from: int = 14,
    amp_frozen: bool = True,
    run_teacher: bool = True,
):
    """Run frozen prefix once, pristine teacher tail + heads for `pl_ref`/physics, and trainable student tail for trunk."""
    mask = input_spatial[:, 0:1, :, :].contiguous()
    mask_sum_hw = torch.sum(mask, dim=(2, 3), keepdim=True)
    mask_sum = torch.sum(mask)
    orig_mask = mask
    orig_mask_sum_hw = mask_sum_hw
    orig_mask_sum = mask_sum

    n_blocks = len(model.blocks)
    use_unfreeze = max(0, min(unfreeze_from, n_blocks))
    amp_ctx = autocast("cuda", enabled=amp_frozen, dtype=torch.float16)

    with torch.no_grad():
        with amp_ctx:
            x_spatial = model.conv_spatial(input_spatial)
            x_global = model.linear_global(input_global).unsqueeze(-1).unsqueeze(-1)
            out = x_spatial + x_global
            if model.metadata_encoder is not None:
                assert input_meta is not None
                x_meta = model.metadata_encoder.forward(input_meta, None)
                out = out + x_meta.unsqueeze(-1).unsqueeze(-1)

            block_shared_data = {}
            backout = torch.sigmoid(model.backout_add_logit_embedding) * out if model.use_trunk_residual_backout else None

            for i in range(use_unfreeze):
                block = model.blocks[i]
                if model.use_trunk_residual_backout:
                    out, backout = model._run_block_with_backout(
                        block, out, backout, i, is_first_block_of_trunk=(i == 0),
                        mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum,
                        extra_outputs=None, block_shared_data=block_shared_data,
                    )
                else:
                    residual = block(out, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum, extra_outputs=None, block_shared_data=block_shared_data)
                    if model.use_trunk_channel_gate:
                        out = model._channel_gated_add(out, residual, i, mask, mask_sum_hw)
                    else:
                        out = out + residual

    out_mid = out.detach()
    backout_mid = backout.detach() if backout is not None else None

    def _run_tail_only(blocks_seq, o_in, b_in, bsd_in):
        o_cur, b_cur = o_in, b_in
        for local_idx, block in enumerate(blocks_seq):
            i = use_unfreeze + local_idx
            if model.use_trunk_residual_backout:
                o_cur, b_cur = model._run_block_with_backout(
                    block, o_cur, b_cur, i, is_first_block_of_trunk=(i == 0),
                    mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum,
                    extra_outputs=None, block_shared_data=bsd_in,
                )
            else:
                residual = block(o_cur, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum, extra_outputs=None, block_shared_data=bsd_in)
                if model.use_trunk_channel_gate:
                    o_cur = model._channel_gated_add(o_cur, residual, i, mask, mask_sum_hw)
                else:
                    o_cur = o_cur + residual
        if model.use_trunk_residual_backout:
            o_cur = o_cur - torch.sigmoid(model.backout_use_logit_final) * b_cur
        o_cur = model.norm_trunkfinal(o_cur, mask=orig_mask, mask_sum_hw=orig_mask_sum_hw, mask_sum=orig_mask_sum)
        o_cur = model.act_trunkfinal(o_cur)
        return o_cur

    def _run_heads_fp32(trunk_out):
        with autocast("cuda", enabled=False):
            trunk_fp32 = trunk_out.float()
            mask_fp32 = orig_mask.float()
            mask_sum_hw_fp32 = orig_mask_sum_hw.float()
            mask_sum_fp32 = orig_mask_sum.float() if isinstance(orig_mask_sum, torch.Tensor) else orig_mask_sum
            input_global_fp32 = input_global.float()
            out_policy = model.policy_head(
                trunk_fp32,
                mask=mask_fp32,
                mask_sum_hw=mask_sum_hw_fp32,
                mask_sum=mask_sum_fp32,
                extra_outputs=None,
            )
            (
                out_value,
                out_miscvalue,
                out_moremiscvalue,
                out_ownership,
                out_scoring,
                _out_futurepos,
                _out_seki,
                _out_scorebelief_logprobs,
            ) = model.value_head(
                trunk_fp32,
                mask=mask_fp32,
                mask_sum_hw=mask_sum_hw_fp32,
                mask_sum=mask_sum_fp32,
                input_global=input_global_fp32,
                extra_outputs=None,
            )
        return trunk_fp32, out_policy, out_value, out_miscvalue, out_ownership, out_scoring

    if not run_teacher:
        with torch.no_grad():
            with amp_ctx:
                trunk_out = _run_tail_only(model.blocks[use_unfreeze:], out_mid, backout_mid, dict(block_shared_data))
            return _run_heads_fp32(trunk_out)

    # Pristine frozen teacher tail -> exact invariant `pl_ref` and physics heads
    with torch.no_grad():
        with amp_ctx:
            trunk_t = _run_tail_only(teacher_tail_blocks, out_mid, backout_mid, dict(block_shared_data))
        _, out_policy, out_value, out_miscvalue, out_ownership, out_scoring = _run_heads_fp32(trunk_t)

    # Student trainable tail -> trunk features only (skip redundant policy/value head calls)
    trunk_s = _run_tail_only(model.blocks[use_unfreeze:], out_mid, backout_mid, dict(block_shared_data))
    f_student = trunk_s.float()
    return f_student, out_policy, out_value, out_miscvalue, out_ownership, out_scoring


def _katago_run_prefix(model, input_spatial, input_global, input_meta, use_unfreeze: int, amp_frozen: bool):
    """Run frozen KataGo stem + blocks [0..use_unfreeze) once under no_grad."""
    mask = input_spatial[:, 0:1, :, :].contiguous()
    mask_sum_hw = torch.sum(mask, dim=(2, 3), keepdim=True)
    mask_sum = torch.sum(mask)
    amp_ctx = autocast("cuda", enabled=amp_frozen, dtype=torch.float16)

    with torch.no_grad():
        with amp_ctx:
            x_spatial = model.conv_spatial(input_spatial)
            x_global = model.linear_global(input_global).unsqueeze(-1).unsqueeze(-1)
            out = x_spatial + x_global
            if model.metadata_encoder is not None:
                assert input_meta is not None
                x_meta = model.metadata_encoder.forward(input_meta, None)
                out = out + x_meta.unsqueeze(-1).unsqueeze(-1)

            block_shared_data = {}
            backout = torch.sigmoid(model.backout_add_logit_embedding) * out if model.use_trunk_residual_backout else None

            for i in range(use_unfreeze):
                block = model.blocks[i]
                if model.use_trunk_residual_backout:
                    out, backout = model._run_block_with_backout(
                        block, out, backout, i, is_first_block_of_trunk=(i == 0),
                        mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum,
                        extra_outputs=None, block_shared_data=block_shared_data,
                    )
                else:
                    residual = block(out, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum, extra_outputs=None, block_shared_data=block_shared_data)
                    if model.use_trunk_channel_gate:
                        out = model._channel_gated_add(out, residual, i, mask, mask_sum_hw)
                    else:
                        out = out + residual

    out_mid = out.detach()
    backout_mid = backout.detach() if backout is not None else None
    return out_mid, backout_mid, block_shared_data, mask, mask_sum_hw, mask_sum


def _katago_run_tail_only(model, blocks_seq, o_in, b_in, bsd_in, use_unfreeze: int, mask, mask_sum_hw, mask_sum):
    o_cur, b_cur = o_in, b_in
    for local_idx, block in enumerate(blocks_seq):
        i = use_unfreeze + local_idx
        if model.use_trunk_residual_backout:
            o_cur, b_cur = model._run_block_with_backout(
                block, o_cur, b_cur, i, is_first_block_of_trunk=(i == 0),
                mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum,
                extra_outputs=None, block_shared_data=bsd_in,
            )
        else:
            residual = block(o_cur, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum, extra_outputs=None, block_shared_data=bsd_in)
            if model.use_trunk_channel_gate:
                o_cur = model._channel_gated_add(o_cur, residual, i, mask, mask_sum_hw)
            else:
                o_cur = o_cur + residual
    if model.use_trunk_residual_backout:
        o_cur = o_cur - torch.sigmoid(model.backout_use_logit_final) * b_cur
    o_cur = model.norm_trunkfinal(o_cur, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum)
    o_cur = model.act_trunkfinal(o_cur)
    return o_cur


def _katago_run_policy_head_fp32(model, trunk_out, mask, mask_sum_hw, mask_sum):
    with autocast("cuda", enabled=False):
        trunk_fp32 = trunk_out.float()
        mask_fp32 = mask.float()
        mask_sum_hw_fp32 = mask_sum_hw.float()
        mask_sum_fp32 = mask_sum.float() if isinstance(mask_sum, torch.Tensor) else mask_sum
        out_policy = model.policy_head(
            trunk_fp32,
            mask=mask_fp32,
            mask_sum_hw=mask_sum_hw_fp32,
            mask_sum=mask_sum_fp32,
            extra_outputs=None,
        )
    return trunk_fp32, out_policy


def katago_dual_tail_policy_forward(
    model,
    teacher_tail_blocks,
    input_spatial,
    input_global,
    input_meta,
    unfreeze_from: int = 14,
    amp_frozen: bool = True,
    run_teacher: bool = True,
):
    """Run frozen prefix once + policy_head ONLY (skips value_head); return (f_student_fp32, out_policy)."""
    n_blocks = len(model.blocks)
    use_unfreeze = max(0, min(unfreeze_from, n_blocks))
    amp_ctx = autocast("cuda", enabled=amp_frozen, dtype=torch.float16)

    out_mid, backout_mid, bsd, mask, mask_sum_hw, mask_sum = _katago_run_prefix(
        model, input_spatial, input_global, input_meta, use_unfreeze, amp_frozen
    )

    if not run_teacher:
        with torch.no_grad():
            with amp_ctx:
                trunk_out = _katago_run_tail_only(
                    model, model.blocks[use_unfreeze:], out_mid, backout_mid, dict(bsd),
                    use_unfreeze, mask, mask_sum_hw, mask_sum,
                )
            return _katago_run_policy_head_fp32(model, trunk_out, mask, mask_sum_hw, mask_sum)

    with torch.no_grad():
        with amp_ctx:
            trunk_t = _katago_run_tail_only(
                model, teacher_tail_blocks, out_mid, backout_mid, dict(bsd),
                use_unfreeze, mask, mask_sum_hw, mask_sum,
            )
        _, out_policy = _katago_run_policy_head_fp32(model, trunk_t, mask, mask_sum_hw, mask_sum)

    trunk_s = _katago_run_tail_only(
        model, model.blocks[use_unfreeze:], out_mid, backout_mid, dict(bsd),
        use_unfreeze, mask, mask_sum_hw, mask_sum,
    )
    return trunk_s.float(), out_policy


def katago_shared_prefix_policy_ref(
    model,
    teacher_tail_blocks,
    input_spatial,
    input_global,
    input_meta,
    unfreeze_from: int = 14,
    amp_frozen: bool = True,
):
    """Run frozen KataGo prefix and frozen teacher policy_head ONCE; return reusable mid state + `out_policy_ref`."""
    n_blocks = len(model.blocks)
    use_unfreeze = max(0, min(unfreeze_from, n_blocks))
    amp_ctx = autocast("cuda", enabled=amp_frozen, dtype=torch.float16)

    with torch.no_grad():
        out_mid, backout_mid, bsd, mask, mask_sum_hw, mask_sum = _katago_run_prefix(
            model, input_spatial, input_global, input_meta, use_unfreeze, amp_frozen
        )
        with amp_ctx:
            trunk_t = _katago_run_tail_only(
                model, teacher_tail_blocks, out_mid, backout_mid, dict(bsd),
                use_unfreeze, mask, mask_sum_hw, mask_sum,
            )
        _, out_policy_ref = _katago_run_policy_head_fp32(model, trunk_t, mask, mask_sum_hw, mask_sum)

    return out_mid, backout_mid, bsd, mask, mask_sum_hw, mask_sum, out_policy_ref


def katago_eval_fold_tail(
    model,
    fold_blocks,
    out_mid,
    backout_mid,
    bsd,
    unfreeze_from: int,
    mask,
    mask_sum_hw,
    mask_sum,
    amp_frozen: bool = True,
):
    """Run one fold's tail blocks under no_grad + shallow-copied bsd and return fp32 trunk features."""
    n_blocks = len(model.blocks)
    use_unfreeze = max(0, min(unfreeze_from, n_blocks))
    amp_ctx = autocast("cuda", enabled=amp_frozen, dtype=torch.float16)
    with torch.no_grad():
        with amp_ctx:
            trunk_k = _katago_run_tail_only(
                model, fold_blocks, out_mid, backout_mid, dict(bsd),
                use_unfreeze, mask, mask_sum_hw, mask_sum,
            )
    return trunk_k.float()


def katago_shared_prefix_multifold_policy_forward(
    model,
    teacher_tail_blocks,
    fold_tail_blocks_list,
    input_spatial,
    input_global,
    input_meta,
    unfreeze_from: int = 14,
    amp_frozen: bool = True,
    fold_callback=None,
):
    """Run frozen KataGo prefix and pristine policy_head ONCE, then stream or collect K fold tails."""
    out_mid, backout_mid, bsd, mask, mask_sum_hw, mask_sum, out_policy_ref = katago_shared_prefix_policy_ref(
        model, teacher_tail_blocks, input_spatial, input_global, input_meta,
        unfreeze_from=unfreeze_from, amp_frozen=amp_frozen,
    )

    if fold_callback is not None:
        for k, fold_blocks in enumerate(fold_tail_blocks_list):
            f_k = katago_eval_fold_tail(
                model, fold_blocks, out_mid, backout_mid, bsd,
                unfreeze_from, mask, mask_sum_hw, mask_sum, amp_frozen=amp_frozen,
            )
            fold_callback(k, f_k, out_policy_ref)
            del f_k
        return None, out_policy_ref

    f_students_list = []
    for fold_blocks in fold_tail_blocks_list:
        f_k = katago_eval_fold_tail(
            model, fold_blocks, out_mid, backout_mid, bsd,
            unfreeze_from, mask, mask_sum_hw, mask_sum, amp_frozen=amp_frozen,
        )
        f_students_list.append(f_k)
    return f_students_list, out_policy_ref
