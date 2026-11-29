"""Step 3C shared module: SEResNet20x256Native, fast Numba 18-plane SE encoder, GPU unpack/D4, and Dual-Head."""

import os
import sys
import copy

import numpy as np
import numba as nb
import torch
import torch.nn as nn
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor

BRANCH_DIR = r"D:\圍棋\分支B"
if BRANCH_DIR not in sys.path:
    sys.path.insert(0, BRANCH_DIR)

import b500_fast_kgfeat as fk

SE_NUM_PLANES = 18
SE_BYTEDATA_LEN = (SE_NUM_PLANES * fk.NUM_CELLS + 7) // 8  # 813 bytes

SE_BIT_BYTE_IDX = np.array([k // 8 for k in range(SE_NUM_PLANES * fk.NUM_CELLS)], dtype=np.int32)
SE_BIT_SHIFT = np.array([7 - (k % 8) for k in range(SE_NUM_PLANES * fk.NUM_CELLS)], dtype=np.uint8)

# Precompute D4 maps for SE (19x19 vertically-flipped row-major grid 0..360, pass=361)
D4_POS_PERM = fk.D4_POS_PERM


@nb.njit(nogil=True, cache=True)
def featurize_se_selected_chunk_njit(
    setup_pla,
    setup_pos,
    setup_off,
    move_pla,
    move_pos,
    move_off,
    game_eval_color,
    game_ids,
    sel_flags,  # uint8[len(move_pla)] == 1 for positions to emit
    pos_to_loc,
    base_board,
    adj,
    out_bits,
    out_tgt,
    out_isb,
    out_isown,
    out_turn,
    out_gidx,
    row_write_offsets,
):
    """Replay games with fast Go engine and emit 18-plane SE packed bits ONLY at sel_flags==1 positions."""
    board = np.empty(fk.ARR_SIZE, dtype=np.uint8)
    head = np.empty(fk.ARR_SIZE, dtype=np.int16)
    nxt = np.empty(fk.ARR_SIZE, dtype=np.int16)
    stones = np.empty(fk.ARR_SIZE, dtype=np.int16)
    libs = np.empty(fk.ARR_SIZE, dtype=np.int16)
    ring = np.zeros((8, fk.NUM_CELLS), dtype=np.uint8)  # ring[0] = current board (standard y*19+x)

    n_games = len(game_ids)
    for gi in range(n_games):
        for i in range(fk.ARR_SIZE):
            board[i] = base_board[i]
            head[i] = 0
            nxt[i] = 0
            stones[i] = 0
            libs[i] = 0

        s0 = setup_off[gi]
        s1 = setup_off[gi + 1]
        for si in range(s0, s1):
            sp = setup_pos[si]
            if 0 <= sp < fk.NUM_CELLS:
                fk._play_stone_on_board(board, head, nxt, stones, libs, pos_to_loc[sp], setup_pla[si], adj)

        for k in range(8):
            for p in range(fk.NUM_CELLS):
                ring[k, p] = 0

        eval_c = game_eval_color[gi]
        gid = game_ids[gi]
        m0 = move_off[gi]
        m1 = move_off[gi + 1]
        n_moves = m1 - m0
        w_ptr = row_write_offsets[gi]

        for t in range(n_moves):
            # Shift history ring & record current pre-move board into ring[0]
            for k in range(7, 0, -1):
                for p in range(fk.NUM_CELLS):
                    ring[k, p] = ring[k - 1, p]
            for p in range(fk.NUM_CELLS):
                ring[0, p] = board[pos_to_loc[p]]

            pla = move_pla[m0 + t]
            opp = 3 - pla
            mpos = move_pos[m0 + t]

            if sel_flags[m0 + t] != 0:
                packed_row = out_bits[w_ptr]
                for b in range(SE_BYTEDATA_LEN):
                    packed_row[b] = 0

                # Interleaved pla/opp for k=0..7 with flip(2): se_pos = (18 - y)*19 + x
                for k in range(8):
                    c_pla = 2 * k
                    c_opp = 2 * k + 1
                    for y in range(19):
                        inv_y_base = (18 - y) * 19
                        src_base = y * 19
                        for x in range(19):
                            v = ring[k, src_base + x]
                            if v == pla:
                                fk._pack_bit_into_row(packed_row, c_pla, inv_y_base + x)
                            elif v == opp:
                                fk._pack_bit_into_row(packed_row, c_opp, inv_y_base + x)

                c_turn = 16 if pla == fk.BLACK else 17
                for p in range(fk.NUM_CELLS):
                    fk._pack_bit_into_row(packed_row, c_turn, p)

                if mpos == fk.PASS_POS:
                    se_tgt = fk.PASS_POS
                else:
                    y_m = mpos // 19
                    x_m = mpos % 19
                    se_tgt = (18 - y_m) * 19 + x_m

                out_tgt[w_ptr] = se_tgt
                out_isb[w_ptr] = 1 if pla == fk.BLACK else 0
                out_isown[w_ptr] = 1 if pla == eval_c else 0
                out_turn[w_ptr] = t
                out_gidx[w_ptr] = gid
                w_ptr += 1

            # Advance board state
            if mpos != fk.PASS_POS and 0 <= mpos < fk.NUM_CELLS:
                mloc = pos_to_loc[mpos]
                if board[mloc] == fk.EMPTY:
                    fk._play_stone_on_board(board, head, nxt, stones, libs, mloc, pla, adj)


def parse_games_raw(sgfs, eval_colors):
    """Parse list of SGFs once into concatenated flat arrays for both C1 (SE) and C2 (KG)."""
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
        hd, sp, spos, mp, mpos = fk.parse_sgf_moves_fast(sgf)
        game_hds[gi] = hd
        game_eval_c[gi] = fk.BLACK if str(col).upper().startswith("B") else fk.WHITE
        if len(sp) > 0:
            setup_pla_list.append(sp)
            setup_pos_list.append(spos)
        setup_off[gi + 1] = setup_off[gi] + len(sp)
        if len(mp) > 0:
            move_pla_list.append(mp)
            move_pos_list.append(mpos)
        move_off[gi + 1] = move_off[gi] + len(mp)

    return {
        "setup_pla": np.concatenate(setup_pla_list) if setup_pla_list else np.zeros(0, dtype=np.int8),
        "setup_pos": np.concatenate(setup_pos_list) if setup_pos_list else np.zeros(0, dtype=np.int16),
        "setup_off": setup_off,
        "move_pla": np.concatenate(move_pla_list) if move_pla_list else np.zeros(0, dtype=np.int8),
        "move_pos": np.concatenate(move_pos_list) if move_pos_list else np.zeros(0, dtype=np.int16),
        "move_off": move_off,
        "game_hds": game_hds,
        "game_eval_c": game_eval_c,
    }


def build_bag16_selection(parsed, k_side=8, seed=42):
    """Select exact (k_side own + k_side opp) move indices per game (pure 8-move bags, stratified by stage).

    Returns (sel_flags uint8[M_all], row_order_idx int64[N_games * 2 * k_side] mapping emitted rows
    into contiguous 8-move bags: bag 2*g = own(k_side), bag 2*g+1 = opp(k_side)).
    """
    rng = np.random.default_rng(seed)
    move_pla = parsed["move_pla"]
    move_pos = parsed["move_pos"]
    move_off = parsed["move_off"]
    eval_c = parsed["game_eval_c"]
    n_games = len(eval_c)

    sel_flags = np.zeros(len(move_pla), dtype=np.uint8)
    # Also support rare case where game has < k_side moves of a side via replacement on duplicate_idx
    game_write_slots = np.zeros((n_games, 2, k_side), dtype=np.int64)

    def _pick_k(cand_t):
        # cand_t are local move indices inside [0..n_moves)
        if len(cand_t) == 0:
            return np.zeros(k_side, dtype=np.int64)
        if len(cand_t) < k_side:
            return np.sort(rng.choice(cand_t, size=k_side, replace=True))
        c_op = cand_t[cand_t < 60]
        c_mid = cand_t[(cand_t >= 60) & (cand_t < 150)]
        c_end = cand_t[cand_t >= 150]
        picks = []
        targets = (k_side // 3 + (1 if k_side % 3 > 0 else 0), k_side // 3 + (1 if k_side % 3 > 1 else 0), k_side // 3)
        for arr, tk in zip((c_op, c_mid, c_end), targets):
            if len(arr) > 0:
                picks.append(rng.choice(arr, size=min(tk, len(arr)), replace=False))
        chosen = np.concatenate(picks) if picks else np.zeros(0, dtype=np.int64)
        if len(chosen) < k_side:
            rem = np.setdiff1d(cand_t, chosen, assume_unique=True)
            chosen = np.concatenate([chosen, rng.choice(rem, size=k_side - len(chosen), replace=False)])
        return np.sort(chosen)

    for gi in range(n_games):
        a, b = int(move_off[gi]), int(move_off[gi + 1])
        ec = int(eval_c[gi])
        t_all = np.arange(b - a, dtype=np.int64)
        nonpass = move_pos[a:b] != fk.PASS_POS
        for side_idx, target_col in ((0, ec), (1, 3 - ec)):
            cand = t_all[nonpass & (move_pla[a:b] == target_col)]
            if len(cand) == 0:
                cand = t_all[move_pla[a:b] == target_col]
            if len(cand) == 0:
                cand = t_all
            chosen = _pick_k(cand)
            global_chosen = a + chosen
            sel_flags[global_chosen] = 1
            game_write_slots[gi, side_idx] = global_chosen

    # Build mapping from unique sorted global indices emitted (where sel_flags==1) to bag slots
    emitted_global = np.flatnonzero(sel_flags)
    # Binary search each slot into emitted_global
    slot_flat = game_write_slots.reshape(-1)
    bag_gather_idx = np.searchsorted(emitted_global, slot_flat).astype(np.int64)
    assert np.all(emitted_global[bag_gather_idx] == slot_flat)
    return sel_flags, bag_gather_idx


def featurize_se_games_fast(sgfs, eval_colors, select_mode="all", k_side=8, seed=42, num_threads=12):
    """Featurize games into packed SE 18-plane uint8 buffers.

    select_mode:
      - 'all': emit EVERY move of every game
      - 'bag16': emit 8 stratified own + 8 stratified opp moves per game, reordered cleanly into pure 8-move bags!
    """
    parsed = parse_games_raw(sgfs, eval_colors)
    n_games = len(eval_colors)
    move_off = parsed["move_off"]
    total_raw = len(parsed["move_pla"])

    if select_mode == "bag16":
        sel_flags, bag_gather_idx = build_bag16_selection(parsed, k_side=k_side, seed=seed)
    else:
        sel_flags = np.ones(total_raw, dtype=np.uint8)
        bag_gather_idx = None

    # Compute per-game emitted offsets
    cs = np.zeros(total_raw + 1, dtype=np.int64)
    np.cumsum(sel_flags, out=cs[1:])
    row_write_offsets = cs[move_off[:-1]]
    n_emit = int(cs[total_raw])

    out_bits = np.empty((n_emit, SE_BYTEDATA_LEN), dtype=np.uint8)
    out_tgt = np.empty(n_emit, dtype=np.int16)
    out_isb = np.empty(n_emit, dtype=np.uint8)
    out_isown = np.empty(n_emit, dtype=np.uint8)
    out_turn = np.empty(n_emit, dtype=np.int16)
    out_gidx = np.empty(n_emit, dtype=np.int32)

    game_ids = np.arange(n_games, dtype=np.int32)
    setup_off = parsed["setup_off"]

    if num_threads <= 1 or n_games <= 16:
        featurize_se_selected_chunk_njit(
            parsed["setup_pla"], parsed["setup_pos"], setup_off,
            parsed["move_pla"], parsed["move_pos"], move_off,
            parsed["game_eval_c"], game_ids, sel_flags,
            fk.POS_TO_LOC, fk.BASE_WALL_BOARD, fk.ADJ,
            out_bits, out_tgt, out_isb, out_isown, out_turn, out_gidx, row_write_offsets,
        )
    else:
        n_workers = min(num_threads, n_games)
        bounds = np.linspace(0, n_games, n_workers + 1, dtype=np.int64)

        def _worker(a, b):
            if a >= b:
                return
            sa, sb = int(setup_off[a]), int(setup_off[b])
            ma, mb = int(move_off[a]), int(move_off[b])
            featurize_se_selected_chunk_njit(
                parsed["setup_pla"][sa:sb], parsed["setup_pos"][sa:sb], setup_off[a : b + 1] - sa,
                parsed["move_pla"][ma:mb], parsed["move_pos"][ma:mb], move_off[a : b + 1] - ma,
                parsed["game_eval_c"][a:b], game_ids[a:b], sel_flags[ma:mb],
                fk.POS_TO_LOC, fk.BASE_WALL_BOARD, fk.ADJ,
                out_bits, out_tgt, out_isb, out_isown, out_turn, out_gidx, row_write_offsets[a:b],
            )

        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_worker, int(bounds[k]), int(bounds[k + 1])) for k in range(n_workers)]
            for f in futs:
                f.result()

    if bag_gather_idx is not None:
        return {
            "bits": out_bits[bag_gather_idx],
            "tgts": out_tgt[bag_gather_idx],
            "isb": out_isb[bag_gather_idx],
            "isown": out_isown[bag_gather_idx],
            "turns": out_turn[bag_gather_idx],
            "gidx": out_gidx[bag_gather_idx],
            "game_hds": parsed["game_hds"],
            "emit_off": None,
        }

    emit_off = cs[move_off]
    return {
        "bits": out_bits,
        "tgts": out_tgt,
        "isb": out_isb,
        "isown": out_isown,
        "turns": out_turn,
        "gidx": out_gidx,
        "game_hds": parsed["game_hds"],
        "emit_off": emit_off,
    }


class SEBitUnpacker(nn.Module):
    """Unpack (B, 813) uint8 SE bits to (B, 18, 19, 19) on GPU & apply D4 transforms."""

    def __init__(self, device="cuda"):
        super().__init__()
        self.register_buffer("byte_idx", torch.from_numpy(SE_BIT_BYTE_IDX.astype(np.int64)).to(device))
        self.register_buffer("shifts", torch.from_numpy(SE_BIT_SHIFT).to(device))
        self.register_buffer("d4_perm", torch.from_numpy(D4_POS_PERM).to(device))

    def unpack(self, packed_u8: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
        b = packed_u8.shape[0]
        bits = (packed_u8[:, self.byte_idx] >> self.shifts) & 1
        return bits.view(b, SE_NUM_PLANES, 19, 19).to(dtype)

    def apply_d4(self, x_spatial: torch.Tensor, tgts: torch.Tensor, sym: int):
        if sym == 0:
            return x_spatial, tgts.long()
        k_rot = sym & 3
        do_flip = (sym >> 2) & 1
        if k_rot:
            x_spatial = torch.rot90(x_spatial, k=k_rot, dims=(-2, -1))
        if do_flip:
            x_spatial = x_spatial.flip(-1)
        return x_spatial.contiguous(), self.d4_perm[sym, tgts.long()]

    def apply_d4_per_sample(self, x_spatial: torch.Tensor, tgts: torch.Tensor, syms: torch.Tensor):
        out_x = x_spatial.clone()
        out_t = tgts.clone().long()
        for sym in range(1, 8):
            m = syms == sym
            if m.any():
                xs, ts = self.apply_d4(x_spatial[m], out_t[m], sym)
                out_x[m] = xs
                out_t[m] = ts
        return out_x, out_t


class SEResBlockNative(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, bias=True)
        self.bn1 = nn.BatchNorm2d(ch, eps=1e-5, momentum=0.1)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(ch, eps=1e-5, momentum=0.1)

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.relu(x + h)


class SEPolicyHeadNative(nn.Module):
    def __init__(self, in_ch, c_pol, k_pol, n_act):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, c_pol, k_pol, padding=k_pol // 2, bias=True)
        self.bn = nn.BatchNorm2d(c_pol, eps=1e-5, momentum=0.1)
        self.fc = nn.Linear(c_pol * 361, n_act, bias=True)

    def forward(self, x):
        h = F.relu(self.bn(self.conv(x)))
        return self.fc(h.flatten(1))


class SEScalarHeadNative(nn.Module):
    def __init__(self, in_ch=256, act_out=None):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, 1, 1, bias=True)
        self.bn = nn.BatchNorm2d(1, eps=1e-5, momentum=0.1)
        self.fc1 = nn.Linear(361, 256, bias=True)
        self.fc2 = nn.Linear(256, 1, bias=True)
        self.act_out = act_out

    def forward(self, x):
        h = F.relu(self.bn(self.conv(x))).flatten(1)
        h = self.fc2(F.relu(self.fc1(h)))
        if self.act_out == "tanh":
            return torch.tanh(h)
        if self.act_out == "sigmoid":
            return torch.sigmoid(h)
        return h


class SEResNet20x256Native(nn.Module):
    def __init__(self, sd_ref):
        super().__init__()
        in_ch = sd_ref["conv.weight"].shape[1]
        ch = sd_ref["conv.weight"].shape[0]
        c_pol, _, k_pol, _ = sd_ref["policy.conv.weight"].shape
        n_act = sd_ref["policy.fc.weight"].shape[0]
        self.conv = nn.Conv2d(in_ch, ch, 3, padding=1, bias=True)
        self.bn = nn.BatchNorm2d(ch, eps=1e-5, momentum=0.1)
        self.residual_blocks = nn.ModuleList([SEResBlockNative(ch) for _ in range(20)])
        self.policy = SEPolicyHeadNative(ch, c_pol, k_pol, n_act)
        self.value = SEScalarHeadNative(ch, "tanh")
        self.score = SEScalarHeadNative(ch, None)
        self.weight = SEScalarHeadNative(ch, "sigmoid")

    def forward_prefix(self, x, unfreeze_from=14):
        with torch.no_grad():
            h = F.relu(self.bn(self.conv(x)))
            for i in range(unfreeze_from):
                h = self.residual_blocks[i](h)
        return h

    def forward_tail(self, h_mid, unfreeze_from=14):
        h = h_mid
        for i in range(unfreeze_from, 20):
            h = self.residual_blocks[i](h)
        return h, self.policy(h), self.value(h), self.score(h), self.weight(h)

    def forward_split(self, x, unfreeze_from=14):
        h_mid = self.forward_prefix(x, unfreeze_from=unfreeze_from).detach()
        return self.forward_tail(h_mid, unfreeze_from=unfreeze_from)


class MoveStateActionHead(nn.Module):
    """Shared Multi-Task Dual-Head (move + 8-move bag attention + CORAL) for C1 (SE) and C2 (KG)."""

    def __init__(self, trunk_ch: int, n_scalar: int, feat_dim: int = 192, nr: int = 10):
        super().__init__()
        self.trunk_ch = trunk_ch
        self.feat_dim = feat_dim
        self.nr = nr
        self.proj_mv = nn.Sequential(
            nn.Linear(trunk_ch, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
        )
        self.proj_ctx = nn.Sequential(
            nn.Linear(2 * trunk_ch + n_scalar, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(384, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(256, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.SiLU(),
        )
        self.head_move_ce = nn.Linear(feat_dim, nr)
        self.head_move_ord = nn.Linear(feat_dim, nr - 1)
        self.head_attn = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.head_bag_ce = nn.Linear(feat_dim, nr)
        self.head_bag_ord = nn.Linear(feat_dim, nr - 1)

    def forward_moves(self, h_trunk: torch.Tensor, tgts: torch.Tensor, scalars: torch.Tensor):
        b = h_trunk.shape[0]
        h_mean = h_trunk.mean((2, 3)).float()
        h_max = h_trunk.amax((2, 3)).float()
        h_flat = h_trunk.flatten(2).float()
        tgt_c = tgts.long().clamp(max=360)
        h_mv = h_flat.gather(2, tgt_c[:, None, None].expand(-1, self.trunk_ch, 1)).squeeze(2)
        is_pass = (tgts == fk.PASS_POS).unsqueeze(1)
        h_mv = torch.where(is_pass, h_mean, h_mv)

        z_mv = self.proj_mv(h_mv)
        z_ctx = self.proj_ctx(torch.cat([h_mean, h_max, scalars.float()], dim=1))
        feat = self.fuse(torch.cat([z_mv, z_ctx], dim=1))
        m_ce = self.head_move_ce(feat)
        m_ord = self.head_move_ord(feat)
        attn_logit = self.head_attn(feat).squeeze(1)
        return feat, m_ce, m_ord, attn_logit

    def forward_bags(self, feat: torch.Tensor, attn_logit: torch.Tensor, bag_size: int = 8):
        n_bags = feat.shape[0] // bag_size
        f_b = feat.view(n_bags, bag_size, self.feat_dim)
        a_b = attn_logit.view(n_bags, bag_size)
        w_imp = torch.softmax(a_b, dim=1)
        bag_feat = (w_imp.unsqueeze(-1) * f_b).sum(dim=1)
        return self.head_bag_ce(bag_feat), self.head_bag_ord(bag_feat), w_imp


def extract_policy_scalars(pol_logits: torch.Tensor, occ_board: torch.Tensor, tgts: torch.Tensor):
    """Given (B, 362) raw logits, (B, 361) occupied mask, (B,) tgt in 0..361, return (pol_logp, gap, top1, ent, top2_diff, illegal_lp)."""
    bs = pol_logits.shape[0]
    il = torch.zeros((bs, 362), device=pol_logits.device, dtype=torch.bool)
    il[:, :361] = occ_board > 0.5
    masked = pol_logits.float().masked_fill(il, -1e9)
    lp = torch.log_softmax(masked, dim=-1)
    p = lp.exp()
    logp_t = lp.gather(1, tgts.long().unsqueeze(1)).squeeze(1)
    top2_vals, top2_idx = torch.topk(lp, 2, dim=-1)
    gap_t = logp_t - top2_vals[:, 0]
    top1_hit = (top2_idx[:, 0] == tgts.long()).float()
    top2_diff = top2_vals[:, 0] - top2_vals[:, 1]
    ent = -(p * lp.clamp(min=-30.0)).sum(dim=-1)
    return logp_t, gap_t, top1_hit, ent, top2_diff, lp


def main():
    """Self-test native SEResNet20x256Native equivalence, SE bit-unpack, and D4 invariance."""
    import csv
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    se_pt = r"D:\圍棋\ChatGPT\棋力預測\程式\artifacts_v6.0.0\external\se_infty_go.pt"
    with open(se_pt, "rb") as f:
        ts_m = torch.jit.load(f, map_location="cuda").eval()
    sd = {k: v.clone() for k, v in ts_m.state_dict().items()}
    native = SEResNet20x256Native(sd).cuda().eval()
    native.load_state_dict(sd, strict=True)

    games, cols = [], []
    with open(r"D:\圍棋\Data_set\棋力預測\train\train_1D.csv", "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            hd, _, _, mp, _ = fk.parse_sgf_moves_fast(row["sgf_content"])
            if hd <= 1 and len(mp) >= 20:
                games.append(row["sgf_content"])
                cols.append(row["color"].strip())
                if len(games) >= 10:
                    break

    res = featurize_se_games_fast(games, cols, select_mode="all", num_threads=4)
    res_bag = featurize_se_games_fast(games, cols, select_mode="bag16", k_side=8, num_threads=4)
    assert len(res_bag["tgts"]) == len(games) * 16
    for g in range(len(games)):
        assert (res_bag["isown"][g * 16 : g * 16 + 8] == 1).all()
        assert (res_bag["isown"][g * 16 + 8 : g * 16 + 16] == 0).all()

    unpacker = SEBitUnpacker(device="cuda")
    with torch.no_grad():
        xb = unpacker.unpack(torch.from_numpy(res["bits"][:64]).cuda(), dtype=torch.float32)
        tb = torch.from_numpy(res["tgts"][:64]).cuda()
        ref = ts_m(xb)
        _, npol, nval, nsc, nwt = native.forward_split(xb, unfreeze_from=14)
        print(
            f"SE Native vs TS MaxDiff: pol={(npol-ref['policy_logit']).abs().max():.2e}, "
            f"val={(nval-ref['value']).abs().max():.2e}, "
            f"sc={(nsc-ref['score']).abs().max():.2e}, wt={(nwt-ref['weight']).abs().max():.2e}"
        )
        assert (npol - ref["policy_logit"]).abs().max().item() <= 1e-5

        # Test D4 coordinate empty invariant across 8 symmetries on all nonpass
        nonpass = res["tgts"] < fk.PASS_POS
        xa = unpacker.unpack(torch.from_numpy(res["bits"][nonpass][:512]).cuda())
        ta = torch.from_numpy(res["tgts"][nonpass][:512]).cuda()
        for sym in range(8):
            xs, ts = unpacker.apply_d4(xa, ta, sym)
            occ = (xs[:, 0] + xs[:, 1]).reshape(len(xa), 361) > 0.5
            assert not occ.gather(1, ts.long().unsqueeze(1)).any().item(), f"SE D4 sym {sym} collision!"

    # Test bag16 top1 on full 10 games (should match ~0.56)
    with torch.no_grad():
        hits, cnt = 0, 0
        for s in range(0, len(res["tgts"]), 512):
            xb = unpacker.unpack(torch.from_numpy(res["bits"][s : s + 512]).cuda())
            tb = torch.from_numpy(res["tgts"][s : s + 512]).cuda()
            _, npol, _, _, _ = native.forward_split(xb, unfreeze_from=14)
            occ = (xb[:, 0] + xb[:, 1]).reshape(len(xb), 361)
            _, _, t1h, _, _, _ = extract_policy_scalars(npol, occ, tb)
            hits += int(t1h.sum().item())
            cnt += len(tb)
        print(f"SE self-test 10 1D games top1={hits/cnt:.4f} ({cnt} pos), bag16 OK, D4 OK!")


if __name__ == "__main__":
    main()
