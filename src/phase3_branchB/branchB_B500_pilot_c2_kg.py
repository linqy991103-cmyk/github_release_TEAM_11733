"""Step 3D: Contender 2 — Unfrozen KataGo b18c384nbt-humanv0 (blocks 14..17) + Mode B fast features + val inference."""

import os
import sys
import math
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BRANCH_DIR = r"D:\圍棋\分支B"
KATAGO_PY_DIR = os.path.join(BRANCH_DIR, "katago_py")
if BRANCH_DIR not in sys.path:
    sys.path.insert(0, BRANCH_DIR)
if KATAGO_PY_DIR not in sys.path:
    sys.path.insert(0, KATAGO_PY_DIR)

import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler

import b500_fast_kgfeat as fk
import b500_se_model as sm
from katago.train.load_model import load_model

PILOT_DIR = os.path.join(BRANCH_DIR, "work", "b500_pilot")
CKPT_KG_PATH = os.path.join(KATAGO_PY_DIR, "b18c384nbt-humanv0.ckpt")
TRAIN_POOL_NPZ = os.path.join(PILOT_DIR, "train_pool_50k.npz")
VAL_SGFS_NPZ = os.path.join(PILOT_DIR, "val_sgfs.npz")

OUT_CKPT = os.path.join(PILOT_DIR, "c2_kg_pilot.pt")
OUT_VAL_NPZ = os.path.join(PILOT_DIR, "c2_kg_val.npz")
OUT_REPORT = os.path.join(PILOT_DIR, "B500_pilot_c2_kg.txt")

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
NR = 10
E1 = 1.0 / math.e
SEED = 20261123
TRAIN_PER_RANK = 3200  # 32,000 games -> 64,000 pure 8-move bags = 512,000 positions
UNFREEZE_FROM = 14
BATCH_BAGS = 16
BAG_SIZE = 8
BATCH_POS = BATCH_BAGS * BAG_SIZE  # 128
EPOCHS = 1.25
LR_BACKBONE = 3e-5
LR_HEAD = 1e-3


def load_npz(path):
    with open(path, "rb") as f:
        z = np.load(f, allow_pickle=True)
        return {k: z[k] for k in z.files}


def save_npz_atomic(path, **kwargs):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **kwargs)
    os.replace(tmp, path)


def save_torch_atomic(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        torch.save(obj, f)
    os.replace(tmp, path)


def pick(P):
    S = P.copy()
    S[:, 1:] += P[:, :-1] * E1
    S[:, :-1] += P[:, 1:] * E1
    return S.argmax(1)


def score_arr(pr, y):
    d = np.abs(pr - y)
    return np.where(d == 0, 1.0, np.where(d == 1, E1, 0.0))


def cum_to_probs_np(q_ord):
    q_m = np.minimum.accumulate(np.clip(q_ord, 0.0, 1.0), axis=1)
    c = np.hstack([np.ones((len(q_m), 1), dtype=np.float32), q_m, np.zeros((len(q_m), 1), dtype=np.float32)])
    p = np.clip(c[:, :-1] - c[:, 1:], 1e-7, None)
    return (p / p.sum(1, keepdims=True)).astype(np.float32)


def compute_exact_opp_ranks(y, hd, colors):
    opp_y = y.copy()
    is_hd1 = hd == 1
    is_b = np.array([str(c).upper().startswith("B") for c in colors], dtype=bool)
    opp_y[is_hd1 & is_b] = np.minimum(opp_y[is_hd1 & is_b] + 1, NR - 1)
    opp_y[is_hd1 & (~is_b)] = np.maximum(opp_y[is_hd1 & (~is_b)] - 1, 0)
    return opp_y


def extract_kg_bag16_chunked(sgfs, cols, k_side=8, seed=SEED, chunk_games=4000):
    """Extract KataGo Mode B features in 4k-game chunks and keep ONLY stratified bag16 positions (508 MB total)."""
    n_games = len(sgfs)
    rng = np.random.default_rng(seed)

    all_bits = []
    all_glob = []
    all_tgts = []
    all_isb = []
    all_isown = []
    all_turns = []
    all_gidx = []
    all_hds = []

    for c0 in range(0, n_games, chunk_games):
        c1 = min(c0 + chunk_games, n_games)
        sg_c = sgfs[c0:c1]
        co_c = cols[c0:c1]
        res_c = fk.featurize_games_fast(sg_c, co_c, mode=fk.MODE_APPROX_14_19, num_threads=12)

        off = res_c["game_off"]
        tgts_all = res_c["tgts"]
        isown_all = res_c["isown"]

        def _pick_k(cand_t):
            if len(cand_t) == 0:
                return np.zeros(k_side, dtype=np.int64)
            if len(cand_t) < k_side:
                return np.sort(rng.choice(cand_t, size=k_side, replace=True))
            c_op = cand_t[cand_t < 60]
            c_mid = cand_t[(cand_t >= 60) & (cand_t < 150)]
            c_end = cand_t[cand_t >= 150]
            picks = []
            for arr, tk in zip((c_op, c_mid, c_end), (3, 3, 2)):
                if len(arr) > 0:
                    picks.append(rng.choice(arr, size=min(tk, len(arr)), replace=False))
            chosen = np.concatenate(picks) if picks else np.zeros(0, dtype=np.int64)
            if len(chosen) < k_side:
                rem = np.setdiff1d(cand_t, chosen, assume_unique=True)
                chosen = np.concatenate([chosen, rng.choice(rem, size=k_side - len(chosen), replace=False)])
            return np.sort(chosen)

        sel_idx = []
        for gi in range(c1 - c0):
            a, b = int(off[gi]), int(off[gi + 1])
            t_all = np.arange(b - a, dtype=np.int64)
            nonpass = tgts_all[a:b] != fk.PASS_POS
            io = isown_all[a:b]
            for want_own in (1, 0):
                cand = t_all[nonpass & (io == want_own)]
                if len(cand) == 0:
                    cand = t_all[io == want_own]
                if len(cand) == 0:
                    cand = t_all
                sel_idx.append(a + _pick_k(cand))

        idx = np.concatenate(sel_idx)
        all_bits.append(res_c["bits"][idx])
        all_glob.append(res_c["glob"][idx])
        all_tgts.append(res_c["tgts"][idx])
        all_isb.append(res_c["isb"][idx])
        all_isown.append(res_c["isown"][idx])
        all_turns.append(res_c["turns"][idx])
        all_gidx.append(res_c["gidx"][idx] + c0)
        all_hds.append(res_c["game_hds"])
        del res_c

    return {
        "bits": np.concatenate(all_bits, axis=0),
        "glob": np.concatenate(all_glob, axis=0),
        "tgts": np.concatenate(all_tgts, axis=0),
        "isb": np.concatenate(all_isb, axis=0),
        "isown": np.concatenate(all_isown, axis=0),
        "turns": np.concatenate(all_turns, axis=0),
        "gidx": np.concatenate(all_gidx, axis=0),
        "game_hds": np.concatenate(all_hds, axis=0),
    }


def extract_katago_scalars(out_policy, out_value, out_miscvalue, out_ownership, occ_board, tgts, trnb, ib, hdb, model):
    """Build 15 physical KataGo scalar signals per move cleanly in fp32."""
    pol_logits = out_policy[:, 0, :].float()
    plp, pgp, pt1, pent, pt2d, _ = sm.extract_policy_scalars(pol_logits, occ_board, tgts)
    val_probs = torch.softmax(out_value.float(), dim=-1)
    wr = val_probs[:, 0]
    misc = out_miscvalue.float()
    smean = (misc[:, 0] * model.scoremean_multiplier) / 20.0
    slead = (misc[:, 2] * model.lead_multiplier) / 20.0
    sstdev = (F.softplus(misc[:, 1]) * model.scorestdev_multiplier) / 20.0

    own_map = torch.tanh(out_ownership.float()).reshape(len(tgts), 361)
    own_mean = own_map.mean(dim=1)
    tgt_c = tgts.long().clamp(max=360).unsqueeze(1)
    own_at_mv = own_map.gather(1, tgt_c).squeeze(1)
    is_pass = (tgts == fk.PASS_POS).float()
    own_at_mv = torch.where(is_pass > 0.5, torch.zeros_like(own_at_mv), own_at_mv)

    scalars = torch.stack([
        plp, pgp, pt1, pent, pt2d,
        wr, smean, slead, sstdev, own_at_mv, own_mean,
        is_pass, trnb, ib, hdb,
    ], dim=1)
    return scalars, plp, pgp, pt1, pent, wr, slead * 20.0, smean * 20.0, sstdev * 20.0, own_at_mv


def aggregate_c2_val_features(
    n_games, emit_off, res_val, head, probs_m, logp_m, ord_m, attn_m, feat_m,
    pol_logp_m, pol_gap_m, pol_top1_m, pol_ent_m, wr_m, sl_m, sm_m, std_m, own_mv_m, device
):
    """Aggregate per-move KataGo predictions & blunder-tail physics stats per game."""
    turns_m = res_val["turns"].astype(np.int32)
    isown_m = res_val["isown"]
    isb_m = res_val["isb"]
    hds_g = res_val["game_hds"].astype(np.float32)

    ar10 = np.arange(NR, dtype=np.float32)
    er_m = (probs_m * ar10[None, :]).sum(1).astype(np.float32)

    # Exact wr/scoreLead deltas between consecutive plies
    delta_wr_m = np.zeros_like(wr_m)
    delta_sl_m = np.zeros_like(sl_m)
    for g in range(n_games):
        a, b = int(emit_off[g]), int(emit_off[g + 1])
        if b - a >= 2:
            toggle = isb_m[a : b - 1] != isb_m[a + 1 : b]
            wr_after = np.where(toggle, 1.0 - wr_m[a + 1 : b], wr_m[a + 1 : b])
            sl_after = np.where(toggle, -sl_m[a + 1 : b], sl_m[a + 1 : b])
            delta_wr_m[a : b - 1] = wr_after - wr_m[a : b - 1]
            delta_sl_m[a : b - 1] = sl_after - sl_m[a : b - 1]

    p_unw = np.zeros((n_games, 2, NR), dtype=np.float32)
    lp_unw = np.zeros((n_games, 2, NR), dtype=np.float32)
    ord_unw = np.zeros((n_games, 2, NR - 1), dtype=np.float32)
    p_att = np.zeros((n_games, 2, NR), dtype=np.float32)
    lp_att = np.zeros((n_games, 2, NR), dtype=np.float32)
    ord_att = np.zeros((n_games, 2, NR - 1), dtype=np.float32)
    emb_unw = np.zeros((n_games, 2, feat_m.shape[1]), dtype=np.float32)
    emb_att = np.zeros((n_games, 2, feat_m.shape[1]), dtype=np.float32)

    side_stat_rows = [[] for _ in range(2)]

    def _side_stats(idx_arr):
        if len(idx_arr) == 0:
            return np.zeros(89, dtype=np.float32)
        plp = pol_logp_m[idx_arr]
        pgp = pol_gap_m[idx_arr]
        pt1 = pol_top1_m[idx_arr]
        pent = pol_ent_m[idx_arr]
        erm = er_m[idx_arr]
        wrm = wr_m[idx_arr]
        slm = sl_m[idx_arr]
        dwr = delta_wr_m[idx_arr]
        dsl = delta_sl_m[idx_arr]
        stm = std_m[idx_arr]
        owm = own_mv_m[idx_arr]
        trn = turns_m[idx_arr]

        out = []
        for arr in (plp, pgp, erm, dwr, dsl, wrm, slm, stm, owm, pent):
            out.extend([
                float(np.mean(arr)),
                float(np.std(arr)),
                float(np.quantile(arr, 0.10)),
                float(np.quantile(arr, 0.25)),
                float(np.quantile(arr, 0.50)),
                float(np.quantile(arr, 0.75)),
                float(np.quantile(arr, 0.90)),
            ])
        # Tail blunder rates & decision sharpness
        out.extend([
            float(np.mean(pt1)),
            float(np.mean(pgp < -1.5)),
            float(np.mean(pgp < -3.0)),
            float(np.mean(pgp < -5.0)),
            float(np.mean(dwr < -0.05)),
            float(np.mean(dwr < -0.12)),
            float(np.mean(dsl < -2.0)),
            float(np.mean(dsl < -5.0)),
            float(np.mean(owm < -0.5)),
            float(np.mean(owm > 0.5)),
        ])
        for m_st in (trn < 60, (trn >= 60) & (trn < 150), trn >= 150):
            if m_st.any():
                out.extend([float(erm[m_st].mean()), float(plp[m_st].mean()), float(dwr[m_st].mean())])
            else:
                out.extend([0.0, 0.0, 0.0])
        return np.asarray(out, dtype=np.float32)

    for g in range(n_games):
        a, b = int(emit_off[g]), int(emit_off[g + 1])
        io = isown_m[a:b]
        for s_idx, want_own in ((0, 1), (1, 0)):
            loc = np.where(io == want_own)[0] + a
            if len(loc) == 0:
                loc = np.arange(a, b)
            p_s = probs_m[loc]
            lp_s = logp_m[loc]
            o_s = ord_m[loc]
            f_s = feat_m[loc]
            at_s = attn_m[loc]
            at_s = at_s - at_s.max()
            w_s = np.exp(at_s)
            w_s = (w_s / np.maximum(w_s.sum(), 1e-12))[:, None]

            p_unw[g, s_idx] = p_s.mean(0)
            lp_unw[g, s_idx] = lp_s.mean(0)
            ord_unw[g, s_idx] = o_s.mean(0)
            emb_unw[g, s_idx] = f_s.mean(0)

            p_att[g, s_idx] = (p_s * w_s).sum(0)
            lp_att[g, s_idx] = (lp_s * w_s).sum(0)
            ord_att[g, s_idx] = (o_s * w_s).sum(0)
            emb_att[g, s_idx] = (f_s * w_s).sum(0)

            side_stat_rows[s_idx].append(_side_stats(loc))

    stat_names = []
    for sname in ("own", "opp"):
        for vname in ("plp", "pgp", "er_mv", "dwr", "dsl", "wr", "sl", "stdev", "own_mv", "pent"):
            for st in ("mu", "sd", "q10", "q25", "q50", "q75", "q90"):
                stat_names.append(f"c2_{sname}_{vname}_{st}")
        for xname in ("top1", "gap15", "gap30", "gap50", "dwr05", "dwr12", "dsl2", "dsl5", "own_bad", "own_good"):
            stat_names.append(f"c2_{sname}_{xname}")
        for stg in ("op", "mid", "end"):
            for mnm in ("er", "plp", "dwr"):
                stat_names.append(f"c2_{sname}_{stg}_{mnm}")

    with torch.no_grad():
        ea_t = torch.from_numpy(emb_att.reshape(-1, feat_m.shape[1])).to(device)
        bag_ce_logits = head.head_bag_ce(ea_t).float().cpu().numpy().reshape(n_games, 2, NR)
        bag_ord_logits = torch.sigmoid(head.head_bag_ord(ea_t)).float().cpu().numpy().reshape(n_games, 2, NR - 1)
    bag_ce_probs = np.exp(bag_ce_logits - bag_ce_logits.max(2, keepdims=True))
    bag_ce_probs /= bag_ce_probs.sum(2, keepdims=True)
    bag_ord_probs = np.stack([cum_to_probs_np(bag_ord_logits[:, 0]), cum_to_probs_np(bag_ord_logits[:, 1])], axis=1)
    bag_probs = 0.6 * bag_ce_probs + 0.4 * bag_ord_probs

    st_own = np.stack(side_stat_rows[0], axis=0)
    st_opp = np.stack(side_stat_rows[1], axis=0)
    diff_st = st_opp - st_own
    stat_names.extend([f"c2_diff_{n.split('_', 2)[2]}" for n in stat_names[: st_own.shape[1]]])

    er_att_own = (bag_probs[:, 0] * ar10[None, :]).sum(1)
    er_att_opp = (bag_probs[:, 1] * ar10[None, :]).sum(1)
    er_unw_own = (p_unw[:, 0] * ar10[None, :]).sum(1)
    er_unw_opp = (p_unw[:, 1] * ar10[None, :]).sum(1)
    cos_emb = (emb_att[:, 0] * emb_att[:, 1]).sum(1) / np.maximum(
        np.linalg.norm(emb_att[:, 0], axis=1) * np.linalg.norm(emb_att[:, 1], axis=1), 1e-6
    )
    isb_g = np.array([isb_m[emit_off[g]] for g in range(n_games)], dtype=np.float32)
    meta_cols = np.stack([
        er_att_own, er_att_opp, er_att_opp - er_att_own,
        er_unw_own, er_unw_opp, er_unw_opp - er_unw_own,
        cos_emb, hds_g, isb_g, (2.0 * isb_g - 1.0) * hds_g,
    ], axis=1).astype(np.float32)
    stat_names.extend([
        "c2_er_att_own", "c2_er_att_opp", "c2_er_att_diff",
        "c2_er_unw_own", "c2_er_unw_opp", "c2_er_unw_diff",
        "c2_cos_emb", "c2_hd", "c2_isb", "c2_hdsgn",
    ])
    X_stats = np.nan_to_num(np.hstack([st_own, st_opp, diff_st, meta_cols]), nan=0.0).astype(np.float32)

    return dict(
        p_unw=p_unw, lp_unw=lp_unw, ord_unw=ord_unw,
        p_att=p_att, lp_att=lp_att, ord_att=ord_att,
        bag_ce_logits=bag_ce_logits.astype(np.float32),
        bag_ord_probs=bag_ord_probs.astype(np.float32),
        bag_probs=bag_probs.astype(np.float32),
        emb_unw=emb_unw, emb_att=emb_att,
        X_stats=X_stats, stat_names=np.array(stat_names),
    )


def main():
    t0 = time.time()
    os.makedirs(PILOT_DIR, exist_ok=True)
    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    log("=== B500 Step 3D: Contender 2 (Unfrozen KataGo b18c384nbt blocks 14..17 + Mode B) ===")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model, _, _ = load_model(CKPT_KG_PATH, use_swa=False, device=device, pos_len=19, verbose=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    # Unfreeze conv/linear parameters inside blocks 14..17; keep norm scale/bias & stats frozen in eval()
    unfrozen_params = []
    ref_anchors = []
    n_blocks = len(model.blocks)
    for bi in range(UNFREEZE_FROM, n_blocks):
        for pname, p in model.blocks[bi].named_parameters():
            if not (".norm." in pname or ".normg." in pname or pname.endswith(".gamma") or pname.endswith(".beta")):
                p.requires_grad = True
                unfrozen_params.append(p)
                ref_anchors.append(p.detach().clone())

    head = sm.MoveStateActionHead(trunk_ch=384, n_scalar=15, feat_dim=192, nr=NR).to(device)
    unpacker = fk.BitUnpacker(device=device)
    meta_1 = fk.build_fox_metadata_tensor(1, device=device)
    n_unfrozen = sum(p.numel() for p in unfrozen_params)
    log(f"KataGo unfrozen params (blocks {UNFREEZE_FROM}..{n_blocks-1}): {n_unfrozen:,}, Head params: {sum(p.numel() for p in head.parameters()):,}")
    assert n_unfrozen > 1_000_000, f"Unexpectedly small unfrozen params: {n_unfrozen}"

    val_data = load_npz(VAL_SGFS_NPZ)

    if os.path.exists(OUT_CKPT):
        log(f"Loading existing C2 checkpoint: {OUT_CKPT}")
        with open(OUT_CKPT, "rb") as f:
            ck = torch.load(f, map_location=device, weights_only=False)
        for bi in range(UNFREEZE_FROM, n_blocks):
            model.blocks[bi].load_state_dict(ck["blocks_tail"][str(bi)])
        head.load_state_dict(ck["head"])
    else:
        tr_all = load_npz(TRAIN_POOL_NPZ)
        tr_y_all = tr_all["y"].astype(np.int64)
        # Sample exact TRAIN_PER_RANK=3200 games per rank = 32,000 games
        rng_s = np.random.default_rng(SEED)
        sel_g = []
        for r in range(NR):
            idx_r = np.where(tr_y_all == r)[0]
            assert len(idx_r) >= TRAIN_PER_RANK
            sel_g.append(np.sort(rng_s.choice(idx_r, size=TRAIN_PER_RANK, replace=False)))
        sel_g = np.concatenate(sel_g)
        tr_sgfs = tr_all["sgf"][sel_g].tolist()
        tr_cols = tr_all["color"][sel_g].tolist()
        tr_y = tr_y_all[sel_g]
        tr_hd = tr_all["hd"][sel_g].astype(np.int64)
        del tr_all

        n_tr_g = len(tr_sgfs)
        log(f"Extracting Mode B approx_14_19 bag16 features for {n_tr_g:,} train games...")
        t_fe0 = time.time()
        tr_feats = extract_kg_bag16_chunked(tr_sgfs, tr_cols, k_side=BAG_SIZE, seed=SEED, chunk_games=4000)
        log(f"Extracted {len(tr_feats['tgts']):,} moves ({len(tr_feats['tgts'])//BAG_SIZE:,} pure 8-move bags) in {time.time()-t_fe0:.2f}s")

        opp_y = compute_exact_opp_ranks(tr_y, tr_hd, tr_cols)
        bag_y = np.empty(n_tr_g * 2, dtype=np.int64)
        bag_y[0::2] = tr_y
        bag_y[1::2] = opp_y

        isown_chk = tr_feats["isown"].reshape(n_tr_g * 2, BAG_SIZE)
        assert (isown_chk[0::2] == 1).all() and (isown_chk[1::2] == 0).all(), "C2 Bag side integrity failed!"

        bits_bags = tr_feats["bits"].reshape(n_tr_g * 2, BAG_SIZE, fk.BYTEDATA_LEN)
        glob_bags = tr_feats["glob"].reshape(n_tr_g * 2, BAG_SIZE, fk.NUM_GLOBAL_FEATURES)
        tgts_bags = tr_feats["tgts"].reshape(n_tr_g * 2, BAG_SIZE)
        isb_bags = tr_feats["isb"].reshape(n_tr_g * 2, BAG_SIZE)
        turns_bags = tr_feats["turns"].reshape(n_tr_g * 2, BAG_SIZE)
        hd_bags = np.repeat(tr_hd, 2)[:, None].repeat(BAG_SIZE, axis=1)
        del tr_feats

        n_bags_tot = n_tr_g * 2
        steps_per_ep = n_bags_tot // BATCH_BAGS
        total_steps = int(round(EPOCHS * steps_per_ep))
        log(f"Training C2 for {EPOCHS} epochs = {total_steps} steps (bs={BATCH_POS} = {BATCH_BAGS}x{BAG_SIZE}, lr_bb={LR_BACKBONE}, lr_hd={LR_HEAD})")

        opt = torch.optim.AdamW([
            {"params": unfrozen_params, "lr": LR_BACKBONE, "weight_decay": 1e-4},
            {"params": head.parameters(), "lr": LR_HEAD, "weight_decay": 1e-3},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-6)
        scaler = GradScaler("cuda")
        rng = np.random.default_rng(SEED + 1)
        ord_thr = torch.arange(NR - 1, device=device)[None, :]

        model.eval()
        head.train()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        perm = rng.permutation(n_bags_tot)
        ptr = 0
        t_tr0 = time.time()
        loss_acc, acc_b_acc, steps_done = 0.0, 0.0, 0

        for step in range(1, total_steps + 1):
            if ptr + BATCH_BAGS > n_bags_tot:
                perm = rng.permutation(n_bags_tot)
                ptr = 0
            b_idx = perm[ptr : ptr + BATCH_BAGS]
            ptr += BATCH_BAGS

            pb = torch.from_numpy(bits_bags[b_idx].reshape(BATCH_POS, fk.BYTEDATA_LEN)).to(device, non_blocking=True)
            gb = torch.from_numpy(glob_bags[b_idx].reshape(BATCH_POS, fk.NUM_GLOBAL_FEATURES)).to(device=device, dtype=torch.float32, non_blocking=True)
            tb = torch.from_numpy(tgts_bags[b_idx].reshape(BATCH_POS)).to(device, non_blocking=True)
            ib = torch.from_numpy(isb_bags[b_idx].reshape(BATCH_POS).astype(np.float32)).to(device, non_blocking=True)
            trnb = torch.from_numpy(turns_bags[b_idx].reshape(BATCH_POS).astype(np.float32) / 300.0).to(device, non_blocking=True)
            hdb = torch.from_numpy(hd_bags[b_idx].reshape(BATCH_POS).astype(np.float32)).to(device, non_blocking=True)
            yb = torch.from_numpy(bag_y[b_idx]).to(device, dtype=torch.long, non_blocking=True)
            ym = yb.repeat_interleave(BAG_SIZE)
            mb = meta_1.expand(BATCH_POS, -1)

            x = unpacker.unpack(pb, dtype=torch.float32)
            syms = torch.randint(0, 8, (BATCH_POS,), device=device)
            x, tb = unpacker.apply_d4_per_sample(x, tb, syms)
            occ = (x[:, 1] + x[:, 2]).reshape(BATCH_POS, 361)

            opt.zero_grad(set_to_none=True)
            with autocast("cuda", dtype=torch.float16):
                out_fp32, out_policy, out_value, out_miscvalue, out_ownership, _ = fk.katago_split_forward(
                    model, x, gb, mb, unfreeze_from=UNFREEZE_FROM, amp_frozen=True
                )

            scalars, plp, pgp, pt1, pent, wr, sl, smn, std, own_mv = extract_katago_scalars(
                out_policy, out_value, out_miscvalue, out_ownership, occ, tb, trnb, ib, hdb, model
            )
            feat, m_ce, m_ord, attn_l = head.forward_moves(out_fp32, tb, scalars)
            b_ce, b_ord, w_imp = head.forward_bags(feat, attn_l, bag_size=BAG_SIZE)

            loss_bce = F.cross_entropy(b_ce, yb, label_smoothing=0.02)
            yb_ord = (yb[:, None] > ord_thr).float()
            loss_bord = F.binary_cross_entropy_with_logits(b_ord, yb_ord)

            loss_mce = F.cross_entropy(m_ce, ym, label_smoothing=0.03)
            ym_ord = (ym[:, None] > ord_thr).float()
            loss_mord = F.binary_cross_entropy_with_logits(m_ord, ym_ord)

            loss_pol = -plp.mean()
            l2_anc = torch.zeros((), device=device)
            for p, p0 in zip(unfrozen_params, ref_anchors):
                l2_anc = l2_anc + (p - p0).square().mean()
            l2_anc = l2_anc / max(len(unfrozen_params), 1)
            attn_ent = -(w_imp * torch.log(w_imp.clamp(min=1e-6))).sum(dim=1).mean()

            loss = (
                0.45 * loss_bce
                + 0.25 * loss_bord
                + 0.20 * loss_mce
                + 0.10 * loss_mord
                + 0.05 * loss_pol
                + 1e-3 * l2_anc
                - 0.01 * attn_ent
            )

            loss_val = float(loss.item())
            assert math.isfinite(loss_val), f"Non-finite C2 loss at step {step}: {loss_val}"

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(unfrozen_params + list(head.parameters()), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

            loss_acc += loss_val
            acc_b_acc += float((b_ce.detach().argmax(1) == yb).float().mean().item())
            steps_done += 1

            if step == 1 or step % 400 == 0 or step == total_steps:
                el = time.time() - t_tr0
                pos_s = (step * BATCH_POS) / max(el, 1e-6)
                vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else 0.0
                log(
                    f"  [C2 step {step:4d}/{total_steps}] loss={loss_acc/steps_done:.4f} "
                    f"(bce={loss_bce.item():.3f} bord={loss_bord.item():.3f} pol={loss_pol.item():.3f}) "
                    f"bag_acc={acc_b_acc/steps_done:.3f} | {pos_s:,.0f} pos/s | VRAM={vram_gb:.2f}GB | {el/60:.1f}m"
                )
                loss_acc, acc_b_acc, steps_done = 0.0, 0.0, 0

        blocks_tail = {str(bi): model.blocks[bi].state_dict() for bi in range(UNFREEZE_FROM, n_blocks)}
        save_torch_atomic({"blocks_tail": blocks_tail, "head": head.state_dict()}, OUT_CKPT)
        del bits_bags, glob_bags, tgts_bags, isb_bags, turns_bags, hd_bags, ref_anchors
        log(f"Saved C2 checkpoint to {OUT_CKPT}")

    torch.cuda.empty_cache()

    # ALL-moves Validation Inference
    model.eval()
    head.eval()
    t_fe_v0 = time.time()
    val_sgfs = val_data["sgf"].tolist()
    val_cols = val_data["color"].tolist()
    val_y = val_data["y"].astype(np.int64)
    val_res = fk.featurize_games_fast(val_sgfs, val_cols, mode=fk.MODE_APPROX_14_19, num_threads=12)
    n_moves_v = len(val_res["tgts"])
    emit_off = val_res["game_off"]
    log(f"Val ALL-moves KataGo Mode B extracted {n_moves_v:,} positions in {time.time()-t_fe_v0:.2f}s")

    probs_m = np.empty((n_moves_v, NR), dtype=np.float32)
    logp_m = np.empty((n_moves_v, NR), dtype=np.float32)
    ord_m = np.empty((n_moves_v, NR - 1), dtype=np.float32)
    attn_m = np.empty(n_moves_v, dtype=np.float32)
    feat_m = np.empty((n_moves_v, 192), dtype=np.float32)
    pol_logp_m = np.empty(n_moves_v, dtype=np.float32)
    pol_gap_m = np.empty(n_moves_v, dtype=np.float32)
    pol_top1_m = np.empty(n_moves_v, dtype=np.float32)
    pol_ent_m = np.empty(n_moves_v, dtype=np.float32)
    wr_m = np.empty(n_moves_v, dtype=np.float32)
    sl_m = np.empty(n_moves_v, dtype=np.float32)
    sm_m = np.empty(n_moves_v, dtype=np.float32)
    std_m = np.empty(n_moves_v, dtype=np.float32)
    own_mv_m = np.empty(n_moves_v, dtype=np.float32)

    t_gpu_inf0 = time.time()
    inf_bs = 512
    hds_per_move = val_res["game_hds"][val_res["gidx"]].astype(np.float32)
    with torch.no_grad():
        for s in range(0, n_moves_v, inf_bs):
            e = min(s + inf_bs, n_moves_v)
            bs = e - s
            pb = torch.from_numpy(val_res["bits"][s:e]).to(device)
            gb = torch.from_numpy(val_res["glob"][s:e].astype(np.float32)).to(device)
            tb = torch.from_numpy(val_res["tgts"][s:e]).to(device, dtype=torch.long)
            ib = torch.from_numpy(val_res["isb"][s:e].astype(np.float32)).to(device)
            trnb = torch.from_numpy(val_res["turns"][s:e].astype(np.float32) / 300.0).to(device)
            hdb = torch.from_numpy(hds_per_move[s:e]).to(device)
            mb = meta_1.expand(bs, -1)

            x = unpacker.unpack(pb, dtype=torch.float32)
            occ = (x[:, 1] + x[:, 2]).reshape(bs, 361)
            with autocast("cuda", dtype=torch.float16):
                out_fp32, out_policy, out_value, out_miscvalue, out_ownership, _ = fk.katago_split_forward(
                    model, x, gb, mb, unfreeze_from=UNFREEZE_FROM, amp_frozen=True
                )

            scalars, plp, pgp, pt1, pent, wr, sl, smn, std, own_mv = extract_katago_scalars(
                out_policy, out_value, out_miscvalue, out_ownership, occ, tb, trnb, ib, hdb, model
            )
            feat, m_ce, m_ord, attn_l = head.forward_moves(out_fp32, tb, scalars)

            lp_cls = F.log_softmax(m_ce.float(), dim=-1)
            p_cls = lp_cls.exp()
            probs_m[s:e] = p_cls.cpu().numpy()
            logp_m[s:e] = (lp_cls - lp_cls.mean(1, keepdim=True)).cpu().numpy()
            ord_m[s:e] = torch.sigmoid(m_ord.float()).cpu().numpy()
            attn_m[s:e] = attn_l.float().cpu().numpy()
            feat_m[s:e] = feat.float().cpu().numpy()
            pol_logp_m[s:e] = plp.cpu().numpy()
            pol_gap_m[s:e] = pgp.cpu().numpy()
            pol_top1_m[s:e] = pt1.cpu().numpy()
            pol_ent_m[s:e] = pent.cpu().numpy()
            wr_m[s:e] = wr.cpu().numpy()
            sl_m[s:e] = sl.cpu().numpy()
            sm_m[s:e] = smn.cpu().numpy()
            std_m[s:e] = std.cpu().numpy()
            own_mv_m[s:e] = own_mv.cpu().numpy()

    inf_el = time.time() - t_gpu_inf0
    log(f"Val ALL-moves GPU inference: {n_moves_v:,} pos in {inf_el:.1f}s ({n_moves_v/inf_el:,.0f} pos/s)")

    agg = aggregate_c2_val_features(
        len(val_y), emit_off, val_res, head,
        probs_m, logp_m, ord_m, attn_m, feat_m,
        pol_logp_m, pol_gap_m, pol_top1_m, pol_ent_m, wr_m, sl_m, sm_m, std_m, own_mv_m, device,
    )
    save_npz_atomic(OUT_VAL_NPZ, **agg, y=val_y, key=val_data["key"], inner_fold=val_data["inner_fold"])

    a4d = (val_y >= 3) & (val_y <= 7)
    def _eval_1g(name, P):
        pr = pick(P)
        sc = score_arr(pr, val_y)
        pc = np.clip(P, 1e-7, 1.0); pc /= pc.sum(1, keepdims=True)
        nll = float(-np.log(pc[np.arange(len(val_y)), val_y]).mean())
        log(f"  [C2 1-game {name:20s}] score={sc.mean():.4f} | A..4D={sc[a4d].mean():.4f} | acc={(pr==val_y).mean():.4f} | off1={(np.abs(pr-val_y)<=1).mean():.4f} | NLL={nll:.4f}")
        return float(sc.mean())

    s_unw = _eval_1g("own_move_unweighted", agg["p_unw"][:, 0])
    s_att_mv = _eval_1g("own_move_attn_weight", agg["p_att"][:, 0])
    s_bag = _eval_1g("own_bag_attn_head", agg["bag_probs"][:, 0])

    ifold = val_data["inner_fold"]
    X_pr = np.hstack([
        agg["bag_ce_logits"][:, 0], agg["bag_ce_logits"][:, 1],
        agg["lp_att"][:, 0], agg["lp_att"][:, 1],
        agg["X_stats"][:, -10:],
    ])
    p_pr = np.zeros((len(val_y), NR), dtype=np.float32)
    for k in range(5):
        tr_m, va_m = ifold != k, ifold == k
        sc = RobustScaler()
        Ztr = np.clip(sc.fit_transform(X_pr[tr_m]), -6.0, 6.0)
        Zva = np.clip(sc.transform(X_pr[va_m]), -6.0, 6.0)
        clf = LogisticRegression(C=0.1, max_iter=300, tol=1e-3)
        clf.fit(Ztr, val_y[tr_m])
        p_pr[va_m] = clf.predict_proba(Zva).astype(np.float32)
    s_probe = _eval_1g("own+opp_LR_probe", p_pr)
    assert max(s_unw, s_bag, s_probe) >= 0.35, "C2 validation score collapsed < 0.35!"

    log(f"Step 3D finished in {(time.time() - t0)/60:.2f}m")
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()
