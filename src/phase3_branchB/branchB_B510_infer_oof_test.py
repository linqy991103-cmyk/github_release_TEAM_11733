"""Phase 2 Part 2A Step 2: Crash-proof, shard-resumable B510 inference for Test (10k, 5-fold shared prefix) & Train OOF (197,554 games)."""

import os
import sys
import csv
import glob
import copy
import time
import argparse
from concurrent.futures import ThreadPoolExecutor

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BRANCH_DIR = r"D:\圍棋\分支B"
KATAGO_PY_DIR = os.path.join(BRANCH_DIR, "katago_py")
if BRANCH_DIR not in sys.path:
    sys.path.insert(0, BRANCH_DIR)
if KATAGO_PY_DIR not in sys.path:
    sys.path.insert(0, KATAGO_PY_DIR)

import numpy as np
import pandas as pd
import torch
from torch.amp import autocast

import b500_fast_kgfeat as fk
import b500_se_model as sm
import b500_condpol as cp
from katago.train.load_model import load_model

CLAUDE_DIR = r"D:\圍棋\Claude\棋力預測\程式"
Z30_PATH = os.path.join(CLAUDE_DIR, "work_v10.3", "pergame_v10.3.0.npz")
FTHALL_TEST_PATH = os.path.join(CLAUDE_DIR, "work_v10.6", "fthall_test.npz")
TRAIN_CSV_DIR = r"D:\圍棋\Data_set\棋力預測\train"
TEST_CSV_DIR = r"D:\圍棋\Data_set\棋力預測\test"

WORK_DIR = os.path.join(BRANCH_DIR, "work")
PROD_DIR = os.path.join(WORK_DIR, "b510_prod")
SHARD_DIR = os.path.join(PROD_DIR, "infer_shards")
B3_SUBSET_NPZ = os.path.join(WORK_DIR, "b3_allmoves_subset198k.npz")
B3_META_NPZ = os.path.join(WORK_DIR, "b3_meta_folds.npz")
CKPT_KG_PATH = os.path.join(KATAGO_PY_DIR, "b18c384nbt-humanv0.ckpt")

TEST_OUT_NPZ = os.path.join(PROD_DIR, "b510_allmoves_test.npz")
OOF_OUT_NPZ = os.path.join(PROD_DIR, "b510_allmoves_subset198k.npz")
FOLD0_VAL_NPZ = os.path.join(PROD_DIR, "b510_fold0_val_check.npz")
LOG_PATH = os.path.join(PROD_DIR, "B510_infer_oof_test.log")

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
NR = 10
UNFREEZE_FROM = 14
SHARD_GAMES = 2000
N_G_SUB = 197554
N_G_TEST = 10000


def _str2bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "t", "yes", "y"):
        return True
    if s in ("0", "false", "f", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got {v!r}")


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    os.makedirs(PROD_DIR, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def load_npz(path):
    with open(path, "rb") as fh:
        z = np.load(fh, allow_pickle=True)
        return {k: z[k] for k in z.files}


def save_npz_atomic(path, **kwargs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, **kwargs)
    os.replace(tmp, path)


def calc_e3(s_arr, c_arr):
    ok = c_arr > 0
    cs = np.maximum(c_arr.astype(np.float64), 1.0)[:, None]
    m = s_arr.astype(np.float64) / cs
    m = m - m.mean(1, keepdims=True)
    mc = np.where(ok[:, None], m, 0.0)
    z = (mc * cs) / 3.0
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    p /= np.maximum(p.sum(1, keepdims=True), 1e-12)
    ex = (p * np.arange(NR, dtype=np.float64)[None, :]).sum(1)
    return np.where(ok, ex, np.nan)


def aggregate_shard_moves(n_games, res, lpt_m, wlpt_m, gap_m, top1_m, ent_m, wm_m, lpt_folds_m=None):
    isown_m = res["isown"]
    turns_m = res["turns"].astype(np.int32)
    gidx_m = res["gidx"]
    phase_m = np.where(turns_m < 60, 1, np.where(turns_m < 150, 2, 3))

    sums_lpt = np.zeros((2, 4, n_games, NR), dtype=np.float32)
    sums_wlpt = np.zeros((2, 4, n_games, NR), dtype=np.float32)
    sums_gap = np.zeros((2, 4, n_games, NR), dtype=np.float32)
    sums_top1 = np.zeros((2, 4, n_games, NR), dtype=np.float32)
    sums_ent = np.zeros((2, 4, n_games, NR), dtype=np.float32)
    cnts = np.zeros((2, 4, n_games), dtype=np.float32)
    wcnts = np.zeros((2, 4, n_games), dtype=np.float32)
    sums_lpt_folds = np.zeros((5, 2, 4, n_games, NR), dtype=np.float32) if lpt_folds_m is not None else None

    for s_idx, want_own in ((0, 1), (1, 0)):
        smask = isown_m == want_own
        if smask.any():
            gs = gidx_m[smask]
            np.add.at(sums_lpt[s_idx, 0], gs, lpt_m[smask])
            np.add.at(sums_wlpt[s_idx, 0], gs, wlpt_m[smask])
            np.add.at(sums_gap[s_idx, 0], gs, gap_m[smask])
            np.add.at(sums_top1[s_idx, 0], gs, top1_m[smask])
            np.add.at(sums_ent[s_idx, 0], gs, ent_m[smask])
            np.add.at(cnts[s_idx, 0], gs, 1.0)
            np.add.at(wcnts[s_idx, 0], gs, wm_m[smask])
            if lpt_folds_m is not None:
                for fk_i in range(5):
                    np.add.at(sums_lpt_folds[fk_i, s_idx, 0], gs, lpt_folds_m[fk_i, smask])
            for ph in (1, 2, 3):
                pm = smask & (phase_m == ph)
                if pm.any():
                    gp = gidx_m[pm]
                    np.add.at(sums_lpt[s_idx, ph], gp, lpt_m[pm])
                    np.add.at(sums_wlpt[s_idx, ph], gp, wlpt_m[pm])
                    np.add.at(sums_gap[s_idx, ph], gp, gap_m[pm])
                    np.add.at(sums_top1[s_idx, ph], gp, top1_m[pm])
                    np.add.at(sums_ent[s_idx, ph], gp, ent_m[pm])
                    np.add.at(cnts[s_idx, ph], gp, 1.0)
                    np.add.at(wcnts[s_idx, ph], gp, wm_m[pm])
                    if lpt_folds_m is not None:
                        for fk_i in range(5):
                            np.add.at(sums_lpt_folds[fk_i, s_idx, ph], gp, lpt_folds_m[fk_i, pm])

    out = dict(
        sums_lpt=sums_lpt, sums_wlpt=sums_wlpt,
        sums_gap=sums_gap, sums_top1=sums_top1, sums_ent=sums_ent,
        cnts=cnts, wcnts=wcnts,
    )
    if sums_lpt_folds is not None:
        out["sums_lpt_folds"] = sums_lpt_folds
    return out


def verify_and_prepare_index():
    """Verify 100% zero-leakage alignment across Z30, subset198k, and b3_meta_folds."""
    log("Verifying Z30 <-> b3_allmoves_subset198k <-> b3_meta_folds zero-leakage alignment...")
    z30 = load_npz(Z30_PATH)
    b3_sub = load_npz(B3_SUBSET_NPZ)
    meta = load_npz(B3_META_NPZ)

    z30_keys = b3_sub["key"].astype(str)
    cols_v1nn = [str(c) for c in z30["cols_v1nn"]]
    idx_hd = cols_v1nn.index("hd")
    idx_isb = cols_v1nn.index("is_black")

    hd_tr_z30 = z30["X_v1nn"][:, idx_hd].astype(np.int64)
    isb_tr_z30 = z30["X_v1nn"][:, idx_isb].astype(np.int64)
    hd_te_z30 = z30["Xt_v1nn"][:, idx_hd].astype(np.int64)
    isb_te_z30 = z30["Xt_v1nn"][:, idx_isb].astype(np.int64)

    key_1m = meta["key_1m"].astype(str)
    key_to_1m = {k: i for i, k in enumerate(key_1m)}
    idx_1m = np.array([key_to_1m[k] for k in z30_keys], dtype=np.int64)
    fold_sub = meta["fold_1m"].astype(np.int64)[idx_1m]
    hd_sub = meta["hd_1m"].astype(np.int64)[idx_1m]
    pid_sub = np.array([str(x) for x in meta["pid_1m"]])[idx_1m]

    assert len(z30_keys) == len(hd_tr_z30) == N_G_SUB, f"Expected {N_G_SUB} games, got {len(z30_keys)}"
    assert (hd_sub == hd_tr_z30).all(), "hd mismatch between meta and Z30!"
    q_of_flat = np.repeat(np.arange(len(z30["cvf"])), np.diff(z30["q_off"]))
    assert (fold_sub[z30["q_flat"]] == z30["cvf"][q_of_flat]).all(), "Fold leakage vs Z30 cvf detected!"
    assert len(hd_te_z30) == N_G_TEST

    log(f"Alignment PASS: N_tr={N_G_SUB:,} (HD<=1={(hd_sub<=1).sum():,}, HD>=2={(hd_sub>=2).sum():,}), N_te={N_G_TEST:,}, 465,560 query cvf 100% verified.")
    return dict(
        z30_keys=z30_keys,
        fold_sub=fold_sub,
        hd_sub=hd_sub,
        pid_sub=pid_sub,
        isb_tr=isb_tr_z30,
        hd_te=hd_te_z30,
        isb_te=isb_te_z30,
    )


def load_base_katago_and_teacher(device, cl: bool):
    model, _, _ = load_model(CKPT_KG_PATH, use_swa=False, device=device, pos_len=19, verbose=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    n_blocks = len(model.blocks)
    teacher_tail = copy.deepcopy(
        torch.nn.ModuleList([model.blocks[bi] for bi in range(UNFREEZE_FROM, n_blocks)])
    ).to(device).eval()
    for p in teacher_tail.parameters():
        p.requires_grad = False
    if cl:
        model.to(memory_format=torch.channels_last)
        teacher_tail.to(memory_format=torch.channels_last)
    return model, teacher_tail


def load_fold_tail_and_head(model, fold_k, device, cl: bool):
    n_blocks = len(model.blocks)
    ck_path = os.path.join(PROD_DIR, f"b510_kg_fold{fold_k}.pt")
    with open(ck_path, "rb") as fh:
        ck = torch.load(fh, map_location=device, weights_only=False)
    tail_k = copy.deepcopy(
        torch.nn.ModuleList([model.blocks[bi] for bi in range(UNFREEZE_FROM, n_blocks)])
    ).to(device).eval()
    for li, bi in enumerate(range(UNFREEZE_FROM, n_blocks)):
        tail_k[li].load_state_dict(ck["blocks_tail"][str(bi)])
    for p in tail_k.parameters():
        p.requires_grad = False
    if cl:
        tail_k.to(memory_format=torch.channels_last)

    head_k = cp.ResidualCondPolHead(
        in_ch=384,
        mid=192,
        n_ctx=3,
        n_prec_scalars=6,
        nr=NR,
        w_clip=float(ck.get("w_clip", 0.8)),
        use_ctx=bool(ck.get("use_ctx", False)),
        allow_pass_delta=bool(ck.get("allow_pass_delta", False)),
    ).to(device).eval()
    head_k.load_state_dict(ck["head"])
    for p in head_k.parameters():
        p.requires_grad = False
    return tail_k, head_k, ck


def run_test_stage(idx_info, unpacker, meta_1, device, bs, cl):
    log(f"\n=== Stage TEST: 10,000 Test Games (5-fold shared-prefix, bs={bs}, cl={cl}, fp32 head) ===")
    os.makedirs(SHARD_DIR, exist_ok=True)
    hd_te = idx_info["hd_te"]
    isb_te = idx_info["isb_te"]

    te_sgfs, te_cols = [], []
    for fn in ("rank_prediction_test_public.csv", "rank_prediction_test_private.csv"):
        q_df = pd.read_csv(os.path.join(TEST_CSV_DIR, fn), dtype=str, keep_default_na=False)
        for i in range(len(q_df)):
            for j in range(1, int(q_df.loc[i, "num_games"]) + 1):
                te_sgfs.append(q_df.loc[i, f"sgf_{j}"])
                te_cols.append(q_df.loc[i, f"color_{j}"].strip())
    assert len(te_sgfs) == N_G_TEST, f"Expected {N_G_TEST} test games, got {len(te_sgfs)}"
    te_isb_chk = np.array([1 if c.upper() == "B" else 0 for c in te_cols], dtype=np.int64)
    assert (te_isb_chk == isb_te).all(), "Test color mismatch vs Z30 Xt_v1nn is_black!"

    shards = [(si, si * SHARD_GAMES, min((si + 1) * SHARD_GAMES, N_G_TEST)) for si in range((N_G_TEST + SHARD_GAMES - 1) // SHARD_GAMES)]
    todo = [sh for sh in shards if not os.path.exists(os.path.join(SHARD_DIR, f"test_s{sh[0]:03d}.npz"))]
    log(f"Test shards total={len(shards)}, todo={len(todo)}")

    if todo:
        model, teacher_tail = load_base_katago_and_teacher(device, cl)
        fold_tails, heads = [], []
        for k in range(5):
            tk, hk, _ = load_fold_tail_and_head(model, k, device, cl)
            fold_tails.append(tk)
            heads.append(hk)

        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t_st = time.time()
        pos_done = 0

        with ThreadPoolExecutor(max_workers=1) as pool:
            def _submit(sh):
                _, a, b = sh
                return pool.submit(fk.featurize_games_fast, te_sgfs[a:b], te_cols[a:b], mode=fk.MODE_APPROX_14_19, num_threads=12)

            fut = _submit(todo[0])
            for ti, sh in enumerate(todo):
                si, a, b = sh
                res = fut.result()
                if ti + 1 < len(todo):
                    fut = _submit(todo[ti + 1])

                n_sh = b - a
                assert (res["game_hds"].astype(np.int64) == hd_te[a:b]).all(), f"Test shard {si} HD mismatch vs Z30!"
                n_mv = len(res["tgts"])
                pos_done += n_mv
                hds_mv = res["game_hds"][res["gidx"]].astype(np.float32)

                lpt_m = np.empty((n_mv, NR), dtype=np.float32)
                wlpt_m = np.empty((n_mv, NR), dtype=np.float32)
                gap_m = np.empty((n_mv, NR), dtype=np.float32)
                top1_m = np.empty((n_mv, NR), dtype=np.float32)
                ent_m = np.empty((n_mv, NR), dtype=np.float32)
                wm_m = np.empty(n_mv, dtype=np.float32)
                lpt_folds_m = np.empty((5, n_mv, NR), dtype=np.float32)

                with torch.inference_mode():
                    for s in range(0, n_mv, bs):
                        e = min(s + bs, n_mv)
                        cur_bs = e - s
                        pb = torch.from_numpy(res["bits"][s:e]).to(device, non_blocking=True)
                        gb = torch.from_numpy(res["glob"][s:e].astype(np.float32)).to(device, non_blocking=True)
                        tb = torch.from_numpy(res["tgts"][s:e]).to(device, dtype=torch.long, non_blocking=True)
                        ib = torch.from_numpy(res["isb"][s:e].astype(np.float32)).to(device, non_blocking=True)
                        trnb = torch.from_numpy(res["turns"][s:e].astype(np.float32) / 300.0).to(device, non_blocking=True)
                        hdb = torch.from_numpy(hds_mv[s:e]).to(device, non_blocking=True)
                        mb = meta_1.expand(cur_bs, -1)

                        x = unpacker.unpack(pb, dtype=torch.float32)
                        occ = (x[:, 1] + x[:, 2]).reshape(cur_bs, 361)
                        if cl:
                            x = x.to(memory_format=torch.channels_last)
                        ctx_t = torch.stack([trnb, ib, hdb], dim=1)
                        cache = {}
                        acc_lpt = acc_wlpt = acc_gap = acc_t1 = acc_ent = acc_wm = None

                        def _cb(k, f_k, p_ref_k):
                            nonlocal acc_lpt, acc_wlpt, acc_gap, acc_t1, acc_ent, acc_wm
                            if "pl" not in cache:
                                pl_b = p_ref_k[:, 0, :].float()
                                b_plp, b_pgp, _, b_ent, _, _ = sm.extract_policy_scalars(pl_b, occ, tb)
                                cache["pl"] = pl_b
                                cache["ps"] = torch.stack([b_plp, b_pgp, b_ent, trnb, ib, hdb], dim=1)
                            _, lpt_k, gap_k, top1_k, ent_k, wm_k, _ = heads[k](
                                f_k.contiguous() if cl else f_k, cache["pl"], occ, tb, ctx_t, cache["ps"], use_amp_head=False
                            )
                            lpt_folds_m[k, s:e] = lpt_k.cpu().numpy()
                            wl_k = lpt_k * wm_k.unsqueeze(1)
                            if acc_lpt is None:
                                acc_lpt, acc_wlpt, acc_gap, acc_t1, acc_ent, acc_wm = lpt_k, wl_k, gap_k, top1_k, ent_k, wm_k
                            else:
                                acc_lpt = acc_lpt + lpt_k
                                acc_wlpt = acc_wlpt + wl_k
                                acc_gap = acc_gap + gap_k
                                acc_t1 = acc_t1 + top1_k
                                acc_ent = acc_ent + ent_k
                                acc_wm = acc_wm + wm_k

                        with autocast("cuda", dtype=torch.float16):
                            fk.katago_shared_prefix_multifold_policy_forward(
                                model, teacher_tail, fold_tails, x, gb, mb,
                                unfreeze_from=UNFREEZE_FROM, amp_frozen=True, fold_callback=_cb,
                            )

                        lpt_m[s:e] = (acc_lpt * 0.2).cpu().numpy()
                        wlpt_m[s:e] = (acc_wlpt * 0.2).cpu().numpy()
                        gap_m[s:e] = (acc_gap * 0.2).cpu().numpy()
                        top1_m[s:e] = (acc_t1 * 0.2).cpu().numpy()
                        ent_m[s:e] = (acc_ent * 0.2).cpu().numpy()
                        wm_m[s:e] = (acc_wm * 0.2).cpu().numpy()

                ag = aggregate_shard_moves(n_sh, res, lpt_m, wlpt_m, gap_m, top1_m, ent_m, wm_m, lpt_folds_m=lpt_folds_m)
                save_npz_atomic(os.path.join(SHARD_DIR, f"test_s{si:03d}.npz"), a=a, b=b, **ag)
                el = max(time.time() - t_st, 1e-6)
                vram = (torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else 0.0
                log(f"  [Test shard {si+1}/{len(shards)}] games {a}..{b} ({n_mv:,} mv) | cum {pos_done/el:.1f} pos/s | VRAM={vram:.2f}GB | {el/60:.1f}m")
                del res, lpt_m, wlpt_m, gap_m, top1_m, ent_m, wm_m, lpt_folds_m, ag

        del model, teacher_tail, fold_tails, heads
        torch.cuda.empty_cache()

    # Merge all 5 test shards -> b510_allmoves_test.npz
    sums_lpt = np.zeros((2, 4, N_G_TEST, NR), dtype=np.float32)
    sums_wlpt = np.zeros((2, 4, N_G_TEST, NR), dtype=np.float32)
    sums_gap = np.zeros((2, 4, N_G_TEST, NR), dtype=np.float32)
    sums_top1 = np.zeros((2, 4, N_G_TEST, NR), dtype=np.float32)
    sums_ent = np.zeros((2, 4, N_G_TEST, NR), dtype=np.float32)
    cnts = np.zeros((2, 4, N_G_TEST), dtype=np.float32)
    wcnts = np.zeros((2, 4, N_G_TEST), dtype=np.float32)
    sums_lpt_folds = np.zeros((5, 2, 4, N_G_TEST, NR), dtype=np.float32)

    for si, a, b in shards:
        sz = load_npz(os.path.join(SHARD_DIR, f"test_s{si:03d}.npz"))
        assert int(sz["a"]) == a and int(sz["b"]) == b
        sums_lpt[:, :, a:b] = sz["sums_lpt"]
        sums_wlpt[:, :, a:b] = sz["sums_wlpt"]
        sums_gap[:, :, a:b] = sz["sums_gap"]
        sums_top1[:, :, a:b] = sz["sums_top1"]
        sums_ent[:, :, a:b] = sz["sums_ent"]
        cnts[:, :, a:b] = sz["cnts"]
        wcnts[:, :, a:b] = sz["wcnts"]
        sums_lpt_folds[:, :, :, a:b] = sz["sums_lpt_folds"]

    for nm, arr in (
        ("sums_lpt", sums_lpt), ("sums_wlpt", sums_wlpt), ("sums_gap", sums_gap),
        ("sums_top1", sums_top1), ("sums_ent", sums_ent), ("cnts", cnts), ("wcnts", wcnts),
        ("sums_lpt_folds", sums_lpt_folds),
    ):
        assert np.isfinite(arr).all(), f"Non-finite values in test {nm}!"
    assert int((cnts[0, 0] > 0).sum()) == N_G_TEST, f"Missing own test games: {(cnts[0,0]>0).sum()}"
    assert int((cnts[1, 0] > 0).sum()) == N_G_TEST, f"Missing opp test games: {(cnts[1,0]>0).sum()}"

    save_npz_atomic(
        TEST_OUT_NPZ,
        sums_lpt=sums_lpt, sums_wlpt=sums_wlpt, sums_gap=sums_gap,
        sums_top1=sums_top1, sums_ent=sums_ent, cnts=cnts, wcnts=wcnts,
        sums_lpt_folds=sums_lpt_folds, hd=hd_te, isb=isb_te,
    )
    log(f"Saved merged test features -> {TEST_OUT_NPZ}")

    # Mandatory Test Sanity Gate
    fa_te = load_npz(FTHALL_TEST_PATH)
    b5_own = calc_e3(sums_lpt[0, 0], cnts[0, 0])
    b5_opp = calc_e3(sums_lpt[1, 0], cnts[1, 0])
    fa_own = calc_e3(fa_te["sums"][0, 0], fa_te["cnts"][0, 0])
    fa_opp = calc_e3(fa_te["sums"][1, 0], fa_te["cnts"][1, 0])

    r_own = float(np.corrcoef(b5_own, fa_own)[0, 1])
    r_opp = float(np.corrcoef(b5_opp, fa_opp)[0, 1])
    r_cross = float(np.corrcoef(b5_own, fa_opp)[0, 1])

    fold_e3s = [calc_e3(sums_lpt_folds[k, 0, 0], cnts[0, 0]) for k in range(5)]
    min_fcorr = 1.0
    for i in range(5):
        for j in range(i + 1, 5):
            cij = float(np.corrcoef(fold_e3s[i], fold_e3s[j])[0, 1])
            min_fcorr = min(min_fcorr, cij)

    log(f"[TEST SANITY GATE] r_own={r_own:.4f} (>=0.90), r_opp={r_opp:.4f} (>=0.90), r_cross={r_cross:.4f} (diff={r_own-r_cross:+.4f} >0.10), min_fold_corr={min_fcorr:.4f} (>=0.95)")
    assert r_own >= 0.90, f"Test Gate FAIL r_own={r_own:.4f}"
    assert r_opp >= 0.90, f"Test Gate FAIL r_opp={r_opp:.4f}"
    assert r_own > r_cross + 0.10, f"Test Gate FAIL own/opp separation: {r_own:.4f} vs {r_cross:.4f}"
    assert min_fcorr >= 0.95, f"Test Gate FAIL min_fold_corr={min_fcorr:.4f}"
    log("[TEST SANITY GATE] PASSED ALL CHECKS!")


def gather_fold_sgfs(idx_info, fold_k):
    z30_keys = idx_info["z30_keys"]
    fold_sub = idx_info["fold_sub"]
    pid_sub = idx_info["pid_sub"]
    isb_tr = idx_info["isb_tr"]

    g_idx_k = np.where(fold_sub == fold_k)[0]
    n_k = len(g_idx_k)
    sample_k = str(z30_keys[0])
    sep = "|" if "|" in sample_k else ("/" if "/" in sample_k else "")
    need = {str(z30_keys[gi]): loc for loc, gi in enumerate(g_idx_k)}

    sgfs_k = [""] * n_k
    cols_k = [""] * n_k
    matched = 0

    for rk in RANKS:
        csv_path = os.path.join(TRAIN_CSV_DIR, f"train_{rk}.csv")
        with open(csv_path, "r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                ck = f"{rk}{sep}{row['game_id']}" if sep else row["game_id"]
                loc = need.get(ck)
                if loc is not None and sgfs_k[loc] == "":
                    sgfs_k[loc] = row["sgf_content"]
                    cols_k[loc] = row["color"].strip()
                    assert str(pid_sub[g_idx_k[loc]]) == row["player_id"], f"Fold {fold_k} PID mismatch at loc {loc}"
                    matched += 1

    assert matched == n_k, f"Fold {fold_k} SGF match mismatch: {matched}/{n_k}"
    isb_chk = np.array([1 if c.upper() == "B" else 0 for c in cols_k], dtype=np.int64)
    assert (isb_chk == isb_tr[g_idx_k]).all(), f"Fold {fold_k} color mismatch vs Z30 is_black!"
    return g_idx_k, sgfs_k, cols_k


def run_oof_fold_stage(fold_k, idx_info, unpacker, meta_1, device, bs, cl):
    log(f"\n=== Stage FOLD {fold_k}: Strict OOF Inference (bs={bs}, cl={cl}, fp32 head) ===")
    os.makedirs(SHARD_DIR, exist_ok=True)
    hd_sub = idx_info["hd_sub"]
    g_idx_k, sgfs_k, cols_k = gather_fold_sgfs(idx_info, fold_k)
    n_k = len(g_idx_k)

    shards = [(si, si * SHARD_GAMES, min((si + 1) * SHARD_GAMES, n_k)) for si in range((n_k + SHARD_GAMES - 1) // SHARD_GAMES)]
    todo = [sh for sh in shards if not os.path.exists(os.path.join(SHARD_DIR, f"oof_f{fold_k}_s{sh[0]:03d}.npz"))]
    log(f"Fold {fold_k}: n_games={n_k:,}, shards={len(shards)}, todo={len(todo)}")

    if todo:
        model, teacher_tail = load_base_katago_and_teacher(device, cl)
        tail_k, head_k, ck_k = load_fold_tail_and_head(model, fold_k, device, cl)
        n_blocks = len(model.blocks)
        for li, bi in enumerate(range(UNFREEZE_FROM, n_blocks)):
            model.blocks[bi] = tail_k[li]
        log(f"Loaded Fold {fold_k} ckpt (best_step={ck_k.get('best_step', 'NA')})")

        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t_st = time.time()
        pos_done = 0

        with ThreadPoolExecutor(max_workers=1) as pool:
            def _submit(sh):
                _, a, b = sh
                return pool.submit(fk.featurize_games_fast, sgfs_k[a:b], cols_k[a:b], mode=fk.MODE_APPROX_14_19, num_threads=12)

            fut = _submit(todo[0])
            for ti, sh in enumerate(todo):
                si, a, b = sh
                res = fut.result()
                if ti + 1 < len(todo):
                    fut = _submit(todo[ti + 1])

                idx_sh = g_idx_k[a:b]
                n_sh = len(idx_sh)
                assert (res["game_hds"].astype(np.int64) == hd_sub[idx_sh]).all(), f"Fold {fold_k} shard {si} HD mismatch!"
                n_mv = len(res["tgts"])
                pos_done += n_mv
                hds_mv = res["game_hds"][res["gidx"]].astype(np.float32)

                lpt_m = np.empty((n_mv, NR), dtype=np.float32)
                wlpt_m = np.empty((n_mv, NR), dtype=np.float32)
                gap_m = np.empty((n_mv, NR), dtype=np.float32)
                top1_m = np.empty((n_mv, NR), dtype=np.float32)
                ent_m = np.empty((n_mv, NR), dtype=np.float32)
                wm_m = np.empty(n_mv, dtype=np.float32)

                with torch.inference_mode():
                    for s in range(0, n_mv, bs):
                        e = min(s + bs, n_mv)
                        cur_bs = e - s
                        pb = torch.from_numpy(res["bits"][s:e]).to(device, non_blocking=True)
                        gb = torch.from_numpy(res["glob"][s:e].astype(np.float32)).to(device, non_blocking=True)
                        tb = torch.from_numpy(res["tgts"][s:e]).to(device, dtype=torch.long, non_blocking=True)
                        ib = torch.from_numpy(res["isb"][s:e].astype(np.float32)).to(device, non_blocking=True)
                        trnb = torch.from_numpy(res["turns"][s:e].astype(np.float32) / 300.0).to(device, non_blocking=True)
                        hdb = torch.from_numpy(hds_mv[s:e]).to(device, non_blocking=True)
                        mb = meta_1.expand(cur_bs, -1)

                        x = unpacker.unpack(pb, dtype=torch.float32)
                        occ = (x[:, 1] + x[:, 2]).reshape(cur_bs, 361)
                        if cl:
                            x = x.to(memory_format=torch.channels_last)
                        with autocast("cuda", dtype=torch.float16):
                            f_stu, out_pol = fk.katago_dual_tail_policy_forward(
                                model, teacher_tail, x, gb, mb, unfreeze_from=UNFREEZE_FROM, amp_frozen=True, run_teacher=True
                            )
                        pl_ref = out_pol[:, 0, :].float()
                        b_plp, b_pgp, _, b_ent, _, _ = sm.extract_policy_scalars(pl_ref, occ, tb)
                        ctx_t = torch.stack([trnb, ib, hdb], dim=1)
                        ps_t = torch.stack([b_plp, b_pgp, b_ent, trnb, ib, hdb], dim=1)
                        _, lpt, gap_r, top1_r, ent_r, w_m, _ = head_k(
                            f_stu.contiguous() if cl else f_stu, pl_ref, occ, tb, ctx_t, ps_t, use_amp_head=False
                        )
                        lpt_m[s:e] = lpt.cpu().numpy()
                        wlpt_m[s:e] = (lpt * w_m.unsqueeze(1)).cpu().numpy()
                        gap_m[s:e] = gap_r.cpu().numpy()
                        top1_m[s:e] = top1_r.cpu().numpy()
                        ent_m[s:e] = ent_r.cpu().numpy()
                        wm_m[s:e] = w_m.cpu().numpy()

                ag = aggregate_shard_moves(n_sh, res, lpt_m, wlpt_m, gap_m, top1_m, ent_m, wm_m)
                save_npz_atomic(os.path.join(SHARD_DIR, f"oof_f{fold_k}_s{si:03d}.npz"), g_idx=idx_sh, **ag)
                el = max(time.time() - t_st, 1e-6)
                vram = (torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else 0.0
                log(f"  [Fold {fold_k} shard {si+1}/{len(shards)}] {a}..{b}/{n_k} ({n_mv:,} mv) | cum {pos_done/el:.1f} pos/s | VRAM={vram:.2f}GB | {el/60:.1f}m")
                del res, lpt_m, wlpt_m, gap_m, top1_m, ent_m, wm_m, ag

        del model, teacher_tail, tail_k, head_k
        torch.cuda.empty_cache()

    if fold_k == 0:
        run_fold0_parity_gate(idx_info, shards, cl)


def run_fold0_parity_gate(idx_info, shards0, cl):
    log("Running Mandatory Fold-0 Parity Gate against b510_fold0_val_check.npz...")
    val_z = load_npz(FOLD0_VAL_NPZ)
    val_keys = val_z["key"].astype(str)
    z30_keys = idx_info["z30_keys"]
    key_to_z30 = {str(k): i for i, k in enumerate(z30_keys)}
    val_gidx = np.array([key_to_z30[k] for k in val_keys], dtype=np.int64)
    assert (idx_info["fold_sub"][val_gidx] == 0).all(), "Val keys not all in Fold 0!"

    # Assemble Fold 0 sums_lpt & cnts across shards
    f0_sums = np.zeros((2, 4, N_G_SUB, NR), dtype=np.float32)
    f0_cnts = np.zeros((2, 4, N_G_SUB), dtype=np.float32)
    for si, _, _ in shards0:
        sz = load_npz(os.path.join(SHARD_DIR, f"oof_f0_s{si:03d}.npz"))
        gi = sz["g_idx"].astype(np.int64)
        f0_sums[:, :, gi, :] = sz["sums_lpt"]
        f0_cnts[:, :, gi] = sz["cnts"]

    oof_val_sums = f0_sums[:, :, val_gidx, :]
    oof_val_cnts = f0_cnts[:, :, val_gidx]
    val_sums = val_z["sums_lpt"]
    val_cnts = val_z["cnts"]

    assert np.array_equal(oof_val_cnts, val_cnts), f"Fold-0 Parity cnts mismatch! max_cnt_diff={np.abs(oof_val_cnts - val_cnts).max()}"
    max_diff = float(np.abs(oof_val_sums - val_sums).max())
    mv_cnt_tot = float(val_cnts[:, 0, :].sum())
    per_mv_mean_diff = float(np.abs(oof_val_sums[:, 0, :, :] - val_sums[:, 0, :, :]).sum() / (mv_cnt_tot * NR))
    corr = float(np.corrcoef(oof_val_sums.ravel(), val_sums.ravel())[0, 1])

    max_lim = 0.05 if cl else 0.01
    log(f"[FOLD-0 PARITY GATE] corr={corr:.7f} (>=0.9999), max_sum_diff={max_diff:.6f} (<={max_lim}), per_move_mean_diff={per_mv_mean_diff:.3e} (<=5e-4)")
    assert corr >= 0.9999, f"Fold-0 Parity corr < 0.9999: {corr:.7f}"
    assert max_diff <= max_lim, f"Fold-0 Parity max_diff > {max_lim}: {max_diff:.6f}"
    assert per_mv_mean_diff <= 5e-4, f"Fold-0 Parity per-move mean diff > 5e-4: {per_mv_mean_diff:.3e}"
    log("[FOLD-0 PARITY GATE] PASSED ALL CHECKS!")


def run_merge_stage(idx_info):
    log("\n=== Stage MERGE: Combining Fold 0..4 OOF Shards -> b510_allmoves_subset198k.npz ===")
    sums_lpt = np.zeros((2, 4, N_G_SUB, NR), dtype=np.float32)
    sums_wlpt = np.zeros((2, 4, N_G_SUB, NR), dtype=np.float32)
    sums_gap = np.zeros((2, 4, N_G_SUB, NR), dtype=np.float32)
    sums_top1 = np.zeros((2, 4, N_G_SUB, NR), dtype=np.float32)
    sums_ent = np.zeros((2, 4, N_G_SUB, NR), dtype=np.float32)
    cnts = np.zeros((2, 4, N_G_SUB), dtype=np.float32)
    wcnts = np.zeros((2, 4, N_G_SUB), dtype=np.float32)
    seen = np.zeros(N_G_SUB, dtype=bool)

    for k in range(5):
        paths = sorted(glob.glob(os.path.join(SHARD_DIR, f"oof_f{k}_s*.npz")))
        assert len(paths) > 0, f"No OOF shards found for fold {k}!"
        cnt_f = 0
        for p in paths:
            sz = load_npz(p)
            gi = sz["g_idx"].astype(np.int64)
            assert (idx_info["fold_sub"][gi] == k).all(), f"Wrong fold in shard {p}!"
            assert not seen[gi].any(), f"Duplicate game index in shard {p}!"
            seen[gi] = True
            cnt_f += len(gi)
            sums_lpt[:, :, gi, :] = sz["sums_lpt"]
            sums_wlpt[:, :, gi, :] = sz["sums_wlpt"]
            sums_gap[:, :, gi, :] = sz["sums_gap"]
            sums_top1[:, :, gi, :] = sz["sums_top1"]
            sums_ent[:, :, gi, :] = sz["sums_ent"]
            cnts[:, :, gi] = sz["cnts"]
            wcnts[:, :, gi] = sz["wcnts"]
        log(f"  Merged Fold {k}: {len(paths)} shards, {cnt_f:,} games")

    assert seen.all(), f"Missing {int((~seen).sum())} games across folds 0..4!"
    for nm, arr in (
        ("sums_lpt", sums_lpt), ("sums_wlpt", sums_wlpt), ("sums_gap", sums_gap),
        ("sums_top1", sums_top1), ("sums_ent", sums_ent), ("cnts", cnts), ("wcnts", wcnts),
    ):
        assert np.isfinite(arr).all(), f"Non-finite values in merged OOF {nm}!"
    n_own_pos = int((cnts[0, 0] > 0).sum())
    assert n_own_pos == N_G_SUB, f"Expected {N_G_SUB} own-nonzero games, got {n_own_pos}"

    save_npz_atomic(
        OOF_OUT_NPZ,
        key=idx_info["z30_keys"],
        fold=idx_info["fold_sub"],
        hd=idx_info["hd_sub"],
        isb=idx_info["isb_tr"],
        sums_lpt=sums_lpt,
        sums_wlpt=sums_wlpt,
        sums_gap=sums_gap,
        sums_top1=sums_top1,
        sums_ent=sums_ent,
        cnts=cnts,
        wcnts=wcnts,
    )
    log(f"MERGE COMPLETE: {OOF_OUT_NPZ} ({N_G_SUB:,} games, 0 NaN/Inf, 100% own nonzero).")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages", type=str, required=True, help="Comma-separated from {test,fold0,fold1,fold2,fold3,fold4,merge}")
    parser.add_argument("--bs", type=int, default=1024)
    parser.add_argument("--cl", type=_str2bool, default=True)
    parser.add_argument("--tf32", type=_str2bool, default=False)
    args = parser.parse_args()

    stages = [s.strip().lower() for s in args.stages.split(",") if s.strip() != ""]
    valid = {"test", "fold0", "fold1", "fold2", "fold3", "fold4", "merge"}
    for s in stages:
        assert s in valid, f"Unknown stage: {s!r}"

    os.makedirs(PROD_DIR, exist_ok=True)
    os.makedirs(SHARD_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = bool(args.tf32)
    torch.backends.cudnn.allow_tf32 = bool(args.tf32)

    log(f"=== B510 Inference Runner Start: stages={stages}, bs={args.bs}, cl={args.cl}, tf32={args.tf32}, dev={device} ===")
    idx_info = verify_and_prepare_index()

    need_gpu = any(s != "merge" for s in stages)
    unpacker = fk.BitUnpacker(device=device) if need_gpu else None
    meta_1 = fk.build_fox_metadata_tensor(1, device=device) if need_gpu else None

    for st in stages:
        if st == "test":
            run_test_stage(idx_info, unpacker, meta_1, device, args.bs, args.cl)
        elif st.startswith("fold"):
            fk_i = int(st[4:])
            run_oof_fold_stage(fk_i, idx_info, unpacker, meta_1, device, args.bs, args.cl)
        elif st == "merge":
            run_merge_stage(idx_info)

    log(f"ALL REQUESTED STAGES FINISHED CLEANLY: {stages}")


if __name__ == "__main__":
    main()
