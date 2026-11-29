"""60-second CPU Decomposition Ablation on cached B600 Fold-0 val_check.npz (N=3,148 / N_Q=6,865)."""

import math
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BRANCH_DIR = r"D:\圍棋\分支B"
if BRANCH_DIR not in sys.path:
    sys.path.insert(0, BRANCH_DIR)

import numpy as np
from scipy.stats import spearmanr

import branchB_B600_train_super_condpol as b6


def pool_stats_query(mat: np.ndarray, val_split: dict) -> np.ndarray:
    """Pool game-level stat matrix into query-level [mean, std] without label leakage."""
    q_flat = val_split["val_q_flat"]
    q_off = val_split["val_q_off"]
    n_q = len(q_off) - 1
    rows = []
    for qi in range(n_q):
        gs = q_flat[q_off[qi] : q_off[qi + 1]]
        sub = mat[gs]
        rows.append(np.concatenate([sub.mean(0), sub.std(0)]).astype(np.float32))
    return np.stack(rows, axis=0).astype(np.float32)


def rawsum_query_flex(
    sums_lpt: np.ndarray,
    cnts: np.ndarray,
    sums_wlpt: np.ndarray,
    wcnts: np.ndarray,
    val_split: dict,
    reg_sq: tuple = (0, 4),
    kg_mat: np.ndarray | None = None,
) -> np.ndarray:
    """Generalized Bayesian raw-sum query pooling across arbitrary regimes + optional game stats."""
    slp = sums_lpt.astype(np.float64)
    cnt = cnts.astype(np.float64)
    swp = sums_wlpt.astype(np.float64)
    wcn = wcnts.astype(np.float64)
    q_flat = val_split["val_q_flat"]
    q_off = val_split["val_q_off"]
    q_n = val_split["val_q_n"]
    n_q = len(q_off) - 1
    hd = val_split["val_hd"].astype(np.float32)
    isb = val_split["val_isb"].astype(np.float32)
    hdsgn = (2.0 * isb - 1.0) * hd

    rows = []
    for qi in range(n_q):
        gs = q_flat[q_off[qi] : q_off[qi + 1]]
        nv = int(q_n[qi])
        sq = math.sqrt(nv)
        q_slp, q_cnt = slp[:, :, gs].sum(2), cnt[:, :, gs].sum(2)
        lp_u = np.where((q_cnt > 0)[..., None], q_slp / np.maximum(q_cnt, 1.0)[..., None], 0.0)
        lp_u -= lp_u.mean(-1, keepdims=True)
        q_swp, q_wcn = swp[:, :, gs].sum(2), wcn[:, :, gs].sum(2)
        lp_w = np.where((q_wcn > 0)[..., None], q_swp / np.maximum(q_wcn, 1.0)[..., None], 0.0)
        lp_w -= lp_w.mean(-1, keepdims=True)
        oh = [1.0 if nv == kk else 0.0 for kk in (5, 10, 15, 20)]
        meta = np.array([float(hd[gs].mean()), float(isb[gs].mean()), float(hdsgn[gs].mean()), math.log(nv)] + oh, dtype=np.float32)
        parts = [lp_u.reshape(-1), lp_w.reshape(-1)]
        for r_ix in reg_sq:
            parts.append(lp_u[:, r_ix].reshape(-1) * sq)
        parts.append(lp_w[:, 0].reshape(-1) * sq)
        if kg_mat is not None:
            parts.append(kg_mat[gs].mean(0))
        parts.append(meta)
        rows.append(np.concatenate(parts).astype(np.float32))
    return np.stack(rows, axis=0).astype(np.float32)


def main():
    t0 = time.time()
    lines = []

    def log(msg: str):
        print(msg, flush=True)
        lines.append(msg)

    log("=== B600 Fold-0 CPU Decomposition Ablation (Frozen kata1 Physics vs B600 CondPol vs B510) ===")

    val_sgf = b6.load_npz(b6.VAL_SGFS_NPZ)
    val_spl = b6.load_npz(b6.VAL_SPLIT_NPZ)
    b510_val = b6.load_npz(b6.B510_F0_VAL_NPZ)
    b600_val = b6.load_npz(os.path.join(b6.PROD_DIR, "b600_fold0_val_check.npz"))

    val_keys = np.array([str(x) for x in val_sgf["key"]])
    assert np.array_equal(val_keys, np.array([str(x) for x in val_spl["val_keys"]]))
    assert np.array_equal(val_keys, np.array([str(x) for x in b510_val["key"]]))
    assert np.array_equal(val_keys, np.array([str(x) for x in b600_val["key"]]))

    val_y = val_sgf["y"].astype(np.int64)
    val_hd = val_sgf["hd"].astype(np.float32)
    val_isb = val_spl["val_isb"].astype(np.float32)
    val_z30_idx = val_sgf["val_z30_idx"].astype(np.int64)
    ifold = val_sgf["inner_fold"].astype(np.int64)
    meta3 = np.stack([val_hd, val_isb, (2.0 * val_isb - 1.0) * val_hd], axis=1).astype(np.float32)

    kg2_all = b600_val["kg2_stats"].astype(np.float32)
    kg2_names = [str(x) for x in b600_val["kg2_stat_names"]]
    frozen_idx = [i for i, nm in enumerate(kg2_names) if "_e3_" not in nm]
    e3_idx = [i for i, nm in enumerate(kg2_names) if "_e3_" in nm]
    assert len(frozen_idx) == 40 and len(e3_idx) == 8, f"Unexpected split: {len(frozen_idx)} / {len(e3_idx)}"
    kg40 = kg2_all[:, frozen_idx].astype(np.float32)

    # ---- SECTION 1: Rank Separation Audit ----
    log("\n===============================================================================")
    log("SECTION 1: RANK SEPARATION AUDIT ON N=3,148 STRICT VAL GAMES (Frozen kata1 & e3)")
    log("===============================================================================")
    audit_cols = [
        "own_ai_plp_mean",
        "own_ai_gap_mean",
        "own_ai_top1_mean",
        "own_all_dwr_mean",
        "own_all_dsl_mean",
        "own_close_dsl_mean",
        "own_close_ai_top1_mean",
        "own_punish_ai_gap_mean",
        "own_sharp_ai_top1_mean",
        "own_e3_std",
        "own_e3_q25",
    ]
    a4d_m = (val_y >= 3) & (val_y <= 7)
    log("Feature                  |  rho_ALL |  rho_A4D |  r_ALL |    D    C    B    A   1D   2D   3D   4D   5D   6D")
    log("-" * 106)
    for col in audit_cols:
        ci = kg2_names.index(col)
        v = kg2_all[:, ci].astype(np.float64)
        sp_all = float(spearmanr(v, val_y).statistic)
        sp_a4d = float(spearmanr(v[a4d_m], val_y[a4d_m]).statistic)
        pr_all = float(np.corrcoef(v, val_y)[0, 1]) if np.std(v) > 1e-12 else 0.0
        rk_means = " ".join(f"{float(v[val_y == r].mean()):4.2f}" if col not in ("own_all_dwr_mean",) else f"{float(v[val_y == r].mean()):4.3f}" for r in range(b6.NR))
        log(f"{col:24s} | {sp_all:+8.4f} | {sp_a4d:+8.4f} | {pr_all:+6.3f} | {rk_means}")

    # ---- SECTION 2: 1-GAME DECOMPOSITION (N=3,148) ----
    X_C_4s, X_C_4s_u88 = b6.build_features_from_agg(
        b600_val["sums_lpt"], b600_val["cnts"], b600_val["sums_wlpt"], b600_val["wcnts"],
        val_hd, val_isb, use_regimes=4,
    )
    reg_sub = [0, 4]  # ALL + Close
    X_C_2reg_kg40, _ = b6.build_features_from_agg(
        b600_val["sums_lpt"][:, reg_sub], b600_val["cnts"][:, reg_sub],
        b600_val["sums_wlpt"][:, reg_sub], b600_val["wcnts"][:, reg_sub],
        val_hd, val_isb, use_regimes=2, kg2_stats=kg40,
    )
    X_A0, _ = b6.build_features_from_agg(
        b510_val["sums_lpt"], b510_val["cnts"], b510_val["sums_wlpt"], b510_val["wcnts"],
        val_hd, val_isb, use_regimes=4,
    )

    configs_1g = [
        ("F_kg40", "Frozen kata1 physics (40+3)", np.hstack([kg40, meta3]).astype(np.float32), 0.12),
        ("F_kg48", "Frozen kata1 + e3 stats (48+3)", np.hstack([kg2_all, meta3]).astype(np.float32), 0.12),
        ("C_4s", "B600 CondPol 4-stage only", X_C_4s, 0.12),
        ("C_2reg_kg40", "B600 2-reg(ALL+Close) + kg40", X_C_2reg_kg40, 0.12),
        ("C_4s_kg40", "B600 4-stage + kg40", np.hstack([X_C_4s, kg40]).astype(np.float32), 0.12),
        ("C_4s_kg48", "B600 4-stage + kg48", np.hstack([X_C_4s, kg2_all]).astype(np.float32), 0.12),
        ("A0_B510", "B510_F0 4-stage core203", X_A0, 0.12),
        ("A0_plus_kg40", "B510_F0 core203 + kg40", np.hstack([X_A0, kg40]).astype(np.float32), 0.12),
        ("A0_C4s_kg48", "B510 + B600_4s_u88 + kg48", np.hstack([X_A0, X_C_4s_u88, kg2_all]).astype(np.float32), 0.10),
    ]

    P_1g = {}
    M_1g = {}
    log("\n===============================================================================")
    log("SECTION 2: 1-GAME DECOMPOSITION (N=3,148, strict inner_fold LR+HGB)")
    log("===============================================================================")
    log("Code         | Description                  | Dims | Overall |  A..4D |    Acc |  Off-1 |    NLL")
    log("-" * 96)
    for code, desc, Xm, clr in configs_1g:
        met, P_oof = b6.eval_pergame_cv(Xm, val_y, ifold, use_hgb=True, c_lr=clr, seed=42)
        P_1g[code] = P_oof
        M_1g[code] = met
        log(f"{code:12s} | {desc:28s} | {Xm.shape[1]:4d} |  {met['sc']:.4f} | {met['a4d']:.4f} | {met['acc']:.4f} | {met['off1']:.4f} | {met['nll']:.4f}")

    pg521 = b6.load_npz(b6.B521_PG_NPZ)
    P_c0_lr = b6.softmax_lp(pg521["lr_jnt_oof"][val_z30_idx].astype(np.float32))
    P_c0_cb = b6.softmax_lp(pg521["cb_jnt_oof"][val_z30_idx].astype(np.float32))
    P_c0_mix = (0.5 * P_c0_lr + 0.5 * P_c0_cb).astype(np.float32)
    del pg521
    P_1g["C0L"] = P_c0_lr
    P_1g["C0M"] = P_c0_mix

    m_c0l = b6.metrics_1g(P_c0_lr, val_y)
    m_c0m = b6.metrics_1g(P_c0_mix, val_y)
    log(f"{'B521_lr':12s} | {'B521_F0 lr_jnt ref':28s} |    0 |  {m_c0l['sc']:.4f} | {m_c0l['a4d']:.4f} | {m_c0l['acc']:.4f} | {m_c0l['off1']:.4f} | {m_c0l['nll']:.4f}")
    log(f"{'B521_mix':12s} | {'B521_F0 50lr+50cb ref':28s} |    0 |  {m_c0m['sc']:.4f} | {m_c0m['a4d']:.4f} | {m_c0m['acc']:.4f} | {m_c0m['off1']:.4f} | {m_c0m['nll']:.4f}")

    log("\n--- Section 2B: 1-Game Strict Inner-CV Blends against B521 ---")
    log("Blend                                      | Overall |  A..4D |    Acc |    NLL | Weights")
    log("-" * 92)
    for bname, plist in (
        ("B521_lr + F_kg40 (ZERO training)", [P_c0_lr, P_1g["F_kg40"]]),
        ("B521_lr + C_4s (B600 CondPol only)", [P_c0_lr, P_1g["C_4s"]]),
        ("B521_lr + C_4s_kg48", [P_c0_lr, P_1g["C_4s_kg48"]]),
        ("B521_lr + A0_plus_kg40", [P_c0_lr, P_1g["A0_plus_kg40"]]),
        ("B521_lr + A0_C4s_kg48", [P_c0_lr, P_1g["A0_C4s_kg48"]]),
        ("B521_mix + F_kg40", [P_c0_mix, P_1g["F_kg40"]]),
        ("B521_mix + A0_plus_kg40", [P_c0_mix, P_1g["A0_plus_kg40"]]),
        ("B521_mix + A0_C4s_kg48", [P_c0_mix, P_1g["A0_C4s_kg48"]]),
    ):
        P_bl, w_bl, tau_bl = b6.blend_convex_exact_cv(plist, val_y, ifold)
        mb = b6.metrics_1g(P_bl, val_y)
        ws = "/".join(f"{w:.3f}" for w in w_bl) + f" (T={tau_bl:.2f})"
        log(f"{bname:42s} |  {mb['sc']:.4f} | {mb['a4d']:.4f} | {mb['acc']:.4f} | {mb['nll']:.4f} | {ws}")

    log("\n--- Section 2C: 1-Game E[rank] Pearson Correlation Matrix (ALL / A..4D) ---")
    corr_keys = ["F_kg40", "C_4s", "A0_B510", "C0L"]
    for i in range(len(corr_keys)):
        for j in range(i + 1, len(corr_keys)):
            ka, kb = corr_keys[i], corr_keys[j]
            ra, r4 = b6._corr_pair(P_1g[ka], P_1g[kb], val_y)
            log(f"  r({ka:8s}, {kb:8s}): ALL={ra:.4f} | A..4D={r4:.4f}")

    # ---- SECTION 3: QUERY-LEVEL DECOMPOSITION (N=6,865) ----
    val_q_idx = val_spl["val_q_idx"].astype(np.int64)
    val_q_y = val_spl["val_q_y"].astype(np.int64)
    val_q_n = val_spl["val_q_n"].astype(np.int64)
    val_q_fold = val_spl["val_q_fold"].astype(np.int64)

    by521 = b6.load_npz(b6.B521_BAYES_NPZ)
    P_q_b521 = by521["oof"][val_q_idx].astype(np.float32)
    del by521

    bl520 = b6.load_npz(b6.B520_BLEND_NPZ)
    k_bl = "oof_selected" if "oof_selected" in bl520 else "oof"
    P_q_b520 = bl520[k_bl][val_q_idx].astype(np.float32)
    del bl520

    Xq_kg40_stats = pool_stats_query(kg40, val_spl)
    Xq_raw_nokg = rawsum_query_flex(
        b600_val["sums_lpt"], b600_val["cnts"], b600_val["sums_wlpt"], b600_val["wcnts"],
        val_spl, reg_sq=(0, 4), kg_mat=None,
    )
    Xq_raw_kg48 = rawsum_query_flex(
        b600_val["sums_lpt"], b600_val["cnts"], b600_val["sums_wlpt"], b600_val["wcnts"],
        val_spl, reg_sq=(0, 4), kg_mat=kg2_all,
    )

    Xq_Q_kg40_only = np.hstack([b6._pool_query_1g(P_1g["F_kg40"], val_spl), Xq_kg40_stats]).astype(np.float32)
    Xq_Q_b600_cp_only = np.hstack([b6._pool_query_1g(P_1g["C_4s"], val_spl), Xq_raw_nokg]).astype(np.float32)
    Xq_Q_b600_4s_kg48 = np.hstack([b6._pool_query_1g(P_1g["C_4s_kg48"], val_spl), Xq_raw_kg48]).astype(np.float32)
    Xq_Q_a0_plus_kg40 = np.hstack([b6._pool_query_1g(P_1g["A0_plus_kg40"], val_spl), Xq_kg40_stats]).astype(np.float32)
    Xq_Q_a0 = b6._pool_query_1g(P_1g["A0_B510"], val_spl)

    Pq = {}
    for qname, Xqm in (
        ("Q_kg40_only", Xq_Q_kg40_only),
        ("Q_b600_cp_only", Xq_Q_b600_cp_only),
        ("Q_b600_4s_kg48", Xq_Q_b600_4s_kg48),
        ("Q_a0_plus_kg40", Xq_Q_a0_plus_kg40),
        ("Q_a0_B510", Xq_Q_a0),
    ):
        Pq[qname], _ = b6.eval_query_cv(Xqm, val_q_y, val_q_fold, use_hgb=True, seed=42)

    q_rows = [
        ("Q_kg40_only (ZERO training)", Pq["Q_kg40_only"], "-"),
        ("Q_b600_cp_only (B600 CP no kg2)", Pq["Q_b600_cp_only"], "-"),
        ("Q_b600_4s_kg48", Pq["Q_b600_4s_kg48"], "-"),
        ("Q_a0_B510", Pq["Q_a0_B510"], "-"),
        ("Q_a0_plus_kg40", Pq["Q_a0_plus_kg40"], "-"),
        ("B521_Bayes_oof[val_q]", P_q_b521, "-"),
        ("B520_Selected_oof[val_q]", P_q_b520, "-"),
    ]

    for bname, plist in (
        ("B521 + Q_kg40_only", [P_q_b521, Pq["Q_kg40_only"]]),
        ("B521 + Q_b600_cp_only", [P_q_b521, Pq["Q_b600_cp_only"]]),
        ("B521 + Q_b600_4s_kg48", [P_q_b521, Pq["Q_b600_4s_kg48"]]),
        ("B521 + Q_a0_plus_kg40", [P_q_b521, Pq["Q_a0_plus_kg40"]]),
        ("B521 + Q_kg40 + Q_b600_cp [3w]", [P_q_b521, Pq["Q_kg40_only"], Pq["Q_b600_cp_only"]]),
        ("B520 + Q_kg40_only", [P_q_b520, Pq["Q_kg40_only"]]),
        ("B520 + Q_b600_cp_only", [P_q_b520, Pq["Q_b600_cp_only"]]),
        ("B520 + Q_b600_4s_kg48", [P_q_b520, Pq["Q_b600_4s_kg48"]]),
        ("B520 + Q_a0_B510 [ctrl]", [P_q_b520, Pq["Q_a0_B510"]]),
        ("B520 + Q_a0_plus_kg40", [P_q_b520, Pq["Q_a0_plus_kg40"]]),
        ("B520 + Q_kg40 + Q_b600_cp [3w]", [P_q_b520, Pq["Q_kg40_only"], Pq["Q_b600_cp_only"]]),
        ("B520 + Q_kg40 + Q_a0_kg40 [3w]", [P_q_b520, Pq["Q_kg40_only"], Pq["Q_a0_plus_kg40"]]),
    ):
        Pb, wb, tb = b6.blend_convex_exact_cv(plist, val_q_y, val_q_fold)
        ws = "/".join(f"{w:.3f}" for w in wb) + f" (T={tb:.2f})"
        q_rows.append((bname, Pb, ws))

    log("\n===============================================================================")
    log("SECTION 3: QUERY-LEVEL DECOMPOSITION (N=6,865 queries, strict val_q_fold)")
    log("===============================================================================")
    log("Model                                |    Eq4 |  A..4D |   n=5 |  n=10 |  n=15 |  n=20 |    NLL | Weights")
    log("-" * 112)
    for qname, Pq_m, w_s in q_rows:
        mq = b6.metrics_query(Pq_m, val_q_y, val_q_n)
        b = mq["byn"]
        log(
            f"{qname:36s} | {mq['eq4']:.4f} | {mq['eq4_a4d']:.4f} | {b[5]:.3f} | {b[10]:.3f} | "
            f"{b[15]:.3f} | {b[20]:.3f} | {mq['nll']:.4f} | {w_s}"
        )

    rep_path = os.path.join(b6.PROD_DIR, "B600_decomp_ablation.txt")
    log(f"\nAblation finished in {time.time() - t0:.1f}s -> {rep_path}")
    b6.write_text_atomic(rep_path, "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
