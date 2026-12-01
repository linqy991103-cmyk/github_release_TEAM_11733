# =============================================================================
# AI CUP 2026 圍棋棋力預測 — 產生 v7 主程式（Claude 版）
# 程式版本：v7.0.0   建立日期：2026-11-14
#
# 由 v3.0.4 / v3.1.4 / v4.0.4 產生 v3.0.5 / v3.1.5 / v4.0.5：
#   1. 加入子集 E（go_expand_job_v7.0.0.py：把既有組補到最多 20 盤；KataGo + human SL 本人 + 對手）
#   2. 階段 B 模擬題的盤數改成和測試集一樣只有 5 / 10 / 15 / 20（不超過該組盤數）
#   3. 多印「依盤數」的分數與四種盤數等權平均（測試集四種各 200 題）
# 另外由 go_ensemble_v6.1.1.py 產生 go_ensemble_v7.0.1.py（融合三個 v*.0.5）。
# 使用方式：整份貼到 Jupyter 單一 cell 執行（只產生檔案，不跑模型）。
# =============================================================================

# ============================== 參數區 =======================================
CODE_DIR = r"D:\圍棋\Claude\棋力預測\程式"
PAIRS    = [("3.0.4", "3.0.5"), ("3.1.4", "3.1.5"), ("4.0.4", "4.0.5")]
# ============================================================================

import os

REPS = [
    # 參數
    ('HS_OUT_D     = CODE_DIR + r"\\work_v4.4.0\\humansl"\n',
     'HS_OUT_D     = CODE_DIR + r"\\work_v4.4.0\\humansl"\n'
     'SUBSET_E_CSV = CODE_DIR + r"\\work_v7.0.0\\train_subset_E.csv"   # 子集 E：既有組補到 20 盤（有多少用多少）\n'
     'KG_OUT_E     = CODE_DIR + r"\\work_v7.0.0\\katago"\n'
     'HS_OUT_E     = CODE_DIR + r"\\work_v7.0.0\\humansl"\n'
     'OPP_OUT_E    = CODE_DIR + r"\\work_v7.0.0\\humansl_opp"\n'),
    # 子集表
    ('    sub = pd.concat([sub, pd.read_csv(SUBSET_D_CSV, dtype={"row": int})], ignore_index=True)\n',
     '    sub = pd.concat([sub, pd.read_csv(SUBSET_D_CSV, dtype={"row": int})], ignore_index=True)\n'
     'if os.path.exists(SUBSET_E_CSV):\n'
     '    sub = pd.concat([sub, pd.read_csv(SUBSET_E_CSV, dtype={"row": int}).drop(columns=["gorder"])], ignore_index=True)\n'),
    # KataGo
    ('for part in ("A", "B", "C", "D"):\n    ss = sub[sub.part == part]\n',
     'for part in ("A", "B", "C", "D", "E"):\n    ss = sub[sub.part == part]\n'),
    ('    df = kg_features_for("train" + part, sg, ss.color.values, {"C": KG_OUT_C, "D": KG_OUT_D}.get(part))\n'
     '    if df is None and part in ("C", "D"):\n',
     '    df = kg_features_for("train" + part, sg, ss.color.values, {"C": KG_OUT_C, "D": KG_OUT_D, "E": KG_OUT_E}.get(part))\n'
     '    if df is None and part in ("C", "D", "E"):\n'),
    # human SL 本人
    ('for part in ("A", "B", "C", "D"):\n    if part in ("C", "D"):\n',
     'for part in ("A", "B", "C", "D", "E"):\n    if part in ("C", "D", "E"):\n'),
    ('        S, C = hs_load("train" + part, len(order), {"C": HS_OUT_C, "D": HS_OUT_D}[part])\n',
     '        S, C = hs_load("train" + part, len(order), {"C": HS_OUT_C, "D": HS_OUT_D, "E": HS_OUT_E}[part])\n'),
    # human SL 對手：子集 E
    ('OS_sum = pd.DataFrame(_Osum, index=HS_sum.index, columns=OPP_PROFILES)\n',
     '_eix = np.where(sub.part.values == "E")[0]\n'
     'if len(_eix):\n'
     '    _Se, _Ce = hs_load("trainE", len(_eix), OPP_OUT_E)\n'
     '    _Osum[_eix] = _Se\n'
     '    _Ocnt[_eix] = _Ce\n'
     'OS_sum = pd.DataFrame(_Osum, index=HS_sum.index, columns=OPP_PROFILES)\n'),
    # 階段 B 模擬題盤數 = 5/10/15/20
    ('        n = rng.randint(Q_MIN_GAMES, min(Q_MAX_GAMES, len(ixs)) + 1)\n',
     '        _opts = [k for k in (5, 10, 15, 20) if k <= len(ixs)]          # 與測試集相同的盤數\n'
     '        n = _opts[rng.randint(len(_opts))]\n'),
    # 依盤數
    ('log("階段A 依棋力", by_rA)\n',
     'log("階段A 依棋力", by_rA)\n'
     '_nB = np.array([len(q) for q in qB_g])\n'
     'by_n = {int(k): round(qscore(expected_pick(OOF[_nB == k]), qB_y[_nB == k]), 4) for k in (5, 10, 15, 20) if (_nB == k).any()}\n'
     'by_nA = {int(k): round(qscore(expected_pick(PA_B[_nB == k]), qB_y[_nB == k]), 4) for k in (5, 10, 15, 20) if (_nB == k).any()}\n'
     'log("依盤數", by_n, "（題數", {int(k): int((_nB == k).sum()) for k in (5, 10, 15, 20)}, "）四種等權平均 %.4f" % np.mean(list(by_n.values())))\n'
     'log("階段A 依盤數", by_nA)\n'),
]

for old, new in PAIRS:
    src = open(os.path.join(CODE_DIR, f"go_rank_claude_v{old}.py"), encoding="utf-8").read()
    for a, b in REPS + [(f'VERSION      = "{old}"', f'VERSION      = "{new}"')]:
        assert src.count(a) == 1, (old, a[:80], src.count(a))
        src = src.replace(a, b)
    head = (f"# v{new}（2026-11-14）：由 v{old} 產生；加入子集 E（組補到 20 盤），階段 B 模擬題盤數改為 5/10/15/20，\n"
            f"#   見 go_make_v7_mains_v7.0.0.py。\n")
    src = head + src
    compile(src, f"go_rank_claude_v{new}.py", "exec")
    open(os.path.join(CODE_DIR, f"go_rank_claude_v{new}.py"), "w", encoding="utf-8").write(src)
    print("寫出", f"go_rank_claude_v{new}.py", len(src))

ens = open(os.path.join(CODE_DIR, "go_ensemble_v6.1.1.py"), encoding="utf-8").read()
for a, b in [('VERSION    = "6.1.1"', 'VERSION    = "7.0.1"'),
             ("test_probs_v3.0.4.npz", "test_probs_v3.0.5.npz"),
             ("test_probs_v3.1.4.npz", "test_probs_v3.1.5.npz"),
             ("test_probs_v4.0.4.npz", "test_probs_v4.0.5.npz"),
             ("# 程式版本：v6.1.1", "# 程式版本：v7.0.1"),
             ("# v6.1.1：加上對手 human SL 特徵的 v3.0.4 / v3.1.4 / v4.0.4 三者融合",
              "# v7.0.1：加入子集 E、模擬題盤數 5/10/15/20 的 v3.0.5 / v3.1.5 / v4.0.5 三者融合")]:
    assert ens.count(a) == 1, a
    ens = ens.replace(a, b)
open(os.path.join(CODE_DIR, "go_ensemble_v7.0.1.py"), "w", encoding="utf-8").write(ens)
print("寫出 go_ensemble_v7.0.1.py")
