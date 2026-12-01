# =============================================================================
# AI CUP 2026 圍棋棋力預測 — 產生 v7.3 主程式（Claude 版）
# 程式版本：v7.3.1   建立日期：2026-11-15
#
# 方案 B：由 v3.0.6 / v3.1.6 / v4.0.6 產生 v3.0.7 / v3.1.7 / v4.0.7，加入子集 F
#   （go_expand_job_v7.3.0.py：還沒分析過的組，每組 ≤20 盤；KataGo + human SL 本人 + 對手）。
#   其餘同 v*.0.6（只跑一組對照、存 stageB_dump 給 lab）。
# 使用方式：整份貼到 Jupyter 單一 cell 執行（只產生檔案，不跑模型）。
# =============================================================================

# ============================== 參數區 =======================================
CODE_DIR = r"D:\圍棋\Claude\棋力預測\程式"
PAIRS    = [("3.0.6", "3.0.7"), ("3.1.6", "3.1.7"), ("4.0.6", "4.0.7")]
# ============================================================================

import os

REPS = [
    ('OPP_OUT_E    = CODE_DIR + r"\\work_v7.0.0\\humansl_opp"\n',
     'OPP_OUT_E    = CODE_DIR + r"\\work_v7.0.0\\humansl_opp"\n'
     'SUBSET_F_CSV = CODE_DIR + r"\\work_v7.3.0\\train_subset_F.csv"   # 子集 F：新的組（有多少用多少）\n'
     'KG_OUT_F     = CODE_DIR + r"\\work_v7.3.0\\katago"\n'
     'HS_OUT_F     = CODE_DIR + r"\\work_v7.3.0\\humansl"\n'
     'OPP_OUT_F    = CODE_DIR + r"\\work_v7.3.0\\humansl_opp"\n'),
    ('    sub = pd.concat([sub, pd.read_csv(SUBSET_E_CSV, dtype={"row": int}).drop(columns=["gorder"])], ignore_index=True)\n',
     '    sub = pd.concat([sub, pd.read_csv(SUBSET_E_CSV, dtype={"row": int}).drop(columns=["gorder"])], ignore_index=True)\n'
     'if os.path.exists(SUBSET_F_CSV):\n'
     '    sub = pd.concat([sub, pd.read_csv(SUBSET_F_CSV, dtype={"row": int}).drop(columns=["gorder"])], ignore_index=True)\n'),
    ('for part in ("A", "B", "C", "D", "E"):\n    ss = sub[sub.part == part]\n',
     'for part in ("A", "B", "C", "D", "E", "F"):\n    ss = sub[sub.part == part]\n'),
    ('{"C": KG_OUT_C, "D": KG_OUT_D, "E": KG_OUT_E}.get(part))\n    if df is None and part in ("C", "D", "E"):\n',
     '{"C": KG_OUT_C, "D": KG_OUT_D, "E": KG_OUT_E, "F": KG_OUT_F}.get(part))\n    if df is None and part in ("C", "D", "E", "F"):\n'),
    ('for part in ("A", "B", "C", "D", "E"):\n    if part in ("C", "D", "E"):\n',
     'for part in ("A", "B", "C", "D", "E", "F"):\n    if part in ("C", "D", "E", "F"):\n'),
    ('{"C": HS_OUT_C, "D": HS_OUT_D, "E": HS_OUT_E}[part])\n',
     '{"C": HS_OUT_C, "D": HS_OUT_D, "E": HS_OUT_E, "F": HS_OUT_F}[part])\n'),
    ('OS_sum = pd.DataFrame(_Osum, index=HS_sum.index, columns=OPP_PROFILES)\n',
     '_fix = np.where(sub.part.values == "F")[0]\n'
     'if len(_fix):\n'
     '    _Sf, _Cf = hs_load("trainF", len(_fix), OPP_OUT_F)\n'
     '    _Osum[_fix] = _Sf\n'
     '    _Ocnt[_fix] = _Cf\n'
     'OS_sum = pd.DataFrame(_Osum, index=HS_sum.index, columns=OPP_PROFILES)\n'),
]

for old, new in PAIRS:
    src = open(os.path.join(CODE_DIR, f"go_rank_claude_v{old}.py"), encoding="utf-8").read()
    for a, b in REPS + [(f'VERSION      = "{old}"', f'VERSION      = "{new}"')]:
        assert src.count(a) == 1, (old, a[:80], src.count(a))
        src = src.replace(a, b)
    head = (f"# v{new}（2026-11-15）：由 v{old} 產生；加入子集 F（方案 B），見 go_make_v73_mains_v7.3.1.py。\n")
    src = head + src
    compile(src, f"go_rank_claude_v{new}.py", "exec")
    open(os.path.join(CODE_DIR, f"go_rank_claude_v{new}.py"), "w", encoding="utf-8").write(src)
    print("寫出", f"go_rank_claude_v{new}.py", len(src))
