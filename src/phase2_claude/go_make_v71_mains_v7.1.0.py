# =============================================================================
# AI CUP 2026 圍棋棋力預測 — 產生 v7.1 主程式（Claude 版）
# 程式版本：v7.1.0   建立日期：2026-11-15
#
# 方案 A（階段 B 建模）的前置：由 v3.0.5 / v3.1.5 / v4.0.5 產生 v3.0.6 / v3.1.6 / v4.0.6，
#   1. 只跑一個對照組（A+KataGo+humanSL+對手），節省時間
#   2. 把階段 B 的訓練矩陣、標籤、折、盤數與測試矩陣存成 work_v*\stageB_dump_v*.npz，
#      給 go_stageB_lab_v7.1.1.py 做建模實驗
#   3. 主程式自己的 submission 改存到 work_v7.1.0（不放 summit）
# 使用方式：整份貼到 Jupyter 單一 cell 執行（只產生檔案，不跑模型）。
# =============================================================================

# ============================== 參數區 =======================================
CODE_DIR = r"D:\圍棋\Claude\棋力預測\程式"
PAIRS    = [("3.0.5", "3.0.6"), ("3.1.5", "3.1.6"), ("4.0.5", "4.0.6")]
OUT_DIR  = CODE_DIR + r"\work_v7.1.0"
# ============================================================================

import os, re

os.makedirs(OUT_DIR, exist_ok=True)
REPS = [
    ('            "A+KataGo+humanSL+NN": colsB}\n',
     '            "A+KataGo+humanSL+NN": colsB}\n'
     'VARIANTS = {"A+KataGo+humanSL+對手": colsA + colsK + ["n_games"] + colsH + colsO}   # v7.1：只跑一組，其餘交給 lab\n'),
    ('PB_test = mB.predict(np.hstack([stageB_matrix(PA_test, KQ_t, nT, HQ_t), HQo_t, NNQ_t])[:, ciU])\n',
     '_XT = np.hstack([stageB_matrix(PA_test, KQ_t, nT, HQ_t), HQo_t, NNQ_t]).astype(np.float32)\n'
     'np.savez(os.path.join(WORK_DIR, f"stageB_dump_v{VERSION}.npz"), XB=XB.astype(np.float32), cols=np.array(colsB),\n'
     '         y=qB_y, cvf=cvf, n=np.array([len(q) for q in qB_g]), pid=np.array(qB_pid, dtype=str),\n'
     '         XT=_XT, question_id=np.array(test_q))\n'
     'log("已存階段 B 資料", os.path.join(WORK_DIR, f"stageB_dump_v{VERSION}.npz"), XB.shape, _XT.shape)\n'
     'PB_test = mB.predict(_XT[:, ciU])\n'),
]

for old, new in PAIRS:
    src = open(os.path.join(CODE_DIR, f"go_rank_claude_v{old}.py"), encoding="utf-8").read()
    for a, b in REPS + [(f'VERSION      = "{old}"', f'VERSION      = "{new}"')]:
        assert src.count(a) == 1, (old, a[:80], src.count(a))
        src = src.replace(a, b)
    src, k = re.subn(r'^SUBMIT_DIR(\s*)=.*$', lambda m: 'SUBMIT_DIR' + m.group(1) + '= r"' + OUT_DIR + '"   # v7.1：中間結果不放 summit',
                     src, flags=re.M)
    assert k == 1, (old, "SUBMIT_DIR", k)
    head = (f"# v{new}（2026-11-15）：由 v{old} 產生；只跑一組對照、存階段 B 資料給 lab（方案 A），\n"
            f"#   見 go_make_v71_mains_v7.1.0.py。\n")
    src = head + src
    compile(src, f"go_rank_claude_v{new}.py", "exec")
    open(os.path.join(CODE_DIR, f"go_rank_claude_v{new}.py"), "w", encoding="utf-8").write(src)
    print("寫出", f"go_rank_claude_v{new}.py", len(src))
