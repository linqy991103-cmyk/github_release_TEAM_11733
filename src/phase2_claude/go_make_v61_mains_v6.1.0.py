# =============================================================================
# AI CUP 2026 圍棋棋力預測 — 產生 v6.1 主程式（Claude 版）
# 程式版本：v6.1.0   建立日期：2026-11-13
#
# 由 v3.0.2 / v3.1.2 / v4.0.2 主程式產生 v3.0.4 / v3.1.4 / v4.0.4：
#   原本的 human SL（目標玩家，6 個 profile）不變，另外加上「對手」落子的 human SL 題組特徵
#   （go_humansl_opp_job_v6.1.0.py：rank_10k/3k/1d/6d，欄位 hso_*）。
#   階段 B 只用對手分析已完成的訓練盤；並列出同一批題目內「有 / 沒有對手特徵」的對照。
# 另外由 go_ensemble_v5.0.1.py 產生 go_ensemble_v6.1.1.py（融合三個 v*.0.4）。
# 使用方式：整份貼到 Jupyter 單一 cell 執行（只產生檔案，不跑模型）。
# =============================================================================

# ============================== 參數區 =======================================
CODE_DIR = r"D:\圍棋\Claude\棋力預測\程式"
PAIRS    = [("3.0.2", "3.0.4"), ("3.1.2", "3.1.4"), ("4.0.2", "4.0.4")]
# ============================================================================

import os

INSERT_LOAD = r'''
# ---- v6.1：對手落子的 human SL（go_humansl_opp_job_v6.1.0.py）----
OPP_DIR      = CODE_DIR + r"\work_v6.1.0\humansl_opp"
OPP_ORDER    = CODE_DIR + r"\work_v6.0.0\dense_order.csv"
OPP_PROFILES = ["rank_10k", "rank_3k", "rank_1d", "rank_6d"]
_HP_OLD = list(HS_PROFILES)
HS_PROFILES = OPP_PROFILES
_oord = pd.read_csv(OPP_ORDER, dtype=str)
_So, _Co = hs_load("train", len(_oord), OPP_DIR)
_pos = pd.Series(np.arange(len(_oord), dtype=float), index=(_oord["rank"] + "|" + _oord["game_id"]).values)
_ix = _pos.reindex((sub["rank"].astype(str) + "|" + sub["game_id"].astype(str)).values).values
_Osum = np.full((len(sub), len(OPP_PROFILES)), np.nan)
_Ocnt = np.zeros(len(sub))
_ok = ~np.isnan(_ix)
_Osum[_ok] = _So[_ix[_ok].astype(int)]
_Ocnt[_ok] = _Co[_ix[_ok].astype(int)]
OS_sum = pd.DataFrame(_Osum, index=HS_sum.index, columns=OPP_PROFILES)
OS_cnt = pd.Series(_Ocnt, index=HS_cnt.index)
OSt_sum, OSt_cnt = hs_load("test", len(test_sg), OPP_DIR)
HS_PROFILES = _HP_OLD
HS_cnt = HS_cnt.where(OS_cnt > 0, 0.0)          # 階段 B 只用對手分析已完成的盤
log("對手 human SL：訓練盤完成", int((_Ocnt > 0).sum()), "/", len(sub),
    "；測試盤完成", int((OSt_cnt > 0).sum()), "/", len(test_sg))
assert (OSt_cnt > 0).mean() > 0.99, "測試集對手分析尚未完成"
'''

REPS = [
    ('HStr_cnt = HS_cnt.loc[KGtr.index].values\n',
     'HStr_cnt = HS_cnt.loc[KGtr.index].values\n'
     'OStr_sum = OS_sum.loc[KGtr.index].values\n'
     'OStr_cnt = OS_cnt.loc[KGtr.index].values\n'),
    ('HQ_B = hs_query(HStr_sum, HStr_cnt, qB_kg)\n',
     'HQ_B = hs_query(HStr_sum, HStr_cnt, qB_kg)\n'
     'HS_PROFILES = OPP_PROFILES\n'
     'HQo_B = hs_query(OStr_sum, OStr_cnt, qB_kg)\n'
     'HS_PROFILES = _HP_OLD\n'
     'colsO = [f"hso_{p}" for p in OPP_PROFILES] + [f"hso_std_{p}" for p in OPP_PROFILES] + ["hso_expect", "hso_moves"]\n'),
    ('XB = np.hstack([stageB_matrix(PA_B, KQ_B, nB, HQ_B), NNQ_B])\n',
     'XB = np.hstack([stageB_matrix(PA_B, KQ_B, nB, HQ_B), HQo_B, NNQ_B])\n'),
    ('colsB = colsA + colsK + ["n_games"] + colsH + colsN\n',
     'colsB = colsA + colsK + ["n_games"] + colsH + colsO + colsN\n'),
    ('            "A+KataGo+humanSL": colsA + colsK + ["n_games"] + colsH,\n',
     '            "A+KataGo+humanSL": colsA + colsK + ["n_games"] + colsH,\n'
     '            "A+KataGo+humanSL+對手": colsA + colsK + ["n_games"] + colsH + colsO,\n'
     '            "A+KataGo+humanSL+NN(無對手)": colsA + colsK + ["n_games"] + colsH + colsN,\n'),
    ('HQ_t = hs_query(HSt_sum, HSt_cnt, qs_test)\n',
     'HQ_t = hs_query(HSt_sum, HSt_cnt, qs_test)\n'
     'HS_PROFILES = OPP_PROFILES\n'
     'HQo_t = hs_query(OSt_sum, OSt_cnt, qs_test)\n'
     'HS_PROFILES = _HP_OLD\n'),
    ('PB_test = mB.predict(np.hstack([stageB_matrix(PA_test, KQ_t, nT, HQ_t), NNQ_t])[:, ciU])\n',
     'PB_test = mB.predict(np.hstack([stageB_matrix(PA_test, KQ_t, nT, HQ_t), HQo_t, NNQ_t])[:, ciU])\n'),
]
ANCHOR = 'HSt_sum, HSt_cnt = hs_load("test", len(test_sg))\n'

for old, new in PAIRS:
    src = open(os.path.join(CODE_DIR, f"go_rank_claude_v{old}.py"), encoding="utf-8").read()
    assert src.count(ANCHOR) == 1, old
    src = src.replace(ANCHOR, ANCHOR + INSERT_LOAD)
    for a, b in REPS + [(f'VERSION      = "{old}"', f'VERSION      = "{new}"')]:
        assert src.count(a) == 1, (old, a)
        src = src.replace(a, b)
    head = (f"# v{new}（2026-11-13）：由 v{old} 產生；加上對手落子的 human SL 題組特徵（hso_*），\n"
            f"#   見 go_make_v61_mains_v6.1.0.py。\n")
    src = head + src
    open(os.path.join(CODE_DIR, f"go_rank_claude_v{new}.py"), "w", encoding="utf-8").write(src)
    compile(src, f"go_rank_claude_v{new}.py", "exec")
    print("寫出", f"go_rank_claude_v{new}.py", len(src))

ens = open(os.path.join(CODE_DIR, "go_ensemble_v5.0.1.py"), encoding="utf-8").read()
for a, b in [('VERSION    = "5.0.1"', 'VERSION    = "6.1.1"'),
             ("test_probs_v3.0.2.npz", "test_probs_v3.0.4.npz"),
             ("test_probs_v3.1.2.npz", "test_probs_v3.1.4.npz"),
             ("test_probs_v4.0.2.npz", "test_probs_v4.0.4.npz"),
             ("# 程式版本：v5.0.1", "# 程式版本：v6.1.1"),
             ("# v5.0.1：子集 A~D 都納入後的 v3.0.2 / v3.1.2 / v4.0.2 三者融合（不含 v5 網路）",
              "# v6.1.1：加上對手 human SL 特徵的 v3.0.4 / v3.1.4 / v4.0.4 三者融合")]:
    assert ens.count(a) == 1, a
    ens = ens.replace(a, b)
open(os.path.join(CODE_DIR, "go_ensemble_v6.1.1.py"), "w", encoding="utf-8").write(ens)
print("寫出 go_ensemble_v6.1.1.py")
