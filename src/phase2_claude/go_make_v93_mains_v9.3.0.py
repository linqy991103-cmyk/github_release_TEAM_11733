# =============================================================================
# AI CUP 2026 圍棋棋力預測 — 產生主程式：v*.0.7 + 外部特徵（SE 強度分數 / 棋力頭）（Claude 版）
# 程式版本：v9.3.0   建立日期：2026-11-17
#
# 把下列每盤特徵併入階段 B（題組層級彙總後加進 XB / XT），並同時跑「有 / 沒有新特徵」兩組對照：
#   se ：go_se_job_v9.2.0.py → work_v9.2.0\se_train.npz / se_test.npz
#        每個 SE 模型：本人 β 平均、標準差、加權平均、前 60 手平均、60 手後平均、對手 β 平均、盤間標準差、手數
#   fth：go_fthead_job_v9.1.0.py → work_v9.1.0\fth_train.npz / fth_test.npz
#        棋力頭 10 級：本人每手平均 log 機率（減平均）、對手的同樣 10 欄、本人總和的貝氏期望等級與最大後驗
# 用法：設定 INCLUDE 與 NEW_TAG 後執行（單一 cell 或 python），會寫出 go_rank_claude_v{主版}.{NEW_TAG}.py
# =============================================================================

# ============================== 參數區 =======================================
CODE_DIR   = r"D:\圍棋\Claude\棋力預測\程式"
BASES      = ["3.0.7", "3.1.7", "4.0.7"]          # 來源主程式
NEW_TAG    = "9"                                   # 新版本最後一碼：3.0.7 → 3.0.9
INCLUDE    = ["se"]                                # ["se"]、["fth"]、["se", "fth"]、["se", "fth", "fto"]
SE_TRAIN   = CODE_DIR + r"\work_v9.2.0\se_train.npz"
SE_TEST    = CODE_DIR + r"\work_v9.2.0\se_test.npz"
FTH_TRAIN  = CODE_DIR + r"\work_v9.1.0\fth_train.npz"
FTH_TEST   = CODE_DIR + r"\work_v9.1.0\fth_test.npz"
FTO_TRAIN  = CODE_DIR + r"\work_v9.4.0\fth_train.npz"   # v9.4：用對手的手訓練的棋力頭
FTO_TEST   = CODE_DIR + r"\work_v9.4.0\fth_test.npz"
# ============================================================================

import os

LOAD_BLOCK = r'''
# ---- v9.3：外部每盤特徵（SE 強度分數 / 棋力頭），由 go_make_v93_mains_v9.3.0.py 加入 ----
EXT_INCLUDE = __INCLUDE__
_kgkey = (sub.loc[KGtr.index, "rank"].astype(str) + "|" + sub.loc[KGtr.index, "game_id"].astype(str)).values
EXT_tr, EXT_te, colsX = [], [], []


def _align(keys):
    _p = pd.Series(np.arange(len(keys)), index=keys)
    _ix = _p.reindex(_kgkey).values
    return _ix


if "se" in EXT_INCLUDE:
    with open(r"__SE_TRAIN__", "rb") as _fh:
        _z = np.load(_fh, allow_pickle=True)
        _key, _F = _z["key"], _z["F"]
    with open(r"__SE_TEST__", "rb") as _fh:
        _Ft = np.load(_fh, allow_pickle=True)["F"]
    assert len(_Ft) == len(test_sg), "SE 測試集盤數不符"
    _ix = _align(_key)
    _G = np.full((len(_kgkey),) + _F.shape[1:], np.nan)
    _ok = ~np.isnan(_ix)
    _G[_ok] = _F[_ix[_ok].astype(int)]
    log("SE 特徵：訓練盤對到", int(_ok.sum()), "/", len(_kgkey))
    EXT_tr.append(("se", _G.reshape(len(_G), -1)))
    EXT_te.append(("se", _Ft.reshape(len(_Ft), -1)))
    SE_NM = 2
    for _m in range(SE_NM):
        colsX += [f"se{_m}_{c}" for c in ("own", "own_std", "own_w", "early", "late", "opp", "gstd", "n")]
if "fth" in EXT_INCLUDE:
    with open(r"__FTH_TRAIN__", "rb") as _fh:
        _z = np.load(_fh, allow_pickle=True)
        _key = _z["key"]
        _A = np.hstack([_z["own_sum"], _z["own_cnt"][:, None], _z["opp_sum"], _z["opp_cnt"][:, None]])
    with open(r"__FTH_TEST__", "rb") as _fh:
        _z = np.load(_fh, allow_pickle=True)
        _At = np.hstack([_z["own_sum"], _z["own_cnt"][:, None], _z["opp_sum"], _z["opp_cnt"][:, None]])
    assert len(_At) == len(test_sg), "棋力頭測試集盤數不符"
    _ix = _align(_key)
    _G = np.full((len(_kgkey), _A.shape[1]), np.nan)
    _ok = ~np.isnan(_ix)
    _G[_ok] = _A[_ix[_ok].astype(int)]
    log("棋力頭特徵：訓練盤對到", int(_ok.sum()), "/", len(_kgkey))
    EXT_tr.append(("fth", _G))
    EXT_te.append(("fth", _At))
    colsX += [f"fth_own{k}" for k in range(NR)] + [f"fth_opp{k}" for k in range(NR)] + ["fth_expect", "fth_pmax"]
if "fto" in EXT_INCLUDE:
    with open(r"__FTO_TRAIN__", "rb") as _fh:
        _z = np.load(_fh, allow_pickle=True)
        _key = _z["key"]
        _A = np.hstack([_z["own_sum"], _z["own_cnt"][:, None], _z["opp_sum"], _z["opp_cnt"][:, None]])
    with open(r"__FTO_TEST__", "rb") as _fh:
        _z = np.load(_fh, allow_pickle=True)
        _At = np.hstack([_z["own_sum"], _z["own_cnt"][:, None], _z["opp_sum"], _z["opp_cnt"][:, None]])
    assert len(_At) == len(test_sg), "對手棋力頭測試集盤數不符"
    _ix = _align(_key)
    _G = np.full((len(_kgkey), _A.shape[1]), np.nan)
    _ok = ~np.isnan(_ix)
    _G[_ok] = _A[_ix[_ok].astype(int)]
    log("對手棋力頭特徵：訓練盤對到", int(_ok.sum()), "/", len(_kgkey))
    EXT_tr.append(("fto", _G))
    EXT_te.append(("fto", _At))
    colsX += [f"fto_own{k}" for k in range(NR)] + [f"fto_opp{k}" for k in range(NR)] + ["fto_expect", "fto_pmax"]


def ext_query(EXT, qs):
    """EXT: [(name, per-game array)]；qs: 每題的盤 index → 題組特徵"""
    outs = []
    for nm, A in EXT:
        if nm == "se":
            F = A.reshape(len(A), 2, 11)     # own_sum, own_sq, own_wsum, own_w, own_n, early_sum, early_n, late_sum, late_n, opp_sum, opp_n
            o = np.full((len(qs), 2 * 8), np.nan, np.float32)
            for i, q in enumerate(qs):
                x = F[q]
                for m in range(2):
                    s = np.nansum(x[:, m], 0)
                    n = max(s[4], 1)
                    mu = s[0] / n
                    gm = x[:, m, 0] / np.maximum(x[:, m, 4], 1)
                    o[i, m * 8:(m + 1) * 8] = [mu, np.sqrt(max(s[1] / n - mu * mu, 0)), s[2] / max(s[3], 1e-6),
                                               s[5] / max(s[6], 1), s[7] / max(s[8], 1), s[9] / max(s[10], 1),
                                               np.nanstd(gm), s[4]]
            outs.append(o)
        else:
            o = np.full((len(qs), 2 * NR + 2), np.nan, np.float32)
            for i, q in enumerate(qs):
                x = np.nansum(A[q], 0)
                own = x[:NR] / max(x[NR], 1)
                opp = x[NR + 1:2 * NR + 1] / max(x[2 * NR + 1], 1)
                z = x[:NR] - x[:NR].max()
                p = np.exp(z); p /= p.sum()
                o[i, :NR] = own - own.mean()
                o[i, NR:2 * NR] = opp - opp.mean()
                o[i, 2 * NR] = (p * np.arange(NR)).sum()
                o[i, 2 * NR + 1] = p.max()
            outs.append(o)
    return np.hstack(outs)


EXT_tr_k = [(nm, A) for nm, A in EXT_tr]
log("外部特徵欄位", len(colsX))
'''

EDITS = [
    # 1. 載入（KGtr / OStr 都定案之後）
    ('log("訓練盤（KataGo + human SL 都有）", len(KGtr))\n', None),
    # 2. 階段 B 矩陣
    ("XB = np.hstack([stageB_matrix(PA_B, KQ_B, nB, HQ_B), HQo_B, NNQ_B])",
     "EXQ_B = ext_query(EXT_tr_k, qB_kg)\nXB = np.hstack([stageB_matrix(PA_B, KQ_B, nB, HQ_B), HQo_B, NNQ_B, EXQ_B])"),
    ("colsB = colsA + colsK + [\"n_games\"] + colsH + colsO + colsN\n",
     "colsB = colsA + colsK + [\"n_games\"] + colsH + colsO + colsN + colsX\n"),
    ('VARIANTS = {"A+KataGo+humanSL+對手": colsA + colsK + ["n_games"] + colsH + colsO}   # v7.1：只跑一組，其餘交給 lab',
     'VARIANTS = {"A+KataGo+humanSL+對手": colsA + colsK + ["n_games"] + colsH + colsO,\n'
     '            "A+KataGo+humanSL+對手+外部": colsA + colsK + ["n_games"] + colsH + colsO + colsX}   # v9.3：有 / 無外部特徵對照'),
    # 3. 測試矩陣
    ("_XT = np.hstack([stageB_matrix(PA_test, KQ_t, nT, HQ_t), HQo_t, NNQ_t]).astype(np.float32)",
     "EXQ_t = ext_query(EXT_te, qs_test)\n_XT = np.hstack([stageB_matrix(PA_test, KQ_t, nT, HQ_t), HQo_t, NNQ_t, EXQ_t]).astype(np.float32)"),
]

block = (LOAD_BLOCK.replace("__INCLUDE__", repr(INCLUDE)).replace("__SE_TRAIN__", SE_TRAIN).replace("__SE_TEST__", SE_TEST)
         .replace("__FTH_TRAIN__", FTH_TRAIN).replace("__FTH_TEST__", FTH_TEST)
         .replace("__FTO_TRAIN__", FTO_TRAIN).replace("__FTO_TEST__", FTO_TEST))
for old in BASES:
    a, b, c = old.split(".")
    new = f"{a}.{b}.{NEW_TAG}"
    src = open(os.path.join(CODE_DIR, f"go_rank_claude_v{old}.py"), encoding="utf-8").read()
    for i, (x, y) in enumerate(EDITS):
        assert src.count(x) == 1, f"{old}: 找不到或不唯一：{x[:60]}"
        src = src.replace(x, x + block if y is None else y)
    vx = f'VERSION      = "{old}"'
    assert src.count(vx) == 1
    src = src.replace(vx, f'VERSION      = "{new}"')
    src = (f"# v{new}：由 go_make_v93_mains_v9.3.0.py 從 v{old} 產生，加入外部特徵 {INCLUDE}（SE 強度分數 / 棋力頭）。\n") + src
    compile(src, f"go_rank_claude_v{new}.py", "exec")
    open(os.path.join(CODE_DIR, f"go_rank_claude_v{new}.py"), "w", encoding="utf-8").write(src)
    print("寫出", f"go_rank_claude_v{new}.py", len(src))
