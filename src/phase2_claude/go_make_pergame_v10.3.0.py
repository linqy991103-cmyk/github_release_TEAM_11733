# =============================================================================
# AI CUP 2026 圍棋棋力預測 — v10.3.0：產生「逐盤資料匯出」主程式
# 建立日期：2026-11-18
# 從 go_rank_claude_v3.0.11.py 產生 go_rank_pergame_v10.3.0.py：
#   題目組法、隨機種子、折數完全不變（題目順序 = stageB_dump_v3.0.11.npz = v9.5.2 的 oof），
#   在「6.5 階段 B」之前插入：存每盤特徵 + 每題用到的盤 index + 階段 A 機率，然後結束（不訓練階段 B）。
# 輸出：work_v10.3\pergame_v10.3.0.npz（給逐盤 MIL 用）
# =============================================================================

# ============================== 參數區 =======================================
CODE_DIR = r"D:\圍棋\Claude\棋力預測\程式"
SRC      = CODE_DIR + r"\go_rank_claude_v3.0.11.py"
DST      = CODE_DIR + r"\go_rank_pergame_v10.3.0.py"
OUT_DIR  = CODE_DIR + r"\work_v10.3"
# ============================================================================

s = open(SRC, encoding="utf-8").read()
HEAD = '''# v10.3.0（2026-11-18）：由 go_make_pergame_v10.3.0.py 從 v3.0.11 產生；只做到階段 B 組題，
#   存「每盤特徵 + 每題的盤 index + 階段 A 機率」到 work_v10.3\\pergame_v10.3.0.npz 後結束（給逐盤 MIL 用）。
'''
INSERT = r'''
# ---- v10.3.0：逐盤資料匯出（給逐盤 MIL），存完就結束 ----
upid = np.array(sorted(set(qB_pid)))
pf = {p: i % QB_CV for i, p in enumerate(np.random.RandomState(SEED).permutation(upid))}
cvf = np.array([pf[p] for p in qB_pid])
_OUT = r"__OUT_DIR__"
os.makedirs(_OUT, exist_ok=True)


def _flat(qs):
    off = np.zeros(len(qs) + 1, np.int64)
    off[1:] = np.cumsum([len(q) for q in qs])
    return np.concatenate(qs).astype(np.int32), off


_gi_tr = sub_k["gidx"].values                                  # KataGo 列 → 100 萬盤的列
_ext_tr = {nm: A.astype(np.float32) for nm, A in EXT_tr}
_ext_te = {nm: A.astype(np.float32) for nm, A in EXT_te}
_qf, _qo = _flat(qB_kg)
_tf, _to = _flat(qs_test)
np.savez(os.path.join(_OUT, "pergame_v10.3.0.npz"),
         # 訓練：每盤（KataGo 子集的列順序）
         X_v1nn=Xv[_gi_tr].astype(np.float32), cols_v1nn=np.array(list(feat_cols_v1) + list(nn_cols)),
         KG=KGtr_v, cols_kg=np.array(kg_cols),
         HS_sum=HStr_sum.astype(np.float32), HS_cnt=HStr_cnt.astype(np.float32), hs_prof=np.array(_HP_OLD),
         OS_sum=OStr_sum.astype(np.float32), OS_cnt=OStr_cnt.astype(np.float32), os_prof=np.array(OPP_PROFILES),
         SE=_ext_tr["se"], FTH=_ext_tr["fth"], FTO=_ext_tr["fto"],
         # 訓練：題目（順序 = stageB_dump_v3.0.11）
         q_flat=_qf, q_off=_qo, y=qB_y, cvf=cvf, n=np.array([len(q) for q in qB_g]), pid=np.array(qB_pid, dtype=str),
         PA=PA_B.astype(np.float32),
         # 測試
         Xt_v1nn=Xt.astype(np.float32), KGt=KGte.values.astype(np.float32),
         HSt_sum=HSt_sum.astype(np.float32), HSt_cnt=HSt_cnt.astype(np.float32),
         OSt_sum=OSt_sum.astype(np.float32), OSt_cnt=OSt_cnt.astype(np.float32),
         SEt=_ext_te["se"], FTHt=_ext_te["fth"], FTOt=_ext_te["fto"],
         t_flat=_tf, t_off=_to, PAt=PA_test.astype(np.float32), question_id=np.array(test_q))
log("v10.3.0 逐盤資料已存", os.path.join(_OUT, "pergame_v10.3.0.npz"), "訓練盤", len(KGtr_v), "題", len(qB_y), "測試盤", len(Xt))
raise SystemExit(0)

'''.replace("__OUT_DIR__", OUT_DIR)
KEY = "# ---- 6.5 階段 B：依玩家 GroupKFold ----"
assert s.count(KEY) == 1
s = HEAD + s.replace(KEY, INSERT + KEY)
assert s.count('VERSION      = "3.0.11"') == 1
s = s.replace('VERSION      = "3.0.11"', 'VERSION      = "10.3.0"')
for need in ["HSt_sum", "OSt_sum", "OStr_sum", "_HP_OLD", "OPP_PROFILES", "PA_test", "qs_test", "nn_cols"]:
    assert need in s, need
open(DST, "w", encoding="utf-8").write(s)
print("已產生", DST)
