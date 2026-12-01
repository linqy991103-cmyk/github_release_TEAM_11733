# =============================================================================
# AI CUP 2026 圍棋棋力預測 — 方案 A：階段 B 建模實驗 + 融合（Claude 版）
# 程式版本：v7.1.1   建立日期：2026-11-15
#
# 讀 v3.0.6 / v3.1.6 / v4.0.6 存下的階段 B 資料（stageB_dump_v*.npz），在同一批題目上比較：
#   base   ：與主程式相同的 LightGBM（葉 15、lr 0.03）
#   w      ：base + 依盤數等權（測試集 5/10/15/20 各 200 題，訓練題 5 盤最多）
#   w_l31  ：等權 + 葉 31、min_data 200、lr 0.05
#   w_l63  ：等權 + 葉 63、min_data 300、lr 0.05、feature_fraction 0.5
#   mlp    ：PyTorch 小型 MLP（等權），作為不同類型的融合成員
# 評分：依盤數四種「等權平均」（= Public 估計；v7.0.1 本機 0.694 → Public 0.714）。
# 先在 v3.0 資料上選 LightGBM 設定與欄位組，再套用到三份資料，最後 LGB + MLP、三模型融合。
# 輸出：summit\v7.1.1_YYYYMMDD_HHMM_A.csv（A = 方案 A：階段 B 建模）
# 使用方式：整份貼到 Jupyter 單一 cell 執行（約 1～1.5 小時，只用 CPU）。
# =============================================================================

# ============================== 參數區 =======================================
VERSION    = "7.1.1"
PLAN_TAG   = "A"                       # 檔名上的方案代號
CODE_DIR   = r"D:\圍棋\Claude\棋力預測\程式"
TEST_DIR   = r"D:\圍棋\Data_set\棋力預測\test"
SUBMIT_DIR = r"D:\圍棋\Claude\棋力預測\summit"
WORK_DIR   = CODE_DIR + r"\work_v7.1.0"
DUMPS      = {"v3.0": CODE_DIR + r"\work_v3.0.0\stageB_dump_v3.0.6.npz",
              "v3.1": CODE_DIR + r"\work_v3.1.0\stageB_dump_v3.1.6.npz",
              "v4.0": CODE_DIR + r"\work_v4.0.0\stageB_dump_v4.0.6.npz"}
SELECT_ON  = "v3.0"                    # 在這份資料上選設定
N_FOLDS    = 5
LGB_THREADS = 12
MLP_EPOCHS = 8
MLP_THREADS = 12
SEED       = 2026
# ============================================================================

import os, math, time, datetime, itertools, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
NR = 10
INV_E = 1.0 / math.e
NS = (5, 10, 15, 20)
T0 = time.time()
os.makedirs(WORK_DIR, exist_ok=True)
LOGF = open(os.path.join(WORK_DIR, f"lab_v{VERSION}.log"), "a", encoding="utf-8")


def log(*a):
    s = f"[{time.time() - T0:7.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOGF.write(s + "\n")
    LOGF.flush()


def expected_pick(P):
    S = P.copy()
    S[:, 1:] += INV_E * P[:, :-1]
    S[:, :-1] += INV_E * P[:, 1:]
    return S.argmax(1)


def qscore(pred, true):
    d = np.abs(np.asarray(pred) - np.asarray(true))
    return float(np.where(d == 0, 1.0, np.where(d == 1, INV_E, 0.0)).mean())


def report(P, y, n):
    by = {k: qscore(expected_pick(P[n == k]), y[n == k]) for k in NS if (n == k).any()}
    return float(np.mean(list(by.values()))), qscore(expected_pick(P), y), by


def fmt(r):
    eq, allq, by = r
    return "等權 %.4f（整體 %.4f；%s）" % (eq, allq, " ".join(f"{k}:{v:.3f}" for k, v in by.items()))


def n_weights(n):
    cnt = {k: (n == k).sum() for k in NS}
    w = np.array([1.0 / cnt[k] for k in n])
    return w / w.mean()


LGB_SETS = {
    "base":  dict(learning_rate=0.03, num_leaves=15, min_data_in_leaf=100, feature_fraction=0.7, weighted=False),
    "w":     dict(learning_rate=0.03, num_leaves=15, min_data_in_leaf=100, feature_fraction=0.7, weighted=True),
    "w_l31": dict(learning_rate=0.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.7, weighted=True),
    "w_l63": dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=300, feature_fraction=0.5, weighted=True),
}


def lgb_params(s):
    return dict(objective="multiclass", num_class=NR, learning_rate=s["learning_rate"], num_leaves=s["num_leaves"],
                min_data_in_leaf=s["min_data_in_leaf"], feature_fraction=s["feature_fraction"],
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, num_threads=LGB_THREADS, verbose=-1, seed=SEED)


def lgb_cv(X, y, cvf, w, s):
    OOF = np.zeros((len(y), NR))
    its = []
    for k in range(N_FOLDS):
        tr, va = cvf != k, cvf == k
        dtr = lgb.Dataset(X[tr], y[tr], weight=w[tr] if s["weighted"] else None)
        dva = lgb.Dataset(X[va], y[va], weight=w[va] if s["weighted"] else None)
        m = lgb.train(lgb_params(s), dtr, 4000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
        OOF[va] = m.predict(X[va], num_iteration=m.best_iteration)
        its.append(m.best_iteration)
    return OOF, its


def lgb_full(X, y, w, s, its, XT):
    m = lgb.train(lgb_params(s), lgb.Dataset(X, y, weight=w if s["weighted"] else None), int(np.mean(its) * 1.1) + 1)
    return m.predict(XT)


# ---- MLP ----
torch.set_num_threads(MLP_THREADS)


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 128), nn.GELU(),
                               nn.Dropout(0.1), nn.Linear(128, NR))

    def forward(self, x):
        return self.f(x)


def mlp_prep(Xtr, Xother):
    med = np.nanmedian(Xtr, 0)
    med = np.where(np.isfinite(med), med, 0.0)
    def f(X):
        X = np.where(np.isfinite(X), X, med)
        return X
    A = f(Xtr)
    mu, sd = A.mean(0), A.std(0) + 1e-6
    return [(f(X) - mu) / sd for X in [Xtr] + Xother]


def mlp_fit_predict(Xtr, ytr, wtr, Xpreds):
    torch.manual_seed(SEED)
    mats = mlp_prep(Xtr, Xpreds)
    xt = torch.tensor(mats[0], dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long)
    wt = torch.tensor(wtr, dtype=torch.float32)
    model = MLP(xt.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = MLP_EPOCHS * ((len(yt) + 1023) // 1024)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    lossf = nn.CrossEntropyLoss(reduction="none")
    model.train()
    for ep in range(MLP_EPOCHS):
        perm = torch.randperm(len(yt))
        for i in range(0, len(yt), 1024):
            b = perm[i:i + 1024]
            loss = (lossf(model(xt[b]), yt[b]) * wt[b]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    model.eval()
    outs = []
    with torch.no_grad():
        for M in mats[1:]:
            outs.append(torch.softmax(model(torch.tensor(M, dtype=torch.float32)), 1).numpy())
    return outs


def mlp_cv(X, y, cvf, w):
    OOF = np.zeros((len(y), NR))
    for k in range(N_FOLDS):
        tr, va = cvf != k, cvf == k
        OOF[va] = mlp_fit_predict(X[tr], y[tr], w[tr], [X[va]])[0]
    return OOF


def blend_search(Ps, y, n, step=0.1):
    """格點搜尋權重（和 = 1），以依盤數等權平均為準"""
    m = len(Ps)
    best_w, best = None, -1
    steps = int(round(1 / step))
    for c in itertools.product(range(steps + 1), repeat=m - 1):
        if sum(c) > steps:
            continue
        w = np.array(list(c) + [steps - sum(c)]) / steps
        s = report(sum(wi * p for wi, p in zip(w, Ps)), y, n)[0]
        if s > best + 1e-9:
            best_w, best = w, s
    return best_w, best


# ---- 讀資料 ----
D = {}
for k, fn in DUMPS.items():
    with np.load(fn, allow_pickle=False) as z:
        D[k] = {a: z[a] for a in z.files}
    log("讀入", k, D[k]["XB"].shape, "測試", D[k]["XT"].shape)
y = D[SELECT_ON]["y"]
n = D[SELECT_ON]["n"]
cvf = D[SELECT_ON]["cvf"]
qid = D[SELECT_ON]["question_id"]
for k in D:
    assert (D[k]["y"] == y).all() and (D[k]["n"] == n).all() and (D[k]["cvf"] == cvf).all(), "三份資料題目不一致"
    assert (D[k]["question_id"] == qid).all()
W = n_weights(n)
log("題數", len(y), "依盤數", {k: int((n == k).sum()) for k in NS})


def colsets(cols):
    cols = [str(c) for c in cols]
    base = [i for i, c in enumerate(cols) if not c.startswith("q")]          # 不含自訓網路題組平均（q*）
    return {"noNN": base, "all": list(range(len(cols)))}


# ---- 1. 在 SELECT_ON 上選設定 ----
d = D[SELECT_ON]
cs = colsets(d["cols"])
res = {}
for csn in ("noNN", "all"):
    X = d["XB"][:, cs[csn]]
    for sn in (["base", "w", "w_l31", "w_l63"] if csn == "noNN" else ["w_l31"]):
        OOF, its = lgb_cv(X, y, cvf, W, LGB_SETS[sn])
        res[(csn, sn)] = (report(OOF, y, n), its, OOF)
        log(f"{SELECT_ON} {csn:5s} {sn:6s}", fmt(res[(csn, sn)][0]), "iters", its)
best_key = max(res, key=lambda k: res[k][0][0])
log("選用 LightGBM 設定", best_key)
csn, sn = best_key

# ---- 2. 三份資料：LGB（選定設定）+ MLP ----
OOFs, TESTs = {}, {}
for k, d in D.items():
    X = d["XB"][:, colsets(d["cols"])[csn]]
    XT = d["XT"][:, colsets(d["cols"])[csn]]
    if k == SELECT_ON:
        oof_l, its = res[best_key][2], res[best_key][1]
    else:
        oof_l, its = lgb_cv(X, y, cvf, W, LGB_SETS[sn])
    log(f"{k} LGB", fmt(report(oof_l, y, n)))
    oof_m = mlp_cv(X, y, cvf, W)
    log(f"{k} MLP", fmt(report(oof_m, y, n)))
    bw, bs = blend_search([oof_l, oof_m], y, n)
    log(f"{k} LGB+MLP 權重 {bw}", "等權 %.4f" % bs)
    pt_l = lgb_full(X, y, W, LGB_SETS[sn], its, XT)
    pt_m = mlp_fit_predict(X, y, W, [XT])[0]
    OOFs[k] = bw[0] * oof_l + bw[1] * oof_m
    TESTs[k] = bw[0] * pt_l + bw[1] * pt_m

# ---- 3. 三模型融合 ----
names = list(OOFs)
eqw = np.full(len(names), 1.0 / len(names))
s_eq = report(sum(w * OOFs[k] for w, k in zip(eqw, names)), y, n)
log("三模型等權", fmt(s_eq))
bw, bs = blend_search([OOFs[k] for k in names], y, n)
log("三模型最佳權重", dict(zip(names, bw)), "等權 %.4f" % bs)
use_w = bw if bs > s_eq[0] + 0.002 else eqw
log("採用權重", dict(zip(names, use_w)))
fin = report(sum(w * OOFs[k] for w, k in zip(use_w, names)), y, n)
log("最終本機", fmt(fin), "（對照：上面 v3.0 base = 原主程式設定）")

P = sum(w * TESTs[k] for w, k in zip(use_w, names))
pk = expected_pick(P)
sub = pd.DataFrame({"question_id": qid, "pred_rank": [RANKS[i] for i in pk]})
samp = pd.read_csv(os.path.join(TEST_DIR, "sample_submission_rank.csv"), dtype=str)
assert list(sub.columns) == list(samp.columns) and len(sub) == 800 and set(sub.question_id) == set(samp.question_id)
out = os.path.join(SUBMIT_DIR, f"v{VERSION}_{datetime.datetime.now():%Y%m%d_%H%M}_{PLAN_TAG}.csv")
sub.to_csv(out, index=False)
np.savez(os.path.join(WORK_DIR, f"test_probs_v{VERSION}.npz"), P=P, question_id=qid,
         oof=sum(w * OOFs[k] for w, k in zip(use_w, names)), y=y, n=n)
log("輸出", out)
print(sub.pred_rank.value_counts().reindex(RANKS))
