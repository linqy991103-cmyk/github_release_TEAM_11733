# =============================================================================
# AI CUP 2026 圍棋棋力預測 — 分支 B：輕量雙流 n-FiLM MIL / 融合 MIL / SetTransformer
# 程式版本：B-v1.2.1   建立日期：2026-11-19
# 改進重點（基於 B-v1.1.0 殘差發現與 Fold-0 快速消融診斷）：
#   1. 使用純淨融合後的 v3.0 + v3.1 + v4.0 + KG + HS/OS + SE + FTH/FTO + Match 共 546 欄逐盤特徵
#      （不含易造成共線捷徑的 s_*_oof），並依語意拆為 [Own | Opp+Match] 兩段。
#   2. 在池化層對 Opp+Match 流屏蔽測試集不存在的 HD>=2 畸變盤（純 HD>=2 題自動退回全盤），
#      避免異常讓子局破壞勝率與對手強度收斂。
#   3. 捨棄在 2 輪訓練下過重且易造成捷徑學習的 LayerNorm / ResMLP / 多任務頭，
#      改用輕量 2 層 MLP + 純序數 BCE + 瓶頸正則化背景 (PA3 / BQ_nolp / BQ_full)。
#   4. 5 種異質架構 × 3 種子 = 15 個模型（支援單模型斷點續跑 + 首模型門檻保護）：
#      - FusedMIL_BQnolp : 全局編碼 + HD<=1 池化 + BQ(無lp) 背景
#      - FusedMIL_BQfull : 全局編碼 + HD<=1 池化 + BQ(全154欄) 背景
#      - DualFiLM_PA3    : Own / Opp+Match / Joint 三流 + n-FiLM + 三網路 PA3 背景
#      - DualLite_BQnolp : 精簡 Own / Opp+Match 雙流 + n-FiLM + 瓶頸正則化 BQ(無lp)
#      - SetTrans_BQnolp : 盤間 Pre-Norm Self-Attention SetTransformer + 瓶頸 BQ(無lp)
# 執行環境：RTX 3060 Ti 8GB、PyTorch 2.x CUDA（15 模型總計約 6~9 分鐘）
# =============================================================================

# ============================== 參數區 =======================================
VERSION    = "B-v1.2.1"
TAG        = "B121"
WORK_DIR   = r"D:\圍棋\分支B\work"
PG_B110    = WORK_DIR + r"\pergame_oof_B110.npz"
BAYES_B110 = WORK_DIR + r"\bayes_B110.npz"
PG_V30     = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\pergame_v10.3.0.npz"
PG_V31     = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\v31\pergame_v10.3.0.npz"
PG_V40     = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\v40\pergame_v10.3.0.npz"
MILE_NPZ   = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\test_probs_v10.3.4.npz"
PARTS_DIR  = WORK_DIR + r"\milB_B121_parts"

SEEDS      = [42, 7, 11]
EPOCHS     = 2           # 嚴格依主線經驗固定 2 輪，絕不看驗證折挑輪數
BATCH      = 1024
GDROP      = 0.25        # 訓練時每題隨機遮掉 25% 的盤（至少保留 3 盤）
NOISE      = 0.10
GATE_S42   = 0.7200      # 第一個模型 (FusedMIL_BQnolp_s42) 門檻檢核
# ============================================================================

import os, sys, math, time, warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(PARTS_DIR, exist_ok=True)

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
NR = len(RANKS)
E1 = 1.0 / math.e
NS = (5, 10, 15, 20)
MAXG = 20
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()

def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} {time.time() - T0:6.1f}s]", *a, flush=True)

def pick(P):
    S = P.copy()
    S[:, 1:] += P[:, :-1] * E1
    S[:, :-1] += P[:, 1:] * E1
    return S.argmax(1)

def score_arr(pr, y):
    d = np.abs(pr - y)
    return np.where(d == 0, 1.0, np.where(d == 1, E1, 0.0))

def eval_all(P, y, n, hd2_mask=None, label=""):
    pr = pick(P)
    sc = score_arr(pr, y)
    byn = {k: round(float(sc[n == k].mean()), 4) for k in NS}
    eq4 = float(np.mean(list(byn.values())))
    nll = float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-7, 1.0)).mean())
    msg = f"[{label}] eq4={eq4:.4f} {byn} NLL={nll:.4f}"
    if hd2_mask is not None:
        m01 = ~hd2_mask
        eq4_01 = float(np.mean([sc[m01 & (n == k)].mean() for k in NS]))
        msg += f" HD<=1_eq4={eq4_01:.4f}"
    log(msg)
    return eq4, byn, nll

def cum_to_probs(Q):
    Q = np.minimum.accumulate(np.clip(Q, 0.0, 1.0), axis=1)
    C = np.hstack([np.ones((len(Q), 1)), Q, np.zeros((len(Q), 1))])
    P = np.clip(C[:, :-1] - C[:, 1:], 1e-7, None)
    return P / P.sum(1, keepdims=True)

def temper(P, T):
    q = np.power(np.clip(P, 1e-9, 1.0), 1.0 / T)
    return q / q.sum(1, keepdims=True)

def load_npz_dict(path):
    with open(path, "rb") as fh:
        z = np.load(fh, allow_pickle=True)
        return {k: z[k] for k in z.files}

def safe_savez(path, **kwargs):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, **kwargs)
    os.replace(tmp, path)

# =============================================================================
# 1. 載入純淨逐盤語意特徵 + 三組題組背景
# =============================================================================
log(f"===== {VERSION} 開始 (裝置 {DEV}) =====")
P11 = load_npz_dict(PG_B110)
B11 = load_npz_dict(BAYES_B110)
Z30 = load_npz_dict(PG_V30)
Z31 = load_npz_dict(PG_V31)
Z40 = load_npz_dict(PG_V40)

y = B11["y"].astype(np.int64)
nq = B11["n"].astype(np.int64)
cvf = B11["cvf"].astype(np.int64)
qid = B11["question_id"]
hd2_q_tr = B11["hd2_q_tr"].astype(bool)
BQ_tr = B11["BQ_tr"].astype(np.float32)
BQ_te = B11["BQ_te"].astype(np.float32)
bq_cols = [str(c) for c in B11["bq_cols"]]

qf, qo = Z30["q_flat"].astype(np.int64), Z30["q_off"].astype(np.int64)
tf, to = Z30["t_flat"].astype(np.int64), Z30["t_off"].astype(np.int64)
nt = np.diff(to).astype(np.int64)

N_G = len(P11["X_own_tr"])
N_T = len(P11["X_own_te"])
N_Q = len(y)
N_QT = len(qid)

def pad_idx(flat, off, fill):
    I = np.full((len(off) - 1, MAXG), fill, np.int64)
    for i in range(len(off) - 1):
        s, e = off[i], off[i + 1]
        I[i, :e - s] = flat[s:e]
    return I

QI = pad_idx(qf, qo, N_G)
TI = pad_idx(tf, to, N_T)

# 純淨逐盤特徵：[OWN (268) | OPP+MATCH (278)]
G_raw_tr = np.hstack([P11["X_own_tr"], P11["X_opp_tr"], P11["X_mat_tr"]]).astype(np.float32)
G_raw_te = np.hstack([P11["X_own_te"], P11["X_opp_te"], P11["X_mat_te"]]).astype(np.float32)
D_OWN0 = P11["X_own_tr"].shape[1]
g_cvf = P11["g_cvf"].astype(np.int64)
hd_tr = P11["hd_tr"].astype(np.int32)
hd_te = P11["hd_te"].astype(np.int32)

# 構造三組原始題組背景 (先不標準化，進折內才標準化)
def pa_feats(PA):
    lp = np.log(np.clip(PA, 1e-6, 1.0)) / 5.0
    ex = (PA * np.arange(NR)).sum(1, keepdims=True) / 9.0
    return np.hstack([lp, ex]).astype(np.float32)

PA3_tr = np.hstack([pa_feats(Z30["PA"]),  pa_feats(Z31["PA"]),  pa_feats(Z40["PA"])])
PA3_te = np.hstack([pa_feats(Z30["PAt"]), pa_feats(Z31["PAt"]), pa_feats(Z40["PAt"])])
nolp_idx = [i for i, c in enumerate(bq_cols) if not c.startswith("q_lp_")]
BQ_nolp_tr = BQ_tr[:, nolp_idx]
BQ_nolp_te = BQ_te[:, nolp_idx]
n_oh_tr = np.stack([(nq == m) for m in NS], 1).astype(np.float32)
n_oh_te = np.stack([(nt == m) for m in NS], 1).astype(np.float32)

# 保存 FTH 供最後殘差診斷使用
FTH_arr = Z30["FTH"].astype(np.float32)
del P11, B11, Z30, Z31, Z40

# =============================================================================
# 2. 預計算 5 折無洩漏標準化快取（CPU float16，總計約 1.2 GB RAM）
# =============================================================================
def fit_norm_params(X):
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
    sc = np.where(np.isfinite(q3 - q1) & ((q3 - q1) > 1e-6), q3 - q1, np.nanstd(X, axis=0) + 1e-6)
    sc = np.where(np.isfinite(sc) & (sc > 1e-6), sc, 1.0)
    hm = np.isnan(X).mean(axis=0) > 0.001
    return med.astype(np.float32), sc.astype(np.float32), hm

def norm_game_split(X, med, sc, hm, d_own0):
    Z = np.clip(np.nan_to_num((X - med) / sc, nan=0.0, posinf=6.0, neginf=-6.0), -6.0, 6.0)
    miss = np.isnan(X)
    m_own = miss[:, :d_own0][:, hm[:d_own0]].astype(np.float32)
    m_opp = miss[:, d_own0:][:, hm[d_own0:]].astype(np.float32)
    out = np.hstack([Z[:, :d_own0], m_own, Z[:, d_own0:], m_opp]).astype(np.float16)
    return out, d_own0 + m_own.shape[1], (X.shape[1] - d_own0) + m_opp.shape[1]

def norm_ctx(A_tr, A_te, tr_mask, n_tr, n_te):
    med, sc, _ = fit_norm_params(A_tr[tr_mask])
    Z_tr = np.clip(np.nan_to_num((A_tr - med) / sc, nan=0.0, posinf=6.0, neginf=-6.0), -6.0, 6.0)
    Z_te = np.clip(np.nan_to_num((A_te - med) / sc, nan=0.0, posinf=6.0, neginf=-6.0), -6.0, 6.0)
    return np.hstack([Z_tr, n_tr]).astype(np.float32), np.hstack([Z_te, n_te]).astype(np.float32)

FOLD_DATA = []
for k in range(5):
    tr_g = (g_cvf != k) & (hd_tr <= 1)
    med_g, sc_g, hm_g = fit_norm_params(G_raw_tr[tr_g])
    Gn_tr, d_own, d_opp = norm_game_split(G_raw_tr, med_g, sc_g, hm_g, D_OWN0)
    Gn_te, _, _         = norm_game_split(G_raw_te, med_g, sc_g, hm_g, D_OWN0)

    tr_q = (cvf != k)
    c_pa3_tr,   c_pa3_te   = norm_ctx(PA3_tr,     PA3_te,     tr_q, n_oh_tr, n_oh_te)
    c_nolp_tr,  c_nolp_te  = norm_ctx(BQ_nolp_tr, BQ_nolp_te, tr_q, n_oh_tr, n_oh_te)
    c_full_tr,  c_full_te  = norm_ctx(BQ_tr,      BQ_te,      tr_q, n_oh_tr, n_oh_te)
    FOLD_DATA.append(dict(
        Gn_tr=Gn_tr, Gn_te=Gn_te, d_own=d_own, d_opp=d_opp, D=Gn_tr.shape[1],
        ctx={
            "pa3":    (c_pa3_tr,  c_pa3_te),
            "bq_nolp":(c_nolp_tr, c_nolp_te),
            "bq_full":(c_full_tr, c_full_te),
        }
    ))
del G_raw_tr, G_raw_te, PA3_tr, PA3_te, BQ_nolp_tr, BQ_nolp_te, BQ_tr, BQ_te
log(f"5 折逐盤與題組特徵快取完成 (D={FOLD_DATA[0]['D']}, d_own={FOLD_DATA[0]['d_own']}, d_opp={FOLD_DATA[0]['d_opp']})")

hd2_tr_t = torch.tensor(np.r_[hd_tr >= 2, False], device=DEV)
hd2_te_t = torch.tensor(np.r_[hd_te >= 2, False], device=DEV)
thr_t = torch.arange(NR - 1, device=DEV, dtype=torch.float32)

# =============================================================================
# 3. 5 種輕量異質架構定義
# =============================================================================
def masked_mean_std(h, m):
    mf = m.unsqueeze(-1).float()
    cnt = mf.sum(1).clamp(min=1.0)
    mu = (h * mf).sum(1) / cnt
    sd = (((h - mu.unsqueeze(1)) ** 2) * mf).sum(1).div(cnt).clamp(min=1e-6).sqrt()
    return torch.cat([mu, sd], dim=1)

class FusedMIL(nn.Module):
    def __init__(self, D, Cdim, hid=256, emb=128, drop=0.30):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Dropout(drop / 2.0), nn.Linear(D, hid), nn.GELU(),
            nn.Dropout(drop), nn.Linear(hid, emb), nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(emb * 2 + Cdim, hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, NR - 1)
        )

    def forward(self, X, m_own, m_opp, Cx, nc):
        h = self.enc(X)
        return self.head(torch.cat([masked_mean_std(h, m_opp), Cx], dim=1))

class DualFiLM3(nn.Module):
    def __init__(self, d_own, d_opp, D, Cdim, drop=0.30):
        super().__init__()
        self.d_own = d_own
        self.enc_own = nn.Sequential(nn.Dropout(drop / 2.0), nn.Linear(d_own, 192), nn.GELU(), nn.Dropout(drop), nn.Linear(192, 96), nn.GELU())
        self.enc_opp = nn.Sequential(nn.Dropout(drop / 2.0), nn.Linear(d_opp, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, 128), nn.GELU())
        self.enc_jnt = nn.Sequential(nn.Dropout(drop / 2.0), nn.Linear(D, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, 128), nn.GELU())
        pdim = 2 * (96 + 128 + 128)
        self.film = nn.Sequential(nn.Linear(5, 64), nn.GELU(), nn.Linear(64, pdim * 2))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.head = nn.Sequential(nn.Linear(pdim + Cdim, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, NR - 1))

    def forward(self, X, m_own, m_opp, Cx, nc):
        z = torch.cat([
            masked_mean_std(self.enc_own(X[:, :, :self.d_own]), m_own),
            masked_mean_std(self.enc_opp(X[:, :, self.d_own:]), m_opp),
            masked_mean_std(self.enc_jnt(X), m_opp),
        ], dim=1)
        g, b = self.film(nc).chunk(2, dim=1)
        z = z * (1.0 + 0.5 * torch.tanh(g)) + 0.5 * torch.tanh(b)
        return self.head(torch.cat([z, Cx], dim=1))

class DualLiteMIL(nn.Module):
    def __init__(self, d_own, d_opp, Cdim, drop=0.35):
        super().__init__()
        self.d_own = d_own
        self.enc_own = nn.Sequential(nn.Dropout(drop / 2.0), nn.Linear(d_own, 160), nn.GELU(), nn.Dropout(drop), nn.Linear(160, 80), nn.GELU())
        self.enc_opp = nn.Sequential(nn.Dropout(drop / 2.0), nn.Linear(d_opp, 224), nn.GELU(), nn.Dropout(drop), nn.Linear(224, 112), nn.GELU())
        pdim = 2 * (80 + 112)
        self.film = nn.Sequential(nn.Linear(5, 48), nn.GELU(), nn.Linear(48, pdim * 2))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.c_proj = nn.Sequential(nn.Dropout(drop), nn.Linear(Cdim, 64), nn.GELU(), nn.Dropout(drop / 2.0))
        self.head = nn.Sequential(nn.Linear(pdim + 64, 224), nn.GELU(), nn.Dropout(drop), nn.Linear(224, NR - 1))

    def forward(self, X, m_own, m_opp, Cx, nc):
        z = torch.cat([
            masked_mean_std(self.enc_own(X[:, :, :self.d_own]), m_own),
            masked_mean_std(self.enc_opp(X[:, :, self.d_own:]), m_opp),
        ], dim=1)
        g, b = self.film(nc).chunk(2, dim=1)
        z = z * (1.0 + 0.5 * torch.tanh(g)) + 0.5 * torch.tanh(b)
        return self.head(torch.cat([z, self.c_proj(Cx)], dim=1))

class SetTransMIL(nn.Module):
    def __init__(self, D, Cdim, emb=128, drop=0.35):
        super().__init__()
        self.enc = nn.Sequential(nn.Dropout(drop / 2.0), nn.Linear(D, 224), nn.GELU(), nn.Dropout(drop), nn.Linear(224, emb), nn.GELU())
        self.attn = nn.TransformerEncoderLayer(
            d_model=emb, nhead=4, dim_feedforward=emb * 2, dropout=drop,
            activation="gelu", batch_first=True, norm_first=True
        )
        self.c_proj = nn.Sequential(nn.Dropout(drop), nn.Linear(Cdim, 64), nn.GELU(), nn.Dropout(drop / 2.0))
        self.head = nn.Sequential(nn.Linear(emb * 2 + 64, 224), nn.GELU(), nn.Dropout(drop), nn.Linear(224, NR - 1))

    def forward(self, X, m_own, m_opp, Cx, nc):
        h = self.enc(X)
        h = h + 0.35 * self.attn(h, src_key_padding_mask=~m_own)
        return self.head(torch.cat([masked_mean_std(h, m_opp), self.c_proj(Cx)], dim=1))

def make_model(arch, d_own, d_opp, D, Cdim, drop):
    if arch == "FusedMIL":
        return FusedMIL(D, Cdim, hid=256, emb=128, drop=drop).to(DEV)
    if arch == "DualFiLM3":
        return DualFiLM3(d_own, d_opp, D, Cdim, drop=drop).to(DEV)
    if arch == "DualLite":
        return DualLiteMIL(d_own, d_opp, Cdim, drop=drop).to(DEV)
    if arch == "SetTrans":
        return SetTransMIL(D, Cdim, emb=128, drop=drop).to(DEV)
    raise ValueError(arch)

SPECS = [
    dict(name="FusedMIL_BQnolp", arch="FusedMIL",  ctx="bq_nolp", drop=0.30, wd=1e-3, lr=1e-3),
    dict(name="FusedMIL_BQfull", arch="FusedMIL",  ctx="bq_full", drop=0.32, wd=2e-3, lr=1e-3),
    dict(name="DualFiLM_PA3",    arch="DualFiLM3", ctx="pa3",     drop=0.30, wd=1e-3, lr=1e-3),
    dict(name="DualLite_BQnolp", arch="DualLite",  ctx="bq_nolp", drop=0.35, wd=3e-3, lr=1e-3),
    dict(name="SetTrans_BQnolp", arch="SetTrans",  ctx="bq_nolp", drop=0.35, wd=3e-3, lr=8e-4),
]

# =============================================================================
# 4. 訓練與評估
# =============================================================================
def run_model(spec, seed):
    mname = f"{spec['name']}_s{seed}"
    part_fn = os.path.join(PARTS_DIR, f"{mname}.npz")
    if os.path.exists(part_fn):
        z = load_npz_dict(part_fn)
        s_, _, _ = eval_all(z["oof"], y, nq, hd2_q_tr, label=f"已快取 {mname}")
        return mname, z["oof"], z["P"], s_

    OOF = np.zeros((N_Q, NR - 1), np.float32)
    PT  = np.zeros((N_QT, NR - 1), np.float32)
    for k in range(5):
        fd = FOLD_DATA[k]
        D, d_own, d_opp = fd["D"], fd["d_own"], fd["d_opp"]
        Ctr, Cte = fd["ctx"][spec["ctx"]]
        Gd  = torch.tensor(np.vstack([fd["Gn_tr"], np.zeros((1, D), np.float16)]), device=DEV)
        Gtd = torch.tensor(np.vstack([fd["Gn_te"], np.zeros((1, D), np.float16)]), device=DEV)

        torch.manual_seed(seed * 10 + k)
        rng = np.random.default_rng(seed * 10 + k)
        tr_idx = np.where(cvf != k)[0]
        va_idx = np.where(cvf == k)[0]

        model = make_model(spec["arch"], d_own, d_opp, D, Ctr.shape[1], spec["drop"])
        opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=spec["wd"])
        sch = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=spec["lr"] * 2.0, total_steps=EPOCHS * math.ceil(len(tr_idx) / BATCH), pct_start=0.2
        )
        scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")

        for ep in range(EPOCHS):
            model.train()
            perm = rng.permutation(tr_idx)
            for s in range(0, len(perm), BATCH):
                b = perm[s:s + BATCH]
                It = torch.tensor(QI[b], device=DEV)
                X = Gd[It].float()
                M = It != N_G
                keep = M & ~((torch.rand(M.shape, device=DEV) < GDROP) & M)
                few = keep.sum(1) < 3
                keep[few] = M[few]
                X = X + NOISE * torch.randn_like(X)

                m01 = keep & (~hd2_tr_t[It])
                m_opp = torch.where(m01.any(1, keepdim=True), m01, keep)
                n_true = M.sum(1).float()
                k_eff = keep.sum(1).float().clamp(min=1.0)
                nc = torch.cat([torch.stack([(n_true == m_).float() for m_ in NS], 1), (1.0 / k_eff.sqrt()).unsqueeze(1)], 1)
                Cx = torch.tensor(Ctr[b], device=DEV)
                T = (torch.tensor(y[b], device=DEV).unsqueeze(1) > thr_t).float()

                with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
                    loss = F.binary_cross_entropy_with_logits(model(X, keep, m_opp, Cx, nc).float(), T)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sch.step()

        model.eval()
        with torch.no_grad(), torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
            for s in range(0, len(va_idx), 4096):
                b = va_idx[s:s + 4096]
                It = torch.tensor(QI[b], device=DEV)
                X = Gd[It].float(); M = It != N_G
                m01 = M & (~hd2_tr_t[It]); m_opp = torch.where(m01.any(1, keepdim=True), m01, M)
                n_true = M.sum(1).float()
                nc = torch.cat([torch.stack([(n_true == m_).float() for m_ in NS], 1), (1.0 / n_true.clamp(min=1.0).sqrt()).unsqueeze(1)], 1)
                OOF[b] = torch.sigmoid(model(X, M, m_opp, torch.tensor(Ctr[b], device=DEV), nc).float()).cpu().numpy()

            pt_k = np.zeros((N_QT, NR - 1), np.float32)
            for s in range(0, N_QT, 4096):
                b = np.arange(s, min(s + 4096, N_QT))
                It = torch.tensor(TI[b], device=DEV)
                X = Gtd[It].float(); M = It != N_T
                m01 = M & (~hd2_te_t[It]); m_opp = torch.where(m01.any(1, keepdim=True), m01, M)
                n_true = M.sum(1).float()
                nc = torch.cat([torch.stack([(n_true == m_).float() for m_ in NS], 1), (1.0 / n_true.clamp(min=1.0).sqrt()).unsqueeze(1)], 1)
                pt_k[b] = torch.sigmoid(model(X, M, m_opp, torch.tensor(Cte[b], device=DEV), nc).float()).cpu().numpy()
            PT += pt_k / 5.0

        del model, opt, Gd, Gtd
        torch.cuda.empty_cache()

    P_oof = cum_to_probs(OOF).astype(np.float32)
    P_te  = cum_to_probs(PT).astype(np.float32)
    s_, _, _ = eval_all(P_oof, y, nq, hd2_q_tr, label=mname)
    safe_savez(part_fn, oof=P_oof, P=P_te)
    return mname, P_oof, P_te, s_

ALL_NAMES, ALL_OOF, ALL_P = [], [], []
for i_sp, spec in enumerate(SPECS):
    for i_sd, seed in enumerate(SEEDS):
        nm, po, pt, sc = run_model(spec, seed)
        ALL_NAMES.append(nm)
        ALL_OOF.append(po)
        ALL_P.append(pt)
        if i_sp == 0 and i_sd == 0 and sc < GATE_S42:
            raise RuntimeError(f"門檻檢查失敗：{nm} eq4={sc:.4f} < {GATE_S42:.4f}，停止執行！")

ALL_OOF = np.stack(ALL_OOF)
ALL_P   = np.stack(ALL_P)

# 各架構 3 種子平均與 15 模型總平均
ARCH_NAMES, ARCH_OOF, ARCH_P = [], [], []
for spec in SPECS:
    idx = [i for i, nm in enumerate(ALL_NAMES) if nm.startswith(spec["name"])]
    ao = ALL_OOF[idx].mean(0)
    ap = ALL_P[idx].mean(0)
    ARCH_NAMES.append(spec["name"])
    ARCH_OOF.append(ao)
    ARCH_P.append(ap)
    eval_all(ao, y, nq, hd2_q_tr, label=f"架構平均 {spec['name']}")

oof_b121 = ALL_OOF.mean(0).astype(np.float32)
P_b121   = ALL_P.mean(0).astype(np.float32)
eq4_b121, _, _ = eval_all(oof_b121, y, nq, hd2_q_tr, label=f"{VERSION} 全部 15 模型集成")

# 殘差診斷 (n=20, HD<=1)
exp_b121 = (oof_b121 * np.arange(NR)).sum(1)
m20_01 = (nq == 20) & (~hd2_q_tr)
def _fth_exp(slc, cnt):
    lp = slc / np.maximum(cnt, 1.0)[:, None]; lp -= lp.mean(1, keepdims=True)
    z = (lp * np.maximum(cnt, 1.0)[:, None]) / 3.0; z -= z.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    return (p * np.arange(NR)).sum(1)
fth_diff_g = _fth_exp(FTH_arr[:, NR + 1:2 * NR + 1], FTH_arr[:, 2 * NR + 1]) - _fth_exp(FTH_arr[:, :NR], FTH_arr[:, NR])
q_fth_diff = np.array([fth_diff_g[qf[qo[i]:qo[i + 1]]].mean() for i in np.where(m20_01)[0]])
log(f"殘差診斷 (n=20, HD<=1) corr(y - E[y], q_fth_opp - q_fth_own)：{np.corrcoef(y[m20_01] - exp_b121[m20_01], q_fth_diff)[0, 1]:+.4f}（MILE 原為 +0.1177）")

# 與主線 MILE 比較與簡易混合
if os.path.exists(MILE_NPZ):
    mz = load_npz_dict(MILE_NPZ)
    ref_s, _, _ = eval_all(mz["oof"], y, nq, hd2_q_tr, label="主線 MILE v10.3.4 基準")
    best = (-1.0, 0.0, 1.0)
    for w in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        for T in [1.0, 1.2, 1.4]:
            Pmix = temper((1.0 - w) * mz["oof"] + w * oof_b121, T)
            sc_m = float(np.mean([score_arr(pick(Pmix), y)[nq == k].mean() for k in NS]))
            if sc_m > best[0]:
                best = (sc_m, w, T)
    log(f"MILE + {TAG} 簡易混合最佳：w_{TAG}={best[1]}, T={best[2]} -> eq4={best[0]:.4f} (相較 MILE {best[0] - ref_s:+.4f})")

safe_savez(
    os.path.join(WORK_DIR, f"milB_{TAG}.npz"),
    names=np.array(ALL_NAMES),
    oof_all=ALL_OOF.astype(np.float32),
    P_all=ALL_P.astype(np.float32),
    arch_names=np.array(ARCH_NAMES),
    arch_oof=np.stack(ARCH_OOF).astype(np.float32),
    arch_P=np.stack(ARCH_P).astype(np.float32),
    oof=oof_b121,
    P=P_b121,
    y=y,
    n=nq,
    cvf=cvf,
    question_id=qid,
)
log(f"已存檔至 {WORK_DIR}\\milB_{TAG}.npz")
log(f"===== {VERSION} 完成，總耗時 {time.time() - T0:.1f}s =====")
