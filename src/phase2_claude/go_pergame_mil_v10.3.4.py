# =============================================================================
# AI CUP 2026 圍棋棋力預測 — v10.3.4：逐盤 MIL 集成（三份逐盤資料 × 多設定 × 多種子）
# 程式版本：v10.3.4   建立日期：2026-11-18
# 由來：v10.3.2 單一 MIL（mean_r：3 輪、dropout 0.3、每題遮 25% 盤）只用 v3.0 逐盤資料就達 0.7177（= v9.5.2 全部），
#   和 v9.5.2 各半混合 → 0.7253。這版：
#   1. 三份逐盤資料（v3.0 / v3.1 / v4.0 自訓網路，KataGo 等外部特徵相同）各自訓練
#   2. 每份資料跑 CONFIGS × SEEDS，OOF / 測試機率全部平均成「MIL 集成」
#   3. MIL 集成和 v9.5.2 依權重 × 溫度混合，選本機最佳；所有模型的 OOF / 測試機率另存，方便之後再融合
# 輸入：work_v10.3\pergame_v10.3.0.npz（v3.0）、work_v10.3\v31\pergame_v10.3.0.npz、work_v10.3\v40\pergame_v10.3.0.npz
# 驗證：依玩家 5 折（cvf，與 stageB_dump / v9.5.2 相同）；固定輪數
# =============================================================================

# ============================== 參數區 =======================================
CODE_DIR  = r"D:\圍棋\Claude\棋力預測\程式"
PG_LIST   = [("v30", CODE_DIR + r"\work_v10.3\pergame_v10.3.0.npz"),
             ("v31", CODE_DIR + r"\work_v10.3\v31\pergame_v10.3.0.npz"),
             ("v40", CODE_DIR + r"\work_v10.3\v40\pergame_v10.3.0.npz")]
PREV_NPZ  = CODE_DIR + r"\work_v9.5.0\test_probs_v9.5.2.npz"
OUT_DIR   = CODE_DIR + r"\work_v10.3"
SUBMIT_DIR = r"D:\圍棋\Claude\棋力預測\summit"
VERSION   = "10.3.4"
CONFIGS   = [dict(name="mean_r",  attn=False, epochs=3, drop=0.3, wd=1e-3, gdrop=0.25, noise=0.10),
             dict(name="attn_r",  attn=True,  epochs=3, drop=0.3, wd=1e-3, gdrop=0.25, noise=0.10),
             dict(name="mean_r2", attn=False, epochs=2, drop=0.4, wd=1e-2, gdrop=0.40, noise=0.20),
             dict(name="mean_r3", attn=False, epochs=4, drop=0.35, wd=3e-3, gdrop=0.35, noise=0.15)]
SEEDS     = [42, 7]
BATCH     = 1024
LR        = 1e-3
HID       = 256
EMB       = 128
MAXG      = 20
TO_SUBMIT = True          # 本機比 v9.5.2 至少高 MIN_GAIN 才複製到 summit
MIN_GAIN  = 0.002
# ============================================================================

import os, time, math, datetime, functools, shutil
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
print = functools.partial(print, flush=True)
LOG = open(os.path.join(OUT_DIR, f"mil_v{VERSION}.log"), "a", encoding="utf-8")
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a); print(s); LOG.write(s + "\n"); LOG.flush()

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]; NR = 10; E1 = 1 / math.e
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()

def pick(P):
    S = P.copy(); S[:, 1:] += P[:, :-1] * E1; S[:, :-1] += P[:, 1:] * E1
    return S.argmax(1)
def eq4(P, y, n):
    pr = pick(P); sc = np.where(pr == y, 1.0, np.where(np.abs(pr - y) == 1, E1, 0.0))
    return float(np.mean([sc[n == k].mean() for k in (5, 10, 15, 20)])), {k: round(float(sc[n == k].mean()), 4) for k in (5, 10, 15, 20)}
def cum_to_probs(Q):
    Q = np.minimum.accumulate(np.clip(Q, 0, 1), axis=1)
    C = np.hstack([np.ones((len(Q), 1)), Q, np.zeros((len(Q), 1))])
    P = np.clip(C[:, :-1] - C[:, 1:], 1e-7, None)
    return P / P.sum(1, keepdims=True)
def temper(P, T):
    q = P ** (1 / T); return q / q.sum(1, keepdims=True)

# ---------------- 每盤特徵（同 v10.3.2） ----------------
def per_game(Z, test, cols_v1nn, cols_kg):
    p = "t" if test else ""
    Xv = Z["Xt_v1nn" if test else "X_v1nn"]; KG = Z["KGt" if test else "KG"]
    HSs, HSc = Z[f"HS{p}_sum" if test else "HS_sum"], Z[f"HS{p}_cnt" if test else "HS_cnt"]
    OSs, OSc = Z[f"OS{p}_sum" if test else "OS_sum"], Z[f"OS{p}_cnt" if test else "OS_cnt"]
    SE, FTH, FTO = Z["SEt" if test else "SE"], Z["FTHt" if test else "FTH"], Z["FTOt" if test else "FTO"]
    blocks, names = [Xv, KG], list(cols_v1nn) + list(cols_kg)
    hs = HSs / np.maximum(HSc, 1)[:, None]; hs = hs - hs.mean(1, keepdims=True)
    os_ = OSs / np.maximum(OSc, 1)[:, None]; os_ = os_ - os_.mean(1, keepdims=True)
    blocks += [hs, os_, np.log1p(HSc)[:, None], np.log1p(OSc)[:, None]]
    names += [f"hs{i}" for i in range(hs.shape[1])] + [f"hso{i}" for i in range(os_.shape[1])] + ["hs_n", "hso_n"]
    se = SE.reshape(len(SE), 2, 11); sb = []
    for m in range(2):
        x = se[:, m]; n_ = np.maximum(x[:, 4], 1); mu = x[:, 0] / n_
        sb += [mu, np.sqrt(np.maximum(x[:, 1] / n_ - mu * mu, 0)), x[:, 2] / np.maximum(x[:, 3], 1e-6),
               x[:, 5] / np.maximum(x[:, 6], 1), x[:, 7] / np.maximum(x[:, 8], 1), x[:, 9] / np.maximum(x[:, 10], 1)]
    blocks.append(np.stack(sb, 1)); names += [f"se{i}" for i in range(12)]
    for nm, A in [("fth", FTH), ("fto", FTO)]:
        own = A[:, :NR] / np.maximum(A[:, NR], 1)[:, None]; opp = A[:, NR + 1:2 * NR + 1] / np.maximum(A[:, 2 * NR + 1], 1)[:, None]
        own = own - own.mean(1, keepdims=True); opp = opp - opp.mean(1, keepdims=True)
        def ex(L, c):
            z = L * np.maximum(c, 1)[:, None]; z = z - z.max(1, keepdims=True); pp = np.exp(z); pp /= pp.sum(1, keepdims=True)
            return (pp * np.arange(NR)).sum(1)
        blocks += [own, opp, ex(own, A[:, NR])[:, None], ex(opp, A[:, 2 * NR + 1])[:, None]]
        names += [f"{nm}_own{i}" for i in range(NR)] + [f"{nm}_opp{i}" for i in range(NR)] + [f"{nm}_eown", f"{nm}_eopp"]
    G = np.hstack(blocks).astype(np.float32)
    def col(c): return G[:, names.index(c)] if c in names else None
    wr = col("kg_final_wr_t"); sl = col("kg_final_sl_t"); hd = col("hd"); isb = col("is_black")
    opp_str = [col("fth_eopp"), col("fto_eopp"), col("se5"), col("se11")]
    own_str = [col("fth_eown"), col("se0")]
    inter = []
    for r in [wr - 0.5 if wr is not None else None, np.tanh(sl / 20) if sl is not None else None]:
        if r is None: continue
        inter += [o * r for o in opp_str] + [o * r for o in own_str]
    if hd is not None and isb is not None:
        hs_ = (2 * isb - 1) * hd
        inter += [hs_] + [o * hs_ for o in opp_str]
        if wr is not None: inter.append((wr - 0.5) * hs_)
    inter += [opp_str[0] - own_str[0], opp_str[1] - own_str[0]]
    return np.hstack([G, np.stack(inter, 1).astype(np.float32)])

def pad(flat, off):
    nq = len(off) - 1; I = np.full((nq, MAXG), -1, np.int64)
    for i in range(nq):
        s, e = off[i], off[i + 1]; I[i, :e - s] = flat[s:e]
    return I
def ctx(PA, n):
    oh = np.stack([(n == k) for k in (5, 10, 15, 20)], 1).astype(np.float32)
    return np.hstack([np.log(np.clip(PA, 1e-6, 1)) / 5, (PA * np.arange(NR)).sum(1, keepdims=True) / 9, oh]).astype(np.float32)

class MIL(nn.Module):
    def __init__(self, D, Cdim, attn, drop):
        super().__init__()
        self.attn = attn
        self.enc = nn.Sequential(nn.Dropout(drop / 2), nn.Linear(D, HID), nn.GELU(), nn.Dropout(drop), nn.Linear(HID, EMB), nn.GELU())
        self.V = nn.Linear(EMB, 64); self.U = nn.Linear(EMB, 64); self.w = nn.Linear(64, 1)
        self.head = nn.Sequential(nn.Linear(EMB * (3 if attn else 2) + Cdim, HID), nn.GELU(), nn.Dropout(drop), nn.Linear(HID, NR - 1))
    def forward(self, X, M, Cx):
        h = self.enc(X); m = M.unsqueeze(-1).float(); cnt = m.sum(1).clamp(min=1)
        mu = (h * m).sum(1) / cnt
        sd = (((h - mu.unsqueeze(1)) ** 2) * m).sum(1).div(cnt).clamp(min=1e-6).sqrt()
        parts = [mu, sd]
        if self.attn:
            a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1).masked_fill(~M, -1e4)
            parts.append((h * torch.softmax(a, 1).unsqueeze(-1)).sum(1))
        return self.head(torch.cat(parts + [Cx], 1))

def batches(Iarr, Carr, idx, Gsrc, bs, yarr=None, shuffle=False, rng=None):
    if shuffle: idx = rng.permutation(idx)
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]; I = torch.tensor(Iarr[b], device=dev)
        yield Gsrc[I].float(), I != (len(Gsrc) - 1), torch.tensor(Carr[b], device=dev), \
              (torch.tensor(yarr[b], device=dev) if yarr is not None else None), b

def predict(model, Iarr, Carr, idx, Gsrc):
    model.eval(); out = np.zeros((len(Iarr), NR - 1), np.float32)
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
        for X, M, Cx, _, b in batches(Iarr, Carr, idx, Gsrc, 4096):
            out[b] = torch.sigmoid(model(X, M, Cx).float()).cpu().numpy()
    return out[idx]

thr = torch.arange(NR - 1, device=dev)
ALL = {}            # 名稱 → (oof P, test P)
y_ref = n_ref = qid = cvf = None
for tag, path in PG_LIST:
    if not os.path.exists(path):
        log("找不到", path, "→ 略過"); continue
    with open(path, "rb") as fh:
        Z = dict(np.load(fh, allow_pickle=True))
    cols_v1nn = [str(c) for c in Z["cols_v1nn"]]
    if len(cols_v1nn) != Z["X_v1nn"].shape[1]: cols_v1nn = [f"v1nn_{i}" for i in range(Z["X_v1nn"].shape[1])]
    cols_kg = [str(c) for c in Z["cols_kg"]]
    y = Z["y"].astype(np.int64); nq = Z["n"]
    if y_ref is None:
        y_ref, n_ref, qid, cvf = y, nq, Z["question_id"], Z["cvf"]
    else:
        assert (y == y_ref).all() and (nq == n_ref).all() and (Z["cvf"] == cvf).all(), f"{tag} 題目順序不同"
    G = per_game(Z, False, cols_v1nn, cols_kg); Gt = per_game(Z, True, cols_v1nn, cols_kg)
    med = np.nanmedian(G, 0); q1, q3 = np.nanpercentile(G, [25, 75], 0)
    sc = np.where(q3 - q1 > 1e-6, q3 - q1, np.nanstd(G, 0) + 1e-6); has_miss = np.isnan(G).mean(0) > 0.001
    def norm(A):
        X = (A - med) / sc; miss = np.isnan(X); X = np.clip(np.nan_to_num(X, nan=0.0), -6, 6)
        return np.hstack([X, miss[:, has_miss].astype(np.float32)]).astype(np.float16)
    G = norm(G); Gt = norm(Gt); D = G.shape[1]
    QI = pad(Z["q_flat"], Z["q_off"]); TI = pad(Z["t_flat"], Z["t_off"])
    C = ctx(Z["PA"], nq); Ct = ctx(Z["PAt"], np.diff(Z["t_off"]))
    Gd = torch.tensor(np.vstack([G, np.zeros((1, D), np.float16)]), device=dev)
    Gtd = torch.tensor(np.vstack([Gt, np.zeros((1, D), np.float16)]), device=dev)
    QI[QI < 0] = len(G); TI[TI < 0] = len(Gt)
    log(f"[{tag}] 每盤 {G.shape} 測試盤 {Gt.shape}  {time.time()-t0:.0f}s")
    del Z
    for cfg in CONFIGS:
        for seed in SEEDS:
            name = f"{tag}_{cfg['name']}_s{seed}"
            OOF = np.zeros((len(y), NR - 1), np.float32); PT = np.zeros((len(TI), NR - 1), np.float32)
            for k in range(5):
                torch.manual_seed(seed * 10 + k); rng = np.random.default_rng(seed * 10 + k)
                tr = np.where(cvf != k)[0]; va = np.where(cvf == k)[0]
                model = MIL(D, C.shape[1], cfg["attn"], cfg["drop"]).to(dev)
                opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=cfg["wd"])
                sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR * 2, total_steps=cfg["epochs"] * math.ceil(len(tr) / BATCH), pct_start=0.2)
                scaler = torch.amp.GradScaler(enabled=dev == "cuda")
                for ep in range(cfg["epochs"]):
                    model.train()
                    for X, M, Cx, yb, _ in batches(QI, C, tr, Gd, BATCH, y, True, rng):
                        T = (yb.unsqueeze(1) > thr).float()
                        keep = M & ~((torch.rand(M.shape, device=dev) < cfg["gdrop"]) & M)
                        few = keep.sum(1) < 3; keep[few] = M[few]
                        X = X + cfg["noise"] * torch.randn_like(X)
                        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                            loss = F.binary_cross_entropy_with_logits(model(X, keep, Cx).float(), T)
                        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
                OOF[va] = predict(model, QI, C, va, Gd)
                PT += predict(model, TI, Ct, np.arange(len(TI)), Gtd) / 5
                del model, opt; torch.cuda.empty_cache()
            P = cum_to_probs(OOF); s_, byn = eq4(P, y, nq)
            ALL[name] = (P.astype(np.float32), cum_to_probs(PT).astype(np.float32))
            log(f"[{name}] OOF eq4={s_:.4f} {byn}  {time.time()-t0:.0f}s")
    del Gd, Gtd; torch.cuda.empty_cache()

np.savez(os.path.join(OUT_DIR, f"mil_v{VERSION}_all.npz"), names=np.array(list(ALL)),
         oof=np.stack([v[0] for v in ALL.values()]), P=np.stack([v[1] for v in ALL.values()]), y=y_ref, n=n_ref, question_id=qid)

# ---------------- 集成 + 和 v9.5.2 混合 ----------------
def avg(keys): return np.mean([ALL[k][0] for k in keys], 0), np.mean([ALL[k][1] for k in keys], 0)
groups = {"MIL全部": list(ALL)}
for tag, _ in PG_LIST: groups[f"MIL_{tag}"] = [k for k in ALL if k.startswith(tag)]
for cfg in CONFIGS: groups[f"MIL_{cfg['name']}"] = [k for k in ALL if f"_{cfg['name']}_" in k]
for g, ks in list(groups.items()):
    if not ks: groups.pop(g); continue
    s_, byn = eq4(avg(ks)[0], y_ref, n_ref); log(f"[集成] {g}（{len(ks)} 個）eq4={s_:.4f} {byn}")
pv = np.load(PREV_NPZ, allow_pickle=True)
assert (pv["y"] == y_ref).all() and (pv["n"] == n_ref).all(), "題目順序和 v9.5.2 不同"
po = pv["oof"] / pv["oof"].sum(1, keepdims=True); pt = pv["P"] / pv["P"].sum(1, keepdims=True)
base = eq4(temper(po, 2.0), y_ref, n_ref)[0]; log(f"v9.5.2 基準（溫度 2.0）：{base:.4f}")
best = (base, None, 0.0, 2.0)
Mo, Mt = avg(groups["MIL全部"])
for w in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]:
    for T in [1.0, 1.4, 2.0, 2.5]:
        s_, byn = eq4(temper((1 - w) * po + w * Mo, T), y_ref, n_ref)
        log(f"[混合] MIL全部 權重 {w:.1f} 溫度 {T}: eq4={s_:.4f} {byn}")
        if s_ > best[0]: best = (s_, "MIL全部", w, T)
log("最佳", best, f"（比 v9.5.2 {best[0]-base:+.4f}）")
if best[1] is not None:
    s_, _, w, T = best
    q = temper((1 - w) * pt + w * Mt, T)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    fn = os.path.join(OUT_DIR, f"v{VERSION}_MILE_{stamp}.csv")
    pd.DataFrame({"question_id": qid, "pred_rank": [RANKS[i] for i in pick(q)]}).to_csv(fn, index=False)
    np.savez(os.path.join(OUT_DIR, f"test_probs_v{VERSION}.npz"), P=q.astype(np.float32), oof=temper((1 - w) * po + w * Mo, T).astype(np.float32),
             y=y_ref, n=n_ref, question_id=qid, w=w, T=T)
    log("已存", fn, "本機", round(s_, 4))
    if TO_SUBMIT and s_ - base >= MIN_GAIN:
        shutil.copy(fn, os.path.join(SUBMIT_DIR, os.path.basename(fn))); log("已複製到 summit")
log("完成", f"{time.time()-t0:.0f}s")
