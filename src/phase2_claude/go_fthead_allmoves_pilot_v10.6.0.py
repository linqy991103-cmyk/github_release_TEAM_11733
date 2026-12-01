# =============================================================================
# AI CUP 2026 圍棋棋力預測 — v10.6.0：棋力頭「每盤看全部手」試驗
# 程式版本：v10.6.0   建立日期：2026-11-19
# 問題：逐盤 MIL 已到頂（v10.5.2 只比 MILE 多 0.0003），要再進步得讓每盤特徵更準。
#   目前棋力頭（v9.1.0，凍結 KataGo human 主幹 + 10 級頭）每盤只取本人 24 手 + 對手 24 手。
# 試驗：從子集隨機取 N_GAMES 盤，改成每盤本人 / 對手「全部手」，用 v9.1.0 已訓練好的兩個頭（OOF：用沒看過該玩家的頭）推論，
#   和原本 24 手的 fth_train.npz 在同一批盤上比較「單盤分數」（邏輯迴歸，依玩家 5 折；同 v9.1.0 第 5 步）。
#   若全部手明顯較好 → 全量重算（約 20+ 小時）；否則放棄這條。
# 背景執行：python go_fthead_allmoves_pilot_v10.6.0.py   進度：work_v10.6\pilot.log
# =============================================================================

# ============================== 參數區 =======================================
VERSION    = "10.6.0"
TRAIN_DIR  = r"D:\圍棋\Data_set\棋力預測\train"
CODE_DIR   = r"D:\圍棋\Claude\棋力預測\程式"
KG_PY_DIR  = CODE_DIR + r"\katago_py"
CKPT       = CODE_DIR + r"\katago_py\b18c384nbt-humanv0.ckpt"
HEADS_PT   = CODE_DIR + r"\work_v9.1.0\heads_epoch2.pt"
FTH_NPZ    = CODE_DIR + r"\work_v9.1.0\fth_train.npz"
SUBSETS    = [CODE_DIR + r"\work_v2.0.0\train_subset.csv", CODE_DIR + r"\work_v4.2.0\train_subset_C.csv",
              CODE_DIR + r"\work_v4.4.0\train_subset_D.csv", CODE_DIR + r"\work_v7.0.0\train_subset_E.csv",
              CODE_DIR + r"\work_v7.3.0\train_subset_F.csv"]
WORK_DIR   = CODE_DIR + r"\work_v10.6"
N_GAMES    = 6000
K_ALL      = 999           # 每方最多取幾手（999 = 全部）
N_WORKERS  = 13
CHUNK      = 25
META_INV   = 9
HEAD_MID   = 160
SEED       = 10600
# ============================================================================

import os, sys, re, time, datetime
import numpy as np
sys.path.insert(0, KG_PY_DIR)
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
HANDI = {2: [(15, 3), (3, 15)], 3: [(15, 3), (3, 15), (3, 3)], 4: [(15, 3), (3, 15), (3, 3), (15, 15)],
         5: [(15, 3), (3, 15), (3, 3), (15, 15), (9, 9)], 6: [(15, 3), (3, 15), (3, 3), (15, 15), (3, 9), (15, 9)],
         7: [(15, 3), (3, 15), (3, 3), (15, 15), (3, 9), (15, 9), (9, 9)],
         8: [(15, 3), (3, 15), (3, 3), (15, 15), (3, 9), (15, 9), (9, 3), (9, 15)],
         9: [(x, y) for x in (3, 9, 15) for y in (3, 9, 15)]}
MV_RE = re.compile(r";([BW])\[([a-s]{0,2})\]")
NBITS = 22 * 361


def parse(sgf):
    m = re.search(r"HD\[(\d+)\]", sgf); hd = int(m.group(1)) if m else 0
    return [(c, ord(s[0]) - 97, ord(s[1]) - 97) if len(s) == 2 else (c, -1, -1) for c, s in MV_RE.findall(sgf)], hd


def rules_for(hd):
    return {"koRule": "KO_SIMPLE", "scoringRule": "SCORING_AREA", "taxRule": "TAX_NONE", "multiStoneSuicideLegal": True,
            "hasButton": False, "encorePhase": 0, "passWouldEndPhase": False, "whiteKomi": 7.5 if hd == 0 else 0.5,
            "asymPowersOfTwo": 0.0}


_F = None
def _init(config):
    global _F
    sys.path.insert(0, KG_PY_DIR)
    from katago.game.features import Features
    _F = Features(config, 19)


def feat_game(sgf, color, seed, k_own, k_opp):          # 同 v9.1.0，取手數由參數決定
    from katago.game.board import Board
    F = _F
    mv, hd = parse(sgf)
    own = [t for t, m in enumerate(mv) if m[0] == color]; opp = [t for t, m in enumerate(mv) if m[0] != color]
    rs = np.random.RandomState(seed); sel = set()
    if own: sel |= set(rs.choice(own, min(k_own, len(own)), replace=False).tolist())
    if opp: sel |= set(rs.choice(opp, min(k_opp, len(opp)), replace=False).tolist())
    if not sel: return None
    rules = rules_for(hd); b = Board(19)
    if hd >= 2:
        for x, y in HANDI.get(hd, HANDI[9]): b.set_stone(Board.BLACK, b.loc(x, y))
        b.set_pla(Board.WHITE)
    boards, moves = [b.copy()], []
    C, G = F.bin_input_shape[0], F.global_input_shape[0]
    bins, globs, tgt, isb, iso = [], [], [], [], []
    last = max(sel)
    for t, (c, x, y) in enumerate(mv):
        if t > last: break
        pla = Board.BLACK if c == "B" else Board.WHITE
        if b.pla != pla:
            b.set_pla(pla); boards[-1] = b.copy()
        loc = Board.PASS_LOC if x < 0 else b.loc(x, y)
        if t in sel:
            bi = np.zeros([1, 361, C], np.float32); gi = np.zeros([1, G], np.float32)
            F.fill_row_features(b, pla, Board.get_opp(pla), boards, moves, len(moves), rules, bi, gi, 0)
            bins.append(np.packbits(bi.reshape(19, 19, C).transpose(2, 0, 1).reshape(-1) > 0.5))
            globs.append(gi[0].astype(np.float16)); tgt.append(361 if x < 0 else y * 19 + x)
            isb.append(c == "B"); iso.append(c == color)
        try: b.play(pla, loc)
        except Exception: break
        moves.append((pla, loc)); boards.append(b.copy())
    if not bins: return None
    return (np.stack(bins), np.stack(globs), np.array(tgt, np.int16), np.array(isb), np.array(iso))


def feat_chunk(items):
    out = []
    for gi, sgf, color, seed, ko, kp in items:
        try: r = feat_game(sgf, color, seed, ko, kp)
        except Exception: r = None
        if r is not None: out.append((gi, r))
    return out


def main():
    import pandas as pd, torch, torch.nn as nn
    from multiprocessing import Pool
    from katago.train.load_model import load_model
    from katago.game.sgfmetadata import SGFMetadata
    os.makedirs(WORK_DIR, exist_ok=True)
    LOGF = os.path.join(WORK_DIR, "pilot.log")
    def log(*a):
        s = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] " + " ".join(str(x) for x in a); print(s, flush=True)
        with open(LOGF, "a", encoding="utf-8") as f: f.write(s + "\n")
    T0 = time.time(); log(f"===== v{VERSION} 開始 =====")

    # 1. 盤：從 v9.1.0 有棋力頭特徵的盤中隨機取 N_GAMES
    with open(FTH_NPZ, "rb") as fh:
        z = np.load(fh, allow_pickle=True); key = z["key"].astype(str); fold = z["fold"]
        own24 = z["own_sum"] / np.maximum(z["own_cnt"], 1)[:, None]; opp24 = z["opp_sum"] / np.maximum(z["opp_cnt"], 1)[:, None]
        ok = (z["own_cnt"] > 0) & (z["opp_cnt"] > 0)
    sub = pd.concat([pd.read_csv(f, dtype=str) for f in SUBSETS], ignore_index=True).drop_duplicates(["rank", "game_id"])
    sub["key"] = sub["rank"] + "|" + sub["game_id"]; sub = sub.set_index("key")
    pick = np.random.RandomState(SEED).choice(np.where(ok)[0], N_GAMES, replace=False)
    S = sub.loc[key[pick]].reset_index()
    sgf = np.empty(len(S), dtype=object)
    for r in RANKS:
        ix = np.where(S["rank"].values == r)[0]
        if len(ix) == 0: continue
        d = pd.read_csv(os.path.join(TRAIN_DIR, f"train_{r}.csv"), usecols=["game_id", "sgf_content"], dtype=str)
        m = dict(zip(d.game_id.values, d.sgf_content.values)); sgf[ix] = [m[g] for g in S.game_id.values[ix]]; del d, m
    y = S["rank"].map({r: i for i, r in enumerate(RANKS)}).values; fd = fold[pick]
    log(f"試驗盤 {len(S)}，玩家 {S.player_id.nunique()}")

    # 2. 特徵（全部手）
    model, _, _ = load_model(CKPT, use_swa=False, device="cuda", pos_len=19, verbose=False); model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    fn = os.path.join(WORK_DIR, "pilot_feat.npz")
    if not os.path.exists(fn):
        items = [(g, sgf[g], S.color.values[g], SEED + g, K_ALL, K_ALL) for g in range(len(S))]
        chunks = [items[i:i + CHUNK] for i in range(0, len(items), CHUNK)]
        res = []; t0 = time.time()
        with Pool(N_WORKERS, initializer=_init, initargs=(model.config,)) as pool:
            for ci, out in enumerate(pool.imap_unordered(feat_chunk, chunks)):
                res += out
                if (ci + 1) % 20 == 0:
                    el = time.time() - t0; log(f"特徵 {ci + 1}/{len(chunks)} 塊  {el / 60:.1f} 分  預估剩 {el / (ci + 1) * (len(chunks) - ci - 1) / 60:.1f} 分")
        res.sort(key=lambda z: z[0])
        Z = dict(P=np.concatenate([r[0] for _, r in res]), G=np.concatenate([r[1] for _, r in res]),
                 T=np.concatenate([r[2] for _, r in res]), B=np.concatenate([r[3] for _, r in res]),
                 O=np.concatenate([r[4] for _, r in res]), GI=np.concatenate([np.full(len(r[2]), g, np.int32) for g, r in res]))
        with open(fn, "wb") as fh: np.savez(fh, **Z)
    with open(fn, "rb") as fh:
        zz = np.load(fh); Z = {k: zz[k] for k in zz.files}
    log(f"局面 {len(Z['T']):,}（每盤平均 {len(Z['T']) / len(S):.0f}）  {(time.time() - T0) / 60:.1f} 分")

    # 3. 推論（v9.1.0 的兩個頭，各盤用沒看過自己的頭 = fold 對應的頭）
    dev = "cuda"; cap = {}
    model.act_trunkfinal.register_forward_hook(lambda m, i, o: cap.__setitem__("f", o))
    def mrow(c):
        return torch.tensor(SGFMetadata(inverseBRank=META_INV, inverseWRank=META_INV, bIsHuman=True, wIsHuman=True,
                                        gameRatednessIsUnknown=True, tcIsUnknown=False, tcIsByoYomi=True, mainTimeSeconds=600,
                                        periodTimeSeconds=30, byoYomiPeriods=3, gameDate=datetime.date(2021, 6, 1),
                                        source=SGFMetadata.SOURCE_FOX).get_metadata_row(nextPlayer=c, boardArea=361), device=dev, dtype=torch.float32)
    metab, metaw = mrow("b"), mrow("w"); shifts = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)
    class Head(nn.Module):
        def __init__(s, cin=384, mid=HEAD_MID, K=10):
            super().__init__(); s.c1 = nn.Conv2d(cin, mid, 3, padding=1); s.act = nn.Mish(); s.c2 = nn.Conv2d(mid, K, 1); s.lp = nn.Linear(mid, K)
        def forward(s, f, pl):
            h = s.act(s.c1(f)); d = s.c2(h).flatten(2); dp = s.lp(h.mean((2, 3))).unsqueeze(-1)
            return pl.unsqueeze(1) + torch.cat([d, dp], 2)
    heads = nn.ModuleList([Head(), Head()]).to(dev)
    with open(HEADS_PT, "rb") as fh: heads.load_state_dict(torch.load(fh, map_location=dev)["heads"])
    heads.eval()
    fold_t = torch.from_numpy(fd.astype(np.int64)).to(dev)
    N = len(Z["T"]); out = np.zeros((N, 10), np.float32); t0 = time.time()
    with torch.no_grad():
        for i in range(0, N, 512):
            idx = np.arange(i, min(i + 512, N))
            x = torch.from_numpy(Z["P"][idx]).to(dev)
            bits = ((x.unsqueeze(-1) >> shifts) & 1).flatten(1)[:, :NBITS].float().view(-1, 22, 19, 19)
            g = torch.from_numpy(Z["G"][idx].astype(np.float32)).to(dev)
            bk = torch.from_numpy(Z["B"][idx]).to(dev)
            m = torch.where(bk.view(-1, 1), metab.view(1, -1), metaw.view(1, -1))
            with torch.autocast("cuda", dtype=torch.float16):
                r = model(bits, g, input_meta=m)
            pl = (r[0][0] if isinstance(r[0], (list, tuple)) else r[0])[:, 0, :].float()
            occ = torch.zeros(len(idx), 362, dtype=torch.bool, device=dev); occ[:, :361] = (bits[:, 1] + bits[:, 2]).flatten(1) > 0
            pl = pl.masked_fill(occ, -1e4); f = cap["f"]
            tg = torch.from_numpy(Z["T"][idx].astype(np.int64)).to(dev)
            S2 = []
            for h in heads:
                with torch.autocast("cuda", dtype=torch.bfloat16): lg = h(f, pl)
                lp = torch.log_softmax(lg.float(), 2); S2.append(lp.gather(2, tg.view(-1, 1, 1).expand(-1, lp.shape[1], 1))[:, :, 0])
            S2 = torch.stack(S2); gi = torch.from_numpy(Z["GI"][idx].astype(np.int64)).to(dev)
            out[idx] = S2[fold_t[gi], torch.arange(len(idx), device=dev)].cpu().numpy()
    log(f"推論完成 {(time.time() - t0) / 60:.1f} 分")
    GI, O = Z["GI"], Z["O"]; n = len(S)
    own_s = np.zeros((n, 10)); own_c = np.zeros(n); opp_s = np.zeros((n, 10)); opp_c = np.zeros(n)
    np.add.at(own_s, GI[O], out[O]); np.add.at(own_c, GI[O], 1); np.add.at(opp_s, GI[~O], out[~O]); np.add.at(opp_c, GI[~O], 1)
    ownA = own_s / np.maximum(own_c, 1)[:, None]; oppA = opp_s / np.maximum(opp_c, 1)[:, None]
    np.savez(os.path.join(WORK_DIR, "pilot_result.npz"), key=key[pick], ownA=ownA, oppA=oppA, own_c=own_c, opp_c=opp_c, y=y)

    # 4. 單盤分數比較（同 v9.1.0 第 5 步）
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    INV_E = 1 / np.e
    pid = S.player_id.values; up = np.unique(pid)
    f5 = {p: i % 5 for i, p in enumerate(np.random.RandomState(2).permutation(up))}; ff = np.array([f5[p] for p in pid])
    def c(A): return A - A.mean(1, keepdims=True)
    def score(X):
        Pm = np.zeros((n, 10))
        for k in range(5):
            tr, va = ff != k, ff == k
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(X[tr], y[tr])
            Pm[np.ix_(va, clf.classes_)] = clf.predict_proba(X[va])
        Sx = Pm.copy(); Sx[:, 1:] += INV_E * Pm[:, :-1]; Sx[:, :-1] += INV_E * Pm[:, 1:]
        d = np.abs(Sx.argmax(1) - y); return np.where(d == 0, 1, np.where(d == 1, INV_E, 0)).mean()
    o24, p24 = c(own24[pick]), c(opp24[pick]); oA, pA = c(ownA), c(oppA)
    log(f"平均手數：本人 {own_c.mean():.0f}、對手 {opp_c.mean():.0f}（原本各 ≤24）")
    for nm, X in [("24 手 本人", o24), ("全部手 本人", oA), ("24 手 本人+對手", np.hstack([o24, p24])),
                  ("全部手 本人+對手", np.hstack([oA, pA])), ("兩者全部", np.hstack([o24, p24, oA, pA]))]:
        log(f"單盤分數 {nm}：{score(X):.4f}")
    log(f"全部完成 {(time.time() - T0) / 60:.1f} 分")


if __name__ == "__main__":
    main()
