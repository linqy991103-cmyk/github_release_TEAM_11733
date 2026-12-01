# =============================================================================
# AI CUP 2026 圍棋棋力預測 — 棋力頭正式版：子集 A～F 全部盤 + 測試集（Claude 版）
# 程式版本：v9.1.0   建立日期：2026-11-17
#
# 根據 v9.0.0 試驗（凍結 KataGo human SL 主幹 + 比賽 10 級棋力頭）：
#   保留玩家驗證，同組 5 盤：只看本人 0.5345、加對手 0.621（舊 v3 網路 5 盤約 0.51；
#   完整階段 B 5 盤題 0.64）→ 做正式版，併入階段 B 當新特徵。
#
# 做法（全部可續跑）：
#   1. 子集 A～F 的所有盤（階段 B 用的盤）依玩家分 2 折；測試集照主程式順序（public → private）
#   2. 特徵：每盤隨機取本人 K_OWN 手 + 對手 K_OPP 手，存成分片 feat\{tag}_{k}.npz
#   3. 同時訓練 2 個棋力頭：折 0 玩家的盤只拿來訓練「頭 1」、折 1 的只訓練「頭 0」→ 每盤都有
#      沒看過自己的頭（out-of-fold）；主幹只跑一次
#   4. 推論：子集盤用自己的 OOF 頭；測試盤用兩個頭的平均
#   5. 輸出每盤 10 級的「本人手 log 機率總和 / 手數」「對手手 log 機率總和 / 手數」
#      work_v9.1.0\fth_train.npz（key = rank|game_id）、fth_test.npz（主程式 test_sg 順序）
#   6. 檢查：子集盤每盤特徵 → 邏輯迴歸（依玩家 5 折）單盤分數（本人 / +對手）
# 背景執行：python go_fthead_job_v9.1.0.py   進度：work_v9.1.0\fthead_job.log
# =============================================================================

# ============================== 參數區 =======================================
VERSION      = "9.1.0"
TRAIN_DIR    = r"D:\圍棋\Data_set\棋力預測\train"
TEST_DIR     = r"D:\圍棋\Data_set\棋力預測\test"
CODE_DIR     = r"D:\圍棋\Claude\棋力預測\程式"
KG_PY_DIR    = CODE_DIR + r"\katago_py"
CKPT         = CODE_DIR + r"\katago_py\b18c384nbt-humanv0.ckpt"
SUBSETS      = [CODE_DIR + r"\work_v2.0.0\train_subset.csv", CODE_DIR + r"\work_v4.2.0\train_subset_C.csv",
                CODE_DIR + r"\work_v4.4.0\train_subset_D.csv", CODE_DIR + r"\work_v7.0.0\train_subset_E.csv",
                CODE_DIR + r"\work_v7.3.0\train_subset_F.csv"]
WORK_DIR     = CODE_DIR + r"\work_v9.1.0"
K_OWN        = 24            # 每盤本人取幾手
K_OPP        = 24            # 每盤對手取幾手
SHARD        = 2000          # 每個分片幾盤
N_WORKERS    = 13
CHUNK        = 50
META_INV     = 9             # 主幹固定 Fox 來源 1d metadata
EPOCHS       = 2
BATCH        = 256
LR           = 1e-3
LAM_DISC     = 1.0
HEAD_MID     = 160
SEED         = 9100
# ============================================================================

import os, sys, re, time, glob, datetime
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
    m = re.search(r"HD\[(\d+)\]", sgf)
    hd = int(m.group(1)) if m else 0
    mv = []
    for c, s in MV_RE.findall(sgf):
        mv.append((c, ord(s[0]) - 97, ord(s[1]) - 97) if len(s) == 2 else (c, -1, -1))
    return mv, hd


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


def feat_game(sgf, color, seed):
    from katago.game.board import Board
    F = _F
    mv, hd = parse(sgf)
    own = [t for t, m in enumerate(mv) if m[0] == color]
    opp = [t for t, m in enumerate(mv) if m[0] != color]
    rs = np.random.RandomState(seed)
    sel = set()
    if own:
        sel |= set(rs.choice(own, min(K_OWN, len(own)), replace=False).tolist())
    if opp:
        sel |= set(rs.choice(opp, min(K_OPP, len(opp)), replace=False).tolist())
    if not sel:
        return None
    rules = rules_for(hd)
    b = Board(19)
    if hd >= 2:
        for x, y in HANDI.get(hd, HANDI[9]):
            b.set_stone(Board.BLACK, b.loc(x, y))
        b.set_pla(Board.WHITE)
    boards, moves = [b.copy()], []
    C, G = F.bin_input_shape[0], F.global_input_shape[0]
    bins, globs, tgt, isb, iso = [], [], [], [], []
    last = max(sel)
    for t, (c, x, y) in enumerate(mv):
        if t > last:
            break
        pla = Board.BLACK if c == "B" else Board.WHITE
        if b.pla != pla:
            b.set_pla(pla)
            boards[-1] = b.copy()
        loc = Board.PASS_LOC if x < 0 else b.loc(x, y)
        if t in sel:
            bi = np.zeros([1, 361, C], np.float32)
            gi = np.zeros([1, G], np.float32)
            F.fill_row_features(b, pla, Board.get_opp(pla), boards, moves, len(moves), rules, bi, gi, 0)
            bins.append(np.packbits(bi.reshape(19, 19, C).transpose(2, 0, 1).reshape(-1) > 0.5))
            globs.append(gi[0].astype(np.float16))
            tgt.append(361 if x < 0 else y * 19 + x)
            isb.append(c == "B")
            iso.append(c == color)
        try:
            b.play(pla, loc)
        except Exception:
            break
        moves.append((pla, loc))
        boards.append(b.copy())
    if not bins:
        return None
    return (np.stack(bins), np.stack(globs), np.array(tgt, np.int16), np.array(isb), np.array(iso))


def feat_chunk(items):
    out = []
    for gi, sgf, color, seed in items:
        try:
            r = feat_game(sgf, color, seed)
        except Exception:
            r = None
        if r is not None:
            out.append((gi, r))
    return out


def main():
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
    from multiprocessing import Pool
    from katago.train.load_model import load_model
    from katago.game.sgfmetadata import SGFMetadata

    os.makedirs(os.path.join(WORK_DIR, "feat"), exist_ok=True)
    LOGF = os.path.join(WORK_DIR, "fthead_job.log")

    def log(*a):
        s = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] " + " ".join(str(x) for x in a)
        print(s, flush=True)
        with open(LOGF, "a", encoding="utf-8") as f:
            f.write(s + "\n")

    T0 = time.time()
    log(f"===== v{VERSION} 開始 =====")

    # ---- 1. 盤清單 ----
    sub = pd.concat([pd.read_csv(f, dtype=str) for f in SUBSETS], ignore_index=True)
    sub = sub.drop_duplicates(["rank", "game_id"]).reset_index(drop=True)
    sgf = np.empty(len(sub), dtype=object)
    for r in RANKS:
        d = pd.read_csv(os.path.join(TRAIN_DIR, f"train_{r}.csv"), usecols=["game_id", "sgf_content"], dtype=str)
        m = dict(zip(d.game_id.values, d.sgf_content.values))
        ix = np.where(sub["rank"].values == r)[0]
        sgf[ix] = [m[g] for g in sub.game_id.values[ix]]
        del d, m
    rng = np.random.RandomState(SEED)
    sub = sub.assign(sgf=sgf).iloc[rng.permutation(len(sub))].reset_index(drop=True)
    upl = np.array(sorted(sub.player_id.unique()))
    pf = {p: i % 2 for i, p in enumerate(np.random.RandomState(SEED + 1).permutation(upl))}
    fold = sub.player_id.map(pf).values.astype(np.int64)
    y_g = sub["rank"].map({r: i for i, r in enumerate(RANKS)}).values.astype(np.int64)
    test_sg, test_cl = [], []
    for fn in ("rank_prediction_test_public.csv", "rank_prediction_test_private.csv"):
        q = pd.read_csv(os.path.join(TEST_DIR, fn), dtype=str, keep_default_na=False)
        for i in range(len(q)):
            for j in range(1, int(q.loc[i, "num_games"]) + 1):
                test_sg.append(q.loc[i, f"sgf_{j}"])
                test_cl.append(q.loc[i, f"color_{j}"])
    log(f"子集盤 {len(sub):,}（玩家 {len(upl):,}，折 0 / 1 盤數 {(fold == 0).sum():,} / {(fold == 1).sum():,}）、測試盤 {len(test_sg):,}")

    # ---- 2. 特徵分片（可續跑）----
    model, _, _ = load_model(CKPT, use_swa=False, device="cuda", pos_len=19, verbose=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    def shards_for(tag, n):
        return [(tag, k, k * SHARD, min((k + 1) * SHARD, n)) for k in range((n + SHARD - 1) // SHARD)]

    all_shards = shards_for("test", len(test_sg)) + shards_for("train", len(sub))
    todo = [s for s in all_shards if not os.path.exists(os.path.join(WORK_DIR, "feat", f"{s[0]}_{s[1]:04d}.npz"))]
    log(f"特徵分片 {len(all_shards)}（還要做 {len(todo)}）")
    if todo:
        t0 = time.time()
        with Pool(N_WORKERS, initializer=_init, initargs=(model.config,)) as pool:
            for si, (tag, k, a, b) in enumerate(todo):
                if tag == "test":
                    items = [(g, test_sg[g], test_cl[g], SEED + 7 * g) for g in range(a, b)]
                else:
                    items = [(g, sub.sgf.values[g], sub.color.values[g], SEED + 13 * g + 5) for g in range(a, b)]
                chunks = [items[i:i + CHUNK] for i in range(0, len(items), CHUNK)]
                res = []
                for out in pool.imap_unordered(feat_chunk, chunks):
                    res += out
                res.sort(key=lambda z: z[0])
                P = np.concatenate([r[0] for _, r in res]); Gl = np.concatenate([r[1] for _, r in res])
                Tg = np.concatenate([r[2] for _, r in res]); Bk = np.concatenate([r[3] for _, r in res])
                Ow = np.concatenate([r[4] for _, r in res])
                GI = np.concatenate([np.full(len(r[2]), g, np.int32) for g, r in res])
                fn = os.path.join(WORK_DIR, "feat", f"{tag}_{k:04d}.npz")
                with open(fn + ".tmp", "wb") as fh:
                    np.savez(fh, P=P, G=Gl, T=Tg, B=Bk, O=Ow, GI=GI)
                os.replace(fn + ".tmp", fn)
                el = time.time() - t0
                log(f"特徵 {tag}_{k:04d}（{b - a} 盤、{len(Tg):,} 局面）  {si + 1}/{len(todo)}  "
                    f"{el / 60:.1f} 分  預估剩 {el / (si + 1) * (len(todo) - si - 1) / 60:.1f} 分")
    log("特徵完成")

    # ---- 3. 兩個棋力頭 ----
    dev = "cuda"
    cap = {}
    model.act_trunkfinal.register_forward_hook(lambda m, i, o: cap.__setitem__("f", o))

    def mrow(c):
        return torch.tensor(SGFMetadata(inverseBRank=META_INV, inverseWRank=META_INV, bIsHuman=True, wIsHuman=True,
                                        gameRatednessIsUnknown=True, tcIsUnknown=False, tcIsByoYomi=True, mainTimeSeconds=600,
                                        periodTimeSeconds=30, byoYomiPeriods=3, gameDate=datetime.date(2021, 6, 1),
                                        source=SGFMetadata.SOURCE_FOX).get_metadata_row(nextPlayer=c, boardArea=361),
                            device=dev, dtype=torch.float32)

    metab, metaw = mrow("b"), mrow("w")
    shifts = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)

    class Head(nn.Module):
        def __init__(s, cin=384, mid=HEAD_MID, K=10):
            super().__init__()
            s.c1 = nn.Conv2d(cin, mid, 3, padding=1)
            s.act = nn.Mish()
            s.c2 = nn.Conv2d(mid, K, 1)
            s.lp = nn.Linear(mid, K)
            for m in (s.c2, s.lp):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)

        def forward(s, f, pl):
            h = s.act(s.c1(f))
            d = s.c2(h).flatten(2)
            dp = s.lp(h.mean((2, 3))).unsqueeze(-1)
            return pl.unsqueeze(1) + torch.cat([d, dp], 2)

    heads = nn.ModuleList([Head(), Head()]).to(dev)

    def trunk(Z, idx):
        x = torch.from_numpy(Z["P"][idx]).to(dev)
        bits = ((x.unsqueeze(-1) >> shifts) & 1).flatten(1)[:, :NBITS].float().view(-1, 22, 19, 19)
        g = torch.from_numpy(Z["G"][idx].astype(np.float32)).to(dev)
        bk = torch.from_numpy(Z["B"][idx]).to(dev)
        m = torch.where(bk.view(-1, 1), metab.view(1, -1), metaw.view(1, -1))
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.float16):
                r = model(bits, g, input_meta=m)
            pl = (r[0][0] if isinstance(r[0], (list, tuple)) else r[0])[:, 0, :].float()
            occ = torch.zeros(len(idx), 362, dtype=torch.bool, device=dev)
            occ[:, :361] = (bits[:, 1] + bits[:, 2]).flatten(1) > 0
            pl = pl.masked_fill(occ, -1e4)
        return cap["f"].detach(), pl

    def scores2(f, pl, tg):
        """→ [2, N, 10]：兩個頭各自的 10 級落子 log 機率"""
        out = []
        for h in heads:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = h(f, pl)
            lp = torch.log_softmax(lg.float(), 2)
            out.append(lp.gather(2, tg.view(-1, 1, 1).expand(-1, lp.shape[1], 1))[:, :, 0])
        return torch.stack(out)

    def load_shard(tag, k):
        with np.load(os.path.join(WORK_DIR, "feat", f"{tag}_{k:04d}.npz")) as z:
            return {n: z[n] for n in z.files}

    tr_sh = [s for s in all_shards if s[0] == "train"]
    te_sh = [s for s in all_shards if s[0] == "test"]
    n_own = 0
    for s in tr_sh[:3]:
        n_own += load_shard("train", s[1])["O"].sum()
    steps_ep = int(n_own / 3 * len(tr_sh) / BATCH)
    opt = torch.optim.AdamW(heads.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * steps_ep + 1000, pct_start=0.05)
    fold_t = torch.from_numpy(fold).to(dev)
    y_t = torch.from_numpy(y_g).to(dev)
    step = 0
    for ep in range(1, EPOCHS + 1):
        hp = os.path.join(WORK_DIR, f"heads_epoch{ep}.pt")
        if os.path.exists(hp):
            with open(hp, "rb") as fh:
                ck = torch.load(fh, map_location=dev)
            heads.load_state_dict(ck["heads"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
            step = ck["step"]
            log(f"epoch {ep} 已存在 → 載入")
            continue
        heads.train()
        t0 = time.time()
        order = np.random.RandomState(SEED + ep).permutation(len(tr_sh))
        lg_s = ld_s = ac_s = 0.0
        cnt = 0
        t_last = time.time()
        for si, oi in enumerate(order):
            Z = load_shard("train", tr_sh[oi][1])
            own = np.where(Z["O"])[0]
            own = own[np.random.RandomState(SEED + 100 * ep + oi).permutation(len(own))]
            for i in range(0, len(own) - BATCH + 1, BATCH):
                idx = np.sort(own[i:i + BATCH])
                f, pl = trunk(Z, idx)
                gi = torch.from_numpy(Z["GI"][idx].astype(np.int64)).to(dev)
                S2 = scores2(f, pl, torch.from_numpy(Z["T"][idx].astype(np.int64)).to(dev))
                hsel = 1 - fold_t[gi]                     # 折 0 的盤訓練頭 1，反之亦然
                s = S2[hsel, torch.arange(len(idx), device=dev)]
                y = y_t[gi]
                l_gen = -s.gather(1, y.view(-1, 1)).mean()
                l_disc = Fn.cross_entropy(s, y)
                loss = l_gen + LAM_DISC * l_disc
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                step += 1
                lg_s += l_gen.item(); ld_s += l_disc.item(); ac_s += (s.argmax(1) == y).float().mean().item(); cnt += 1
                if step % 1000 == 0:
                    el = time.time() - t0
                    done = (si + i / max(len(own), 1)) / len(tr_sh)
                    log(f"epoch {ep} step {step:,}  L_gen {lg_s / cnt:.4f}  L_disc {ld_s / cnt:.4f}（隨機 2.3026）  單手猜中 {ac_s / cnt:.3f}  "
                        f"{BATCH * cnt / (time.time() - t_last):,.0f} 局面/秒  本輪 {100 * done:.0f}%  剩 {el / max(done, 1e-6) * (1 - done) / 60:.0f} 分")
                    t_last = time.time()
                    lg_s = ld_s = ac_s = 0.0
                    cnt = 0
        with open(hp + ".tmp", "wb") as fh:
            torch.save({"heads": heads.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step}, fh)
        os.replace(hp + ".tmp", hp)
        log(f"epoch {ep} 完成（{(time.time() - t0) / 60:.0f} 分）")

    # ---- 4. 推論 ----
    heads.eval()

    def infer(tag, shards, n):
        own_s = np.zeros((n, 10)); own_c = np.zeros(n); opp_s = np.zeros((n, 10)); opp_c = np.zeros(n)
        t0 = time.time()
        for si, s in enumerate(shards):
            Z = load_shard(tag, s[1])
            N = len(Z["T"])
            out = np.zeros((N, 10), np.float32)
            with torch.no_grad():
                for i in range(0, N, 512):
                    idx = np.arange(i, min(i + 512, N))
                    f, pl = trunk(Z, idx)
                    S2 = scores2(f, pl, torch.from_numpy(Z["T"][idx].astype(np.int64)).to(dev))
                    if tag == "test":
                        out[idx] = S2.mean(0).cpu().numpy()
                    else:
                        gi = torch.from_numpy(Z["GI"][idx].astype(np.int64)).to(dev)
                        out[idx] = S2[fold_t[gi], torch.arange(len(idx), device=dev)].cpu().numpy()
            GI, O = Z["GI"], Z["O"]
            np.add.at(own_s, GI[O], out[O]); np.add.at(own_c, GI[O], 1)
            np.add.at(opp_s, GI[~O], out[~O]); np.add.at(opp_c, GI[~O], 1)
            if (si + 1) % 10 == 0 or si + 1 == len(shards):
                el = time.time() - t0
                log(f"推論 {tag} {si + 1}/{len(shards)}  {el / 60:.1f} 分  預估剩 {el / (si + 1) * (len(shards) - si - 1) / 60:.1f} 分")
        return own_s, own_c, opp_s, opp_c

    o = infer("test", te_sh, len(test_sg))
    with open(os.path.join(WORK_DIR, "fth_test.npz"), "wb") as fh:
        np.savez(fh, own_sum=o[0], own_cnt=o[1], opp_sum=o[2], opp_cnt=o[3])
    log("測試集完成", int((o[1] > 0).sum()), "/", len(test_sg))
    o = infer("train", tr_sh, len(sub))
    key = (sub["rank"].astype(str) + "|" + sub["game_id"].astype(str)).values
    with open(os.path.join(WORK_DIR, "fth_train.npz"), "wb") as fh:
        np.savez(fh, key=key.astype(str), own_sum=o[0], own_cnt=o[1], opp_sum=o[2], opp_cnt=o[3], fold=fold)
    log("子集完成", int((o[1] > 0).sum()), "/", len(sub))

    # ---- 5. 檢查：單盤分數 ----
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    INV_E = 1 / np.e
    ok = o[1] > 0
    mo = o[0] / np.maximum(o[1], 1)[:, None]; mo -= mo.mean(1, keepdims=True)
    mp = o[2] / np.maximum(o[3], 1)[:, None]; mp -= mp.mean(1, keepdims=True)
    samp = np.where(ok)[0][np.random.RandomState(1).permutation(ok.sum())[:30000]]
    pid = sub.player_id.values[samp]
    up = np.unique(pid)
    f5 = {p: i % 5 for i, p in enumerate(np.random.RandomState(2).permutation(up))}
    ff = np.array([f5[p] for p in pid])
    yy = y_g[samp]
    for nm, X in (("本人", mo[samp]), ("+對手", np.hstack([mo[samp], mp[samp]]))):
        Pm = np.zeros((len(yy), 10))
        for k in range(5):
            tr, va = ff != k, ff == k
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(X[tr], yy[tr])
            Pm[np.ix_(va, clf.classes_)] = clf.predict_proba(X[va])
        S = Pm.copy(); S[:, 1:] += INV_E * Pm[:, :-1]; S[:, :-1] += INV_E * Pm[:, 1:]
        d = np.abs(S.argmax(1) - yy)
        log(f"檢查（3 萬盤，依玩家 5 折）單盤分數 {nm}：{np.where(d == 0, 1, np.where(d == 1, INV_E, 0)).mean():.4f}")
    log(f"全部完成，耗時 {(time.time() - T0) / 3600:.2f} 小時")


if __name__ == "__main__":
    main()
