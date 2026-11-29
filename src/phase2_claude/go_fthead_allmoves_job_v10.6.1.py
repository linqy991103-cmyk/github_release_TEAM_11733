# =============================================================================
# AI CUP 2026 圍棋棋力預測 — v10.6.1：棋力頭「每盤看全部手」全量推論（子集 19.8 萬盤 + 測試 1 萬盤）
# 程式版本：v10.6.1   建立日期：2026-11-19
# 根據 v10.6.0 試驗（6000 盤，同一批盤、同一個頭）：單盤分數 本人 0.352 → 0.455、本人+對手 0.399 → 0.500（每方 24 手 → 全部手）。
# 本版：沿用 v9.1.0 已訓練的兩個頭（訓練盤用沒看過該玩家的頭 = OOF，測試盤用兩頭平均），每盤本人 / 對手全部手推論，
#   並依手數分段（佈局 <60、中盤 60–149、後盤 ≥150）各自加總。CPU 建下一個分片的棋盤特徵時，GPU 同時推論目前分片。
#   只存每盤加總（不存原始特徵）；每個分片一個檔，可續跑。全部完成後合併成 fthall_train.npz / fthall_test.npz。
# 背景執行：python go_fthead_allmoves_job_v10.6.1.py   進度：work_v10.6\allmoves_job.log
# （以下為 v10.6.0 說明）
# 問題：逐盤 MIL 已到頂（v10.5.2 只比 MILE 多 0.0003），要再進步得讓每盤特徵更準。
#   目前棋力頭（v9.1.0，凍結 KataGo human 主幹 + 10 級頭）每盤只取本人 24 手 + 對手 24 手。
# 試驗：從子集隨機取 N_GAMES 盤，改成每盤本人 / 對手「全部手」，用 v9.1.0 已訓練好的兩個頭（OOF：用沒看過該玩家的頭）推論，
#   和原本 24 手的 fth_train.npz 在同一批盤上比較「單盤分數」（邏輯迴歸，依玩家 5 折；同 v9.1.0 第 5 步）。
#   若全部手明顯較好 → 全量重算（約 20+ 小時）；否則放棄這條。
# 背景執行：python go_fthead_allmoves_pilot_v10.6.0.py   進度：work_v10.6\pilot.log
# =============================================================================

# ============================== 參數區 =======================================
VERSION    = "10.6.1"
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
TEST_DIR   = r"D:\圍棋\Data_set\棋力預測\test"
K_ALL      = 999           # 每方最多取幾手（999 = 全部）
SHARD      = 2000          # 每個分片幾盤
PHASE_CUT  = (60, 150)     # 佈局 / 中盤 / 後盤 的手數分界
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
    bins, globs, tgt, isb, iso, tix = [], [], [], [], [], []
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
            isb.append(c == "B"); iso.append(c == color); tix.append(t)
        try: b.play(pla, loc)
        except Exception: break
        moves.append((pla, loc)); boards.append(b.copy())
    if not bins: return None
    return (np.stack(bins), np.stack(globs), np.array(tgt, np.int16), np.array(isb), np.array(iso), np.array(tix, np.int16))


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
    try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception: pass
    OUT = os.path.join(WORK_DIR, "allmoves"); os.makedirs(OUT, exist_ok=True)
    LOGF = os.path.join(WORK_DIR, "allmoves_job.log")
    def log(*a):
        s = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] " + " ".join(str(x) for x in a); print(s, flush=True)
        with open(LOGF, "a", encoding="utf-8") as f: f.write(s + "\n")
    T0 = time.time(); log(f"===== v{VERSION} 開始 =====")

    # 1. 盤清單：訓練 = v9.1.0 fth_train.npz 的 key 順序；測試 = 主程式 test_sg 順序
    with open(FTH_NPZ, "rb") as fh:
        z = np.load(fh, allow_pickle=True); key = z["key"].astype(str); fold = z["fold"].astype(np.int64)
    sub = pd.concat([pd.read_csv(f, dtype=str) for f in SUBSETS], ignore_index=True).drop_duplicates(["rank", "game_id"])
    sub["key"] = sub["rank"] + "|" + sub["game_id"]; S = sub.set_index("key").loc[key].reset_index()
    sgf = np.empty(len(S), dtype=object)
    for r in RANKS:
        ix = np.where(S["rank"].values == r)[0]
        d = pd.read_csv(os.path.join(TRAIN_DIR, f"train_{r}.csv"), usecols=["game_id", "sgf_content"], dtype=str)
        m = dict(zip(d.game_id.values, d.sgf_content.values)); sgf[ix] = [m[g] for g in S.game_id.values[ix]]; del d, m
    test_sg, test_cl = [], []
    for fn in ("rank_prediction_test_public.csv", "rank_prediction_test_private.csv"):
        q = pd.read_csv(os.path.join(TEST_DIR, fn), dtype=str, keep_default_na=False)
        for i in range(len(q)):
            for j in range(1, int(q.loc[i, "num_games"]) + 1):
                test_sg.append(q.loc[i, f"sgf_{j}"]); test_cl.append(q.loc[i, f"color_{j}"])
    log(f"訓練盤 {len(S):,}、測試盤 {len(test_sg):,}")
    def shards_for(tag, n): return [(tag, k, k * SHARD, min((k + 1) * SHARD, n)) for k in range((n + SHARD - 1) // SHARD)]
    tr_sh = shards_for("train", len(S)); tr_sh = [tr_sh[i] for i in np.random.RandomState(SEED).permutation(len(tr_sh))]
    all_sh = shards_for("test", len(test_sg)) + tr_sh                      # 測試先做；訓練分片隨機順序（中途也能用）
    todo = [s for s in all_sh if not os.path.exists(os.path.join(OUT, f"{s[0]}_{s[1]:04d}.npz"))]
    log(f"分片 {len(all_sh)}，還要做 {len(todo)}")

    # 2. 模型與頭
    model, _, _ = load_model(CKPT, use_swa=False, device="cuda", pos_len=19, verbose=False); model.eval()
    for p in model.parameters(): p.requires_grad_(False)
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
    with open(HEADS_PT, "rb") as fh: heads.load_state_dict(torch.load(fh, map_location=dev, weights_only=False)["heads"])
    heads.eval()
    fold_t = torch.from_numpy(fold).to(dev)

    def items_for(sh):
        tag, k, a, b = sh
        if tag == "test": return [(g, test_sg[g], test_cl[g], SEED + 7 * g, K_ALL, K_ALL) for g in range(a, b)]
        return [(g, sgf[g], S.color.values[g], SEED + 13 * g + 5, K_ALL, K_ALL) for g in range(a, b)]

    def infer(sh, res):
        tag, k, a, b = sh
        res.sort(key=lambda z: z[0])
        P = np.concatenate([r[0] for _, r in res]); Gl = np.concatenate([r[1] for _, r in res]); Tg = np.concatenate([r[2] for _, r in res])
        Bk = np.concatenate([r[3] for _, r in res]); Ow = np.concatenate([r[4] for _, r in res]); Tx = np.concatenate([r[5] for _, r in res])
        GI = np.concatenate([np.full(len(r[2]), g, np.int64) for g, r in res])
        N = len(Tg); out = np.zeros((N, 10), np.float32)
        with torch.no_grad():
            for i in range(0, N, 512):
                idx = np.arange(i, min(i + 512, N))
                x = torch.from_numpy(P[idx]).to(dev)
                bits = ((x.unsqueeze(-1) >> shifts) & 1).flatten(1)[:, :NBITS].float().view(-1, 22, 19, 19)
                g = torch.from_numpy(Gl[idx].astype(np.float32)).to(dev); bk = torch.from_numpy(Bk[idx]).to(dev)
                m = torch.where(bk.view(-1, 1), metab.view(1, -1), metaw.view(1, -1))
                with torch.autocast("cuda", dtype=torch.float16):
                    r = model(bits, g, input_meta=m)
                pl = (r[0][0] if isinstance(r[0], (list, tuple)) else r[0])[:, 0, :].float()
                occ = torch.zeros(len(idx), 362, dtype=torch.bool, device=dev); occ[:, :361] = (bits[:, 1] + bits[:, 2]).flatten(1) > 0
                pl = pl.masked_fill(occ, -1e4); f = cap["f"]; tg = torch.from_numpy(Tg[idx].astype(np.int64)).to(dev)
                S2 = []
                for h in heads:
                    with torch.autocast("cuda", dtype=torch.bfloat16): lg = h(f, pl)
                    lp = torch.log_softmax(lg.float(), 2); S2.append(lp.gather(2, tg.view(-1, 1, 1).expand(-1, lp.shape[1], 1))[:, :, 0])
                S2 = torch.stack(S2)
                if tag == "test":
                    out[idx] = S2.mean(0).cpu().numpy()
                else:
                    gi = torch.from_numpy(GI[idx]).to(dev)
                    out[idx] = S2[fold_t[gi], torch.arange(len(idx), device=dev)].cpu().numpy()
        n = b - a; li = GI - a
        ph = np.digitize(Tx, PHASE_CUT)                       # 0 佈局 1 中盤 2 後盤
        sums = np.zeros((2, 4, n, 10), np.float32); cnts = np.zeros((2, 4, n), np.float32)   # [本人/對手, 全部/佈局/中盤/後盤]
        for side, msk in ((0, Ow), (1, ~Ow)):
            np.add.at(sums[side, 0], li[msk], out[msk]); np.add.at(cnts[side, 0], li[msk], 1)
            for p_ in range(3):
                mm = msk & (ph == p_)
                np.add.at(sums[side, p_ + 1], li[mm], out[mm]); np.add.at(cnts[side, p_ + 1], li[mm], 1)
        fn = os.path.join(OUT, f"{tag}_{k:04d}.npz")
        with open(fn + ".tmp", "wb") as fh: np.savez(fh, a=a, b=b, sums=sums, cnts=cnts)
        os.replace(fn + ".tmp", fn)
        return N

    # 3. 管線：CPU 建下一個分片，GPU 推論目前分片
    if todo:
        t0 = time.time(); npos = 0
        with Pool(N_WORKERS, initializer=_init, initargs=(model.config,)) as pool:
            def submit(sh):
                it = items_for(sh); return pool.map_async(feat_chunk, [it[i:i + CHUNK] for i in range(0, len(it), CHUNK)])
            pend = submit(todo[0])
            for si, sh in enumerate(todo):
                res = [x for part in pend.get() for x in part]
                if si + 1 < len(todo): pend = submit(todo[si + 1])
                npos += infer(sh, res)
                el = time.time() - t0
                log(f"分片 {sh[0]}_{sh[1]:04d} 完成  {si + 1}/{len(todo)}  局面 {npos:,}（{npos / el:,.0f}/秒）  "
                    f"{el / 3600:.2f} 時  預估剩 {el / (si + 1) * (len(todo) - si - 1) / 3600:.2f} 時")

    # 4. 合併
    def merge(tag, n, shs):
        sums = np.zeros((2, 4, n, 10), np.float32); cnts = np.zeros((2, 4, n), np.float32)
        for sh in shs:
            with np.load(os.path.join(OUT, f"{sh[0]}_{sh[1]:04d}.npz")) as zz:
                a, b = int(zz["a"]), int(zz["b"]); sums[:, :, a:b] = zz["sums"]; cnts[:, :, a:b] = zz["cnts"]
        return sums, cnts
    s_, c_ = merge("test", len(test_sg), [s for s in all_sh if s[0] == "test"])
    with open(os.path.join(WORK_DIR, "fthall_test.npz"), "wb") as fh: np.savez(fh, sums=s_, cnts=c_)
    s_, c_ = merge("train", len(S), [s for s in all_sh if s[0] == "train"])
    with open(os.path.join(WORK_DIR, "fthall_train.npz"), "wb") as fh: np.savez(fh, key=key, sums=s_, cnts=c_, fold=fold)
    log(f"全部完成（訓練盤有特徵 {(c_[0, 0] > 0).sum():,} / {len(S):,}），耗時 {(time.time() - T0) / 3600:.2f} 小時")


if __name__ == "__main__":
    main()
