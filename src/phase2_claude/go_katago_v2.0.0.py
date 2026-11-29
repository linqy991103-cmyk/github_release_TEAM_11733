# =============================================================================
# AI CUP 2026 圍棋棋力預測 — KataGo 分析模組（Claude 版）
# 程式版本：v2.0.0   建立日期：2026-11-09
#
# 用 KataGo analysis engine（maxVisits=1，也就是只看神經網路一次，不搜尋）逐手分析棋譜，
# 每個局面記錄：
#   wr / sl      : 輪到誰下、那一方的勝率 / 領先目數（KataGo 主模型）
#   pp / pmax    : 實際落子在 KataGo policy 下的機率、policy 最高機率
#   prank        : 實際落子在 policy 中的名次（0 = 第一推薦）
#   pent         : policy 熵
#   hpp[k]       : （選用）實際落子在 human SL 模型第 k 個棋力 profile 下的機率
# 結果分批存成 npz（可中斷續跑），供 v2.0 主程式彙整成每盤特徵。
#
# 可單獨匯入使用：
#   exec(open(r"...\go_katago_v2.0.0.py", encoding="utf-8").read())
#   run_analysis(sgf_list, out_dir, tag="test")
# =============================================================================

# ============================== 參數區 =======================================
KATAGO_DIR    = r"D:\AICUP2026\katago"           # 必須是英文路徑（KataGo 不吃中文路徑）
KATAGO_EXE    = KATAGO_DIR + r"\katago.exe"
KATAGO_MODEL  = KATAGO_DIR + r"\b18c384nbt.bin.gz"
HUMAN_MODEL   = KATAGO_DIR + r"\b18c384nbt-humanv0.bin.gz"
KG_THREADS    = 96          # 同時分析的局面數（越大 GPU batch 越滿）
KG_BATCH      = 96          # GPU 最大 batch
KG_NN_THREADS = 2           # 每個模型的 GPU server thread 數
KG_INFLIGHT   = 64          # 同時送進 KataGo 的棋局數上限
KG_CHUNK      = 1000        # 每多少盤存一個 npz（中斷可續跑）
# ============================================================================

import os, sys, json, time, threading, subprocess, queue
import numpy as np

try:
    import orjson as _json
    _loads = _json.loads
except Exception:
    _loads = json.loads

GTP_COLS = "ABCDEFGHJKLMNOPQRST"
# 讓子石位置（由訓練資料反推：讓子點上從不落子）(x, y)，y=0 為上方
HANDI = {
    2: [(15, 3), (3, 15)],
    3: [(15, 3), (3, 15), (3, 3)],
    4: [(15, 3), (3, 15), (3, 3), (15, 15)],
    5: [(15, 3), (3, 15), (3, 3), (15, 15), (9, 9)],
    6: [(15, 3), (3, 15), (3, 3), (15, 15), (3, 9), (15, 9)],
    7: [(15, 3), (3, 15), (3, 3), (15, 15), (3, 9), (15, 9), (9, 9)],
    8: [(15, 3), (3, 15), (3, 3), (15, 15), (3, 9), (15, 9), (9, 3), (9, 15)],
    9: [(x, y) for x in (3, 9, 15) for y in (3, 9, 15)],
}


def _gtp(x, y):
    return GTP_COLS[x] + str(19 - y)


def parse_sgf_moves(s):
    """回傳 (moves[(color, x, y)], hd)；x,y = -1 表 pass"""
    j = s.find("HD[")
    hd = 0
    if j >= 0:
        k = s.index("]", j)
        hd = int(s[j + 3:k])
        body = s[k + 1:]
    else:
        body = s[s.index(";", 1):]
    mv = []
    i = 0
    n = len(body)
    while True:
        i = body.find(";", i)
        if i < 0 or i + 3 >= n:
            break
        c = body[i + 1]
        if c not in "BW" or body[i + 2] != "[":
            i += 1
            continue
        e = body.index("]", i)
        q = body[i + 3:e]
        if len(q) == 2 and q != "tt":
            mv.append((c, ord(q[0]) - 97, ord(q[1]) - 97))
        else:
            mv.append((c, -1, -1))
        i = e
    return mv, hd


def build_query(qid, moves, hd, profile=None, use_handi=True, turns=None):
    q = {
        "id": qid,
        "moves": [[c, _gtp(x, y) if x >= 0 else "pass"] for c, x, y in moves],
        "rules": {"ko": "SIMPLE", "scoring": "AREA", "tax": "NONE", "suicide": True, "hasButton": False,
                  "whiteHandicapBonus": "0", "friendlyPassOk": True},   # 簡單劫（伺服器棋譜有超級劫規則下的非法手）
        "komi": 7.5 if hd == 0 else 0.5,
        "boardXSize": 19, "boardYSize": 19,
        "analyzeTurns": list(range(len(moves) + 1)) if turns is None else list(turns),
        "maxVisits": 1,
        "includePolicy": True,
    }
    if hd >= 2 and use_handi:
        q["initialStones"] = [["B", _gtp(x, y)] for x, y in HANDI.get(hd, HANDI[9])]
    if profile is not None:
        q["overrideSettings"] = {"humanSLProfile": profile}
    return q


def write_config(path):
    cfg = f"""logDir = analysis_logs
logAllRequests = false
logAllResponses = false
logSearchInfo = false
logToStderr = false
reportAnalysisWinratesAs = SIDETOMOVE
analysisPVLen = 1
maxVisits = 1
numAnalysisThreads = {KG_THREADS}
numSearchThreadsPerAnalysisThread = 1
nnMaxBatchSize = {KG_BATCH}
nnCacheSizePowerOfTwo = 21
nnMutexPoolSizePowerOfTwo = 17
numNNServerThreadsPerModel = {KG_NN_THREADS}
cudaUseFP16 = true
rootNumSymmetriesToSample = 1
"""
    with open(path, "w", encoding="ascii") as f:
        f.write(cfg)


class KataGo:
    def __init__(self, use_human=False):
        cfg = os.path.join(KATAGO_DIR, "aicup_analysis.cfg")
        write_config(cfg)
        env = os.environ.copy()
        extra = [KATAGO_DIR]
        if os.environ.get("CUDA_PATH"):
            extra.append(os.path.join(os.environ["CUDA_PATH"], "bin"))
        env["PATH"] = ";".join(extra) + ";" + env.get("PATH", "")
        cmd = [KATAGO_EXE, "analysis", "-config", cfg, "-model", KATAGO_MODEL]
        if use_human:
            cmd += ["-human-model", HUMAN_MODEL]
        self.err = open(os.path.join(KATAGO_DIR, "katago_stderr.log"), "w", encoding="utf-8", errors="replace")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err,
                                  cwd=KATAGO_DIR, env=env, bufsize=1 << 20)
        self.out = queue.Queue()
        self.t = threading.Thread(target=self._reader, daemon=True)
        self.t.start()

    def _reader(self):
        for line in self.p.stdout:
            self.out.put(line)
        self.out.put(None)

    def send(self, q):
        self.p.stdin.write(json.dumps(q, separators=(",", ":")).encode() + b"\n")
        self.p.stdin.flush()

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=30)
        except Exception:
            self.p.kill()
        self.err.close()


def _policy_stats(pol, mv_idx):
    p = np.asarray(pol, np.float32)
    legal = p >= 0
    pl = np.where(legal, p, 0)
    s = pl.sum()
    if s > 0:
        pl = pl / s
    pp = pl[mv_idx] if mv_idx >= 0 else 0.0
    rank = int((pl > pp).sum()) if mv_idx >= 0 else 361
    nz = pl[pl > 1e-9]
    ent = float(-(nz * np.log(nz)).sum())
    return float(pp), float(pl.max()), rank, ent


def run_analysis(sgf_list, out_dir, tag, profiles=None, log=print, turns_fn=None, with_main=True):
    """sgf_list: list[str]；profiles: None 或 human SL profile 名稱 list（例如 ["rank_10k","rank_1d"]）。
    每 KG_CHUNK 盤存一個 out_dir/kg_{tag}_{chunk}.npz；已存在的 chunk 會跳過（續跑）。
    turns_fn(moves, g) → 要分析的 turn list（None = 全部）；with_main=False 時只跑 human SL。"""
    os.makedirs(out_dir, exist_ok=True)
    profiles = profiles or []
    use_human = len(profiles) > 0
    n_games = len(sgf_list)
    chunks = [(c, list(range(c * KG_CHUNK, min(n_games, (c + 1) * KG_CHUNK))))
              for c in range((n_games + KG_CHUNK - 1) // KG_CHUNK)]
    todo = [(c, idx) for c, idx in chunks if not os.path.exists(os.path.join(out_dir, f"kg_{tag}_{c:04d}.npz"))]
    if not todo:
        log(f"[{tag}] 全部 {len(chunks)} 批已完成")
        return
    kg = None
    t0 = time.time()
    done_pos = 0
    n_err = [0]
    retried = set()
    try:
        for ci, (c, idx) in enumerate(todo):
            # 每 4 批重開一次 KataGo（長時間連跑速度會逐漸變慢）
            if kg is None or ci % 4 == 0:
                if kg is not None:
                    kg.close()
                kg = KataGo(use_human=use_human)
            parsed = {}
            res = {}
            pending = {}          # qid -> 剩餘 turn 數
            send_list = []
            for g in idx:
                mv, hd = parse_sgf_moves(sgf_list[g])
                n = len(mv)
                mvidx = np.array([y * 19 + x if x >= 0 else 361 for _, x, y in mv] + [-1], np.int32)
                parsed[g] = (mv, hd, mvidx)
                res[g] = dict(wr=np.full(n + 1, np.nan, np.float32), sl=np.full(n + 1, np.nan, np.float32),
                              pp=np.full(n + 1, np.nan, np.float32), pmax=np.full(n + 1, np.nan, np.float32),
                              prank=np.full(n + 1, -1, np.int16), pent=np.full(n + 1, np.nan, np.float32),
                              hpp=np.full((n + 1, len(profiles)), np.nan, np.float32))
                tl = None if turns_fn is None else list(turns_fn(mv, g))
                parsed[g] = (mv, hd, mvidx, tl)
                if with_main:
                    send_list.append((f"{g}|m", g, None, -1))
                for k, pr in enumerate(profiles):
                    send_list.append((f"{g}|h{k}", g, pr, k))
            si = 0
            inflight = 0
            while si < len(send_list) or pending:
                while si < len(send_list) and inflight < KG_INFLIGHT:
                    qid, g, pr, k = send_list[si]
                    mv, hd, _, tl = parsed[g]
                    if tl is not None and len(tl) == 0:
                        si += 1
                        continue
                    kg.send(build_query(qid, mv, hd, pr, turns=tl))
                    pending[qid] = (len(mv) + 1) if tl is None else len(tl)
                    inflight += 1
                    si += 1
                line = kg.out.get(timeout=600)
                if line is None:
                    raise RuntimeError("KataGo 結束了，請看 katago_stderr.log")
                r = _loads(line)
                if "error" in r:
                    qid = r.get("id")
                    gq = int(qid.split("|")[0]) if qid else -1
                    if qid in pending and qid not in retried and parsed[gq][1] >= 2:
                        # 讓子棋若出現非法手，多半是讓子石位置不是標準星位 → 改用無讓子石重送
                        retried.add(qid)
                        mv_, hd_, _, tl_ = parsed[gq]
                        kk = qid.split("|")[1]
                        pr_ = None if kk == "m" else profiles[int(kk[1:])]
                        kg.send(build_query(qid, mv_, hd_, pr_, use_handi=False, turns=tl_))
                        continue
                    if qid in pending:          # 該盤違規（例如非法著手）：整盤留 NaN，繼續
                        n_err[0] += 1
                        if n_err[0] <= 5:
                            log(f"[{tag}] KataGo 拒絕 {qid}: {str(r.get('error'))[:200]}")
                        del pending[qid]
                        inflight -= 1
                        continue
                    raise RuntimeError("KataGo 錯誤: " + str(r)[:500])
                if "warning" in r and "turnNumber" not in r:
                    continue
                qid = r["id"]
                gs, kind = qid.split("|")
                g = int(gs)
                t = r["turnNumber"]
                mvidx = parsed[g][2]
                R = res[g]
                if kind == "m":
                    ri = r["rootInfo"]
                    R["wr"][t] = ri["winrate"]
                    R["sl"][t] = ri["scoreLead"]
                    pp, pmx, rk, ent = _policy_stats(r["policy"], int(mvidx[t]))
                    R["pp"][t] = pp
                    R["pmax"][t] = pmx
                    R["prank"][t] = rk
                    R["pent"][t] = ent
                else:
                    k = int(kind[1:])
                    hp = r.get("humanPolicy")
                    if hp is not None and mvidx[t] >= 0:
                        p = np.asarray(hp, np.float32)
                        p = np.where(p >= 0, p, 0)
                        R["hpp"][t, k] = p[mvidx[t]] / max(p.sum(), 1e-9)
                done_pos += 1
                pending[qid] -= 1
                if pending[qid] == 0:
                    del pending[qid]
                    inflight -= 1
            # 存檔
            lens = np.array([len(parsed[g][0]) + 1 for g in idx], np.int64)
            offs = np.concatenate([[0], np.cumsum(lens)])
            pack = {k: np.concatenate([res[g][k] for g in idx]) for k in ("wr", "sl", "pp", "pmax", "prank", "pent", "hpp")}
            np.savez(os.path.join(out_dir, f"kg_{tag}_{c:04d}.npz"), game_idx=np.array(idx), offs=offs,
                     hd=np.array([parsed[g][1] for g in idx], np.int8),
                     profiles=np.array(profiles if profiles else [""]), **pack)
            el = time.time() - t0
            log(f"[{tag}] 批 {c + 1}/{len(chunks)} 完成  累計 {done_pos:,} 次評估  {done_pos / el:,.0f}/秒  {el / 60:.1f} 分")
    finally:
        if kg is not None:
            kg.close()


def load_analysis(out_dir, tag):
    """讀回所有 chunk → dict（依 game_idx 排序後串接）"""
    import glob
    fs = sorted(glob.glob(os.path.join(out_dir, f"kg_{tag}_*.npz")))
    parts = [dict(np.load(f, allow_pickle=False)) for f in fs]
    return parts
