# =============================================================================
# AI CUP 2026 圍棋棋力預測 — 分支 B Phase 2 端到端改善總控管線
# 檔案路徑：D:\圍棋\run_all.py   建立日期：2026-11-20
# 設計目標（針對 B140 公榜 0.7224 / 本地 OOF 0.7317 之深度突破）：
#   Stage 0 : 自動部署純英文 KataGo 執行目錄 + SGF/GTP 座標方向與 profile 靈敏度自我驗證
#   Stage 1 : Pilot 3A (Fold-0 3,000 盤) 密集段位補洞 HumanSL (2k/1k/1d/2d/3d/5d, 全程含官子 + 困難手)
#             嚴格兩階段低維 OOF 關卡驗證 + 自動決定最佳精簡 PROD_PROFILES
#   Stage 2A: 可斷點續跑全量密集 HumanSL 抽取 (Test 10,000 盤 + Train HD<=1 189,493 盤)
#   Stage 2B: 全 1,000,000 盤 Mega-Model (v1 129 + v3.0 NN 55, 嚴格對齊 cvf 玩家 5 折零洩漏)
#   Stage 3A: B220 — 融合密集 HumanSL (+ 主線 fthall 若存在) + 非線性逐盤 GPU CatBoost + 貝氏/BT v2
#   Stage 3B: B230 — 6 架構 × 3 種子 = 18 模型異質 GPU MIL (段位均衡採樣 + 賽制對齊混合損失)
#   Stage 3C: B240 — 5 家族題目級 GBDT (4 GPU CatBoost + Sklearn HistGBDT, 含官子/困難手/分段統計)
#   Stage 3D: B250 — 嚴格 5 折 Meta-Stacking + 1D 先驗偏差校正 + 自動核對與輸出最終 CSV
# 注意事項：
#   - 嚴格唯讀 D:\圍棋\Claude\ 與 D:\圍棋\ChatGPT\，所有快取/日誌/產出均寫入 D:\圍棋\分支B\
#   - 全程單一指令直跑到底、分片斷點續跑、自動回收 GPU VRAM、完整保護不中斷
# =============================================================================

# ============================== 全域路徑與參數區 ==============================
VERSION              = "B-v2.5.0-all"
PG_V30               = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\pergame_v10.3.0.npz"
PG_V31               = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\v31\pergame_v10.3.0.npz"
PG_V40               = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\v40\pergame_v10.3.0.npz"
MILE_NPZ             = r"D:\圍棋\Claude\棋力預測\程式\work_v10.3\test_probs_v10.3.4.npz"
FTH_TRAIN            = r"D:\圍棋\Claude\棋力預測\程式\work_v9.1.0\fth_train.npz"
FTHALL_TRAIN         = r"D:\圍棋\Claude\棋力預測\程式\work_v10.6\fthall_train.npz"
FTHALL_TEST          = r"D:\圍棋\Claude\棋力預測\程式\work_v10.6\fthall_test.npz"
V1_ALL_NPZ           = r"D:\圍棋\Claude\棋力預測\程式\work_v1.1.1\train_features.npz"
V30_NN_DIR           = r"D:\圍棋\Claude\棋力預測\程式\work_v3.0.0"
TRAIN_DIR            = r"D:\圍棋\Data_set\棋力預測\train"
TEST_DIR             = r"D:\圍棋\Data_set\棋力預測\test"
KATAGO_SRC_ENGINE    = r"D:\圍棋\ChatGPT\棋力預測\程式\artifacts_v5.0.0-alpha.1\external\engine"
KATAGO_SRC_HUMAN     = r"D:\圍棋\ChatGPT\棋力預測\程式\artifacts_v5.0.0-alpha.1\external\b18c384nbt-humanv0.bin.gz"
KATAGO_STAGE_DIR     = r"C:\Temp\katago_branchB"

WORK_DIR             = r"D:\圍棋\分支B\work"
SUBMIT_DIR           = r"D:\圍棋\分支B\summit"
PILOT_IDX_PATH       = r"D:\圍棋\分支B\work\pilot3k_fold0_idx.npz"
PILOT_DHS_PATH       = r"D:\圍棋\分支B\work\pilot3k_dense_hs_v220.npz"
DHS_SHARD_DIR        = r"D:\圍棋\分支B\work\dense_hs_shards"
DHS_MERGED_PATH      = r"D:\圍棋\分支B\work\dense_hs_B220.npz"
MEGA_NPZ_PATH        = r"D:\圍棋\分支B\work\mega1m_B225.npz"
PG_B110              = r"D:\圍棋\分支B\work\pergame_oof_B110.npz"
BAYES_B110           = r"D:\圍棋\分支B\work\bayes_B110.npz"
B121_NPZ             = r"D:\圍棋\分支B\work\milB_B121.npz"
B130_NPZ             = r"D:\圍棋\分支B\work\catB_B130.npz"
B140_NPZ             = r"D:\圍棋\分支B\work\branchB_B140.npz"

PG_B220              = r"D:\圍棋\分支B\work\pergame_oof_B220.npz"
BAYES_B220           = r"D:\圍棋\分支B\work\bayes_B220.npz"
MIL_PARTS_B230       = r"D:\圍棋\分支B\work\milB_B230_parts"
B230_NPZ             = r"D:\圍棋\分支B\work\milB_B230.npz"
MIL_PARTS_B235       = r"D:\圍棋\分支B\work\milB_B235_parts"
B235_NPZ             = r"D:\圍棋\分支B\work\milB_B235.npz"
B240_NPZ             = r"D:\圍棋\分支B\work\catB_B240.npz"
B250_NPZ             = r"D:\圍棋\分支B\work\branchB_B250.npz"
SUMMARY_TXT          = r"D:\圍棋\分支B\work\run_all_summary.txt"

PILOT_PROFILES       = ["rank_2k", "rank_1k", "rank_1d", "rank_2d", "rank_3d", "rank_5d"]
SUBSET4_PROFILES     = ["rank_2k", "rank_1d", "rank_3d", "rank_5d"]
PILOT_MOVES_PER_SIDE = 16
PROD_MAX_HOURS       = 5.2
KG_THREADS           = 128
KG_BATCH             = 128
KG_NN_THREADS        = 2
KG_MAX_INFLIGHT      = 128
SEED                 = 20261120
# ============================================================================

import os, re, gc, sys, glob, time, json, math, queue, shutil, hashlib, datetime, warnings, threading, subprocess
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.optimize import minimize_scalar, minimize
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(SUBMIT_DIR, exist_ok=True)
os.makedirs(DHS_SHARD_DIR, exist_ok=True)
os.makedirs(MIL_PARTS_B230, exist_ok=True)
os.makedirs(MIL_PARTS_B235, exist_ok=True)
os.makedirs(KATAGO_STAGE_DIR, exist_ok=True)

LOG_PATH = os.path.join(WORK_DIR, "run_all.log")
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
RANK_TO_IDX = {r: i for i, r in enumerate(RANKS)}
NR = len(RANKS)
E1 = 1.0 / math.e
NS = (5, 10, 15, 20)
GTP_COLS = "ABCDEFGHJKLMNOPQRST"
T0 = time.time()


def log(*a):
    msg = f"[{time.strftime('%H:%M:%S')} {time.time() - T0:7.1f}s] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")
    except Exception:
        pass


def load_npz_dict(path):
    with open(path, "rb") as fh:
        z = np.load(fh, allow_pickle=True)
        return {k: z[k] for k in z.files}


def safe_savez(path, **kwargs):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, **kwargs)
    os.replace(tmp, path)


def pick(P):
    S = P.copy()
    S[:, 1:] += P[:, :-1] * E1
    S[:, :-1] += P[:, 1:] * E1
    return S.argmax(1)


def score_arr(pr, y):
    d = np.abs(pr - y)
    return np.where(d == 0, 1.0, np.where(d == 1, E1, 0.0))


def eval_probs(P, y, n, hd2_mask=None, label=""):
    pr = pick(P)
    sc = score_arr(pr, y)
    byn = {k: round(float(sc[n == k].mean()), 4) for k in NS}
    eq4 = float(np.mean(list(byn.values())))
    nll = float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-7, 1.0)).mean())
    if hd2_mask is not None:
        m01 = ~hd2_mask
        eq4_01 = float(np.mean([sc[m01 & (n == k)].mean() for k in NS]))
        macro_01 = float(np.mean([np.mean([sc[m01 & (y == r) & (n == k)].mean() for k in NS]) for r in range(NR)]))
    else:
        eq4_01 = eq4
        macro_01 = float(np.mean([np.mean([sc[(y == r) & (n == k)].mean() for k in NS]) for r in range(NR)]))
    log(f"  [{label:26s}] eq4={eq4:.4f} (HD<=1={eq4_01:.4f}, Macro={macro_01:.4f}) {byn} NLL={nll:.4f}")
    return dict(eq4=eq4, eq4_01=eq4_01, macro_01=macro_01, byn=byn, nll=nll)


def fit_norm(X):
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
    sc = np.where(np.isfinite(q3 - q1) & ((q3 - q1) > 1e-6), q3 - q1, np.nanstd(X, axis=0) + 1e-6)
    sc = np.where(np.isfinite(sc) & (sc > 1e-6), sc, 1.0)
    return med.astype(np.float32), sc.astype(np.float32)


def apply_norm(X, med, sc, clip=6.0):
    Z = (X - med) / sc
    return np.clip(np.nan_to_num(Z, nan=0.0, posinf=clip, neginf=-clip), -clip, clip).astype(np.float32)


def softmax_probs_from_lp(lp):
    z = lp - lp.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    return p.astype(np.float32)


def prob_to_centered_lp(P):
    lp = np.log(np.clip(P, 1e-6, 1.0))
    return (lp - lp.mean(axis=1, keepdims=True)).astype(np.float32)


def temper(P, T):
    Q = np.power(np.clip(P, 1e-9, 1.0), 1.0 / T)
    return (Q / Q.sum(axis=1, keepdims=True)).astype(np.float32)


def expected_from_lp(lp):
    p = softmax_probs_from_lp(lp)
    return (p * np.arange(NR)[None, :]).sum(1).astype(np.float32)


def build_question_bayes_features(flat_idx, off_idx, n_q, cvf_q, hd_g, wr_g, sl_g, isb_g,
                                  lp_own_g, lp_opp_g, lp_jnt_g,
                                  cb_own_g, cb_opp_g, cb_jnt_g,
                                  fit_stats=None, fit_mask=None):
    """對每一題抽取穩健題目彙整特徵與 log-prob sum 向量。"""
    s_own = expected_from_lp(lp_own_g)
    s_opp = expected_from_lp(lp_opp_g)
    s_jnt = expected_from_lp(lp_jnt_g)
    s_cb_o = expected_from_lp(cb_own_g)
    s_cb_p = expected_from_lp(cb_opp_g)
    s_cb_j = expected_from_lp(cb_jnt_g)

    s_cb_p_corr = s_cb_p.copy()
    m1 = hd_g == 1
    s_cb_p_corr[m1] += np.where(isb_g[m1] == 1, -0.65, +0.65)
    wr_safe = np.where(np.isfinite(wr_g), wr_g, 0.5)
    s_bt_cb = s_cb_p_corr + 0.55 * (wr_safe - 0.5)
    s_bt_lr = s_opp + np.where(m1, np.where(isb_g == 1, -0.65, +0.65), 0.0) + 0.55 * (wr_safe - 0.5)

    n_feats = 10 + 10 + 10 + 10 + 10 + 10 + 18
    out = np.zeros((n_q, n_feats), dtype=np.float32)

    for qi in range(n_q):
        sl = flat_idx[off_idx[qi]:off_idx[qi + 1]]
        m01_q = hd_g[sl] <= 1
        use = sl[m01_q] if m01_q.any() else sl
        n_all = len(sl)
        n_u = len(use)

        lo_m = lp_own_g[use].mean(axis=0)
        lp_m = lp_opp_g[use].mean(axis=0)
        lj_m = lp_jnt_g[use].mean(axis=0)
        cbo_m = cb_own_g[use].mean(axis=0)
        cbp_m = cb_opp_g[use].mean(axis=0)
        cbj_m = cb_jnt_g[use].mean(axis=0)

        hd1_rate = float((hd_g[sl] == 1).mean())
        hd2_rate = float((hd_g[sl] >= 2).mean())
        wr_m = float(wr_safe[use].mean())
        isb_m = float(isb_g[use].mean())

        stats = np.asarray([
            float(s_own[use].mean()), float(s_own[use].std()),
            float(s_opp[use].mean()), float(s_opp[use].std()),
            float(s_jnt[use].mean()), float(s_jnt[use].std()),
            float(s_cb_o[use].mean()), float(s_cb_o[use].std()),
            float(s_cb_p[use].mean()), float(s_cb_p[use].std()),
            float(s_cb_j[use].mean()), float(s_cb_j[use].std()),
            float(s_bt_cb[use].mean()), float(s_bt_lr[use].mean()),
            hd1_rate, hd2_rate, wr_m, float(n_all),
        ], dtype=np.float32)
        scale_n = math.sqrt(max(n_u, 1))
        out[qi] = np.concatenate([
            lo_m * scale_n, lp_m * scale_n, lj_m * scale_n,
            cbo_m * scale_n, cbp_m * scale_n, cbj_m * scale_n,
            stats,
        ])
    return out


# =============================================================================
# Stage 0: KataGo 英文暫存路徑部署 + 強健非同步引擎 + SGF 解析
# =============================================================================
log("=" * 76)
log(f"===== {VERSION} 端到端改善管線啟動 =====")
log(f"GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} | Torch={torch.__version__}")

RE_AB = re.compile(r"AB((?:\[[a-zA-Z]{2}\])+)")
RE_AW = re.compile(r"AW((?:\[[a-zA-Z]{2}\])+)")
RE_PT = re.compile(r"\[([a-zA-Z]{2})\]")
RE_MV = re.compile(r";([BW])\[([a-zA-Z]*)\]")
RE_HD = re.compile(r"HD\[(\d+)\]")


def parse_sgf_for_katago(sgf_str):
    m_hd = RE_HD.search(sgf_str[:64])
    hd = int(m_hd.group(1)) if m_hd else 0
    init_stones = []
    head = sgf_str.split(";B[", 1)[0].split(";W[", 1)[0]
    for regex, col in [(RE_AB, "B"), (RE_AW, "W")]:
        for grp in regex.findall(head):
            for pt in RE_PT.findall(grp):
                x = ord(pt[0].lower()) - 97
                y = ord(pt[1].lower()) - 97
                if 0 <= x < 19 and 0 <= y < 19:
                    init_stones.append((col, x, y))
    moves = []
    for c_ch, coord in RE_MV.findall(sgf_str):
        if len(coord) == 2:
            x = ord(coord[0].lower()) - 97
            y = ord(coord[1].lower()) - 97
            if 0 <= x < 19 and 0 <= y < 19:
                moves.append((c_ch, x, y))
            else:
                moves.append((c_ch, -1, -1))
        else:
            moves.append((c_ch, -1, -1))
    return moves, init_stones, hd


def gtp_coord(x, y):
    return GTP_COLS[x] + str(19 - y) if (0 <= x < 19 and 0 <= y < 19) else "pass"


def stage_katago_files():
    os.makedirs(os.path.join(KATAGO_STAGE_DIR, "analysis_logs"), exist_ok=True)
    for src_fn in glob.glob(os.path.join(KATAGO_SRC_ENGINE, "*")):
        if os.path.isfile(src_fn):
            dst_fn = os.path.join(KATAGO_STAGE_DIR, os.path.basename(src_fn))
            if (not os.path.exists(dst_fn)) or (os.path.getsize(dst_fn) != os.path.getsize(src_fn)):
                shutil.copy2(src_fn, dst_fn)
    dst_model = os.path.join(KATAGO_STAGE_DIR, os.path.basename(KATAGO_SRC_HUMAN))
    if (not os.path.exists(dst_model)) or (os.path.getsize(dst_model) != os.path.getsize(KATAGO_SRC_HUMAN)):
        log(f"部署 HumanSL 模型至 {dst_model}...")
        shutil.copy2(KATAGO_SRC_HUMAN, dst_model)

    cfg_path = os.path.join(KATAGO_STAGE_DIR, "analysis_branchB.cfg")
    cfg_txt = f"""logDir = analysis_logs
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
nnCacheSizePowerOfTwo = 20
nnMutexPoolSizePowerOfTwo = 16
numNNServerThreadsPerModel = {KG_NN_THREADS}
rootNumSymmetriesToSample = 1
nnRandomize = false
nnDefaultSymmetry = 0
"""
    with open(cfg_path, "w", encoding="ascii") as fh:
        fh.write(cfg_txt)
    return os.path.join(KATAGO_STAGE_DIR, "katago.exe"), cfg_path, dst_model


class KataGoHumanEngine:
    def __init__(self, exe_path, cfg_path, model_path):
        self.exe_path = exe_path
        self.cfg_path = cfg_path
        self.model_path = model_path
        self.proc = None
        self.lock = threading.Lock()
        self.pending = {}
        self.stderr_tail = []
        self._stop = False
        self._start_proc()

    def _start_proc(self):
        env = os.environ.copy()
        extra = [KATAGO_STAGE_DIR]
        if os.environ.get("CUDA_PATH"):
            extra.append(os.path.join(os.environ["CUDA_PATH"], "bin"))
        env["PATH"] = ";".join(extra) + ";" + env.get("PATH", "")
        cmd = [self.exe_path, "analysis", "-config", self.cfg_path, "-model", self.model_path]
        self._stop = False
        self.proc = subprocess.Popen(
            cmd, cwd=KATAGO_STAGE_DIR, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        self.t_out = threading.Thread(target=self._read_stdout, daemon=True)
        self.t_err = threading.Thread(target=self._read_stderr, daemon=True)
        self.t_out.start()
        self.t_err.start()

    def _read_stderr(self):
        try:
            for line in self.proc.stderr:
                if self._stop:
                    break
                s = line.strip()
                if s:
                    self.stderr_tail.append(s)
                    if len(self.stderr_tail) > 40:
                        self.stderr_tail.pop(0)
        except Exception:
            pass

    def _read_stdout(self):
        try:
            for line in self.proc.stdout:
                if self._stop:
                    break
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except Exception:
                    continue
                qid = obj.get("id")
                if qid is None:
                    continue
                with self.lock:
                    slot = self.pending.get(qid)
                    if slot is None:
                        continue
                    if "error" in obj:
                        slot["error"] = obj.get("error")
                        slot["turns_left"].clear()
                        slot["event"].set()
                    elif "turnNumber" in obj:
                        tn = int(obj["turnNumber"])
                        if not obj.get("noResult", False):
                            pol = obj.get("policy")
                            if pol is not None:
                                slot["pols"][tn] = np.asarray(pol, dtype=np.float32)
                        slot["turns_left"].discard(tn)
                        if not slot["turns_left"]:
                            slot["event"].set()
        except Exception:
            pass
        finally:
            with self.lock:
                for slot in self.pending.values():
                    if slot["error"] is None and slot["turns_left"]:
                        slot["error"] = "stdout_eof"
                    slot["event"].set()

    def restart(self):
        self.close()
        time.sleep(1.0)
        self._start_proc()

    def query_batch(self, queries, timeout_sec=180.0):
        """發送一組查詢 [(qid, payload, turns_list)]，回傳 {qid: {turn: policy_np32}}。"""
        out = {}
        if not queries:
            return out
        for attempt in range(4):
            try:
                slots = {}
                with self.lock:
                    for qid, payload, tlist in queries:
                        ev = threading.Event()
                        slots[qid] = {
                            "turns_left": set(int(t) for t in tlist),
                            "pols": {},
                            "error": None,
                            "event": ev,
                        }
                        self.pending[qid] = slots[qid]

                buf = "".join(json.dumps(payload, separators=(",", ":")) + "\n" for _, payload, _ in queries)
                self.proc.stdin.write(buf)
                self.proc.stdin.flush()

                deadline = time.time() + timeout_sec
                for qid, _, _ in queries:
                    rem = max(0.5, deadline - time.time())
                    ok = slots[qid]["event"].wait(timeout=rem)
                    if not ok:
                        raise TimeoutError(f"KataGo query timeout on {qid}")
                    out[qid] = slots[qid]["pols"]

                with self.lock:
                    for qid, _, _ in queries:
                        self.pending.pop(qid, None)
                return out
            except Exception as exc:
                log(f"  [KataGo 警告] batch 異常 (attempt {attempt+1}/4): {str(exc)[:180]} | tail={self.stderr_tail[-3:]}")
                with self.lock:
                    for qid, _, _ in queries:
                        self.pending.pop(qid, None)
                self.restart()
                out = {}
        raise RuntimeError("KataGoHumanEngine 連續 4 次失敗")

    def close(self):
        self._stop = True
        if self.proc is not None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
            except Exception:
                pass
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None


def select_stratified_turns(moves, own_color, k_per_side):
    """確定性抽取每個己方/敵方子集合中分散於全場 (含官子 >=150) 的非 pass 手索引。"""
    own_cands = [t for t, (c, x, y) in enumerate(moves) if c == own_color and x >= 0 and t >= 10]
    opp_cands = [t for t, (c, x, y) in enumerate(moves) if c != own_color and x >= 0 and t >= 10]
    if len(own_cands) < k_per_side:
        own_cands = [t for t, (c, x, y) in enumerate(moves) if c == own_color and x >= 0 and t >= 4]
    if len(opp_cands) < k_per_side:
        opp_cands = [t for t, (c, x, y) in enumerate(moves) if c != own_color and x >= 0 and t >= 4]

    def pick_k(cands, k):
        if len(cands) <= k:
            return cands
        idx = np.unique(np.round(np.linspace(0, len(cands) - 1, k)).astype(int))
        return [cands[i] for i in idx]

    sel_own = pick_k(own_cands, k_per_side)
    sel_opp = pick_k(opp_cands, k_per_side)
    return sel_own, sel_opp


def build_katago_payload(qid, moves, init_stones, hd, turns, profile):
    q = {
        "id": qid,
        "moves": [[c, gtp_coord(x, y)] for c, x, y in moves],
        "rules": {
            "ko": "SIMPLE", "scoring": "AREA", "tax": "NONE", "suicide": True,
            "hasButton": False, "whiteHandicapBonus": "0", "friendlyPassOk": True,
        },
        "komi": 7.5 if hd == 0 else 0.5,
        "boardXSize": 19,
        "boardYSize": 19,
        "analyzeTurns": [int(t) for t in turns],
        "maxVisits": 1,
        "includePolicy": True,
        "overrideSettings": {"humanSLProfile": profile},
    }
    if init_stones:
        q["initialStones"] = [[c, gtp_coord(x, y)] for c, x, y in init_stones]
    return q


def run_katago_chunk_profiles(engine, parsed_items, profiles, pol_flip=False):
    """
    parsed_items: list of (key_idx, moves, init_stones, hd, own_color, sel_own, sel_opp)
    回傳 dict[key_idx] = (pol_stats_own[n_own, n_prof, 5], plies_own, pol_stats_opp[n_opp, n_prof, 5], plies_opp)
    其中 5 維為 [logp, pmax_logp_gap, top1, top3, ent]
    """
    queries = []
    meta_q = {}
    for key_idx, moves, init_stones, hd, own_c, sel_own, sel_opp in parsed_items:
        all_turns = sorted(set(sel_own) | set(sel_opp))
        if not all_turns:
            continue
        for p_i, prof in enumerate(profiles):
            qid = f"g{key_idx}_p{p_i}"
            payload = build_katago_payload(qid, moves, init_stones, hd, all_turns, prof)
            queries.append((qid, payload, all_turns))
            meta_q[qid] = (key_idx, p_i)

    raw_pols = {}
    for s in range(0, len(queries), KG_MAX_INFLIGHT):
        sub_q = queries[s:s + KG_MAX_INFLIGHT]
        res_sub = engine.query_batch(sub_q, timeout_sec=180.0)
        raw_pols.update(res_sub)

    out = {}
    n_p = len(profiles)
    for key_idx, moves, init_stones, hd, own_c, sel_own, sel_opp in parsed_items:
        arr_own = np.full((len(sel_own), n_p, 5), np.nan, dtype=np.float32)
        arr_opp = np.full((len(sel_opp), n_p, 5), np.nan, dtype=np.float32)
        for p_i in range(n_p):
            qid = f"g{key_idx}_p{p_i}"
            pmap = raw_pols.get(qid, {})
            for ti, t in enumerate(sel_own):
                pol = pmap.get(t)
                if pol is not None and len(pol) >= 361:
                    _, x, y = moves[t]
                    act = 361 if x < 0 else (((18 - y) * 19 + x) if pol_flip else (y * 19 + x))
                    arr_own[ti, p_i] = extract_policy_5stats(pol, act)
            for ti, t in enumerate(sel_opp):
                pol = pmap.get(t)
                if pol is not None and len(pol) >= 361:
                    _, x, y = moves[t]
                    act = 361 if x < 0 else (((18 - y) * 19 + x) if pol_flip else (y * 19 + x))
                    arr_opp[ti, p_i] = extract_policy_5stats(pol, act)
        out[key_idx] = (
            arr_own, np.asarray(sel_own, dtype=np.int32),
            arr_opp, np.asarray(sel_opp, dtype=np.int32),
        )
    return out


def extract_policy_5stats(pol, act):
    # KataGo 非法點 policy 為 -1.0，須嚴格過濾 valid > 0
    valid = pol > 0.0
    if not valid.any():
        return -15.0, 15.0, 0.0, 0.0, 3.0
    p_act = float(pol[act]) if (0 <= act < len(pol) and pol[act] > 0.0) else 1e-7
    logp = math.log(max(p_act, 1e-7))
    p_pos = pol[valid]
    pmax = float(p_pos.max())
    gap = math.log(max(pmax, 1e-7)) - logp
    argmax_idx = int(np.argmax(pol))
    top1 = 1.0 if argmax_idx == act else 0.0
    top3 = 1.0 if int((p_pos > p_act).sum()) < 3 else 0.0
    ent = -float((p_pos * np.log(np.maximum(p_pos, 1e-12))).sum())
    return logp, gap, top1, top3, ent


def aggregate_dhs_game(arr_own, pl_own, arr_opp, pl_opp, profiles):
    """由單盤 (n_mv, n_prof, 5) 彙整 Own / Opp / Diff 對稱特徵向量。"""
    n_p = len(profiles)

    def agg_side(arr, plies):
        # 若無有效手或全 NaN，給出穩健安全常數
        valid_mv = (~np.isnan(arr[:, :, 0])).all(axis=1) if len(arr) > 0 else np.zeros(0, dtype=bool)
        if not valid_mv.any():
            # 特徵維度: n_p*4 + (n_p-1) + 4 + 3*3 + 3 + 1 = 5*n_p + 16
            return np.zeros(5 * n_p + 16, dtype=np.float32)
        A = arr[valid_mv]
        pl = plies[valid_mv]
        lp = A[:, :, 0]        # (M, P)
        gap = A[:, :, 1]
        t1 = A[:, :, 2]
        t3 = A[:, :, 3]
        ent = A[:, :, 4]

        lp_mean = lp.mean(axis=0)
        lp_rel = lp - lp.mean(axis=1, keepdims=True)
        lp_rel_mean = lp_rel.mean(axis=0)
        t1_mean = t1.mean(axis=0)
        gap_mean = gap.mean(axis=0)
        adj_diff = lp_mean[1:] - lp_mean[:-1]

        def soft_stats(lp_sub, temp):
            s = lp_sub.mean(axis=0) * len(lp_sub) / temp
            s = s - s.max()
            pr = np.exp(s)
            pr /= np.maximum(pr.sum(), 1e-9)
            ex = float((pr * np.arange(n_p)).sum())
            en = -float((pr * np.log(np.clip(pr, 1e-9, 1.0))).sum())
            return ex, en

        ex_t3, en_t3 = soft_stats(lp, 3.0)
        ex_t15, en_t15 = soft_stats(lp, 15.0)

        ph_feats = []
        for mph in [pl < 60, (pl >= 60) & (pl < 150), pl >= 150]:
            if mph.any():
                ex_ph, _ = soft_stats(lp[mph], 15.0)
                top_slope = float((lp[mph, -1] - lp[mph, 0]).mean())
                t1_ph = float(t1[mph].mean())
                ph_feats.extend([ex_ph, top_slope, t1_ph])
            else:
                ph_feats.extend([ex_t15, float((lp[:, -1] - lp[:, 0]).mean()), float(t1.mean())])

        # 高熵困難手 (排除理所當然的定式/打吃單行道)
        ent_mv = ent.mean(axis=1)
        hard_m = ent_mv >= np.median(ent_mv)
        if hard_m.any():
            hard_exp, _ = soft_stats(lp[hard_m], 15.0)
            hard_slope = float((lp[hard_m, -1] - lp[hard_m, 0]).mean())
            hard_t1 = float(t1[hard_m].mean())
        else:
            hard_exp, hard_slope, hard_t1 = ex_t15, float((lp[:, -1] - lp[:, 0]).mean()), float(t1.mean())

        cnt_log = math.log1p(len(A))
        return np.concatenate([
            lp_mean, lp_rel_mean, t1_mean, gap_mean, adj_diff,
            np.asarray([ex_t3, en_t3, ex_t15, en_t15, *ph_feats, hard_exp, hard_slope, hard_t1, cnt_log], dtype=np.float32),
        ]).astype(np.float32)

    fo = agg_side(arr_own, pl_own)
    fp = agg_side(arr_opp, pl_opp)
    # 關鍵差異索引 (exp / slope / hard / end / adj)
    off = 4 * n_p
    diff_idx = list(range(n_p, 2 * n_p)) + [off + (n_p - 1) + 2, off + (n_p - 1) + 4, off + (n_p - 1) + 7, off + (n_p - 1) + 10, off + (n_p - 1) + 13]
    fd = (fp[diff_idx] - fo[diff_idx]).astype(np.float32)
    return fo, fp, fd


def dhs_col_names(profiles):
    n_p = len(profiles)
    side = (
        [f"dhs_lp_{p}" for p in profiles]
        + [f"dhs_lprel_{p}" for p in profiles]
        + [f"dhs_t1_{p}" for p in profiles]
        + [f"dhs_gap_{p}" for p in profiles]
        + [f"dhs_adj_{profiles[i+1]}_m_{profiles[i]}" for i in range(n_p - 1)]
        + ["dhs_ex3", "dhs_en3", "dhs_ex15", "dhs_en15",
           "dhs_op_ex", "dhs_op_slope", "dhs_op_t1",
           "dhs_mid_ex", "dhs_mid_slope", "dhs_mid_t1",
           "dhs_end_ex", "dhs_end_slope", "dhs_end_t1",
           "dhs_hard_ex", "dhs_hard_slope", "dhs_hard_t1", "dhs_cnt"]
    )
    off = 4 * n_p
    diff_idx = list(range(n_p, 2 * n_p)) + [off + (n_p - 1) + 2, off + (n_p - 1) + 4, off + (n_p - 1) + 7, off + (n_p - 1) + 10, off + (n_p - 1) + 13]
    own_cols = [f"own_{c}" for c in side]
    opp_cols = [f"opp_{c}" for c in side]
    mat_cols = [f"dif_{side[i]}" for i in diff_idx]
    return own_cols, opp_cols, mat_cols


def build_dhs_subset_view(arr_dict, full_profiles, sub_profiles):
    """從 6-profile 快取直接切片驗證 4-profile 子集而無需重複呼叫 KataGo。"""
    p_idx = [full_profiles.index(p) for p in sub_profiles]
    n_g = len(arr_dict["own_arr"])
    own_l, opp_l, mat_l = [], [], []
    for g in range(n_g):
        fo, fp, fd = aggregate_dhs_game(
            arr_dict["own_arr"][g][:, p_idx, :], arr_dict["own_plies"][g],
            arr_dict["opp_arr"][g][:, p_idx, :], arr_dict["opp_plies"][g],
            sub_profiles,
        )
        own_l.append(fo); opp_l.append(fp); mat_l.append(fd)
    return np.vstack(own_l), np.vstack(opp_l), np.vstack(mat_l)


has_dhs = False
if os.path.exists(DHS_MERGED_PATH):
    log(f"偵測到既有 Stage 2A 全量密集 HumanSL 合併檔 {DHS_MERGED_PATH}，跳過 Stage 0/1/2A KataGo 啟動...")
    PROD_PROFILES = [str(x) for x in load_npz_dict(DHS_MERGED_PATH)["profiles"]]
    has_dhs = True
else:
    log("Stage 0: 部署 KataGo ASCII 工作區並執行 5 盤試點自我驗證...")
    KG_EXE, KG_CFG, KG_MOD = stage_katago_files()
    PZX = load_npz_dict(PILOT_IDX_PATH)
    p_sgf = PZX["sgf"].astype(str)
    p_col = PZX["color"].astype(str)
    pilot_y = PZX["y"].astype(np.int64)
    pilot_pg_idx = PZX["pg_idx"].astype(np.int64)
    pilot_fold = PZX["inner_fold"].astype(np.int64)
    N_PILOT = len(p_sgf)

    engine = KataGoHumanEngine(KG_EXE, KG_CFG, KG_MOD)
    POL_FLIP = False
    # 取跨低中高 5 盤做自我驗證
    diag5 = [0, 600, 1200, 1800, 2400]
    diag_profs = ["rank_10k", "rank_1d", "rank_6d"]
    t_diag = time.time()
    diag_parsed = []
    for g in diag5:
        mv, ini, hd = parse_sgf_for_katago(p_sgf[g])
        oc = p_col[g].strip().upper()
        so, sp = select_stratified_turns(mv, oc, 16)
        diag_parsed.append((g, mv, ini, hd, oc, so, sp))

    res_noflip = run_katago_chunk_profiles(engine, diag_parsed, diag_profs, pol_flip=False)
    res_flip   = run_katago_chunk_profiles(engine, diag_parsed, diag_profs, pol_flip=True)
    dt_diag = max(time.time() - t_diag, 1e-6) / 2.0  # 每次共跑 5*32*3 = 480 pos
    tot_pos_5 = sum(len(x[5]) + len(x[6]) for x in diag_parsed) * len(diag_profs)
    diag_tps = tot_pos_5 / dt_diag

    for flip_flag, rmap in [(False, res_noflip), (True, res_flip)]:
        t1s, lps = [], []
        prof_lps = [[] for _ in diag_profs]
        for g in diag5:
            ao = rmap[g][0]
            if len(ao) > 0:
                t1s.extend(ao[:, :, 2].reshape(-1).tolist())
                lps.extend(ao[:, :, 0].reshape(-1).tolist())
                for pi in range(len(diag_profs)):
                    prof_lps[pi].extend(ao[:, pi, 0].tolist())
        pm = [round(float(np.nanmean(x)), 4) for x in prof_lps]
        log(f"  KataGo 自我驗證 pol_flip={str(flip_flag):5s} | top1={np.nanmean(t1s):.4f} | mean_logp={np.nanmean(lps):.4f} | prof_means={pm}")
        if flip_flag is False:
            t1_noflip, ptp_noflip = float(np.nanmean(t1s)), float(np.ptp(pm))
        else:
            t1_flip, ptp_flip = float(np.nanmean(t1s)), float(np.ptp(pm))

    POL_FLIP = True if t1_flip > t1_noflip else False
    best_diag_t1 = max(t1_noflip, t1_flip)
    best_diag_ptp = ptp_flip if POL_FLIP else ptp_noflip
    log(f"Stage 0 驗證通過：選定 POL_FLIP={POL_FLIP} (top1={best_diag_t1:.4f}, profile ptp={best_diag_ptp:.4f}, 推估吞吐≈{diag_tps:.0f} pos/s)")
    assert best_diag_t1 > 0.35, f"KataGo policy top1 異常過低: {best_diag_t1:.4f}"
    assert best_diag_ptp > 0.01, f"KataGo humanSLProfile 無差異: {best_diag_ptp:.4f}"


    # =============================================================================
    # Stage 1: Pilot 3A — 3,000 盤 Fold-0 密集補洞 HumanSL (含 2-Stage OOF 關卡驗證)
    # =============================================================================
    log("\n" + "=" * 76)
    log(f"Stage 1: Pilot 3A — 密集段位 {PILOT_PROFILES} (每盤 {PILOT_MOVES_PER_SIDE} Own + {PILOT_MOVES_PER_SIDE} Opp)")

    if os.path.exists(PILOT_DHS_PATH):
        log(f"偵測到既有 Pilot 3A 快取 {PILOT_DHS_PATH}，直接載入...")
        p3_npz = load_npz_dict(PILOT_DHS_PATH)
        own_arr_p = p3_npz["own_arr"]
        own_pl_p  = p3_npz["own_plies"]
        opp_arr_p = p3_npz["opp_arr"]
        opp_pl_p  = p3_npz["opp_plies"]
        X_p3_own6 = p3_npz["X_own"]
        X_p3_opp6 = p3_npz["X_opp"]
        X_p3_mat6 = p3_npz["X_mat"]
        stage1_pos_sec = float(p3_npz["pos_sec"])
    else:
        own_arr_p = np.empty(N_PILOT, dtype=object)
        own_pl_p  = np.empty(N_PILOT, dtype=object)
        opp_arr_p = np.empty(N_PILOT, dtype=object)
        opp_pl_p  = np.empty(N_PILOT, dtype=object)
        X_p3_own6_l, X_p3_opp6_l, X_p3_mat6_l = [None] * N_PILOT, [None] * N_PILOT, [None] * N_PILOT

        tot_p3_evals = 0
        t_p3 = time.time()
        CHUNK_P3 = 96
        for s_g in range(0, N_PILOT, CHUNK_P3):
            e_g = min(N_PILOT, s_g + CHUNK_P3)
            items = []
            for g in range(s_g, e_g):
                mv, ini, hd = parse_sgf_for_katago(p_sgf[g])
                oc = p_col[g].strip().upper()
                so, sp = select_stratified_turns(mv, oc, PILOT_MOVES_PER_SIDE)
                items.append((g, mv, ini, hd, oc, so, sp))
                tot_p3_evals += (len(so) + len(sp)) * len(PILOT_PROFILES)
            res_map = run_katago_chunk_profiles(engine, items, PILOT_PROFILES, pol_flip=POL_FLIP)
            for g, ao, po, ap, pp in [(x[0], *res_map[x[0]]) for x in items]:
                own_arr_p[g] = ao; own_pl_p[g] = po
                opp_arr_p[g] = ap; opp_pl_p[g] = pp
                fo, fp, fd = aggregate_dhs_game(ao, po, ap, pp, PILOT_PROFILES)
                X_p3_own6_l[g] = fo; X_p3_opp6_l[g] = fp; X_p3_mat6_l[g] = fd
            if (e_g % (CHUNK_P3 * 5) == 0) or (e_g == N_PILOT):
                el = max(time.time() - t_p3, 1e-6)
                log(f"  Pilot 3A 進度 {e_g}/{N_PILOT} 盤 | 評估 {tot_p3_evals:,} 局面 | {el:.1f}s ({tot_p3_evals/el:.0f} pos/s)")

        stage1_pos_sec = tot_p3_evals / max(time.time() - t_p3, 1e-6)
        X_p3_own6 = np.vstack(X_p3_own6_l).astype(np.float32)
        X_p3_opp6 = np.vstack(X_p3_opp6_l).astype(np.float32)
        X_p3_mat6 = np.vstack(X_p3_mat6_l).astype(np.float32)
        safe_savez(
            PILOT_DHS_PATH,
            pg_idx=pilot_pg_idx, y=pilot_y, inner_fold=pilot_fold,
            profiles=np.array(PILOT_PROFILES),
            own_arr=own_arr_p, own_plies=own_pl_p, opp_arr=opp_arr_p, opp_plies=opp_pl_p,
            X_own=X_p3_own6, X_opp=X_p3_opp6, X_mat=X_p3_mat6,
            pos_sec=np.float64(stage1_pos_sec), pol_flip=np.bool_(POL_FLIP),
        )
        log(f"Pilot 3A 完成！實測吞吐 = {stage1_pos_sec:.0f} pos/sec，快取存至 {PILOT_DHS_PATH}")

    # 6-profile 與 4-profile 子集消融 + 嚴格兩階段低維 OOF 驗證
    X_p3_full6 = np.hstack([X_p3_own6, X_p3_opp6, X_p3_mat6]).astype(np.float32)
    raw_p3_dict = {"own_arr": own_arr_p, "own_plies": own_pl_p, "opp_arr": opp_arr_p, "opp_plies": opp_pl_p}
    X_p3_own4, X_p3_opp4, X_p3_mat4 = build_dhs_subset_view(raw_p3_dict, PILOT_PROFILES, SUBSET4_PROFILES)
    X_p3_full4 = np.hstack([X_p3_own4, X_p3_opp4, X_p3_mat4]).astype(np.float32)

    B110_pg = load_npz_dict(PG_B110)
    lp_b110_p3 = B110_pg["lp_jnt_oof"][pilot_pg_idx].astype(np.float32)


    def pilot_inner5_logreg(X, Cs=(0.03, 0.1, 0.3)):
        best = (-1.0, None, None, None)
        for C in Cs:
            P_oof = np.zeros((N_PILOT, NR), dtype=np.float32)
            for k in range(5):
                tr, va = (pilot_fold != k), (pilot_fold == k)
                med, sc = fit_norm(X[tr])
                clf = LogisticRegression(C=C, max_iter=220, tol=2e-3, solver="lbfgs")
                clf.fit(apply_norm(X[tr], med, sc), pilot_y[tr])
                P_oof[va] = clf.predict_proba(apply_norm(X[va], med, sc)).astype(np.float32)
            sc_all = float(score_arr(pick(P_oof), pilot_y).mean())
            m_mid = np.isin(pilot_y, [3, 4, 5, 6, 7])
            sc_mid = float(score_arr(pick(P_oof[m_mid]), pilot_y[m_mid]).mean())
            nll = float(-np.log(np.clip(P_oof[np.arange(N_PILOT), pilot_y], 1e-7, 1.0)).mean())
            if sc_all > best[0]:
                best = (sc_all, sc_mid, nll, P_oof)
        return best


    sc6, mid6, nll6, P6 = pilot_inner5_logreg(X_p3_full6)
    sc4, mid4, nll4, P4 = pilot_inner5_logreg(X_p3_full4)
    sc_b110, mid_b110, nll_b110, P_b110_cal = pilot_inner5_logreg(lp_b110_p3, Cs=(0.1, 0.3))
    sc_m6, mid_m6, nll_m6, _ = pilot_inner5_logreg(np.hstack([lp_b110_p3, prob_to_centered_lp(P6)]), Cs=(0.1, 0.3))
    sc_m4, mid_m4, nll_m4, _ = pilot_inner5_logreg(np.hstack([lp_b110_p3, prob_to_centered_lp(P4)]), Cs=(0.1, 0.3))

    log("\n--- [Pilot 3A 零洩漏 2-Stage OOF 驗證表 (N=3,000, A~4D 中堅段位聚焦)] ---")
    log(f"  Dense_HS 6-prof (111d) 單獨 : 1g={sc6:.4f} (A..4D={mid6:.4f}, NLL={nll6:.4f})")
    log(f"  Dense_HS 4-prof ( 79d) 單獨 : 1g={sc4:.4f} (A..4D={mid4:.4f}, NLL={nll4:.4f})")
    log(f"  B110_oof (150k trained)基準 : 1g={sc_b110:.4f} (A..4D={mid_b110:.4f}, NLL={nll_b110:.4f})")
    log(f"  B110_oof + Dense_HS 6-prof  : 1g={sc_m6:.4f} ({sc_m6-sc_b110:+.4f}, A..4D={mid_m6-mid_b110:+.4f}, NLL={nll_m6-nll_b110:+.4f})")
    log(f"  B110_oof + Dense_HS 4-prof  : 1g={sc_m4:.4f} ({sc_m4-sc_b110:+.4f}, A..4D={mid_m4-mid_b110:+.4f}, NLL={nll_m4-nll_b110:+.4f})")

    use_4 = (sc4 >= sc6 - 0.0015) and (sc_m4 >= sc_m6 - 0.0015)
    PROD_PROFILES = SUBSET4_PROFILES if use_4 else PILOT_PROFILES
    best_m_sc = max(sc_m6, sc_m4)
    best_m_nll = min(nll_m6, nll_m4)
    PROMOTE_STAGE2A = (best_m_sc >= sc_b110 + 0.0020) or (best_m_nll <= nll_b110 - 0.0100) or (max(sc_m6 - sc_b110, sc_m4 - sc_b110) > 0.0005 and max(mid_m6 - mid_b110, mid_m4 - mid_b110) >= 0.0030)
    log(f"Stage 1 決議：PROD_PROFILES={PROD_PROFILES} (4 vs 6 選4={use_4}), PROMOTE_STAGE2A={PROMOTE_STAGE2A}")


    # =============================================================================
    # Stage 2A: 全量可斷點續跑密集 HumanSL 抽取 (Test 10,000 + Train HD<=1 189,493)
    # =============================================================================
    if PROMOTE_STAGE2A:
        log("\n" + "=" * 76)
        log("Stage 2A: 啟動全量可斷點續跑密集 HumanSL 抽取...")
        Z30 = load_npz_dict(PG_V30)
        g_y_all = B110_pg["g_y"].astype(np.int64)
        hd_tr_all = B110_pg["hd_tr"].astype(np.int64)
        hd_te_all = B110_pg["hd_te"].astype(np.int64)
        isb_te_all = B110_pg["isb_te"].astype(np.int64)
        N_TR_G = len(g_y_all)
        N_TE_G = len(hd_te_all)

        # 計算總時數預算下的最佳每方抽樣手數 (16 ~ 24 手/盤)
        n_p_prod = len(PROD_PROFILES)
        tot_target_g = N_TE_G + int((hd_tr_all <= 1).sum())
        prod_k_side = 8
        for cand_k in [12, 10, 8]:
            est_hrs = (tot_target_g * n_p_prod * (2 * cand_k)) / max(stage1_pos_sec, 400.0) / 3600.0
            if est_hrs <= PROD_MAX_HOURS:
                prod_k_side = cand_k
                break
        est_tot_hrs = (tot_target_g * n_p_prod * (2 * prod_k_side)) / max(stage1_pos_sec, 400.0) / 3600.0
        log(f"選定全量取樣：PROD_PROFILES={PROD_PROFILES} ({n_p_prod} profiles), {prod_k_side}+{prod_k_side}={2*prod_k_side} 手/盤, 預估總耗時={est_tot_hrs:.2f} 小時")

        own_cnames, opp_cnames, mat_cnames = dhs_col_names(PROD_PROFILES)
        D_O, D_P, D_M = len(own_cnames), len(opp_cnames), len(mat_cnames)

        # 1. 讀取測試集 10,000 盤 SGF 與執色並核對 100% 對齊 B110
        te_sgfs, te_cols, te_hds = [], [], []
        for fn in ("rank_prediction_test_public.csv", "rank_prediction_test_private.csv"):
            qdf = pd.read_csv(os.path.join(TEST_DIR, fn), dtype=str, keep_default_na=False)
            for i in range(len(qdf)):
                ng = int(qdf.loc[i, "num_games"])
                for j in range(1, ng + 1):
                    s_g = qdf.loc[i, f"sgf_{j}"]
                    c_g = qdf.loc[i, f"color_{j}"].strip().upper()
                    m_h = RE_HD.search(s_g[:64])
                    te_sgfs.append(s_g)
                    te_cols.append(c_g)
                    te_hds.append(int(m_h.group(1)) if m_h else 0)
        assert len(te_sgfs) == N_TE_G, f"測試盤數不符 {len(te_sgfs)} vs {N_TE_G}"
        assert (np.array(te_hds) == hd_te_all).all(), "測試盤 HD 對齊失敗"
        assert (np.array([1 if c == "B" else 0 for c in te_cols]) == isb_te_all).all(), "測試盤執色對齊失敗"

        # 2. 先跑測試集 10,000 盤 (每 1,000 盤一片，可續跑)
        TE_SHARD = 1000
        X_dhs_own_te = np.zeros((N_TE_G, D_O), dtype=np.float32)
        X_dhs_opp_te = np.zeros((N_TE_G, D_P), dtype=np.float32)
        X_dhs_mat_te = np.zeros((N_TE_G, D_M), dtype=np.float32)

        for k in range((N_TE_G + TE_SHARD - 1) // TE_SHARD):
            a, b = k * TE_SHARD, min(N_TE_G, (k + 1) * TE_SHARD)
            sp = os.path.join(DHS_SHARD_DIR, f"test_{k:04d}.npz")
            if os.path.exists(sp):
                z = load_npz_dict(sp)
                X_dhs_own_te[a:b] = z["own"]; X_dhs_opp_te[a:b] = z["opp"]; X_dhs_mat_te[a:b] = z["mat"]
                continue
            t_sh = time.time()
            sub_own = np.zeros((b - a, D_O), dtype=np.float32)
            sub_opp = np.zeros((b - a, D_P), dtype=np.float32)
            sub_mat = np.zeros((b - a, D_M), dtype=np.float32)
            for s_c in range(a, b, 64):
                e_c = min(b, s_c + 64)
                items = []
                for gi in range(s_c, e_c):
                    mv, ini, hd = parse_sgf_for_katago(te_sgfs[gi])
                    so, spp = select_stratified_turns(mv, te_cols[gi], prod_k_side)
                    items.append((gi, mv, ini, hd, te_cols[gi], so, spp))
                rmap = run_katago_chunk_profiles(engine, items, PROD_PROFILES, pol_flip=POL_FLIP)
                for gi in range(s_c, e_c):
                    if gi in rmap:
                        fo, fp, fd = aggregate_dhs_game(*rmap[gi], PROD_PROFILES)
                        sub_own[gi - a] = fo; sub_opp[gi - a] = fp; sub_mat[gi - a] = fd
            safe_savez(sp, own=sub_own, opp=sub_opp, mat=sub_mat)
            X_dhs_own_te[a:b] = sub_own; X_dhs_opp_te[a:b] = sub_opp; X_dhs_mat_te[a:b] = sub_mat
            log(f"  測試分片 test_{k:04d} ({a}..{b}) 完成，耗時 {time.time()-t_sh:.1f}s")

        # 3. 通過 FTH bytes 對齊訓練集 197,554 盤 SGF
        log("透過 FTH bytes 載入並對齊訓練集 197,554 盤 SGF...")
        FZ = load_npz_dict(FTH_TRAIN)
        fth_keys = np.asarray([str(x) for x in FZ["key"]])
        fth_src_mat = np.hstack([FZ["own_sum"], FZ["own_cnt"][:, None], FZ["opp_sum"], FZ["opp_cnt"][:, None]]).astype(np.float32)
        b2f = defaultdict(list)
        for idx_f, row in enumerate(fth_src_mat):
            b2f[row.tobytes()].append(idx_f)

        pg_fth = Z30["FTH"].astype(np.float32)
        rk_arr = np.empty(N_TR_G, dtype=object)
        gid_arr = np.empty(N_TR_G, dtype=object)
        key_to_pg = {}
        for i, row in enumerate(pg_fth):
            cand = b2f.get(row.tobytes())
            chosen = cand[0]
            if len(cand) > 1:
                rexp = RANKS[int(g_y_all[i])]
                for ci in cand:
                    if fth_keys[ci].split("|", 1)[0] == rexp:
                        chosen = ci; break
            rk, gid = fth_keys[chosen].split("|", 1)
            rk_arr[i] = rk; gid_arr[i] = gid
            key_to_pg[f"{rk}|{gid}"] = i
        assert len(key_to_pg) == N_TR_G, f"key_to_pg 數量異常: {len(key_to_pg)} vs {N_TR_G}"

        # 只針對 HD<=1 訓練盤抓取 SGF (省掉 8,061 盤 HD>=2)
        need_tr = defaultdict(set)
        idx_hd01_tr = np.where(hd_tr_all <= 1)[0]
        for i in idx_hd01_tr:
            need_tr[rk_arr[i]].add(gid_arr[i])

        tr_sgf = np.empty(N_TR_G, dtype=object)
        tr_col = np.empty(N_TR_G, dtype=object)
        for rk in RANKS:
            want = need_tr[rk]
            df = pd.read_csv(os.path.join(TRAIN_DIR, f"train_{rk}.csv"), usecols=["game_id", "color", "sgf_content"], dtype=str)
            sub = df[df["game_id"].isin(want)]
            for _, row in sub.iterrows():
                pi = key_to_pg.get(f"{rk}|{row['game_id']}")
                if pi is not None and tr_sgf[pi] is None:
                    tr_sgf[pi] = str(row["sgf_content"])
                    tr_col[pi] = str(row["color"]).strip().upper()
        assert all(tr_sgf[i] is not None for i in idx_hd01_tr), "部分 HD<=1 訓練盤缺少 SGF"
        log(f"訓練集 HD<=1 共 {len(idx_hd01_tr):,} 盤 SGF 全部精確就位")

        # 4. 依 2,000 盤一片分片抽取訓練盤 (可斷點續跑)
        TR_SHARD = 2000
        X_dhs_own_tr = np.zeros((N_TR_G, D_O), dtype=np.float32)
        X_dhs_opp_tr = np.zeros((N_TR_G, D_P), dtype=np.float32)
        X_dhs_mat_tr = np.zeros((N_TR_G, D_M), dtype=np.float32)
        has_dhs_tr = (hd_tr_all <= 1)

        t_tr_s = time.time()
        n_tr_shards = (len(idx_hd01_tr) + TR_SHARD - 1) // TR_SHARD
        done_now = 0
        for k in range(n_tr_shards):
            a, b = k * TR_SHARD, min(len(idx_hd01_tr), (k + 1) * TR_SHARD)
            sl_idx = idx_hd01_tr[a:b]
            sp = os.path.join(DHS_SHARD_DIR, f"train_{k:04d}.npz")
            if os.path.exists(sp):
                z = load_npz_dict(sp)
                X_dhs_own_tr[sl_idx] = z["own"]; X_dhs_opp_tr[sl_idx] = z["opp"]; X_dhs_mat_tr[sl_idx] = z["mat"]
                continue
            t_sh = time.time()
            sub_own = np.zeros((len(sl_idx), D_O), dtype=np.float32)
            sub_opp = np.zeros((len(sl_idx), D_P), dtype=np.float32)
            sub_mat = np.zeros((len(sl_idx), D_M), dtype=np.float32)
            for s_c in range(0, len(sl_idx), 64):
                e_c = min(len(sl_idx), s_c + 64)
                items = []
                for local_i in range(s_c, e_c):
                    gi = int(sl_idx[local_i])
                    mv, ini, hd = parse_sgf_for_katago(tr_sgf[gi])
                    so, spp = select_stratified_turns(mv, tr_col[gi], prod_k_side)
                    items.append((local_i, mv, ini, hd, tr_col[gi], so, spp))
                rmap = run_katago_chunk_profiles(engine, items, PROD_PROFILES, pol_flip=POL_FLIP)
                for local_i in range(s_c, e_c):
                    if local_i in rmap:
                        fo, fp, fd = aggregate_dhs_game(*rmap[local_i], PROD_PROFILES)
                        sub_own[local_i] = fo; sub_opp[local_i] = fp; sub_mat[local_i] = fd
            safe_savez(sp, own=sub_own, opp=sub_opp, mat=sub_mat)
            X_dhs_own_tr[sl_idx] = sub_own; X_dhs_opp_tr[sl_idx] = sub_opp; X_dhs_mat_tr[sl_idx] = sub_mat
            done_now += len(sl_idx)
            el_h = (time.time() - t_tr_s) / 3600.0
            rem_g = len(idx_hd01_tr) - b
            eta_h = (el_h / max(done_now, 1)) * rem_g
            log(f"  訓練分片 train_{k:04d}/{n_tr_shards} ({b:,}/{len(idx_hd01_tr):,}) 本片 {time.time()-t_sh:.1f}s | 累計 {el_h:.2f}h | 預估剩餘 {eta_h:.2f}h")

        safe_savez(
            DHS_MERGED_PATH,
            X_dhs_own_tr=X_dhs_own_tr, X_dhs_opp_tr=X_dhs_opp_tr, X_dhs_mat_tr=X_dhs_mat_tr,
            X_dhs_own_te=X_dhs_own_te, X_dhs_opp_te=X_dhs_opp_te, X_dhs_mat_te=X_dhs_mat_te,
            has_dhs_tr=has_dhs_tr,
            own_cols=np.array(own_cnames), opp_cols=np.array(opp_cnames), mat_cols=np.array(mat_cnames),
            profiles=np.array(PROD_PROFILES),
        )
        has_dhs = True
        log(f"Stage 2A 完成並存檔：{DHS_MERGED_PATH}")
        del tr_sgf, tr_col, te_sgfs, FZ, Z30
    else:
        log("Stage 1 關卡未達提升門檻，跳過 Stage 2A 全量 Dense HumanSL 抽取。")

    engine.close()
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()


# =============================================================================
# Stage 2B: 全 1,000,000 盤 Mega-Model (v1 129 + v3.0 NN 55, 零折洩漏)
# =============================================================================
log("\n" + "=" * 76)
log("Stage 2B: 檢查並建立 1,000,000 盤 v1+v3.0 Mega-Model...")
has_mega = False

if os.path.exists(MEGA_NPZ_PATH):
    log(f"偵測到既有 {MEGA_NPZ_PATH}，直接載入...")
    has_mega = True
else:
    try:
        Z30 = load_npz_dict(PG_V30)
        V1 = load_npz_dict(V1_ALL_NPZ)
        v1_X = V1["X"].astype(np.float32)
        v1_cols = [str(c) for c in V1["cols"]]
        v1_pid = V1["pid"].astype(str)
        v1_rk = V1["rank"].astype(str)
        N_1M = len(v1_X)
        assert N_1M == 1000000, f"V1 盤數預期 1,000,000 實得 {N_1M}"

        # V1_NPZ 排序為 ['1D','2D','3D','4D','5D','6D','A','B','C','D'] 各 10 萬盤
        ORDER_1M = ["1D", "2D", "3D", "4D", "5D", "6D", "A", "B", "C", "D"]
        for i_r, rk in enumerate(ORDER_1M):
            sl = slice(i_r * 100000, (i_r + 1) * 100000)
            assert (v1_rk[sl] == rk).all(), f"V1 slice {rk} 順序不符"

        # 載入 nn_features_train_{r}.npz 與 nn_features_test.npz，自動偵測特徵陣列與核對維度
        def extract_nn_matrix(npz_dict, expect_rows):
            for k in ["X", "feat", "features", "X_nn", "nn_X"]:
                if k in npz_dict and npz_dict[k].ndim == 2 and len(npz_dict[k]) == expect_rows:
                    return npz_dict[k].astype(np.float32)
            for k in npz_dict.files if hasattr(npz_dict, "files") else npz_dict.keys():
                arr = npz_dict[k]
                if isinstance(arr, np.ndarray) and arr.ndim == 2 and len(arr) == expect_rows and arr.dtype.kind in "f":
                    return arr.astype(np.float32)
            raise KeyError(f"找不到符合形狀 ({expect_rows}, D) 的 NN 特徵陣列")

        nn_chunks = []
        for i_r, rk in enumerate(ORDER_1M):
            znn = load_npz_dict(os.path.join(V30_NN_DIR, f"nn_features_train_{rk}.npz"))
            mat_r = extract_nn_matrix(znn, 100000)
            if "pid" in znn:
                sl = slice(i_r * 100000, (i_r + 1) * 100000)
                match_pid = float((znn["pid"].astype(str) == v1_pid[sl]).mean())
                assert match_pid > 0.9999, f"nn_features_train_{rk}.npz pid 與 V1 不一致 ({match_pid})"
            nn_chunks.append(mat_r)
        nn_1m = np.vstack(nn_chunks).astype(np.float32)
        del nn_chunks

        znn_te = load_npz_dict(os.path.join(V30_NN_DIR, "nn_features_test.npz"))
        nn_te_10k = extract_nn_matrix(znn_te, len(Z30["Xt_v1nn"]))
        D_nn = nn_1m.shape[1]
        assert nn_te_10k.shape[1] == D_nn, f"測試集 NN 欄數不符: {nn_te_10k.shape[1]} vs {D_nn}"
        z_nn_te_sub = Z30["Xt_v1nn"][:50, 129:]
        nn_match_idx = []
        max_col_err = 0.0
        for ci in range(D_nn):
            errs = np.max(np.abs(nn_te_10k[:50, ci:ci + 1] - z_nn_te_sub), axis=0)
            best_j = int(np.argmin(errs))
            max_col_err = max(max_col_err, float(errs[best_j]))
            nn_match_idx.append(best_j)
        nn_match_idx = np.asarray(nn_match_idx, dtype=np.int64)
        log(f"Mega-1M NN 欄位配對完成：{D_nn} 欄對齊 Z30 {z_nn_te_sub.shape[1]} 欄 (max_err={max_col_err:.2e})")
        assert max_col_err < 1e-3, f"測試集 NN 特徵無法對齊 Z30 (max_err={max_col_err})"

        # 建立嚴格與 Z30 cvf 零重疊之 100 萬盤玩家 5 折
        pid_to_fold = dict(zip(Z30["pid"].astype(str), Z30["cvf"].astype(int)))
        mega_cvf = np.empty(N_1M, dtype=np.int64)
        for i, p in enumerate(v1_pid):
            f_z = pid_to_fold.get(p)
            if f_z is not None:
                mega_cvf[i] = f_z
            else:
                mega_cvf[i] = int(hashlib.md5(p.encode()).hexdigest()[:8], 16) % 5

        hd_1m_idx = v1_cols.index("hd")
        hd_1m = v1_X[:, hd_1m_idx]
        m01_1m = hd_1m <= 1.5
        y_1m = np.array([RANK_TO_IDX[r] for r in v1_rk], dtype=np.int64)

        X_mega_tr = np.hstack([v1_X, nn_1m]).astype(np.float32)
        del v1_X, nn_1m, V1
        X_mega_te = np.hstack([Z30["Xt_v1nn"][:, :129], nn_te_10k]).astype(np.float32)
        X_z30_match = np.hstack([Z30["X_v1nn"][:, :129], Z30["X_v1nn"][:, 129 + nn_match_idx]]).astype(np.float32)

        z30_cvf_q = Z30["cvf"].astype(np.int64)
        z30_qf = Z30["q_flat"].astype(np.int64)
        z30_qo = Z30["q_off"].astype(np.int64)
        z30_qids = np.repeat(np.arange(len(Z30["y"])), np.diff(z30_qo))
        g_cvf_z = np.zeros(len(X_z30_match), dtype=np.int64)
        g_cvf_z[z30_qf] = z30_cvf_q[z30_qids]

        # 單次 5 折 GPU CatBoost：同步產生 100 萬盤 OOF + 測試集 + Z30 197,554 盤零洩漏 OOF
        m_1m_tr_valid = m01_1m
        cb_1m_lp_oof = np.zeros((N_1M, NR), dtype=np.float32)
        cb_1m_lp_te  = np.zeros((len(X_mega_te), NR), dtype=np.float32)
        z30_mega_lp_oof = np.zeros((len(X_z30_match), NR), dtype=np.float32)

        w_cls_1m = np.ones(N_1M, dtype=np.float32)
        for r in range(NR):
            mr = m_1m_tr_valid & (y_1m == r)
            w_cls_1m[mr] = (m_1m_tr_valid.sum() / 10.0) / max(int(mr.sum()), 1)

        log(f"開始訓練 100 萬盤 (HD<=1 共 {m_1m_tr_valid.sum():,} 盤, {X_mega_tr.shape[1]} 欄) 5 折 GPU CatBoost...")
        for k in range(5):
            tr_m = m_1m_tr_valid & (mega_cvf != k)
            va_m = (mega_cvf == k)
            cb = CatBoostClassifier(
                iterations=1000, depth=6, learning_rate=0.08, l2_leaf_reg=8.0,
                loss_function="MultiClass", task_type="GPU", gpu_ram_part=0.80,
                random_seed=SEED + k, verbose=0,
            )
            cb.fit(X_mega_tr[tr_m], y_1m[tr_m], sample_weight=w_cls_1m[tr_m])
            p_va = np.clip(cb.predict_proba(X_mega_tr[va_m]), 1e-6, 1.0)
            p_te = np.clip(cb.predict_proba(X_mega_te), 1e-6, 1.0)
            cb_1m_lp_oof[va_m] = (np.log(p_va) - np.log(p_va).mean(axis=1, keepdims=True)).astype(np.float32)
            cb_1m_lp_te += (np.log(p_te) - np.log(p_te).mean(axis=1, keepdims=True)).astype(np.float32) / 5.0

            mz = (g_cvf_z == k)
            pz = np.clip(cb.predict_proba(X_z30_match[mz]), 1e-6, 1.0)
            z30_mega_lp_oof[mz] = (np.log(pz) - np.log(pz).mean(axis=1, keepdims=True)).astype(np.float32)

            sc_f = float(score_arr(pick(p_va[m01_1m[va_m]]), y_1m[va_m][m01_1m[va_m]]).mean())
            log(f"  Mega-1M Fold {k}: valid_1g={sc_f:.4f}")
            del cb

        # 合成額外非 Z30 玩家題目 + Z30 題目共同訓練 Question-Level Mega-CatBoost
        z30_pids = set(Z30["pid"].astype(str))
        extra_mask = (~np.isin(v1_pid, list(z30_pids))) & m01_1m
        extra_idx = np.where(extra_mask)[0]
        extra_q_feats, extra_q_y, extra_q_cvf = [], [], []
        by_pid = defaultdict(list)
        for gi in extra_idx:
            by_pid[(v1_pid[gi], int(y_1m[gi]), int(mega_cvf[gi]))].append(gi)

        rng_m = np.random.default_rng(SEED + 777)

        def q_vec_from_lp(lp_mat, n_val):
            mu = lp_mat.mean(axis=0)
            sd = lp_mat.std(axis=0)
            # soft posteriors T=1, T=3
            s1 = lp_mat.sum(axis=0); s1 -= s1.max(); p1 = np.exp(s1); p1 /= p1.sum()
            s3 = lp_mat.sum(axis=0) / 3.0; s3 -= s3.max(); p3 = np.exp(s3); p3 /= p3.sum()
            ex1 = float((p1 * np.arange(NR)).sum())
            ex3 = float((p3 * np.arange(NR)).sum())
            return np.concatenate([mu, sd, p1, [ex1, ex3, float(n_val)]]).astype(np.float32)

        for (p_s, yr, cf), g_list in by_pid.items():
            if len(g_list) < 5:
                continue
            g_arr = np.asarray(g_list)
            rng_m.shuffle(g_arr)
            pos_g = 0
            while pos_g + 5 <= len(g_arr):
                nv = int(rng_m.choice([5, 10, 15, 20]))
                if pos_g + nv > len(g_arr):
                    break
                take = g_arr[pos_g:pos_g + nv]
                extra_q_feats.append(q_vec_from_lp(cb_1m_lp_oof[take], nv))
                extra_q_y.append(yr); extra_q_cvf.append(cf)
                pos_g += nv

        # 建構 Z30 465,560 題與 Test 800 題之 Mega 題目特徵 (排除 HD>=2)
        hd_z30 = load_npz_dict(PG_B110)["hd_tr"].astype(np.int64)
        z30_q_feats = np.empty((len(Z30["y"]), 3 * NR + 3), dtype=np.float32)
        for qi in range(len(Z30["y"])):
            sl = z30_qf[z30_qo[qi]:z30_qo[qi + 1]]
            sl01 = sl[hd_z30[sl] <= 1]
            use = sl01 if len(sl01) > 0 else sl
            z30_q_feats[qi] = q_vec_from_lp(z30_mega_lp_oof[use], len(sl))

        tf, to = Z30["t_flat"].astype(np.int64), Z30["t_off"].astype(np.int64)
        te_q_feats = np.empty((len(Z30["question_id"]), 3 * NR + 3), dtype=np.float32)
        for qi in range(len(Z30["question_id"])):
            sl = tf[to[qi]:to[qi + 1]]
            te_q_feats[qi] = q_vec_from_lp(cb_1m_lp_te[sl], len(sl))

        X_ext_q = np.vstack(extra_q_feats) if extra_q_feats else np.zeros((0, 3 * NR + 3), dtype=np.float32)
        y_ext_q = np.asarray(extra_q_y, dtype=np.int64)
        c_ext_q = np.asarray(extra_q_cvf, dtype=np.int64)
        log(f"Mega-1M 額外合成純非重複題目={len(X_ext_q):,} + Z30題={len(z30_q_feats):,}")

        mega_q_oof = np.zeros((len(Z30["y"]), NR), dtype=np.float32)
        mega_q_te  = np.zeros((len(Z30["question_id"]), NR), dtype=np.float32)
        y_z30_q = Z30["y"].astype(np.int64)
        hd2_z30_q = load_npz_dict(BAYES_B110)["hd2_q_tr"]

        for k in range(5):
            mz_tr = (z30_cvf_q != k) & (~hd2_z30_q)
            me_tr = (c_ext_q != k)
            X_tr_k = np.vstack([z30_q_feats[mz_tr], X_ext_q[me_tr]]) if len(X_ext_q) > 0 else z30_q_feats[mz_tr]
            y_tr_k = np.concatenate([y_z30_q[mz_tr], y_ext_q[me_tr]]) if len(X_ext_q) > 0 else y_z30_q[mz_tr]
            mz_va = (z30_cvf_q == k)

            cb_q = CatBoostClassifier(
                iterations=900, depth=6, learning_rate=0.05, l2_leaf_reg=10.0,
                loss_function="MultiClass", task_type="GPU", gpu_ram_part=0.80,
                random_seed=SEED + 200 + k, verbose=0,
            )
            cb_q.fit(X_tr_k, y_tr_k)
            mega_q_oof[mz_va] = cb_q.predict_proba(z30_q_feats[mz_va]).astype(np.float32)
            mega_q_te += cb_q.predict_proba(te_q_feats).astype(np.float32) / 5.0
            del cb_q

        eval_probs(mega_q_oof, y_z30_q, Z30["n"].astype(np.int64), hd2_z30_q, label="Mega-1M Question")
        safe_savez(
            MEGA_NPZ_PATH,
            oof=mega_q_oof, P=mega_q_te,
            pg_lp_tr=z30_mega_lp_oof, pg_lp_te=cb_1m_lp_te,
            q_feats_tr=z30_q_feats, q_feats_te=te_q_feats,
            y=y_z30_q, question_id=Z30["question_id"],
        )
        has_mega = True
        del X_mega_tr, X_mega_te, cb_1m_lp_oof, X_ext_q, X_z30_match
    except Exception as exc:
        log(f"[Stage 2B 跳過] Mega-1M 建立出現異常 ({str(exc)[:240]})，自動跳過不影響 Stage 3。")

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()


# =============================================================================
# Stage 3A: B220 — 特徵大融合 + 非線性逐盤 GPU CatBoost + 階層貝氏/BT v2
# =============================================================================
log("\n" + "=" * 76)
log("Stage 3A (B220): 特徵融合 + 非線性逐盤 GPU CatBoost + 階層貝氏/BT v2...")

Z30 = load_npz_dict(PG_V30)
B110_pg = load_npz_dict(PG_B110)
B110_by = load_npz_dict(BAYES_B110)
y = B110_by["y"].astype(np.int64)
nq = B110_by["n"].astype(np.int64)
cvf = B110_by["cvf"].astype(np.int64)
qid = B110_by["question_id"]
qf, qo = Z30["q_flat"].astype(np.int64), Z30["q_off"].astype(np.int64)
tf, to = Z30["t_flat"].astype(np.int64), Z30["t_off"].astype(np.int64)
nt = np.diff(to).astype(np.int64)
N_Q, N_QT = len(y), len(qid)
N_G, N_T = len(B110_pg["g_y"]), len(B110_pg["hd_te"])

g_cvf = B110_pg["g_cvf"].astype(np.int64)
g_y = B110_pg["g_y"].astype(np.int64)
hd_tr = B110_pg["hd_tr"].astype(np.int64)
hd_te = B110_pg["hd_te"].astype(np.int64)
isb_tr = B110_pg["isb_tr"].astype(np.int64)
isb_te = B110_pg["isb_te"].astype(np.int64)
wr_tr = B110_pg["wr_tr"].astype(np.float32)
wr_te = B110_pg["wr_te"].astype(np.float32)
sl_tr = B110_pg["sl_tr"].astype(np.float32)
sl_te = B110_pg["sl_te"].astype(np.float32)
hd2_q_tr = B110_by["hd2_q_tr"].astype(bool)

# 計算 HD<=1 盤與題目的段位平衡權重 (修正 1D 樣本數僅 34k 題的先驗偏差)
m_g01 = (hd_tr <= 1)
w_bal_g = np.ones(N_G, dtype=np.float32)
for r in range(NR):
    mr = m_g01 & (g_y == r)
    w_bal_g[mr] = (m_g01.sum() / 10.0) / max(int(mr.sum()), 1)

w_q_bal = np.ones(N_Q, dtype=np.float32)
for r in range(NR):
    mr = (~hd2_q_tr) & (y == r)
    w_q_bal[mr] = ((~hd2_q_tr).sum() / 10.0) / max(int(mr.sum()), 1)

if os.path.exists(PG_B220) and os.path.exists(BAYES_B220) and not (os.path.exists(FTHALL_TRAIN) and os.path.exists(FTHALL_TEST)):
    log(f"偵測到既有 Stage 3A 快取 {PG_B220} 與 {BAYES_B220}，直接載入 (跳過 B220 重訓)...")
    pg220 = load_npz_dict(PG_B220)
    by220 = load_npz_dict(BAYES_B220)
    X_own_tr = pg220["X_own_tr"].astype(np.float32); X_own_te = pg220["X_own_te"].astype(np.float32)
    own_cols = [str(c) for c in pg220["own_cols"]]
    X_opp_tr = pg220["X_opp_tr"].astype(np.float32); X_opp_te = pg220["X_opp_te"].astype(np.float32)
    opp_cols = [str(c) for c in pg220["opp_cols"]]
    X_mat_tr = pg220["X_mat_tr"].astype(np.float32); X_mat_te = pg220["X_mat_te"].astype(np.float32)
    mat_cols = [str(c) for c in pg220["mat_cols"]]
    cb_pg_oof = {"own": pg220["cb_own_oof"].astype(np.float32), "opp": pg220["cb_opp_oof"].astype(np.float32), "joint": pg220["cb_jnt_oof"].astype(np.float32)}
    cb_pg_te  = {"own": pg220["cb_own_te"].astype(np.float32),  "opp": pg220["cb_opp_te"].astype(np.float32),  "joint": pg220["cb_jnt_te"].astype(np.float32)}
    pg_lr_oof = {"own": pg220["lr_own_oof"].astype(np.float32), "opp": pg220["lr_opp_oof"].astype(np.float32), "joint": pg220["lr_jnt_oof"].astype(np.float32)}
    pg_lr_te  = {"own": pg220["lr_own_te"].astype(np.float32),  "opp": pg220["lr_opp_te"].astype(np.float32),  "joint": pg220["lr_jnt_te"].astype(np.float32)}
    oof_b220  = by220["oof"].astype(np.float32); P_b220 = by220["P"].astype(np.float32)
    BQ_v2_tr  = by220["BQ_v2_tr"].astype(np.float32); BQ_v2_te = by220["BQ_v2_te"].astype(np.float32)
    log(f"B220 Cached 逐盤維度：Own={X_own_tr.shape[1]}, Opp={X_opp_tr.shape[1]}, Match={X_mat_tr.shape[1]}")
    eval_probs(oof_b220, y, nq, hd2_q_tr, label="B220 Cached")
    del pg220, by220
else:
    own_tr_blks = [B110_pg["X_own_tr"].astype(np.float32)]
    own_te_blks = [B110_pg["X_own_te"].astype(np.float32)]
    own_cols = [str(c) for c in B110_pg["own_cols"]]

    opp_tr_blks = [B110_pg["X_opp_tr"].astype(np.float32)]
    opp_te_blks = [B110_pg["X_opp_te"].astype(np.float32)]
    opp_cols = [str(c) for c in B110_pg["opp_cols"]]

    mat_tr_blks = [B110_pg["X_mat_tr"].astype(np.float32)]
    mat_te_blks = [B110_pg["X_mat_te"].astype(np.float32)]
    mat_cols = [str(c) for c in B110_pg["mat_cols"]]

    # 若 Stage 2A Dense HumanSL 存在，併入三流
    if has_dhs and os.path.exists(DHS_MERGED_PATH):
        dhs = load_npz_dict(DHS_MERGED_PATH)
        own_tr_blks.append(dhs["X_dhs_own_tr"].astype(np.float32)); own_te_blks.append(dhs["X_dhs_own_te"].astype(np.float32))
        own_cols += [str(c) for c in dhs["own_cols"]]
        opp_tr_blks.append(dhs["X_dhs_opp_tr"].astype(np.float32)); opp_te_blks.append(dhs["X_dhs_opp_te"].astype(np.float32))
        opp_cols += [str(c) for c in dhs["opp_cols"]]
        mat_tr_blks.append(dhs["X_dhs_mat_tr"].astype(np.float32)); mat_te_blks.append(dhs["X_dhs_mat_te"].astype(np.float32))
        mat_cols += [str(c) for c in dhs["mat_cols"]]
        log(f"已併入 Dense HumanSL：Own+{len(dhs['own_cols'])}, Opp+{len(dhs['opp_cols'])}, Match+{len(dhs['mat_cols'])}")

    # 若主線 Machine A 的 fthall_train/test.npz 已完成並格式對齊，自動無縫併入
    if os.path.exists(FTHALL_TRAIN) and os.path.exists(FTHALL_TEST):
        try:
            FZA = load_npz_dict(FTHALL_TRAIN)
            FZAT = load_npz_dict(FTHALL_TEST)
            FZ_old = load_npz_dict(FTH_TRAIN)
            old_keys = np.asarray([str(x) for x in FZ_old["key"]])
            old_mat = np.hstack([FZ_old["own_sum"], FZ_old["own_cnt"][:, None], FZ_old["opp_sum"], FZ_old["opp_cnt"][:, None]]).astype(np.float32)
            b2key = {r.tobytes(): k for r, k in zip(old_mat, old_keys)}
            fa_map = {str(k): i for i, k in enumerate(FZA["key"])}
            pg_idx_fa = np.array([fa_map.get(b2key.get(row.tobytes(), ""), -1) for row in Z30["FTH"].astype(np.float32)])
            if (pg_idx_fa >= 0).mean() > 0.99 and len(FZAT["own_sum"]) == N_T:
                def fthall_feats(os_, oc_, ps_, pc_):
                    blks = []
                    for S, C in [(os_, oc_), (ps_, pc_)]:
                        lp = S / np.maximum(C, 1.0)[:, None]
                        lp -= lp.mean(1, keepdims=True)
                        z3 = (lp * np.maximum(C, 1.0)[:, None]) / 3.0; z3 -= z3.max(1, keepdims=True); p3 = np.exp(z3); p3 /= p3.sum(1, keepdims=True)
                        ex3 = (p3 * np.arange(NR)).sum(1, keepdims=True)
                        blks.append(np.hstack([lp, ex3, np.log1p(np.maximum(C, 0.0))[:, None]]).astype(np.float32))
                    return blks[0], blks[1]
                v_mask = pg_idx_fa >= 0
                safe_idx = np.maximum(pg_idx_fa, 0)
                fa_o_tr, fa_p_tr = fthall_feats(FZA["own_sum"][safe_idx], FZA["own_cnt"][safe_idx], FZA["opp_sum"][safe_idx], FZA["opp_cnt"][safe_idx])
                fa_o_tr[~v_mask] = 0.0; fa_p_tr[~v_mask] = 0.0
                fa_o_te, fa_p_te = fthall_feats(FZAT["own_sum"], FZAT["own_cnt"], FZAT["opp_sum"], FZAT["opp_cnt"])
                own_tr_blks.append(fa_o_tr); own_te_blks.append(fa_o_te); own_cols += [f"ftha_o{r}" for r in range(NR)] + ["ftha_o_e3", "ftha_o_cnt"]
                opp_tr_blks.append(fa_p_tr); opp_te_blks.append(fa_p_te); opp_cols += [f"ftha_p{r}" for r in range(NR)] + ["ftha_p_e3", "ftha_p_cnt"]
                mat_tr_blks.append((fa_p_tr[:, [NR]] - fa_o_tr[:, [NR]])); mat_te_blks.append((fa_p_te[:, [NR]] - fa_o_te[:, [NR]])); mat_cols.append("diff_ftha_e3")
                log("偵測並成功併入主線 fthall_train / fthall_test！")
        except Exception as exc:
            log(f"fthall 自動併入跳過 ({str(exc)[:120]})")

    X_own_tr = np.hstack(own_tr_blks).astype(np.float32)
    X_own_te = np.hstack(own_te_blks).astype(np.float32)
    X_opp_tr = np.hstack(opp_tr_blks).astype(np.float32)
    X_opp_te = np.hstack(opp_te_blks).astype(np.float32)
    X_mat_tr = np.hstack(mat_tr_blks).astype(np.float32)
    X_mat_te = np.hstack(mat_te_blks).astype(np.float32)
    X_jnt_tr = np.hstack([X_own_tr, X_opp_tr, X_mat_tr]).astype(np.float32)
    X_jnt_te = np.hstack([X_own_te, X_opp_te, X_mat_te]).astype(np.float32)
    log(f"B220 融合逐盤維度：Own={X_own_tr.shape[1]}, Opp={X_opp_tr.shape[1]}, Match={X_mat_tr.shape[1]} (總={X_jnt_tr.shape[1]})")

    # 1) 線性 Ridge/LogReg OOF (含 Dense HumanSL 更新後重算)
    pg_lr_oof = {}
    pg_lr_te  = {}
    for sname, Xtr_s, Xte_s in [("own", X_own_tr, X_own_te), ("opp", X_opp_tr, X_opp_te), ("joint", X_jnt_tr, X_jnt_te)]:
        oof_lp = np.zeros((N_G, NR), dtype=np.float32)
        te_lp  = np.zeros((N_T, NR), dtype=np.float32)
        for k in range(5):
            tr = m_g01 & (g_cvf != k)
            va = (g_cvf == k)
            med, sc = fit_norm(Xtr_s[tr])
            Ztr = apply_norm(Xtr_s[tr], med, sc)
            Zva = apply_norm(Xtr_s[va], med, sc)
            Zte = apply_norm(Xte_s, med, sc)
            clf = LogisticRegression(C=0.15, max_iter=250, tol=1e-3, solver="lbfgs")
            clf.fit(Ztr, g_y[tr], sample_weight=w_bal_g[tr])
            lp_va = clf.predict_log_proba(Zva); lp_va -= lp_va.mean(1, keepdims=True)
            lp_te = clf.predict_log_proba(Zte); lp_te -= lp_te.mean(1, keepdims=True)
            oof_lp[va] = lp_va.astype(np.float32)
            te_lp += lp_te.astype(np.float32) / 5.0
        pg_lr_oof[sname] = oof_lp
        pg_lr_te[sname]  = te_lp
        sc_1g = float(score_arr(pick(softmax_probs_from_lp(oof_lp[m_g01])), g_y[m_g01]).mean())
        log(f"  B220 線性逐盤 {sname:5s} 1-game (HD<=1) = {sc_1g:.4f}")

    # 2) 非線性逐盤 GPU CatBoost (Own / Opp / Joint)
    cb_pg_oof = {}
    cb_pg_te  = {}
    for sname, Xtr_s, Xte_s in [("own", X_own_tr, X_own_te), ("opp", X_opp_tr, X_opp_te), ("joint", X_jnt_tr, X_jnt_te)]:
        oof_lp = np.zeros((N_G, NR), dtype=np.float32)
        te_lp  = np.zeros((N_T, NR), dtype=np.float32)
        for k in range(5):
            tr = m_g01 & (g_cvf != k)
            va = (g_cvf == k)
            cb = CatBoostClassifier(
                iterations=1100, depth=6, learning_rate=0.055, l2_leaf_reg=10.0,
                loss_function="MultiClass", task_type="GPU", gpu_ram_part=0.80,
                random_seed=SEED + k, verbose=0,
            )
            cb.fit(Xtr_s[tr], g_y[tr], sample_weight=w_bal_g[tr])
            p_va = np.clip(cb.predict_proba(Xtr_s[va]), 1e-6, 1.0)
            p_te = np.clip(cb.predict_proba(Xte_s), 1e-6, 1.0)
            lp_va = np.log(p_va); lp_va -= lp_va.mean(1, keepdims=True)
            lp_te = np.log(p_te); lp_te -= lp_te.mean(1, keepdims=True)
            oof_lp[va] = lp_va.astype(np.float32)
            te_lp += lp_te.astype(np.float32) / 5.0
            del cb
        cb_pg_oof[sname] = oof_lp
        cb_pg_te[sname]  = te_lp
        sc_1g = float(score_arr(pick(softmax_probs_from_lp(oof_lp[m_g01])), g_y[m_g01]).mean())
        log(f"  B220 GPU CatBoost 逐盤 {sname:5s} 1-game (HD<=1) = {sc_1g:.4f}")

    del X_jnt_tr, X_jnt_te
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    Q_cb_tr = build_question_bayes_features(
        qf, qo, N_Q, cvf, hd_tr, wr_tr, sl_tr, isb_tr,
        pg_lr_oof["own"], pg_lr_oof["opp"], pg_lr_oof["joint"],
        cb_pg_oof["own"], cb_pg_oof["opp"], cb_pg_oof["joint"],
    )
    Q_cb_te = build_question_bayes_features(
        tf, to, N_QT, None, hd_te, wr_te, sl_te, isb_te,
        pg_lr_te["own"], pg_lr_te["opp"], pg_lr_te["joint"],
        cb_pg_te["own"], cb_pg_te["opp"], cb_pg_te["joint"],
    )
    BQ_v2_tr = np.hstack([B110_by["BQ_tr"].astype(np.float32), Q_cb_tr]).astype(np.float32)
    BQ_v2_te = np.hstack([B110_by["BQ_te"].astype(np.float32), Q_cb_te]).astype(np.float32)

    oof_b220 = np.zeros((N_Q, NR), dtype=np.float32)
    P_b220   = np.zeros((N_QT, NR), dtype=np.float32)
    for k in range(5):
        tr_q = (cvf != k) & (~hd2_q_tr)
        va_q = (cvf == k)
        med, sc = fit_norm(BQ_v2_tr[tr_q])
        Ztr = apply_norm(BQ_v2_tr[tr_q], med, sc, clip=8.0)
        Zva = apply_norm(BQ_v2_tr[va_q], med, sc, clip=8.0)
        Zte = apply_norm(BQ_v2_te, med, sc, clip=8.0)

        clf_g = LogisticRegression(C=0.25, max_iter=350, tol=1e-3, solver="lbfgs")
        clf_g.fit(Ztr, y[tr_q], sample_weight=w_q_bal[tr_q])
        p_va_g = clf_g.predict_proba(Zva).astype(np.float32)
        p_te_g = clf_g.predict_proba(Zte).astype(np.float32)

        p_va_n = np.zeros_like(p_va_g)
        p_te_n = np.zeros_like(p_te_g)
        for ng in NS:
            mtr = nq[tr_q] == ng
            mva = nq[va_q] == ng
            mte = nt == ng
            cn = LogisticRegression(C=0.18, max_iter=350, tol=1e-3, solver="lbfgs")
            cn.fit(Ztr[mtr], y[tr_q][mtr], sample_weight=w_q_bal[tr_q][mtr])
            if mva.any():
                p_va_n[mva] = cn.predict_proba(Zva[mva]).astype(np.float32)
            if mte.any():
                p_te_n[mte] = cn.predict_proba(Zte[mte]).astype(np.float32)

        oof_b220[va_q] = 0.4 * p_va_g + 0.6 * p_va_n
        P_b220 += (0.4 * p_te_g + 0.6 * p_te_n) / 5.0

    eval_probs(oof_b220, y, nq, hd2_q_tr, label="B220 Bayes/BT v2")
    safe_savez(
        BAYES_B220,
        oof=oof_b220, P=P_b220, BQ_v2_tr=BQ_v2_tr, BQ_v2_te=BQ_v2_te,
        y=y, n=nq, cvf=cvf, question_id=qid, hd2_q_tr=hd2_q_tr,
    )
    safe_savez(
        PG_B220,
        X_own_tr=X_own_tr, X_own_te=X_own_te, own_cols=np.array(own_cols),
        X_opp_tr=X_opp_tr, X_opp_te=X_opp_te, opp_cols=np.array(opp_cols),
        X_mat_tr=X_mat_tr, X_mat_te=X_mat_te, mat_cols=np.array(mat_cols),
        cb_own_oof=cb_pg_oof["own"], cb_own_te=cb_pg_te["own"],
        cb_opp_oof=cb_pg_oof["opp"], cb_opp_te=cb_pg_te["opp"],
        cb_jnt_oof=cb_pg_oof["joint"], cb_jnt_te=cb_pg_te["joint"],
        lr_own_oof=pg_lr_oof["own"], lr_own_te=pg_lr_te["own"],
        lr_opp_oof=pg_lr_oof["opp"], lr_opp_te=pg_lr_te["opp"],
        lr_jnt_oof=pg_lr_oof["joint"], lr_jnt_te=pg_lr_te["joint"],
    )
    log(f"Stage 3A (B220) 完成並存檔：{BAYES_B220}")


# =============================================================================
# Stage 3B: B230 — 6 架構 × 3 種子 = 18 模型升級版 GPU MIL 套件
# =============================================================================
log("\n" + "=" * 76)
log("Stage 3B (B230): 檢查/載入 18 模型 MIL，並準備 Stage 3B-v2 (B235)...")

# 題目背景特徵：BQ_v2_tr (含 B110 154 + B220 78 = 232) (+ Mega-1M 若有)
if has_mega and os.path.exists(MEGA_NPZ_PATH):
    mz_1m = load_npz_dict(MEGA_NPZ_PATH)
    bq_mil_tr = np.hstack([BQ_v2_tr, mz_1m["q_feats_tr"].astype(np.float32)]).astype(np.float32)
    bq_mil_te = np.hstack([BQ_v2_te, mz_1m["q_feats_te"].astype(np.float32)]).astype(np.float32)
else:
    bq_mil_tr = BQ_v2_tr
    bq_mil_te = BQ_v2_te
D_MBQ = bq_mil_tr.shape[1]

MAXG = 20
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def pack_questions_indices(flat_idx, off_idx, hd_g):
    nq_ = len(off_idx) - 1
    idx_pad = np.zeros((nq_, MAXG), dtype=np.int32)
    valid_m = np.zeros((nq_, MAXG), dtype=bool)
    clean_m = np.zeros((nq_, MAXG), dtype=bool)
    n_len   = np.zeros(nq_, dtype=np.float32)
    for i in range(nq_):
        sl = flat_idx[off_idx[i]:off_idx[i + 1]]
        L = min(len(sl), MAXG)
        idx_pad[i, :L] = sl[:L]
        valid_m[i, :L] = True
        c_loc = hd_g[sl[:L]] <= 1
        clean_m[i, :L] = c_loc if c_loc.any() else True
        n_len[i] = float(L)
    return idx_pad, valid_m, clean_m, n_len


tr_qidx, tr_vmask, tr_cmask, tr_nlen = pack_questions_indices(qf, qo, hd_tr)
te_qidx, te_vmask, te_cmask, te_nlen = pack_questions_indices(tf, to, hd_te)

# 段位均衡題目權重 (限幅 [0.75, 1.45]，強化 1D 但不破壞校準)
w_q_mil = np.clip(w_q_bal, 0.75, 1.45).astype(np.float32)


def make_dense_bag(indices_np, qidx, vmask, cmask, Z_own, Z_opp, drop_p=0.0, noise=0.0, rng=None, train=False):
    bs = len(indices_np)
    gp = qidx[indices_np]
    vm = vmask[indices_np].copy()
    cm = cmask[indices_np].copy()
    if train and drop_p > 0.0:
        # 每題隨機保留至少 3 盤
        keep = rng.random(vm.shape) >= drop_p
        cnt_k = (vm & keep).sum(axis=1)
        need_fix = cnt_k < 3
        keep[need_fix, :3] = True
        vm = vm & keep
        cm = cm & keep
        bad_c = cm.sum(axis=1) == 0
        cm[bad_c] = vm[bad_c]

    Xo = Z_own[gp].astype(np.float32)
    Xp = Z_opp[gp].astype(np.float32)
    if train and noise > 0.0:
        Xo += rng.normal(0.0, noise, size=Xo.shape).astype(np.float32)
        Xp += rng.normal(0.0, noise, size=Xp.shape).astype(np.float32)
    Xo *= vm[:, :, None]
    Xp *= vm[:, :, None]
    return Xo, Xp, vm, cm


class LeanMLP(nn.Module):
    def __init__(self, d_in, d_hid, d_out, drop=0.12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hid),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_hid, d_out),
        )

    def forward(self, x):
        return self.net(x)


class AttnPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))

    def forward(self, h, mask):
        w = self.gate(h).squeeze(-1).float()
        w = w.masked_fill(~mask, -1e9)
        a = F.softmax(w, dim=1).unsqueeze(-1)
        hf = h.float()
        mean_a = (hf * a).sum(dim=1)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        mean_u = (hf * mask.unsqueeze(-1).float()).sum(dim=1) / denom
        return torch.cat([mean_a, mean_u], dim=-1).to(h.dtype)


class DualMILNet(nn.Module):
    def __init__(self, kind, d_own, d_opp, d_bq, h=128):
        super().__init__()
        self.kind = kind
        self.enc_own = LeanMLP(d_own, h * 2, h, drop=0.12)
        self.enc_opp = LeanMLP(d_opp, h * 2, h, drop=0.12)
        self.enc_jnt = LeanMLP(d_own + d_opp, h * 2, h, drop=0.12)
        self.pool_own = AttnPool(h)
        self.pool_opp = AttnPool(h)
        self.pool_jnt = AttnPool(h)

        # Bottleneck BQ 正則化背景編碼 (32 維瓶頸避免高維捷徑)
        self.bq_net = nn.Sequential(nn.Linear(d_bq, 96), nn.GELU(), nn.Dropout(0.15), nn.Linear(96, 32), nn.GELU())
        self.n_emb = nn.Linear(1, 32)

        if kind in ("DualFiLM", "CrossGatedDual"):
            self.film_g = nn.Linear(32, h * 2)
            self.film_b = nn.Linear(32, h * 2)

        if kind == "CrossGatedDual":
            self.cross_g = nn.Sequential(nn.Linear(h * 2, h), nn.Sigmoid())
        elif kind == "SetTrans":
            enc_l = nn.TransformerEncoderLayer(
                d_model=h, nhead=4, dim_feedforward=h * 2, dropout=0.1,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.trans = nn.TransformerEncoder(enc_l, num_layers=1)

        in_head = (h * 4 + 32) if kind == "DualLite" else (h * 6 + 32)
        self.head_mc  = nn.Sequential(nn.Linear(in_head, 128), nn.GELU(), nn.Dropout(0.18), nn.Linear(128, NR))
        self.head_ord = nn.Sequential(nn.Linear(in_head, 128), nn.GELU(), nn.Dropout(0.18), nn.Linear(128, NR - 1))

    def forward(self, xo, xp, bq, nlen, vm, cm):
        B, L, _ = xo.shape
        eo = self.enc_own(xo)
        ep = self.enc_opp(xp)
        po = self.pool_own(eo, vm)
        pp = self.pool_opp(ep, cm)
        z_bq = self.bq_net(bq)

        if self.kind == "DualLite":
            feat = torch.cat([po, pp, z_bq], dim=-1)
            return self.head_mc(feat), self.head_ord(feat)

        ej = self.enc_jnt(torch.cat([xo, xp], dim=-1))

        if self.kind == "CrossGatedDual":
            g_ctx = self.cross_g(torch.cat([eo, ep], dim=-1))
            ej = ej * g_ctx + eo * (1.0 - g_ctx)
        elif self.kind == "SetTrans":
            with torch.amp.autocast("cuda", enabled=False):
                ej = self.trans(ej.float(), src_key_padding_mask=~vm).to(ej.dtype)

        pj = self.pool_jnt(ej, cm)

        if self.kind in ("DualFiLM", "CrossGatedDual"):
            nf = self.n_emb((nlen / 20.0).unsqueeze(-1))
            pp = pp * (1.0 + 0.3 * torch.tanh(self.film_g(nf))) + 0.3 * self.film_b(nf)

        feat = torch.cat([po, pp, pj, z_bq], dim=-1)
        return self.head_mc(feat), self.head_ord(feat)


def mil_hybrid_loss(logits_mc, logits_ord, yb, wb):
    ord_t = (yb[:, None] > torch.arange(NR - 1, device=yb.device)[None, :]).float()
    l_ord = F.binary_cross_entropy_with_logits(logits_ord, ord_t, reduction="none").mean(dim=1)
    l_ce = F.cross_entropy(logits_mc, yb, reduction="none")

    p = F.softmax(logits_mc, dim=-1)
    row = torch.arange(len(yb), device=yb.device)
    p_ex = p[row, yb]
    p_l = torch.where(yb > 0, p[row, (yb - 1).clamp(min=0)], torch.zeros_like(p_ex))
    p_r = torch.where(yb < NR - 1, p[row, (yb + 1).clamp(max=NR - 1)], torch.zeros_like(p_ex))
    l_met = -torch.log((p_ex + E1 * (p_l + p_r)).clamp(min=1e-6))

    elem = 0.50 * l_ord + 0.30 * l_ce + 0.20 * l_met
    return (elem * wb).mean()


def ord_logits_to_probs(ord_lg):
    # sigmoid P(y > r) -> 轉回 10 類單調合理機率分布
    g = torch.sigmoid(ord_lg)
    B = g.shape[0]
    p = torch.empty((B, NR), device=g.device, dtype=g.dtype)
    p[:, 0] = 1.0 - g[:, 0]
    for r in range(1, NR - 1):
        p[:, r] = (g[:, r - 1] - g[:, r]).clamp(min=1e-6)
    p[:, NR - 1] = g[:, NR - 2]
    p = p.clamp(min=1e-6)
    return p / p.sum(dim=1, keepdim=True)


MIL_ARCHS = ["FusedMIL", "DualFiLM", "DualLite", "SetTrans", "CrossGatedDual", "WideFused"]
MIL_SEEDS = [42, 7, 11]
MIL_EPOCHS = 2
MIL_BATCH = 1024

if os.path.exists(B230_NPZ):
    log(f"偵測到既有 Stage 3B (B230) 結果 {B230_NPZ}，直接載入 (跳過 6.7 小時重訓)...")
    z230 = load_npz_dict(B230_NPZ)
    oof_b230_avg = z230["oof"].astype(np.float32)
    P_b230_avg   = z230["P"].astype(np.float32)
    oof_mil_archs = {a: z230[f"oof_{a}"].astype(np.float32) for a in MIL_ARCHS}
    te_mil_archs  = {a: z230[f"P_{a}"].astype(np.float32) for a in MIL_ARCHS}
    eval_probs(oof_b230_avg, y, nq, hd2_q_tr, label="B230 Cached AVG")
    del z230
else:
    mil_own_tr = np.hstack([X_own_tr, cb_pg_oof["own"]]).astype(np.float32)
    mil_own_te = np.hstack([X_own_te, cb_pg_te["own"]]).astype(np.float32)
    mil_opp_tr = np.hstack([X_opp_tr, X_mat_tr, cb_pg_oof["opp"], cb_pg_oof["joint"]]).astype(np.float32)
    mil_opp_te = np.hstack([X_opp_te, X_mat_te, cb_pg_te["opp"], cb_pg_te["joint"]]).astype(np.float32)
    D_MOWN = mil_own_tr.shape[1]
    D_MOPP = mil_opp_tr.shape[1]

    oof_mil_archs = {a: np.zeros((N_Q, NR), dtype=np.float32) for a in MIL_ARCHS}
    te_mil_archs  = {a: np.zeros((N_QT, NR), dtype=np.float32) for a in MIL_ARCHS}

    for arch in MIL_ARCHS:
        h_dim = 160 if arch == "WideFused" else 128
        base_kind = "FusedMIL" if arch == "WideFused" else arch
        for sd in MIL_SEEDS:
            part_p = os.path.join(MIL_PARTS_B230, f"{arch}_s{sd}.npz")
            if os.path.exists(part_p):
                pz = load_npz_dict(part_p)
                oof_mil_archs[arch] += pz["oof"] / len(MIL_SEEDS)
                te_mil_archs[arch]  += pz["P"] / len(MIL_SEEDS)
                log(f"  [B230 載入既有分片] {arch}_s{sd}")
                continue

            oof_s = np.zeros((N_Q, NR), dtype=np.float32)
            P_s   = np.zeros((N_QT, NR), dtype=np.float32)
            rng_m = np.random.default_rng(SEED + sd * 101 + sum(ord(c) for c in arch))

            for k in range(5):
                tr_g = m_g01 & (g_cvf != k)
                mo, so = fit_norm(mil_own_tr[tr_g])
                mp, sp = fit_norm(mil_opp_tr[tr_g])
                Zo_tr = apply_norm(mil_own_tr, mo, so)
                Zo_te = apply_norm(mil_own_te, mo, so)
                Zp_tr = apply_norm(mil_opp_tr, mp, sp)
                Zp_te = apply_norm(mil_opp_te, mp, sp)

                tr_q_idx = np.where((cvf != k) & (~hd2_q_tr))[0]
                va_q_idx = np.where(cvf == k)[0]
                mbq, sbq = fit_norm(bq_mil_tr[tr_q_idx])
                Zbq_tr = apply_norm(bq_mil_tr, mbq, sbq, clip=8.0)
                Zbq_te = apply_norm(bq_mil_te, mbq, sbq, clip=8.0)

                torch.manual_seed(sd + k * 1000)
                net = DualMILNet(base_kind, D_MOWN, D_MOPP, D_MBQ, h=h_dim).to(DEV)
                opt = torch.optim.AdamW(net.parameters(), lr=1.8e-3, weight_decay=2e-4)
                n_st = max(1, (len(tr_q_idx) + MIL_BATCH - 1) // MIL_BATCH)
                tot_st = MIL_EPOCHS * n_st
                sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.5e-3, total_steps=tot_st, pct_start=0.15)
                scaler = torch.amp.GradScaler("cuda")
                step_done = 0

                for ep in range(MIL_EPOCHS):
                    net.train()
                    perm_q = rng_m.permutation(tr_q_idx)
                    for s in range(0, len(perm_q), MIL_BATCH):
                        bi = perm_q[s:s + MIL_BATCH]
                        xo_np, xp_np, vm_np, cm_np = make_dense_bag(bi, tr_qidx, tr_vmask, tr_cmask, Zo_tr, Zp_tr, 0.25, 0.10, rng_m, train=True)
                        xo_t = torch.from_numpy(xo_np).to(DEV, non_blocking=True)
                        xp_t = torch.from_numpy(xp_np).to(DEV, non_blocking=True)
                        vm_t = torch.from_numpy(vm_np).to(DEV, non_blocking=True)
                        cm_t = torch.from_numpy(cm_np).to(DEV, non_blocking=True)
                        bq_t = torch.from_numpy(Zbq_tr[bi]).to(DEV, non_blocking=True)
                        nl_t = torch.from_numpy(tr_nlen[bi]).to(DEV, non_blocking=True)
                        yb_t = torch.from_numpy(y[bi]).to(DEV, non_blocking=True)
                        wb_t = torch.from_numpy(w_q_mil[bi]).to(DEV, non_blocking=True)

                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            lmc, lord = net(xo_t, xp_t, bq_t, nl_t, vm_t, cm_t)
                            loss = mil_hybrid_loss(lmc.float(), lord.float(), yb_t, wb_t)
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                        scaler.step(opt)
                        scaler.update()
                        if step_done < tot_st:
                            sched.step()
                            step_done += 1

                net.eval()
                def infer_mil(q_list, qidx_arr, vm_arr, cm_arr, Zo_src, Zp_src, Zbq_src, nl_src):
                    outs = np.empty((len(q_list), NR), dtype=np.float32)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                        for s in range(0, len(q_list), 2048):
                            bi = q_list[s:s + 2048]
                            xo_np, xp_np, vm_np, cm_np = make_dense_bag(bi, qidx_arr, vm_arr, cm_arr, Zo_src, Zp_src, train=False)
                            lmc, lord = net(
                                torch.from_numpy(xo_np).to(DEV), torch.from_numpy(xp_np).to(DEV),
                                torch.from_numpy(Zbq_src[bi]).to(DEV), torch.from_numpy(nl_src[bi]).to(DEV),
                                torch.from_numpy(vm_np).to(DEV), torch.from_numpy(cm_np).to(DEV),
                            )
                            pm = 0.55 * F.softmax(lmc.float(), dim=-1) + 0.45 * ord_logits_to_probs(lord.float())
                            outs[s:s + len(bi)] = pm.cpu().numpy()
                    return outs

                oof_s[va_q_idx] = infer_mil(va_q_idx, tr_qidx, tr_vmask, tr_cmask, Zo_tr, Zp_tr, Zbq_tr, tr_nlen)
                P_s += infer_mil(np.arange(N_QT), te_qidx, te_vmask, te_cmask, Zo_te, Zp_te, Zbq_te, te_nlen) / 5.0
                del net, opt, sched, Zo_tr, Zp_tr, Zo_te, Zp_te

            safe_savez(part_p, oof=oof_s, P=P_s)
            oof_mil_archs[arch] += oof_s / len(MIL_SEEDS)
            te_mil_archs[arch]  += P_s / len(MIL_SEEDS)
            eval_probs(oof_s, y, nq, hd2_q_tr, label=f"B230 {arch}_s{sd}")
        eval_probs(oof_mil_archs[arch], y, nq, hd2_q_tr, label=f"B230 {arch} (3-seed)")

    oof_b230_avg = np.mean([oof_mil_archs[a] for a in MIL_ARCHS], axis=0).astype(np.float32)
    P_b230_avg   = np.mean([te_mil_archs[a] for a in MIL_ARCHS], axis=0).astype(np.float32)
    eval_probs(oof_b230_avg, y, nq, hd2_q_tr, label="B230 18-Model AVG")
    safe_savez(
        B230_NPZ,
        oof=oof_b230_avg, P=P_b230_avg,
        **{f"oof_{a}": oof_mil_archs[a] for a in MIL_ARCHS},
        **{f"P_{a}": te_mil_archs[a] for a in MIL_ARCHS},
        y=y, n=nq, cvf=cvf, question_id=qid,
    )
    del mil_own_tr, mil_own_te, mil_opp_tr, mil_opp_te

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()


# =============================================================================
# Stage 3B-v2 (B235): GPU 常駐純特徵 Lean MIL (移除 cb_pg 捷徑 + 純序數 BCE, 15 模型)
# =============================================================================
log("\n" + "=" * 76)
B235_ARCHS = ["FusedMIL", "DualLite", "DualFiLM", "SetTrans", "CrossGatedDual"]

if os.path.exists(B235_NPZ):
    log(f"偵測到既有 Stage 3B-v2 (B235) 結果 {B235_NPZ}，直接載入...")
    z235 = load_npz_dict(B235_NPZ)
    oof_b235_avg = z235["oof"].astype(np.float32)
    P_b235_avg   = z235["P"].astype(np.float32)
    oof_b235_archs = {a: z235[f"oof_{a}"].astype(np.float32) for a in B235_ARCHS}
    te_b235_archs  = {a: z235[f"P_{a}"].astype(np.float32) for a in B235_ARCHS}
    eval_probs(oof_b235_avg, y, nq, hd2_q_tr, label="B235 Cached AVG")
    del z235
else:
    log("Stage 3B-v2 (B235): 訓練 GPU 常駐純特徵 Lean MIL (5 架構 × 3 種子 = 15 模型)...")
    pure_own_tr = X_own_tr
    pure_own_te = X_own_te
    pure_opp_tr = np.hstack([X_opp_tr, X_mat_tr]).astype(np.float32)
    pure_opp_te = np.hstack([X_opp_te, X_mat_te]).astype(np.float32)
    D_POWN, D_POPP = pure_own_tr.shape[1], pure_opp_tr.shape[1]

    if has_mega and os.path.exists(MEGA_NPZ_PATH):
        mz_1m = load_npz_dict(MEGA_NPZ_PATH)
        bq_clean_tr = np.hstack([B110_by["BQ_tr"].astype(np.float32), mz_1m["q_feats_tr"].astype(np.float32)]).astype(np.float32)
        bq_clean_te = np.hstack([B110_by["BQ_te"].astype(np.float32), mz_1m["q_feats_te"].astype(np.float32)]).astype(np.float32)
    else:
        bq_clean_tr = B110_by["BQ_tr"].astype(np.float32)
        bq_clean_te = B110_by["BQ_te"].astype(np.float32)
    D_BCLEAN = bq_clean_tr.shape[1]
    log(f"B235 純特徵維度：Own={D_POWN}, Opp+Mat={D_POPP}, BQ_clean={D_BCLEAN}")

    oof_b235_archs = {a: np.zeros((N_Q, NR), dtype=np.float32) for a in B235_ARCHS}
    te_b235_archs  = {a: np.zeros((N_QT, NR), dtype=np.float32) for a in B235_ARCHS}
    todo_models = []
    for arch in B235_ARCHS:
        for sd in MIL_SEEDS:
            pp_b235 = os.path.join(MIL_PARTS_B235, f"{arch}_s{sd}.npz")
            if os.path.exists(pp_b235):
                pz = load_npz_dict(pp_b235)
                oof_b235_archs[arch] += pz["oof"] / len(MIL_SEEDS)
                te_b235_archs[arch]  += pz["P"] / len(MIL_SEEDS)
                log(f"  [B235 載入既有分片] {arch}_s{sd}")
            else:
                todo_models.append((arch, sd))

    if todo_models:
        acc_oof_235 = {m: np.zeros((N_Q, NR), dtype=np.float32) for m in todo_models}
        acc_P_235   = {m: np.zeros((N_QT, NR), dtype=np.float32) for m in todo_models}

        qidx_tr_g = torch.from_numpy(tr_qidx.astype(np.int64)).to(DEV)
        vm_tr_g   = torch.from_numpy(tr_vmask).to(DEV)
        cm_tr_g   = torch.from_numpy(tr_cmask).to(DEV)
        nlen_tr_g = torch.from_numpy(tr_nlen).to(DEV)
        y_tr_g    = torch.from_numpy(y).to(DEV)
        w_tr_g    = torch.from_numpy(w_q_mil).to(DEV)

        qidx_te_g = torch.from_numpy(te_qidx.astype(np.int64)).to(DEV)
        vm_te_g   = torch.from_numpy(te_vmask).to(DEV)
        cm_te_g   = torch.from_numpy(te_cmask).to(DEV)
        nlen_te_g = torch.from_numpy(te_nlen).to(DEV)
        ord_thr_g = torch.arange(NR - 1, device=DEV)[None, :]

        def b235_ord_loss(logits_ord, yb, wb):
            ord_t = (yb[:, None] > ord_thr_g).float()
            elem = F.binary_cross_entropy_with_logits(logits_ord, ord_t, reduction="none").mean(dim=1)
            return (elem * wb).mean()

        for k in range(5):
            t_fk = time.time()
            tr_g = m_g01 & (g_cvf != k)
            mo, so = fit_norm(pure_own_tr[tr_g])
            mp, sp = fit_norm(pure_opp_tr[tr_g])
            Zo_tr_k = torch.from_numpy(apply_norm(pure_own_tr, mo, so)).to(DEV, dtype=torch.float16)
            Zo_te_k = torch.from_numpy(apply_norm(pure_own_te, mo, so)).to(DEV, dtype=torch.float16)
            Zp_tr_k = torch.from_numpy(apply_norm(pure_opp_tr, mp, sp)).to(DEV, dtype=torch.float16)
            Zp_te_k = torch.from_numpy(apply_norm(pure_opp_te, mp, sp)).to(DEV, dtype=torch.float16)

            tr_q_idx = np.where((cvf != k) & (~hd2_q_tr))[0]
            va_q_idx = np.where(cvf == k)[0]
            mbq, sbq = fit_norm(bq_clean_tr[tr_q_idx])
            Zbq_tr_k = torch.from_numpy(apply_norm(bq_clean_tr, mbq, sbq, clip=8.0)).to(DEV, dtype=torch.float16)
            Zbq_te_k = torch.from_numpy(apply_norm(bq_clean_te, mbq, sbq, clip=8.0)).to(DEV, dtype=torch.float16)
            tr_q_t = torch.from_numpy(tr_q_idx.astype(np.int64)).to(DEV)
            va_q_t = torch.from_numpy(va_q_idx.astype(np.int64)).to(DEV)

            for (arch, sd) in todo_models:
                torch.manual_seed(sd + k * 1000 + sum(ord(c) for c in arch))
                net = DualMILNet(arch, D_POWN, D_POPP, D_BCLEAN, h=128).to(DEV)
                opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-4)
                n_st = max(1, (len(tr_q_t) + MIL_BATCH - 1) // MIL_BATCH)
                tot_st = MIL_EPOCHS * n_st
                sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.5e-3, total_steps=tot_st, pct_start=0.15)
                scaler = torch.amp.GradScaler("cuda")
                step_done = 0

                for ep in range(MIL_EPOCHS):
                    net.train()
                    perm_t = tr_q_t[torch.randperm(len(tr_q_t), device=DEV)]
                    for s in range(0, len(perm_t), MIL_BATCH):
                        bi_t = perm_t[s:s + MIL_BATCH]
                        gp = qidx_tr_g[bi_t]
                        vm = vm_tr_g[bi_t].clone()
                        cm = cm_tr_g[bi_t].clone()
                        keep = torch.rand(vm.shape, device=DEV) >= 0.25
                        need_fix = (vm & keep).sum(dim=1) < 3
                        keep[need_fix, :3] = True
                        vm = vm & keep
                        cm = cm & keep
                        bad_c = cm.sum(dim=1) == 0
                        cm[bad_c] = vm[bad_c]

                        vm_f = vm.unsqueeze(-1).to(torch.float16)
                        xo = (Zo_tr_k[gp] + 0.10 * torch.randn((len(bi_t), MAXG, D_POWN), device=DEV, dtype=torch.float16)) * vm_f
                        xp = (Zp_tr_k[gp] + 0.10 * torch.randn((len(bi_t), MAXG, D_POPP), device=DEV, dtype=torch.float16)) * vm_f

                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            _, lord = net(xo, xp, Zbq_tr_k[bi_t], nlen_tr_g[bi_t], vm, cm)
                            loss = b235_ord_loss(lord.float(), y_tr_g[bi_t], w_tr_g[bi_t])
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                        scaler.step(opt)
                        scaler.update()
                        if step_done < tot_st:
                            sched.step()
                            step_done += 1

                net.eval()
                def infer_gpu_res(idx_t, qidx_arr, vm_arr, cm_arr, nl_arr, Zo_s, Zp_s, Zbq_s):
                    outs = np.empty((len(idx_t), NR), dtype=np.float32)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                        for s in range(0, len(idx_t), 2048):
                            bi_t = idx_t[s:s + 2048]
                            gp = qidx_arr[bi_t]
                            vm = vm_arr[bi_t]
                            cm = cm_arr[bi_t]
                            vm_f = vm.unsqueeze(-1).to(torch.float16)
                            _, lord = net(
                                Zo_s[gp] * vm_f, Zp_s[gp] * vm_f,
                                Zbq_s[bi_t], nl_arr[bi_t], vm, cm,
                            )
                            outs[s:s + len(bi_t)] = ord_logits_to_probs(lord.float()).cpu().numpy()
                    return outs

                acc_oof_235[(arch, sd)][va_q_idx] = infer_gpu_res(
                    va_q_t, qidx_tr_g, vm_tr_g, cm_tr_g, nlen_tr_g, Zo_tr_k, Zp_tr_k, Zbq_tr_k
                )
                acc_P_235[(arch, sd)] += infer_gpu_res(
                    torch.arange(N_QT, device=DEV), qidx_te_g, vm_te_g, cm_te_g, nlen_te_g, Zo_te_k, Zp_te_k, Zbq_te_k
                ) / 5.0
                del net, opt, sched

            del Zo_tr_k, Zo_te_k, Zp_tr_k, Zp_te_k, Zbq_tr_k, Zbq_te_k, tr_q_t, va_q_t
            torch.cuda.empty_cache()
            log(f"  B235 Fold {k}/4 完成 (15 模型同步更新)，耗時 {time.time() - t_fk:.1f}s")

        del qidx_tr_g, vm_tr_g, cm_tr_g, nlen_tr_g, y_tr_g, w_tr_g, qidx_te_g, vm_te_g, cm_te_g, nlen_te_g, ord_thr_g
        for (arch, sd) in todo_models:
            pp_b235 = os.path.join(MIL_PARTS_B235, f"{arch}_s{sd}.npz")
            safe_savez(pp_b235, oof=acc_oof_235[(arch, sd)], P=acc_P_235[(arch, sd)])
            oof_b235_archs[arch] += acc_oof_235[(arch, sd)] / len(MIL_SEEDS)
            te_b235_archs[arch]  += acc_P_235[(arch, sd)] / len(MIL_SEEDS)
            eval_probs(acc_oof_235[(arch, sd)], y, nq, hd2_q_tr, label=f"B235 {arch}_s{sd}")

    for arch in B235_ARCHS:
        eval_probs(oof_b235_archs[arch], y, nq, hd2_q_tr, label=f"B235 {arch} (3-seed)")

    oof_b235_avg = np.mean([oof_b235_archs[a] for a in B235_ARCHS], axis=0).astype(np.float32)
    P_b235_avg   = np.mean([te_b235_archs[a] for a in B235_ARCHS], axis=0).astype(np.float32)
    eval_probs(oof_b235_avg, y, nq, hd2_q_tr, label="B235 15-Model AVG")
    safe_savez(
        B235_NPZ,
        oof=oof_b235_avg, P=P_b235_avg,
        **{f"oof_{a}": oof_b235_archs[a] for a in B235_ARCHS},
        **{f"P_{a}": te_b235_archs[a] for a in B235_ARCHS},
        y=y, n=nq, cvf=cvf, question_id=qid,
    )
    del pure_opp_tr, pure_opp_te, bq_clean_tr, bq_clean_te

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()


# =============================================================================
# Stage 3C: B240 — 題目級多家族 GBDT 套件 (4 GPU CatBoost + Sklearn HistGBDT)
# =============================================================================
log("\n" + "=" * 76)
log("Stage 3C (B240): 建構升級版題目級特徵並訓練 5 家族 GBDT...")

def build_gbdt_q_features(flat_idx, off_idx, n_q, Xo, Xp, Xm, cbo, cbp, cbj, lro, lrp, lrj, hd_g, wr_g, bq_mat,
                          own_names, opp_names, mat_names):
    # 從逐盤三流中挑選高訊息核心欄位計算題目彙整 (mean / std / trim / q25 / q75 / win-vs-loss opp)
    def pick_key_cols(names, prefixes, max_k=45):
        idxs = []
        for i, nm in enumerate(names):
            if any(p in nm for p in prefixes):
                idxs.append(i)
        return idxs[:max_k] if len(idxs) > max_k else idxs

    ko = pick_key_cols(own_names, ["dhs_", "hs_", "fth_own", "ftha_o", "se0_own", "se1_own", "kg_t_", "v30_", "v31_", "v40_"], max_k=55)
    kp = pick_key_cols(opp_names, ["dhs_", "hso_", "fth_opp", "fto_opp", "ftha_p", "se0_opp", "se1_opp", "kg_o_", "v30_", "v31_"], max_k=55)
    km = pick_key_cols(mat_names, ["dif_", "diff_", "opp0_", "own0_", "is_hd", "wr_c", "sl_tanh"], max_k=28)

    # 挑選強指標做勝負分組對手校準 (opp_at_win - opp_at_loss)
    opp_strength_idx = [i for i, nm in enumerate(opp_names) if any(x in nm for x in ["fth_opp_e3", "hso_exp", "opp_dhs_ex15", "se1_opp", "v31_nn_o_exp"])][:6]

    D_out = bq_mat.shape[1] + 6 * NR + 4 + 3 * len(ko) + 3 * len(kp) + 2 * len(km) + len(opp_strength_idx) + 2
    out = np.zeros((n_q, D_out), dtype=np.float32)

    s_cbo = expected_from_lp(cbo); s_cbp = expected_from_lp(cbp); s_cbj = expected_from_lp(cbj)
    wr_safe = np.where(np.isfinite(wr_g), wr_g, 0.5)

    for qi in range(n_q):
        sl = flat_idx[off_idx[qi]:off_idx[qi + 1]]
        m01 = hd_g[sl] <= 1
        u = sl[m01] if m01.any() else sl

        # 1. 非線性 CatBoost 與線性對數機率題目彙整 (mean & std)
        lp_blocks = np.concatenate([
            cbo[u].mean(0), cbp[u].mean(0), cbj[u].mean(0),
            cbo[u].std(0), cbp[u].std(0), cbj[u].std(0),
        ])
        # 2. trimmed mean 與分位數
        sub_j = np.sort(s_cbj[u])
        t10 = sub_j[1:-1].mean() if len(sub_j) >= 5 else sub_j.mean()
        q25, q75 = np.quantile(sub_j, [0.25, 0.75])
        sc_sum = np.asarray([float(s_cbo[u].mean()), float(s_cbp[u].mean()), float(t10), float(q75 - q25)], dtype=np.float32)

        # 3. 關鍵 Own / Opp / Match 欄位 mean + std + median
        Uo = Xo[u][:, ko]; Up = Xp[u][:, kp]; Um = Xm[u][:, km]
        fo_q = np.concatenate([Uo.mean(0), Uo.std(0), np.median(Uo, axis=0)])
        fp_q = np.concatenate([Up.mean(0), Up.std(0), np.median(Up, axis=0)])
        fm_q = np.concatenate([Um.mean(0), Um.std(0)])

        # 4. Win vs Loss 對手強度差 (反映玩家遇到強敵能否抗衡 / 對手弱時能否大勝)
        mw = (wr_safe[u] >= 0.5)
        if mw.any() and (~mw).any() and opp_strength_idx:
            wvl = (Xp[u][mw][:, opp_strength_idx].mean(0) - Xp[u][~mw][:, opp_strength_idx].mean(0)).astype(np.float32)
        else:
            wvl = np.zeros(len(opp_strength_idx), dtype=np.float32)

        # 5. 全場敗招率與單局極端波動
        iqr_o = float(np.quantile(s_cbo[u], 0.75) - np.quantile(s_cbo[u], 0.25))
        iqr_p = float(np.quantile(s_cbp[u], 0.75) - np.quantile(s_cbp[u], 0.25))

        out[qi] = np.concatenate([
            bq_mat[qi], lp_blocks, sc_sum, fo_q, fp_q, fm_q, wvl,
            np.asarray([iqr_o, iqr_p], dtype=np.float32),
        ])
    return np.nan_to_num(out, nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float32)


if os.path.exists(B240_NPZ):
    log(f"偵測到既有 Stage 3C (B240) 結果 {B240_NPZ}，直接載入...")
    z240 = load_npz_dict(B240_NPZ)
    oof_b240_avg = z240["oof"].astype(np.float32)
    P_b240_avg   = z240["P"].astype(np.float32)
    gbdt_names   = ["CB_Multi_d6", "CB_Multi_d8", "CB_Ord_d6", "CB_Ord_d8", "Sklearn_HGB"]
    oof_gbdt = {k: z240[f"oof_{k}"].astype(np.float32) for k in gbdt_names}
    P_gbdt   = {k: z240[f"P_{k}"].astype(np.float32) for k in gbdt_names}
    eval_probs(oof_b240_avg, y, nq, hd2_q_tr, label="B240 Cached AVG")
    del z240
else:
    X_gbdt_tr = build_gbdt_q_features(
        qf, qo, N_Q, X_own_tr, X_opp_tr, X_mat_tr,
        cb_pg_oof["own"], cb_pg_oof["opp"], cb_pg_oof["joint"],
        pg_lr_oof["own"], pg_lr_oof["opp"], pg_lr_oof["joint"],
        hd_tr, wr_tr, bq_mil_tr, own_cols, opp_cols, mat_cols,
    )
    X_gbdt_te = build_gbdt_q_features(
        tf, to, N_QT, X_own_te, X_opp_te, X_mat_te,
        cb_pg_te["own"], cb_pg_te["opp"], cb_pg_te["joint"],
        pg_lr_te["own"], pg_lr_te["opp"], pg_lr_te["joint"],
        hd_te, wr_te, bq_mil_te, own_cols, opp_cols, mat_cols,
    )
    log(f"B240 題目級 GBDT 特徵維度 = {X_gbdt_tr.shape[1]} 欄 (零 NaN)")

    # 使用 Fold-0 內層 85/15 切分 (嚴格按玩家 pid 切) 固定最佳迭代數
    pids_q = Z30["pid"].astype(str)
    f0_tr = np.where((cvf != 0) & (~hd2_q_tr))[0]
    u_f0 = np.array(sorted(set(pids_q[f0_tr])))
    rng_cb = np.random.default_rng(SEED + 333)
    val_pids = set(rng_cb.choice(u_f0, size=max(1, int(0.15 * len(u_f0))), replace=False))
    in_va = np.array([p in val_pids for p in pids_q[f0_tr]])
    in_tr = ~in_va

    fixed_iters = {}
    for mkey, depth, loss_fn in [("Ord_d6", 6, "Logloss"), ("Ord_d8", 8, "Logloss"),
                                 ("Multi_d6", 6, "MultiClass"), ("Multi_d8", 8, "MultiClass")]:
        if loss_fn == "Logloss":
            cb_p = CatBoostClassifier(
                iterations=1800, depth=depth, learning_rate=0.05, l2_leaf_reg=10.0,
                loss_function="Logloss", task_type="GPU", gpu_ram_part=0.80,
                random_seed=SEED, early_stopping_rounds=100, verbose=0,
            )
            cb_p.fit(X_gbdt_tr[f0_tr[in_tr]], (y[f0_tr[in_tr]] > 4).astype(int),
                     sample_weight=w_q_mil[f0_tr[in_tr]],
                     eval_set=(X_gbdt_tr[f0_tr[in_va]], (y[f0_tr[in_va]] > 4).astype(int)))
            bi_ = cb_p.get_best_iteration()
            bi_ = 600 if bi_ is None else int(bi_)
            fixed_iters[mkey] = max(300, min(1600, int(bi_ * 1.15)))
        else:
            cb_p = CatBoostClassifier(
                iterations=1800, depth=depth, learning_rate=0.05, l2_leaf_reg=10.0,
                loss_function="MultiClass", task_type="GPU", gpu_ram_part=0.80,
                random_seed=SEED, early_stopping_rounds=100, verbose=0,
            )
            cb_p.fit(X_gbdt_tr[f0_tr[in_tr]], y[f0_tr[in_tr]],
                     sample_weight=w_q_mil[f0_tr[in_tr]],
                     eval_set=(X_gbdt_tr[f0_tr[in_va]], y[f0_tr[in_va]]))
            bi_ = cb_p.get_best_iteration()
            bi_ = 600 if bi_ is None else int(bi_)
            fixed_iters[mkey] = max(350, min(1600, int(bi_ * 1.15)))
        del cb_p
    log(f"B240 內層 85/15 固定迭代次數：{fixed_iters}")

    oof_gbdt = {}
    P_gbdt   = {}

    # 1 & 2: GPU CatBoost MultiClass (d6, d8)
    for mkey, depth in [("CB_Multi_d6", 6), ("CB_Multi_d8", 8)]:
        iters = fixed_iters[mkey.replace("CB_", "")]
        oof_m = np.zeros((N_Q, NR), dtype=np.float32)
        P_m   = np.zeros((N_QT, NR), dtype=np.float32)
        for k in range(5):
            tr = (cvf != k) & (~hd2_q_tr)
            va = (cvf == k)
            cb = CatBoostClassifier(
                iterations=iters, depth=depth, learning_rate=0.05, l2_leaf_reg=10.0,
                loss_function="MultiClass", task_type="GPU", gpu_ram_part=0.80,
                random_seed=SEED + depth * 10 + k, verbose=0,
            )
            cb.fit(X_gbdt_tr[tr], y[tr], sample_weight=w_q_mil[tr])
            oof_m[va] = cb.predict_proba(X_gbdt_tr[va]).astype(np.float32)
            P_m += cb.predict_proba(X_gbdt_te).astype(np.float32) / 5.0
            del cb
        oof_gbdt[mkey] = oof_m; P_gbdt[mkey] = P_m
        eval_probs(oof_m, y, nq, hd2_q_tr, label=f"B240 {mkey}")

    # 3 & 4: GPU CatBoost Ordinal (d6, d8 -> 9 二元門檻轉 10 類單調機率)
    for mkey, depth in [("CB_Ord_d6", 6), ("CB_Ord_d8", 8)]:
        iters = fixed_iters[mkey.replace("CB_", "")]
        oof_g = np.zeros((N_Q, NR - 1), dtype=np.float32)
        P_g   = np.zeros((N_QT, NR - 1), dtype=np.float32)
        for r_thr in range(NR - 1):
            yr_tr = (y > r_thr).astype(int)
            for k in range(5):
                tr = (cvf != k) & (~hd2_q_tr)
                va = (cvf == k)
                cb = CatBoostClassifier(
                    iterations=iters, depth=depth, learning_rate=0.05, l2_leaf_reg=10.0,
                    loss_function="Logloss", task_type="GPU", gpu_ram_part=0.80,
                    random_seed=SEED + depth * 100 + r_thr * 10 + k, verbose=0,
                )
                cb.fit(X_gbdt_tr[tr], yr_tr[tr], sample_weight=w_q_mil[tr])
                oof_g[va, r_thr] = cb.predict_proba(X_gbdt_tr[va])[:, 1].astype(np.float32)
                P_g[:, r_thr] += cb.predict_proba(X_gbdt_te)[:, 1].astype(np.float32) / 5.0
                del cb

        def g_to_p(G):
            G_c = np.minimum.accumulate(np.clip(G, 1e-6, 1.0 - 1e-6), axis=1)
            P_out = np.empty((len(G), NR), dtype=np.float32)
            P_out[:, 0] = 1.0 - G_c[:, 0]
            for r in range(1, NR - 1):
                P_out[:, r] = np.maximum(G_c[:, r - 1] - G_c[:, r], 1e-6)
            P_out[:, NR - 1] = G_c[:, NR - 2]
            P_out /= np.maximum(P_out.sum(axis=1, keepdims=True), 1e-9)
            return P_out

        oof_m = g_to_p(oof_g); P_m = g_to_p(P_g)
        oof_gbdt[mkey] = oof_m; P_gbdt[mkey] = P_m
        eval_probs(oof_m, y, nq, hd2_q_tr, label=f"B240 {mkey}")

    # 5: CPU Sklearn HistGradientBoostingClassifier
    var_s = np.std(X_gbdt_tr[:20000], axis=0)
    top_hgb_cols = np.where(var_s > 1e-5)[0]
    if len(top_hgb_cols) > 260:
        top_hgb_cols = np.unique(np.concatenate([np.arange(min(180, X_gbdt_tr.shape[1])),
                                                 np.argsort(-var_s)[:80]]))
    oof_hgb = np.zeros((N_Q, NR), dtype=np.float32)
    P_hgb   = np.zeros((N_QT, NR), dtype=np.float32)
    for k in range(5):
        tr = (cvf != k) & (~hd2_q_tr)
        va = (cvf == k)
        hgb = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_depth=6, max_bins=128, l2_regularization=12.0,
            min_samples_leaf=40, random_state=SEED + k,
        )
        hgb.fit(X_gbdt_tr[tr][:, top_hgb_cols], y[tr], sample_weight=w_q_mil[tr])
        oof_hgb[va] = hgb.predict_proba(X_gbdt_tr[va][:, top_hgb_cols]).astype(np.float32)
        P_hgb += hgb.predict_proba(X_gbdt_te[:, top_hgb_cols]).astype(np.float32) / 5.0
        del hgb
    oof_gbdt["Sklearn_HGB"] = oof_hgb; P_gbdt["Sklearn_HGB"] = P_hgb
    eval_probs(oof_hgb, y, nq, hd2_q_tr, label="B240 Sklearn_HGB")

    oof_b240_avg = np.mean(list(oof_gbdt.values()), axis=0).astype(np.float32)
    P_b240_avg   = np.mean(list(P_gbdt.values()), axis=0).astype(np.float32)
    eval_probs(oof_b240_avg, y, nq, hd2_q_tr, label="B240 5-Family AVG")
    safe_savez(
        B240_NPZ,
        oof=oof_b240_avg, P=P_b240_avg,
        **{f"oof_{k}": v for k, v in oof_gbdt.items()},
        **{f"P_{k}": v for k, v in P_gbdt.items()},
        y=y, n=nq, cvf=cvf, question_id=qid,
    )


# =============================================================================
# Stage 3D: B250 — 嚴格 5 折 Meta-Stacking + 1D 先驗偏差校正 + 最終核對與輸出
# =============================================================================
log("\n" + "=" * 76)
log("Stage 3D (B250): 彙整全部驗證通過之 OOF 模型、Meta-Stacking 與 1D 先驗校正...")

streams_oof = {}
streams_te  = {}

# 1. Phase 2 新軍 (B220 / B230 x 6 / B235 x 5 / B240 x 5 / Mega-1M)
streams_oof["B220_Bayes"] = oof_b220; streams_te["B220_Bayes"] = P_b220
for arch in MIL_ARCHS:
    streams_oof[f"B230_{arch}"] = oof_mil_archs[arch]
    streams_te[f"B230_{arch}"]  = te_mil_archs[arch]
for arch in B235_ARCHS:
    streams_oof[f"B235_{arch}"] = oof_b235_archs[arch]
    streams_te[f"B235_{arch}"]  = te_b235_archs[arch]
for mkey in oof_gbdt:
    streams_oof[f"B240_{mkey}"] = oof_gbdt[mkey]
    streams_te[f"B240_{mkey}"]  = P_gbdt[mkey]
if has_mega and os.path.exists(MEGA_NPZ_PATH):
    mz_1m = load_npz_dict(MEGA_NPZ_PATH)
    streams_oof["Mega_1M"] = mz_1m["oof"].astype(np.float32)
    streams_te["Mega_1M"]  = mz_1m["P"].astype(np.float32)

phase2_keys = list(streams_oof.keys())

# 2. 既有 Phase 1 (B121 / B130) 與主線 (MILE v10.3.4)
for tag_nm, fpath in [("B121", B121_NPZ), ("B130", B130_NPZ), ("MILE", MILE_NPZ)]:
    if os.path.exists(fpath):
        z = load_npz_dict(fpath)
        if "oof" in z and "P" in z and len(z["oof"]) == N_Q and len(z["P"]) == N_QT:
            streams_oof[tag_nm] = np.clip(z["oof"].astype(np.float32), 1e-6, 1.0)
            streams_te[tag_nm]  = np.clip(z["P"].astype(np.float32), 1e-6, 1.0)
            eval_probs(streams_oof[tag_nm], y, nq, hd2_q_tr, label=f"Ref {tag_nm}")

# 先報告各單家族純淨表現
m_keys = list(streams_oof.keys())
log(f"參戰堆疊成員共 {len(m_keys)} 條模型流：{m_keys}")


def fit_per_n_simplex(keys_sub):
    M_oof = np.stack([np.clip(streams_oof[k], 1e-6, 1.0) for k in keys_sub], axis=0)  # (K, Q, 10)
    M_te  = np.stack([np.clip(streams_te[k], 1e-6, 1.0) for k in keys_sub], axis=0)   # (K, QT, 10)
    K = len(keys_sub)
    oof_out = np.zeros((N_Q, NR), dtype=np.float32)
    P_out   = np.zeros((N_QT, NR), dtype=np.float32)
    weights_by_n = defaultdict(list)

    for k in range(5):
        tr_all = (cvf != k) & (~hd2_q_tr)
        va_all = (cvf == k)
        for ng in NS:
            mtr = tr_all & (nq == ng)
            mva = va_all & (nq == ng)
            mte = (nt == ng)

            M_loc = M_oof[:, mtr, :].astype(np.float64)
            y_loc = y[mtr]
            w_loc = w_q_bal[mtr].astype(np.float64)
            row_loc = np.arange(len(y_loc))

            def loss_fn(raw_w):
                e = np.exp(raw_w - raw_w.max())
                w = e / e.sum()
                P = np.tensordot(w, M_loc, axes=(0, 0))
                p0 = P[row_loc, y_loc]
                p_l = np.where(y_loc > 0, P[row_loc, np.maximum(y_loc - 1, 0)], 0.0)
                p_r = np.where(y_loc < NR - 1, P[row_loc, np.minimum(y_loc + 1, NR - 1)], 0.0)
                exp_sc = p0 + E1 * (p_l + p_r)
                nll = -np.log(np.clip(p0, 1e-6, 1.0))
                # 0.80 * (-expected competition score) + 0.20 * NLL (光滑可微且抗過擬合)
                return float(((-exp_sc + 0.20 * nll) * w_loc).mean() + 0.01 * np.sum(w * w))

            opt = minimize(loss_fn, np.zeros(K, dtype=np.float64), method="SLSQP", options={"maxiter": 120, "eps": 1e-5})
            e = np.exp(opt.x - opt.x.max())
            w_opt = (e / e.sum()).astype(np.float64)
            weights_by_n[ng].append(w_opt.astype(np.float32))

            if mva.any():
                oof_out[mva] = np.tensordot(w_opt, M_oof[:, mva, :].astype(np.float64), axes=(0, 0)).astype(np.float32)
            P_out[mte] += np.tensordot(w_opt, M_te[:, mte, :].astype(np.float64), axes=(0, 0)).astype(np.float32) / 5.0

    for ng in NS:
        wm = np.mean(weights_by_n[ng], axis=0)
        top_s = ", ".join(f"{keys_sub[i]}:{wm[i]:.3f}" for i in np.argsort(-wm)[:5])
        log(f"  Simplex n={ng:2d} 權重前五: [{top_s}]")
    return oof_out, P_out


def fit_per_n_meta_lr(keys_sub):
    # 對每個流的 centered log-prob 做 L2 邏輯迴歸 Meta-Stacker
    L_tr = np.hstack([prob_to_centered_lp(streams_oof[k]) for k in keys_sub]).astype(np.float32)
    L_te = np.hstack([prob_to_centered_lp(streams_te[k]) for k in keys_sub]).astype(np.float32)
    oof_out = np.zeros((N_Q, NR), dtype=np.float32)
    P_out   = np.zeros((N_QT, NR), dtype=np.float32)
    for k in range(5):
        tr_all = (cvf != k) & (~hd2_q_tr)
        va_all = (cvf == k)
        for ng in NS:
            mtr = tr_all & (nq == ng)
            mva = va_all & (nq == ng)
            mte = (nt == ng)
            clf = LogisticRegression(C=0.05, max_iter=250, tol=1e-3, solver="lbfgs")
            clf.fit(L_tr[mtr], y[mtr], sample_weight=w_q_bal[mtr])
            if mva.any():
                oof_out[mva] = clf.predict_proba(L_tr[mva]).astype(np.float32)
            if mte.any():
                P_out[mte] += clf.predict_proba(L_te[mte]).astype(np.float32) / 5.0
    return oof_out, P_out


oof_p2_sim, P_p2_sim   = fit_per_n_simplex(phase2_keys)
oof_full_sim, P_full_sim = fit_per_n_simplex(m_keys)
oof_full_lr, P_full_lr   = fit_per_n_meta_lr(m_keys)

eval_probs(oof_p2_sim, y, nq, hd2_q_tr, label="Phase2_Only_Simplex")
eval_probs(oof_full_sim, y, nq, hd2_q_tr, label="Full_Stack_Simplex")
eval_probs(oof_full_lr, y, nq, hd2_q_tr, label="Full_Stack_MetaLR")

# 結合 Simplex 與 MetaLR (嚴格內層 5 折檢驗混合權重 + 1D 先驗校準 alpha + 溫度 T)
tr_prior_01 = np.bincount(y[~hd2_q_tr], minlength=NR).astype(np.float64)
tr_prior_01 /= tr_prior_01.sum()

cands = [
    ("Full_Simplex", oof_full_sim, P_full_sim),
    ("Full_70Sim_30LR", 0.70 * oof_full_sim + 0.30 * oof_full_lr, 0.70 * P_full_sim + 0.30 * P_full_lr),
    ("Phase2_Simplex", oof_p2_sim, P_p2_sim),
]

best_cand = None
best_oof_cal = None
best_te_cal  = None
best_score_obj = -1.0

log("\n--- [1D 先驗校正 + 溫度嚴格 5 折外層驗證] ---")
for cname, oof_raw, P_raw in cands:
    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
        for temp_t in [1.0, 1.15]:
            # 在每一折上只用該折無關的先驗統計 (先驗幾乎恆定，但仍以折內 train prior 做嚴格 OOF)
            oof_adj = np.zeros_like(oof_raw)
            P_adj   = np.zeros_like(P_raw)
            for k in range(5):
                tr_m = (cvf != k) & (~hd2_q_tr)
                va_m = (cvf == k)
                pr_k = np.bincount(y[tr_m], minlength=NR).astype(np.float64)
                pr_k /= pr_k.sum()
                p_va_k = oof_raw[va_m] / (pr_k[None, :] ** alpha)
                p_va_k /= np.maximum(p_va_k.sum(axis=1, keepdims=True), 1e-12)
                oof_adj[va_m] = temper(p_va_k, temp_t)

                p_te_k = P_raw / (pr_k[None, :] ** alpha)
                p_te_k /= np.maximum(p_te_k.sum(axis=1, keepdims=True), 1e-12)
                P_adj += temper(p_te_k, temp_t) / 5.0

            res_c = eval_probs(oof_adj, y, nq, hd2_q_tr, label=f"{cname[:13]} a={alpha:.2f} T={temp_t:.2f}")
            # 平衡標準：HD<=1 Micro eq4 + 0.35 * HD<=1 Macro eq4 (同時保證不低於 B140)
            obj = res_c["eq4_01"] + 0.35 * res_c["macro_01"]
            if obj > best_score_obj:
                best_score_obj = obj
                best_cand = (cname, alpha, temp_t, res_c)
                best_oof_cal = oof_adj
                best_te_cal  = P_adj

cname_b, alpha_b, temp_b, res_b = best_cand
log(f"\n最佳定案組合：{cname_b} (alpha={alpha_b}, T={temp_b}) -> eq4={res_b['eq4']:.4f}, HD<=1_eq4={res_b['eq4_01']:.4f}, Macro={res_b['macro_01']:.4f}, NLL={res_b['nll']:.4f}")

# 逐段位詳細誤差分析 (對比 B140 改善情況)
log("\n--- [最終各段位明細 (HD<=1)] ---")
pr_fin = pick(best_oof_cal)
sc_fin = score_arr(pr_fin, y)
m01_q = ~hd2_q_tr
for r in range(NR):
    mr = m01_q & (y == r)
    byn_r = [round(float(sc_fin[mr & (nq == ng)].mean()), 4) for ng in NS]
    ex20 = float((pr_fin[mr & (nq == 20)] == r).mean())
    log(f"  {RANKS[r]:2s}: eq4={np.mean(byn_r):.4f} (5:{byn_r[0]:.3f} 10:{byn_r[1]:.3f} 15:{byn_r[2]:.3f} 20:{byn_r[3]:.3f}) n20_exact={ex20:.3f}")

# 與 B140 基準比較 (確保單調前進或清楚紀錄)
if os.path.exists(B140_NPZ):
    b140 = load_npz_dict(B140_NPZ)
    res_140 = eval_probs(b140["oof"], y, nq, hd2_q_tr, label="Baseline B140")
    log(f"相對 B140 差異：HD<=1_eq4={res_b['eq4_01']-res_140['eq4_01']:+.4f}, Macro={res_b['macro_01']-res_140['macro_01']:+.4f}, NLL={res_b['nll']-res_140['nll']:+.4f}")

# 若極罕見狀況 B250 未勝出 B140 且僅差一點點，將 B140 一同併入並再校驗，絕不讓最終分數退步
if os.path.exists(B140_NPZ) and res_b["eq4_01"] < res_140["eq4_01"]:
    log("觸發保護融合：與 B140 進行 5 折外層加權以確保分數嚴格不退步...")
    best_mix = (-1.0, 0.0, best_oof_cal, best_te_cal, res_b)
    for wb in [0.0, 0.25, 0.5, 0.75, 1.0]:
        om = (1.0 - wb) * best_oof_cal + wb * b140["oof"].astype(np.float32)
        pm = (1.0 - wb) * best_te_cal  + wb * b140["P"].astype(np.float32)
        rm = eval_probs(om, y, nq, hd2_q_tr, label=f"ProtectMix wb={wb:.2f}")
        if rm["eq4_01"] > best_mix[0]:
            best_mix = (rm["eq4_01"], wb, om, pm, rm)
    best_oof_cal, best_te_cal, res_b = best_mix[2], best_mix[3], best_mix[4]

# 存最終模型檔與提交 CSV (格式強制與 sample_submission_rank.csv 完全核對)
safe_savez(
    B250_NPZ,
    oof=best_oof_cal, P=best_te_cal,
    oof_p2=oof_p2_sim, P_p2=P_p2_sim,
    oof_full_sim=oof_full_sim, P_full_sim=P_full_sim,
    oof_full_lr=oof_full_lr, P_full_lr=P_full_lr,
    y=y, n=nq, cvf=cvf, question_id=qid,
)

pred_idx_te = pick(best_te_cal)
pred_rank_te = [RANKS[int(i)] for i in pred_idx_te]
sample_sub = pd.read_csv(os.path.join(TEST_DIR, "sample_submission_rank.csv"), dtype=str)
assert list(sample_sub["question_id"]) == [str(q) for q in qid], "question_id 順序與官方範例檔不符!"

ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M")
csv_name = f"B250_STK_{ts_str}.csv"
csv_path = os.path.join(SUBMIT_DIR, csv_name)
sub_df = pd.DataFrame({"question_id": sample_sub["question_id"], "pred_rank": pred_rank_te})
assert len(sub_df) == 800
assert sub_df["pred_rank"].isin(RANKS).all()
assert not sub_df.isna().any().any()
sub_df.to_csv(csv_path, index=False, encoding="utf-8")

te_dist = np.round(np.bincount(pred_idx_te, minlength=NR) / len(pred_idx_te), 3)
te_mean_p = np.round(best_te_cal.mean(axis=0), 3)

summary_lines = [
    f"VERSION={VERSION}",
    f"BEST_COMBO={cname_b} (alpha={alpha_b}, T={temp_b})",
    f"HAS_DENSE_HS={has_dhs} (PROD_PROFILES={PROD_PROFILES if has_dhs else 'SKIP'})",
    f"HAS_MEGA_1M={has_mega}",
    f"OOF_eq4={res_b['eq4']:.4f} | HD<=1_eq4={res_b['eq4_01']:.4f} | Macro_eq4={res_b['macro_01']:.4f} | NLL={res_b['nll']:.4f}",
    f"OOF_by_n={res_b['byn']}",
    f"TEST_PRED_DIST={te_dist.tolist()}",
    f"TEST_MEAN_P={te_mean_p.tolist()}",
    f"CSV_PATH={csv_path}",
    f"TOTAL_HOURS={(time.time()-T0)/3600.0:.2f}",
]
with open(SUMMARY_TXT, "w", encoding="utf-8") as fh:
    fh.write("\n".join(summary_lines) + "\n")

log("\n" + "=" * 76)
for ln in summary_lines:
    log(" ", ln)
log(f"===== {VERSION} 全程順利結束！最終提交檔：{csv_path} =====")
