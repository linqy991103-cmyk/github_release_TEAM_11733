"""B600 Step 1: Download, verify, and benchmark superhuman KataGo kata1-b18c384nbt."""

import copy
import csv
import json
import os
import shutil
import sys
import time
import urllib.request
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BRANCH_DIR = r"D:\圍棋\分支B"
if BRANCH_DIR not in sys.path:
    sys.path.insert(0, BRANCH_DIR)

KG_DIR = os.path.join(BRANCH_DIR, "katago_py")
if KG_DIR not in sys.path:
    sys.path.insert(0, KG_DIR)

import b500_condpol as cp
import b500_fast_kgfeat as fk
import b500_se_model as sm
from katago.game.features import Features
from katago.train.load_model import load_model

ZIP_URL = (
    "https://media.katagotraining.org/uploaded/networks/zips/kata1/"
    "kata1-b18c384nbt-s9996604416-d4316597426.zip"
)
ZIP_NAME = "kata1-b18c384nbt-s9996604416-d4316597426.zip"
ZIP_PATH = os.path.join(KG_DIR, ZIP_NAME)
EXTRACT_DIR = os.path.join(KG_DIR, "kata1_b18c384nbt")
ASCII_MIRROR_DIR = r"C:\Temp\katago_branchB\kata1_b18c384nbt"

WORK_DIR = r"D:\圍棋\分支B\work\b600_prod"
REPORT_PATH = os.path.join(WORK_DIR, "B600_setup.txt")
TRAIN_1D_CSV = r"D:\圍棋\Data_set\棋力預測\train\train_1D.csv"


def atomic_download(url: str, dst_path: str, log_fn) -> None:
    if os.path.exists(dst_path) and zipfile.is_zipfile(dst_path):
        sz_mb = os.path.getsize(dst_path) / (1024 ** 2)
        log_fn(f"Detected existing valid zip: {dst_path} ({sz_mb:.2f} MB)")
        return
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    tmp_path = dst_path + ".tmp"
    log_fn(f"Downloading {url} -> {dst_path} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    downloaded = 0
    next_log_mb = 50
    t_dl = time.time()
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as out_f:
        total_hdr = resp.headers.get("Content-Length")
        total_mb = int(total_hdr) / (1024 ** 2) if total_hdr and total_hdr.isdigit() else 0.0
        while True:
            buf = resp.read(4 * 1024 * 1024)
            if not buf:
                break
            out_f.write(buf)
            downloaded += len(buf)
            dl_mb = downloaded / (1024 ** 2)
            if dl_mb >= next_log_mb:
                dt = max(time.time() - t_dl, 1e-6)
                tot_s = f"/{total_mb:.1f}" if total_mb > 0 else ""
                log_fn(f"  downloaded {dl_mb:.1f}{tot_s} MB ({dl_mb / dt:.1f} MB/s)")
                next_log_mb += 50
    if not zipfile.is_zipfile(tmp_path):
        raise RuntimeError(f"Downloaded file is not a valid zip: {tmp_path}")
    os.replace(tmp_path, dst_path)
    log_fn(f"Download complete: {dst_path} ({os.path.getsize(dst_path) / (1024 ** 2):.2f} MB)")


def find_ckpt_and_config(root_dir: str):
    ckpt_candidates = []
    cfg_candidates = []
    found_files = []
    for cur_root, _, files in os.walk(root_dir):
        for fn in sorted(files):
            fp = os.path.join(cur_root, fn)
            found_files.append((os.path.relpath(fp, root_dir), os.path.getsize(fp)))
            low = fn.lower()
            if low.endswith(".ckpt") or low.endswith(".pt") or low.endswith(".pth"):
                ckpt_candidates.append(fp)
            elif low.endswith(".config.json") or low == "config.json":
                cfg_candidates.append(fp)
    ckpt_candidates.sort(key=lambda p: (0 if os.path.basename(p).lower() == "model.ckpt" else 1, p))
    return ckpt_candidates, cfg_candidates, found_files


def try_load_kata1(ckpt_path: str, cfg_path: str | None, device: str, log_fn):
    def _attempt_from_dir(target_ckpt: str):
        for use_swa in (True, False):
            try:
                model, swa_model, other = load_model(
                    target_ckpt, use_swa=use_swa, device=device, pos_len=19, verbose=True
                )
                return model, swa_model, other, use_swa, None
            except (RuntimeError, KeyError, AttributeError) as ex:
                log_fn(f"  load_model(use_swa={use_swa}) raised {type(ex).__name__}: {ex}")
        raise RuntimeError(f"Both use_swa=True and use_swa=False failed for {target_ckpt}")

    try:
        model, swa_model, other, used_swa, _ = _attempt_from_dir(ckpt_path)
        return model, swa_model, other, used_swa, ckpt_path
    except OSError as ex:
        log_fn(f"  Direct non-ASCII path load raised OSError ({ex}); copying to {ASCII_MIRROR_DIR} ...")
        os.makedirs(ASCII_MIRROR_DIR, exist_ok=True)
        dst_ckpt = os.path.join(ASCII_MIRROR_DIR, os.path.basename(ckpt_path))
        shutil.copy2(ckpt_path, dst_ckpt)
        if cfg_path and os.path.exists(cfg_path):
            shutil.copy2(cfg_path, os.path.join(ASCII_MIRROR_DIR, os.path.basename(cfg_path)))
        model, swa_model, other, used_swa, _ = _attempt_from_dir(dst_ckpt)
        return model, swa_model, other, used_swa, dst_ckpt


def main():
    os.makedirs(WORK_DIR, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    t0 = time.time()
    lines = []

    def log(msg=""):
        line = f"[{time.time() - t0:6.1f}s] {msg}"
        print(line, flush=True)
        lines.append(line)

    log("=" * 84)
    log("B600 Step 1: Superhuman KataGo (kata1-b18c384nbt) Setup, Verification & Benchmark")
    log("=" * 84)
    log(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | GPU: {torch.cuda.get_device_name(0)}")

    # 1. Download & Extract
    atomic_download(ZIP_URL, ZIP_PATH, log)
    os.makedirs(EXTRACT_DIR, exist_ok=True)
    ckpts, cfgs, found_files = find_ckpt_and_config(EXTRACT_DIR)
    if not ckpts:
        log(f"Extracting {ZIP_PATH} -> {EXTRACT_DIR} ...")
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(EXTRACT_DIR)
        ckpts, cfgs, found_files = find_ckpt_and_config(EXTRACT_DIR)

    log(f"Extracted files in {EXTRACT_DIR} ({len(found_files)} total):")
    for rel, sz in found_files:
        log(f"  - {rel} ({sz / (1024 ** 2):.2f} MB)")
    if not ckpts:
        raise FileNotFoundError(f"No checkpoint (.ckpt/.pt/.pth) found inside {EXTRACT_DIR}")

    ckpt_path = ckpts[0]
    cfg_path = cfgs[0] if cfgs else None
    log(f"Selected checkpoint: {ckpt_path}")
    if cfg_path:
        log(f"Selected config: {cfg_path}")

    # Inspect raw checkpoint top-level keys safely via binary file handle
    with open(ckpt_path, "rb") as f:
        raw_ckpt = torch.load(f, map_location="cpu", weights_only=False)
    if isinstance(raw_ckpt, dict):
        log(f"Raw checkpoint keys: {sorted(raw_ckpt.keys())}")
        if "swa_model" in raw_ckpt and isinstance(raw_ckpt["swa_model"], dict):
            swa_keys = list(raw_ckpt["swa_model"].keys())[:6]
            log(f"  swa_model present ({len(raw_ckpt['swa_model'])} entries), sample keys: {swa_keys}")
        if "model" in raw_ckpt and isinstance(raw_ckpt["model"], dict):
            m_keys = list(raw_ckpt["model"].keys())[:6]
            log(f"  model present ({len(raw_ckpt['model'])} entries), sample keys: {m_keys}")
        if "config" in raw_ckpt:
            log(f"  raw config embedded in ckpt: version={raw_ckpt['config'].get('version')}, trunk={raw_ckpt['config'].get('trunk_num_channels')}")
    del raw_ckpt

    # 2. Load via KataGo load_model and verify schema/compatibility
    model, swa_model, other_sd, used_swa, loaded_path = try_load_kata1(ckpt_path, cfg_path, "cuda", log)
    if used_swa and swa_model is not None:
        active_model = swa_model.module if hasattr(swa_model, "module") else swa_model
    else:
        active_model = model
    active_model = active_model.cuda().eval()

    cfg = active_model.config
    feat_helper = Features(cfg, pos_len=19)
    version = cfg.get("version")
    trunk_ch = cfg.get("trunk_num_channels")
    n_blocks = len(active_model.blocks)
    has_meta = active_model.metadata_encoder is not None
    log(
        f"Loaded model from {loaded_path} | used_swa={used_swa} (swa_model is {'present' if swa_model is not None else 'None'})"
    )
    log(
        f"Schema check: version={version}, trunk_num_channels={trunk_ch}, len(blocks)={n_blocks}, "
        f"metadata_encoder={'PRESENT' if has_meta else 'None'}, "
        f"bin_input_shape={feat_helper.bin_input_shape}, global_input_shape={feat_helper.global_input_shape}"
    )
    log(f"Full model config JSON: {json.dumps(cfg, sort_keys=True)}")

    assert version == 14, f"Expected version==14, got {version}"
    assert trunk_ch == 384, f"Expected trunk_num_channels==384, got {trunk_ch}"
    assert n_blocks == 18, f"Expected len(blocks)==18, got {n_blocks}"
    assert not has_meta, "Expected metadata_encoder is None for kata1 superhuman model!"
    assert feat_helper.bin_input_shape == [22, 19, 19], f"Unexpected bin shape {feat_helper.bin_input_shape}"
    assert feat_helper.global_input_shape == [19], f"Unexpected global shape {feat_helper.global_input_shape}"

    # 3. Load 10 real HD<=1 games from train_1D.csv
    games_1d, cols_1d = [], []
    with open(TRAIN_1D_CSV, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            hd, _, _, mp, _ = fk.parse_sgf_moves_fast(row["sgf_content"])
            if hd <= 1 and len(mp) >= 20:
                games_1d.append(row["sgf_content"])
                cols_1d.append(row["color"].strip())
                if len(games_1d) >= 10:
                    break
    assert len(games_1d) == 10, f"Expected 10 train_1D games, got {len(games_1d)}"
    fe = fk.featurize_games_fast(games_1d, cols_1d, mode=fk.MODE_APPROX_14_19, num_threads=8)
    n_pos_10 = len(fe["tgts"])
    log(f"Featurized 10 train_1D HD<=1 games: {n_pos_10} positions (bits shape={fe['bits'].shape}, glob shape={fe['glob'].shape})")

    unpacker = fk.BitUnpacker(device="cuda")
    teacher_tail = copy.deepcopy(active_model.blocks[12:]).cuda().eval()
    for p in teacher_tail.parameters():
        p.requires_grad_(False)

    # 4. Exact equivalence test on 64 real positions
    bx64 = unpacker.unpack(torch.from_numpy(fe["bits"][:64]).cuda(), dtype=torch.float32)
    gx64 = torch.from_numpy(fe["glob"][:64]).cuda().float()

    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    with torch.no_grad():
        ref_f, ref_pol, ref_val, ref_misc, ref_own, ref_sc = fk.katago_dual_tail_forward(
            active_model, None, bx64, gx64, None, unfreeze_from=18, amp_frozen=False, run_teacher=False
        )
        ref16_f, ref16_pol, ref16_val, ref16_misc, _, _ = fk.katago_dual_tail_forward(
            active_model, None, bx64, gx64, None, unfreeze_from=18, amp_frozen=True, run_teacher=False
        )
        dt32_f, dt32_pol, dt32_val, dt32_misc, _, _ = fk.katago_dual_tail_forward(
            active_model, teacher_tail, bx64, gx64, None, unfreeze_from=12, amp_frozen=False, run_teacher=True
        )
        dt16_f, dt16_pol, dt16_val, dt16_misc, _, _ = fk.katago_dual_tail_forward(
            active_model, teacher_tail, bx64, gx64, None, unfreeze_from=12, amp_frozen=True, run_teacher=True
        )

    occ64 = (bx64[:, 1] + bx64[:, 2]).reshape(len(bx64), 361) > 0.5
    il64 = torch.zeros((len(bx64), 362), device="cuda", dtype=torch.bool)
    il64[:, :361] = occ64

    def _pol_lp(pol_t):
        return F.log_softmax(pol_t[:, 0, :].float().masked_fill(il64, -1e9), dim=-1)

    diff32_f = (dt32_f - ref_f).abs().max().item()
    diff32_p = (dt32_pol - ref_pol).abs().max().item()
    diff32_v = (dt32_val - ref_val).abs().max().item()
    diff32_m = (dt32_misc - ref_misc).abs().max().item()
    diff32_max = max(diff32_f, diff32_p, diff32_v, diff32_m)

    diff16_f = (dt16_f - ref_f).abs().max().item()
    diff16_p = (dt16_pol - ref_pol).abs().max().item()
    diff16_v = (dt16_val - ref_val).abs().max().item()
    diff16_m = (dt16_misc - ref_misc).abs().max().item()
    diff16_max = max(diff16_f, diff16_p, diff16_v, diff16_m)

    diff16_vs_ref16 = max(
        (dt16_f - ref16_f).abs().max().item(),
        (dt16_pol - ref16_pol).abs().max().item(),
        (dt16_val - ref16_val).abs().max().item(),
        (dt16_misc - ref16_misc).abs().max().item(),
    )
    dt16_f_mae = (dt16_f - ref_f).abs().mean().item()
    dt16_p_mae = (dt16_pol[:, 0, :] - ref_pol[:, 0, :]).masked_select(~il64).abs().mean().item()
    dt16_lp_max = (_pol_lp(dt16_pol) - _pol_lp(ref_pol)).masked_select(~il64).abs().max().item()
    dt16_lp_mae = (_pol_lp(dt16_pol) - _pol_lp(ref_pol)).masked_select(~il64).abs().mean().item()
    dt16_wr_max = (dt16_val.float().softmax(1)[:, 0] - ref_val.float().softmax(1)[:, 0]).abs().max().item()
    dt16_sl_max = ((dt16_misc[:, 2] - ref_misc[:, 2]) * 20.0).abs().max().item()

    log(
        f"Dual-tail equivalence fp32 (tf32=False, unfreeze=12) vs fp32 ref: max_diff={diff32_max:.2e} "
        f"(f={diff32_f:.2e}, pol={diff32_p:.2e}, val={diff32_v:.2e}, misc={diff32_m:.2e})"
    )
    log(
        f"Dual-tail fp16 (amp_frozen=True, unfreeze=12) vs fp32 ref: raw max_diff={diff16_max:.2e} "
        f"(f={diff16_f:.2e} [|ref_f|_max={ref_f.abs().max():.1f}, mae={dt16_f_mae:.2e}], "
        f"pol={diff16_p:.2e} [|ref_pol|_max={ref_pol.abs().max():.1f}, legal_mae={dt16_p_mae:.2e}], "
        f"val={diff16_v:.2e}, misc={diff16_m:.2e})"
    )
    log(
        f"  fp16 calibrated diffs vs fp32 ref: legal_logp_max={dt16_lp_max:.2e}, legal_logp_mae={dt16_lp_mae:.2e}, "
        f"winrate_max={dt16_wr_max:.2e}, scoreLead_max={dt16_sl_max:.2e} | dt16 vs ref16 raw_max={diff16_vs_ref16:.2e}"
    )
    assert diff32_max < 1e-3, f"fp32 dual-tail equivalence failed: {diff32_max}"
    assert dt16_wr_max < 5e-3 and dt16_lp_mae < 5e-3, f"fp16 calibrated drift too high: wr={dt16_wr_max}, lp_mae={dt16_lp_mae}"

    # Check channels_last inference numerical consistency too
    cl_model = copy.deepcopy(active_model).cuda().eval().to(memory_format=torch.channels_last)
    bx64_cl = bx64.to(memory_format=torch.channels_last)
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.float16):
            cl_f, cl_pol, cl_val, cl_misc, _, _ = fk.katago_dual_tail_forward(
                cl_model, None, bx64_cl, gx64, None, unfreeze_from=18, amp_frozen=True, run_teacher=False
            )
    diff_cl = max(
        (cl_pol - ref_pol).abs().max().item(),
        (cl_val - ref_val).abs().max().item(),
        (cl_misc - ref_misc).abs().max().item(),
    )
    cl_lp_mae = (_pol_lp(cl_pol) - _pol_lp(ref_pol)).masked_select(~il64).abs().mean().item()
    cl_wr_max = (cl_val.float().softmax(1)[:, 0] - ref_val.float().softmax(1)[:, 0]).abs().max().item()
    log(
        f"Channels-last fp16 (tf32=False) vs fp32 ref: raw_max={diff_cl:.2e} | "
        f"legal_logp_mae={cl_lp_mae:.2e}, winrate_max={cl_wr_max:.2e}"
    )
    assert cl_wr_max < 5e-3 and cl_lp_mae < 5e-3, f"channels_last calibrated drift too high: wr={cl_wr_max}, lp_mae={cl_lp_mae}"

    # 5. Evaluate 10 real 1D games stats (top1, mean_logp, winrate, scoreLead)
    all_t1, all_lp, all_wr, all_sl, all_isown = [], [], [], [], []
    with torch.no_grad():
        for s in range(0, n_pos_10, 256):
            e = min(s + 256, n_pos_10)
            bx = unpacker.unpack(torch.from_numpy(fe["bits"][s:e]).cuda(), dtype=torch.float32)
            gx = torch.from_numpy(fe["glob"][s:e]).cuda().float()
            tb = torch.from_numpy(fe["tgts"][s:e]).cuda()
            _, pol, val, misc, _, _ = fk.katago_dual_tail_forward(
                active_model, None, bx, gx, None, unfreeze_from=18, amp_frozen=True, run_teacher=False
            )
            occ = (bx[:, 1] + bx[:, 2]).reshape(len(bx), 361)
            lp_t, _, t1_h, _, _, _ = sm.extract_policy_scalars(pol[:, 0, :], occ, tb)
            wr = val.float().softmax(dim=1)[:, 0]
            sl = misc.float()[:, 2] * 20.0
            all_t1.append(t1_h.cpu().numpy())
            all_lp.append(lp_t.cpu().numpy())
            all_wr.append(wr.cpu().numpy())
            all_sl.append(sl.cpu().numpy())
            all_isown.append(fe["isown"][s:e])

    arr_t1 = np.concatenate(all_t1)
    arr_lp = np.concatenate(all_lp)
    arr_wr = np.concatenate(all_wr)
    arr_sl = np.concatenate(all_sl)
    arr_own = np.concatenate(all_isown) == 1
    log(
        f"10-game train_1D stats (ALL {n_pos_10} moves): "
        f"top1={arr_t1.mean():.4f} | mean_logp={arr_lp.mean():.4f} | "
        f"wr mean={arr_wr.mean():.4f} (min={arr_wr.min():.4f}, max={arr_wr.max():.4f}) | "
        f"scoreLead mean={arr_sl.mean():.2f}, std={arr_sl.std():.2f}, abs_p50={np.median(np.abs(arr_sl)):.2f}"
    )
    log(
        f"10-game train_1D stats (OWN {arr_own.sum()} moves): "
        f"top1={arr_t1[arr_own].mean():.4f} | mean_logp={arr_lp[arr_own].mean():.4f} | "
        f"Recommended warmup gate mean_logp >= {arr_lp.mean() - 0.10:.2f} (real mean_logp={arr_lp.mean():.4f})"
    )

    # 6. Infer Benchmarks (bs=1024, cl=True, tf32=False; value+policy vs policy-only)
    log("\n--- Inference Benchmarks (fp16, cl=True, tf32=False) ---")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def run_infer_bench(bs_val: int, with_value: bool):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        bx_b = bx64[:1].expand(bs_val, -1, -1, -1).contiguous(memory_format=torch.channels_last)
        gx_b = gx64[:1].expand(bs_val, -1).contiguous()
        n_warm, n_rep = 3, 12
        with torch.no_grad():
            for _ in range(n_warm):
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    if with_value:
                        _ = fk.katago_dual_tail_forward(
                            cl_model, None, bx_b, gx_b, None, unfreeze_from=18, amp_frozen=True, run_teacher=False
                        )
                    else:
                        _ = fk.katago_dual_tail_policy_forward(
                            cl_model, None, bx_b, gx_b, None, unfreeze_from=18, amp_frozen=True, run_teacher=False
                        )
            torch.cuda.synchronize()
            t_s = time.time()
            for _ in range(n_rep):
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    if with_value:
                        _ = fk.katago_dual_tail_forward(
                            cl_model, None, bx_b, gx_b, None, unfreeze_from=18, amp_frozen=True, run_teacher=False
                        )
                    else:
                        _ = fk.katago_dual_tail_policy_forward(
                            cl_model, None, bx_b, gx_b, None, unfreeze_from=18, amp_frozen=True, run_teacher=False
                        )
            torch.cuda.synchronize()
            dt = time.time() - t_s
        ps = (n_rep * bs_val) / dt
        vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
        tag = "with_value_head" if with_value else "policy_only    "
        log(f"  [Infer ] bs={bs_val:4d} cl=True tf32=False {tag} -> {ps:6,.1f} pos/s | peak VRAM={vram:.2f} GB")
        return ps, vram

    infer_results = {}
    for bs_i in (1024, 512):
        for wv in (True, False):
            try:
                ps, vr = run_infer_bench(bs_i, wv)
                infer_results[(bs_i, wv)] = (ps, vr)
            except Exception as ex:
                log(f"  [Infer ] bs={bs_i:4d} with_value={wv} FAILED: {ex}")

    del cl_model
    torch.cuda.empty_cache()

    # 7. Train Benchmark: unfreeze_from=12, bs=128 + fp32 ResidualCondPolHead(n_prec_scalars=8, use_ctx=False, allow_pass_delta=False)
    log("\n--- Train Benchmark (unfreeze_from=12, bs=128, fp32 ResidualCondPolHead, dual-tail) ---")
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
    torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn

    def run_train_bench(unfreeze_from: int, bs_train: int = 128, policy_only_tail: bool = True):
        for p in active_model.parameters():
            p.requires_grad_(False)
        for b in active_model.blocks[unfreeze_from:]:
            for p in b.parameters():
                p.requires_grad_(True)
        active_model.eval()
        tail_ref = copy.deepcopy(active_model.blocks[unfreeze_from:]).cuda().eval()
        for p in tail_ref.parameters():
            p.requires_grad_(False)

        head = cp.ResidualCondPolHead(
            in_ch=384,
            mid=192,
            n_ctx=3,
            n_prec_scalars=8,
            nr=10,
            w_clip=1.5,
            use_ctx=False,
            allow_pass_delta=False,
        ).cuda()
        head.train()
        unfrozen_params = [p for b in active_model.blocks[unfreeze_from:] for p in b.parameters() if p.requires_grad]
        ref_anchors = [p.detach().clone() for p in unfrozen_params]
        opt = torch.optim.AdamW(
            [
                {"params": unfrozen_params, "lr": 2.0e-5, "weight_decay": 0.0},
                {"params": list(head.parameters()), "lr": 5.0e-4, "weight_decay": 1e-4},
            ]
        )
        bx_t = bx64[:1].expand(bs_train, -1, -1, -1).contiguous()
        gx_t = gx64[:1].expand(bs_train, -1).contiguous()
        occ_t = (bx_t[:, 1] + bx_t[:, 2]).reshape(bs_train, 361)
        tg_t = torch.randint(0, 361, (bs_train,), device="cuda")
        ctx_t = torch.zeros((bs_train, 3), device="cuda", dtype=torch.float32)
        prec_t = torch.zeros((bs_train, 8), device="cuda", dtype=torch.float32)
        ym = torch.randint(0, 10, (bs_train,), device="cuda")
        yb = torch.randint(0, 10, (bs_train // 8,), device="cuda")

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t_s = time.time()
        for it in range(18):
            if it == 4:
                torch.cuda.synchronize()
                t_s = time.time()
            opt.zero_grad(set_to_none=True)
            if policy_only_tail:
                f_stud, pol_t = fk.katago_dual_tail_policy_forward(
                    active_model,
                    tail_ref,
                    bx_t,
                    gx_t,
                    None,
                    unfreeze_from=unfreeze_from,
                    amp_frozen=True,
                    run_teacher=True,
                )
            else:
                f_stud, pol_t, _, _, _, _ = fk.katago_dual_tail_forward(
                    active_model,
                    tail_ref,
                    bx_t,
                    gx_t,
                    None,
                    unfreeze_from=unfreeze_from,
                    amp_frozen=True,
                    run_teacher=True,
                )
            _, lpt, _, _, _, _, a_m = head(
                f_stud,
                pol_t[:, 0, :].float(),
                occ_t,
                tg_t,
                ctx_t,
                prec_t,
                use_amp_head=False,
            )
            loss, _ = cp.condpol_bag_loss(
                lpt,
                a_m,
                head,
                ym,
                yb,
                bag_size=8,
                unfrozen_params=unfrozen_params,
                ref_anchors=ref_anchors,
                l2_coef=20.0,
                w_disc=1.0,
                w_bag_unw=0.25,
                w_bag_w=0.30,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(unfrozen_params + list(head.parameters()), 1.0)
            opt.step()
        torch.cuda.synchronize()
        dt = time.time() - t_s
        ps = (14 * bs_train) / dt
        vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
        est_20k_min = (20000 * bs_train) / max(ps, 1.0) / 60.0
        mode_s = "pol-only-tail" if policy_only_tail else "full-dual-tail"
        log(
            f"  [Train ] unfreeze_from={unfreeze_from} bs={bs_train} {mode_s:14s} fp32-head -> "
            f"{ps:5,.1f} pos/s | peak VRAM={vram:.2f} GB | est 20k-step GPU time={est_20k_min:.1f} min"
        )
        del head, opt, unfrozen_params, ref_anchors, tail_ref
        torch.cuda.empty_cache()
        return ps, vram

    tr_ps_12, tr_vram_12 = run_train_bench(unfreeze_from=12, bs_train=128, policy_only_tail=True)
    tr_ps_12_full, tr_vram_12_full = run_train_bench(unfreeze_from=12, bs_train=128, policy_only_tail=False)
    tr_ps_14, tr_vram_14 = run_train_bench(unfreeze_from=14, bs_train=128, policy_only_tail=True)

    log("\n--- Gate Check Summary ---")
    best_infer_ps = max((v[0] for v in infer_results.values()), default=0.0)
    log(f"  Train unfreeze_from=12 VRAM = {tr_vram_12:.2f} GB (target < 5.50 GB, hard limit < 6.50 GB)")
    log(f"  Best infer speed = {best_infer_ps:.1f} pos/s (target >= 400.0 pos/s)")
    if tr_vram_12 >= 6.50:
        log("  WARNING: Train VRAM >= 6.50 GB HARD LIMIT!")
    elif tr_vram_12 >= 5.50:
        log("  NOTE: Train VRAM between 5.50 GB and 6.50 GB.")
    else:
        log("  PASS: Train VRAM comfortably < 5.50 GB.")
    if best_infer_ps < 400.0:
        log("  WARNING: Best infer throughput < 400 pos/s!")
    else:
        log("  PASS: Infer throughput >= 400 pos/s.")

    tmp_rep = REPORT_PATH + ".tmp"
    with open(tmp_rep, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp_rep, REPORT_PATH)
    log(f"Saved report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
