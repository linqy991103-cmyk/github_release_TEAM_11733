# =============================================================================
# AI CUP 2026 圍棋棋力預測 — B500 Step 2: 下載 KataGo/python 與 b18c384nbt-humanv0.ckpt + 驗證與壓測
# 程式版本：B-v5.0.0-kgsetup   建立日期：2026-11-22
# 輸出報告：D:\圍棋\分支B\work\B500_katago_setup.txt
# 嚴格唯讀：不修改 D:\圍棋\Claude\ 或 D:\圍棋\ChatGPT\ 任何檔案
# =============================================================================

import os
import re
import sys
import stat
import time
import shutil
import urllib.request
import subprocess
import datetime
import warnings
from multiprocessing import Pool
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

KG_DIR = r"D:\圍棋\分支B\katago_py"
KG_PKG = os.path.join(KG_DIR, "katago")
CKPT_PATH = os.path.join(KG_DIR, "b18c384nbt-humanv0.ckpt")
TEMP_DIR = r"C:\Temp\katago_branchB"
CKPT_ASCII = os.path.join(TEMP_DIR, "b18c384nbt-humanv0.ckpt")
CKPT_URL = "https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.ckpt"

OUT_DIR = r"D:\圍棋\分支B\work"
REPORT_PATH = os.path.join(OUT_DIR, "B500_katago_setup.txt")
TRAIN_1D_CSV = r"D:\圍棋\Data_set\棋力預測\train\train_1D.csv"

os.makedirs(KG_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

MV_RE = re.compile(r";([BW])\[([a-s]{0,2})\]")
HANDI = {
    2: [(15, 3), (3, 15)], 3: [(15, 3), (3, 15), (3, 3)], 4: [(15, 3), (3, 15), (3, 3), (15, 15)],
    5: [(15, 3), (3, 15), (3, 3), (15, 15), (9, 9)], 6: [(15, 3), (3, 15), (3, 3), (15, 15), (3, 9), (15, 9)],
    7: [(15, 3), (3, 15), (3, 3), (15, 15), (3, 9), (15, 9), (9, 9)],
    8: [(15, 3), (3, 15), (3, 3), (15, 15), (3, 9), (15, 9), (9, 3), (9, 15)],
    9: [(x, y) for x in (3, 9, 15) for y in (3, 9, 15)],
}

_F_CPU = None


def _rm_readonly(func, path, exc_info):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def parse_sgf(sgf):
    m = re.search(r"HD\[(\d+)\]", sgf)
    hd = int(m.group(1)) if m else 0
    mv = [(c, ord(s[0]) - 97, ord(s[1]) - 97) if len(s) == 2 else (c, -1, -1) for c, s in MV_RE.findall(sgf)]
    return mv, hd


def rules_for(hd):
    return {
        "koRule": "KO_SIMPLE", "scoringRule": "SCORING_AREA", "taxRule": "TAX_NONE",
        "multiStoneSuicideLegal": True, "hasButton": False, "encorePhase": 0,
        "passWouldEndPhase": False, "whiteKomi": 7.5 if hd == 0 else 0.5, "asymPowersOfTwo": 0.0,
    }


def _cpu_init(config):
    global _F_CPU
    if KG_DIR not in sys.path:
        sys.path.insert(0, KG_DIR)
    from katago.game.features import Features
    _F_CPU = Features(config, 19)


def _cpu_feat_game(item):
    sgf, color = item
    from katago.game.board import Board
    F_feat = _F_CPU
    mv, hd = parse_sgf(sgf)
    rules = rules_for(hd)
    b = Board(19)
    if hd >= 2:
        for x, y in HANDI.get(hd, HANDI[9]):
            b.set_stone(Board.BLACK, b.loc(x, y))
        b.set_pla(Board.WHITE)
    boards, moves = [b.copy()], []
    C, G = F_feat.bin_input_shape[0], F_feat.global_input_shape[0]
    bins, globs, tgts, isb, isown = [], [], [], [], []
    for t, (c, x, y) in enumerate(mv):
        pla = Board.BLACK if c == "B" else Board.WHITE
        if b.pla != pla:
            b.set_pla(pla)
            boards[-1] = b.copy()
        loc = Board.PASS_LOC if x < 0 else b.loc(x, y)
        bi = np.zeros([1, 361, C], np.float32)
        gi = np.zeros([1, G], np.float32)
        F_feat.fill_row_features(b, pla, Board.get_opp(pla), boards, moves, len(moves), rules, bi, gi, 0)
        bins.append(np.packbits(bi.reshape(19, 19, C).transpose(2, 0, 1).reshape(-1) > 0.5))
        globs.append(gi[0].astype(np.float16))
        tgts.append(361 if x < 0 else y * 19 + x)
        isb.append(c == "B")
        isown.append(c == color)
        try:
            b.play(pla, loc)
        except Exception:
            break
        moves.append((pla, loc))
        boards.append(b.copy())
    if not bins:
        return None
    return (np.stack(bins), np.stack(globs), np.array(tgts, np.int16), np.array(isb), np.array(isown))


def split_forward_humanv0(model, input_spatial, input_global, input_meta, unfreeze_from=14):
    """完全對齊 katago.train.model_pytorch.Model.forward，在前段 frozen_blocks 包裝 no_grad + detach。"""
    mask = input_spatial[:, 0:1, :, :].contiguous()
    mask_sum_hw = torch.sum(mask, dim=(2, 3), keepdim=True)
    mask_sum = torch.sum(mask)
    orig_mask = mask
    orig_mask_sum_hw = mask_sum_hw
    orig_mask_sum = mask_sum

    with torch.no_grad():
        x_spatial = model.conv_spatial(input_spatial)
        x_global = model.linear_global(input_global).unsqueeze(-1).unsqueeze(-1)
        out = x_spatial + x_global
        if model.metadata_encoder is not None:
            x_meta = model.metadata_encoder.forward(input_meta, None)
            out = out + x_meta.unsqueeze(-1).unsqueeze(-1)

        block_shared_data = {}
        if getattr(model, "gab_template_mlp", None) is not None:
            from katago.train.model_pytorch import GAB_TEMPLATES, GABTemplateData
            templates = model.gab_template_mlp(mask.shape[2] * mask.shape[3])
            block_shared_data[GAB_TEMPLATES] = GABTemplateData(templates=templates)
        if getattr(model, "tab_module", None) is not None:
            from katago.train.model_pytorch import TAB_KQ, TABKeyQueryData
            tab_keys, tab_queries = model.tab_module(out, mask)
            block_shared_data[TAB_KQ] = TABKeyQueryData(keys=tab_keys, queries=tab_queries)

        for i in range(unfreeze_from):
            residual = model.blocks[i](
                out, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum,
                extra_outputs=None, block_shared_data=block_shared_data,
            )
            out = out + residual

    out = out.detach()
    for i in range(unfreeze_from, len(model.blocks)):
        residual = model.blocks[i](
            out, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum,
            extra_outputs=None, block_shared_data=block_shared_data,
        )
        out = out + residual

    out = model.norm_trunkfinal(out, mask=orig_mask, mask_sum_hw=orig_mask_sum_hw, mask_sum=orig_mask_sum)
    out = model.act_trunkfinal(out)

    with torch.amp.autocast("cuda", enabled=False):
        out_fp32 = out.float()
        mask_fp32 = orig_mask.float()
        mask_sum_hw_fp32 = orig_mask_sum_hw.float()
        mask_sum_fp32 = orig_mask_sum.float() if isinstance(orig_mask_sum, torch.Tensor) else orig_mask_sum
        input_global_fp32 = input_global.float()

        out_policy = model.policy_head(
            out_fp32, mask=mask_fp32, mask_sum_hw=mask_sum_hw_fp32, mask_sum=mask_sum_fp32, extra_outputs=None,
        )
        (
            out_value,
            out_miscvalue,
            out_moremiscvalue,
            out_ownership,
            out_scoring,
            out_futurepos,
            out_seki,
            out_scorebelief_logprobs,
        ) = model.value_head(
            out_fp32, mask=mask_fp32, mask_sum_hw=mask_sum_hw_fp32, mask_sum=mask_sum_fp32,
            input_global=input_global_fp32, extra_outputs=None,
        )
    return out_fp32, out_policy, out_value, out_miscvalue, out_ownership, out_scoring


def main():
    t0 = time.time()
    fh = open(REPORT_PATH, "w", encoding="utf-8")

    def log(msg=""):
        line = f"[{time.time()-t0:6.1f}s] {msg}"
        print(line, flush=True)
        fh.write(line + "\n")
        fh.flush()

    log("=" * 84)
    log("B500 Step 2: KataGo Python + b18c384nbt-humanv0.ckpt 安裝、驗證與壓測")
    log("=" * 84)

    # 1. 安裝 KataGo/python/katago 到 D:\圍棋\分支B\katago_py\katago
    load_model_py = os.path.join(KG_PKG, "train", "load_model.py")
    if not os.path.exists(load_model_py):
        repo_tmp = r"D:\圍棋\分支B\katago_repo_tmp"
        if os.path.exists(repo_tmp):
            shutil.rmtree(repo_tmp, onerror=_rm_readonly)
        log("透過 git sparse-checkout 下載 lightvector/KataGo python/katago ...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
             "https://github.com/lightvector/KataGo.git", repo_tmp],
            check=True,
        )
        subprocess.run(["git", "-C", repo_tmp, "sparse-checkout", "set", "python/katago"], check=True)
        shutil.copytree(os.path.join(repo_tmp, "python", "katago"), KG_PKG, dirs_exist_ok=True)
        shutil.rmtree(repo_tmp, onerror=_rm_readonly)
        log(f"katago 套件複製完成：{KG_PKG}")
    else:
        log(f"偵測到既有 katago 套件：{KG_PKG}")

    # 2. 下載 b18c384nbt-humanv0.ckpt (308.8 MB)
    if not os.path.exists(CKPT_PATH) or os.path.getsize(CKPT_PATH) < 300 * 1024 * 1024:
        log(f"下載 b18c384nbt-humanv0.ckpt 至 {CKPT_PATH} ...")
        tmp_ckpt = CKPT_PATH + ".tmp"
        req = urllib.request.Request(CKPT_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_ckpt, "wb") as out_f:
            shutil.copyfileobj(resp, out_f, length=1024 * 1024)
        os.replace(tmp_ckpt, CKPT_PATH)
        log(f"下載完成：size={os.path.getsize(CKPT_PATH) / (1024**2):.1f} MB")
    else:
        log(f"偵測到既有 checkpoint：{CKPT_PATH} ({os.path.getsize(CKPT_PATH) / (1024**2):.1f} MB)")

    # 3. 載入與結構檢查
    if KG_DIR not in sys.path:
        sys.path.insert(0, KG_DIR)
    from katago.train.load_model import load_model
    from katago.game.features import Features
    from katago.game.sgfmetadata import SGFMetadata

    try:
        model, _, _ = load_model(CKPT_PATH, use_swa=False, device="cuda", pos_len=19, verbose=False)
        used_ckpt = CKPT_PATH
    except Exception as ex:
        log(f"中文路徑直接 load_model 失敗 ({ex})，鏡像至 {CKPT_ASCII}...")
        shutil.copy2(CKPT_PATH, CKPT_ASCII)
        model, _, _ = load_model(CKPT_ASCII, use_swa=False, device="cuda", pos_len=19, verbose=False)
        used_ckpt = CKPT_ASCII

    model.eval()
    log(f"成功載入模型：{used_ckpt}")
    log(f"len(model.blocks)={len(model.blocks)}, block_types={[type(b).__name__ for b in model.blocks]}")
    log(f"model.config keys={sorted(list(model.config.keys()))}")
    for k in ["version", "trunk_num_channels", "norm_kind", "use_fixup", "use_brenorm",
              "use_trunk_residual_backout", "has_intermediate_head", "transformer_seq_layout",
              "use_rw_registers", "use_trunk_channel_gate", "metadata_encoder"]:
        if k in model.config:
            log(f"  config['{k}'] = {model.config[k]}")
    log(f"total params={sum(p.numel() for p in model.parameters()):,}")

    # 3B. split_forward_humanv0 數值等價性檢查 (random batch, eval mode)
    torch.manual_seed(42)
    B_chk = 8
    meta_ex = torch.tensor(SGFMetadata(
        inverseBRank=9, inverseWRank=9, bIsHuman=True, wIsHuman=True,
        gameRatednessIsUnknown=True, tcIsUnknown=False, tcIsByoYomi=True,
        mainTimeSeconds=600, periodTimeSeconds=30, byoYomiPeriods=3,
        gameDate=datetime.date(2021, 6, 1), source=SGFMetadata.SOURCE_FOX,
    ).get_metadata_row(nextPlayer="b", boardArea=361), device="cuda", dtype=torch.float32).unsqueeze(0).expand(B_chk, -1).contiguous()
    bits_chk = (torch.rand(B_chk, 22, 19, 19, device="cuda") > 0.7).float()
    bits_chk[:, 0] = 1.0  # on-board mask
    g_chk = torch.randn(B_chk, model.config.get("num_global_features", 19), device="cuda")
    # 獲取 real input shape from Features
    F_feat = Features(model.config, 19)
    log(f"Features.bin_input_shape={F_feat.bin_input_shape}, global_input_shape={F_feat.global_input_shape}")
    g_chk = torch.randn(B_chk, F_feat.global_input_shape[0], device="cuda")

    cap = {}
    hk = model.act_trunkfinal.register_forward_hook(lambda m, i, o: cap.__setitem__("tf", o))
    with torch.no_grad():
        ref_all = model(bits_chk, g_chk, input_meta=meta_ex)
    hk.remove()
    ref_main = ref_all[0]
    log(f"model() 輸出結構：len(ref_all)={len(ref_all)}, len(ref_all[0])={len(ref_main)}")
    for idx_o, el in enumerate(ref_main):
        log(f"  ref_main[{idx_o}]: {None if el is None else tuple(el.shape)}")

    with torch.no_grad():
        sf_tf, sf_pol, sf_val, sf_misc, sf_own, sf_sc = split_forward_humanv0(model, bits_chk, g_chk, meta_ex, unfreeze_from=14)
    d_tf = float((sf_tf - cap["tf"].float()).abs().max())
    d_pol = float((sf_pol - ref_main[0].float()).abs().max())
    d_val = float((sf_val - ref_main[1].float()).abs().max())
    d_own = float((sf_own - ref_main[4].float()).abs().max())
    log(f"split_forward_humanv0 等價差異: max_diff trunk_final={d_tf:.2e}, policy={d_pol:.2e}, value={d_val:.2e}, ownership={d_own:.2e}")
    assert max(d_tf, d_pol, d_val, d_own) < 1e-3, f"split_forward 誤差超標！{max(d_tf, d_pol, d_val, d_own)}"

    # 4. 10 盤真實 train_1D.csv 棋譜驗證 + metadata SGFMetadata 測試
    df1d = pd.read_csv(TRAIN_1D_CSV, usecols=["color", "sgf_content"], dtype=str, nrows=50)
    real_items = []
    for sgf_s, clr_s in zip(df1d["sgf_content"], df1d["color"]):
        _, hd = parse_sgf(sgf_s)
        if hd <= 1:
            real_items.append((sgf_s, clr_s))
        if len(real_items) >= 10:
            break
    _cpu_init(model.config)
    real_res = [_cpu_feat_game(it) for it in real_items]
    real_res = [r for r in real_res if r is not None]
    shifts = torch.arange(7, -1, -1, device="cuda", dtype=torch.uint8)
    P_np = np.concatenate([r[0] for r in real_res])
    Gl_np = np.concatenate([r[1] for r in real_res])
    Tg_np = np.concatenate([r[2] for r in real_res])
    Bk_np = np.concatenate([r[3] for r in real_res])

    metab = torch.tensor(SGFMetadata(
        inverseBRank=9, inverseWRank=9, bIsHuman=True, wIsHuman=True,
        gameRatednessIsUnknown=True, tcIsUnknown=False, tcIsByoYomi=True,
        mainTimeSeconds=600, periodTimeSeconds=30, byoYomiPeriods=3,
        gameDate=datetime.date(2021, 6, 1), source=SGFMetadata.SOURCE_FOX,
    ).get_metadata_row(nextPlayer="b", boardArea=361), device="cuda", dtype=torch.float32)
    metaw = torch.tensor(SGFMetadata(
        inverseBRank=9, inverseWRank=9, bIsHuman=True, wIsHuman=True,
        gameRatednessIsUnknown=True, tcIsUnknown=False, tcIsByoYomi=True,
        mainTimeSeconds=600, periodTimeSeconds=30, byoYomiPeriods=3,
        gameDate=datetime.date(2021, 6, 1), source=SGFMetadata.SOURCE_FOX,
    ).get_metadata_row(nextPlayer="w", boardArea=361), device="cuda", dtype=torch.float32)

    lps_r, top1_r, wr_r, sl_r, own_min, own_max = [], [], [], [], [], []
    with torch.no_grad():
        for i in range(0, len(Tg_np), 256):
            idx = slice(i, min(i + 256, len(Tg_np)))
            px = torch.from_numpy(P_np[idx]).cuda()
            bits = ((px.unsqueeze(-1) >> shifts) & 1).flatten(1)[:, :22 * 361].float().view(-1, 22, 19, 19)
            gx = torch.from_numpy(Gl_np[idx].astype(np.float32)).cuda()
            bx = torch.from_numpy(Bk_np[idx]).cuda()
            mx = torch.where(bx.view(-1, 1), metab.view(1, -1), metaw.view(1, -1))
            with torch.amp.autocast("cuda", dtype=torch.float16):
                _, sp, sv, sm, so, _ = split_forward_humanv0(model, bits, gx, mx, unfreeze_from=14)
            pl = sp[:, 0, :].float()
            occ = torch.zeros(len(gx), 362, dtype=torch.bool, device="cuda")
            occ[:, :361] = (bits[:, 1] + bits[:, 2]).flatten(1) > 0
            pl = pl.masked_fill(occ, -1e4)
            at = torch.from_numpy(Tg_np[idx].astype(np.int64)).cuda()
            lps_r.extend(pl.log_softmax(1).gather(1, at[:, None]).squeeze(1).cpu().tolist())
            top1_r.extend((pl.argmax(1) == at).cpu().tolist())
            vp = sv.float().softmax(1)
            wr_r.extend(vp[:, 0].cpu().tolist())
            sl_r.extend((sm.float()[:, 2] * 20.0).cpu().tolist())
            ow = torch.tanh(so.float())
            own_min.append(float(ow.min()))
            own_max.append(float(ow.max()))
    log(f"10 盤 train_1D ({len(Tg_np)} 手) 真實棋譜驗證: top1={np.mean(top1_r):.4f} | mean_logp={np.mean(lps_r):.4f} "
        f"| winrate=[{min(wr_r):.3f},{max(wr_r):.3f}] | sl_scaled=[{min(sl_r):.1f},{max(sl_r):.1f}] | own=[{min(own_min):.3f},{max(own_max):.3f}]")

    # 5. RTX 3060 Ti GPU 吞吐與顯存壓測
    log("\n--- RTX 3060 Ti GPU 吞吐與顯存基準 ---")
    def bench_infer(bs, dtype):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        bx = bits_chk[:1].expand(bs, -1, -1, -1).contiguous()
        gx = g_chk[:1].expand(bs, -1).contiguous()
        mx = metab.view(1, -1).expand(bs, -1).contiguous()
        with torch.no_grad():
            for _ in range(3):
                with torch.amp.autocast("cuda", dtype=dtype):
                    _ = split_forward_humanv0(model, bx, gx, mx, unfreeze_from=18)
            torch.cuda.synchronize()
            ts = time.time()
            for _ in range(15):
                with torch.amp.autocast("cuda", dtype=dtype):
                    _ = split_forward_humanv0(model, bx, gx, mx, unfreeze_from=18)
            torch.cuda.synchronize()
            dt = time.time() - ts
        ps = (15 * bs) / dt
        vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
        log(f"  [Infer ] bs={bs:3d} {str(dtype).split('.')[-1]:8s} -> {ps:6,.0f} pos/s | peak VRAM={vram:.2f} GB")

    for bs_i in (256, 512):
        for dt_i in (torch.float16, torch.bfloat16):
            try:
                bench_infer(bs_i, dt_i)
            except Exception as ex:
                log(f"  [Infer ] bs={bs_i:3d} {dt_i} FAILED: {ex}")

    # 測試 unfreeze_from=14 & 12 訓練速度 + VRAM
    class TinyDualHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = torch.nn.Conv2d(384, 160, 3, padding=1)
            self.c2 = torch.nn.Conv2d(160, 10, 1)
            self.lp = torch.nn.Linear(160, 10)
            self.mlp = torch.nn.Sequential(torch.nn.Linear(384 * 3, 256), torch.nn.SiLU(), torch.nn.Linear(256, 10))
        def forward(self, tf, pl, tg):
            h = F.silu(self.c1(tf))
            lg = pl.unsqueeze(1) + torch.cat([self.c2(h).flatten(2), self.lp(h.mean((2, 3))).unsqueeze(-1)], 2)
            lp = F.log_softmax(lg, 2).gather(2, tg.view(-1, 1, 1).expand(-1, 10, 1))[:, :, 0]
            b = tf.shape[0]
            fp = tf.flatten(2).gather(2, tg.clamp(max=360).view(b, 1, 1).expand(-1, 384, 1)).squeeze(2)
            fm = tf.mean((2, 3))
            z = self.mlp(torch.cat([fp, fm, fp - fm], 1))
            return lp, z

    def bench_train(unfreeze_from, bs, dtype):
        for p in model.parameters():
            p.requires_grad_(False)
        for b in model.blocks[unfreeze_from:]:
            for p in b.parameters():
                p.requires_grad_(True)
        head = TinyDualHead().cuda()
        params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
        opt = torch.optim.AdamW(params, lr=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))
        bx = bits_chk[:1].expand(bs, -1, -1, -1).contiguous()
        gx = g_chk[:1].expand(bs, -1).contiguous()
        mx = metab.view(1, -1).expand(bs, -1).contiguous()
        tg = torch.randint(0, 361, (bs,), device="cuda")
        yy = torch.randint(0, 10, (bs,), device="cuda")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model.eval()  # 凍結所有 BN/brenorm 統計，僅更新權重
        head.train()
        for it in range(15):
            if it == 3:
                torch.cuda.synchronize()
                ts = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=dtype):
                tf, sp, _, _, _, _ = split_forward_humanv0(model, bx, gx, mx, unfreeze_from=unfreeze_from)
                lp, zd = head(tf, sp[:, 0, :], tg)
                loss = -lp.gather(1, yy[:, None]).mean() + F.cross_entropy(lp, yy) + F.cross_entropy(zd, yy)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize()
        dt = time.time() - ts
        ps = (12 * bs) / dt
        vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
        log(f"  [Train ] unfreeze={unfreeze_from} bs={bs:3d} {str(dtype).split('.')[-1]:8s} -> {ps:6,.0f} pos/s | peak VRAM={vram:.2f} GB")
        del head, opt, scaler
        torch.cuda.empty_cache()

    for uf, bs_list in [(14, [128, 256]), (12, [128])]:
        for bs_t in bs_list:
            for dt_t in (torch.float16, torch.bfloat16):
                try:
                    bench_train(uf, bs_t, dt_t)
                except Exception as ex:
                    log(f"  [Train ] unfreeze={uf} bs={bs_t:3d} {dt_t} FAILED: {ex}")

    # 6. CPU 特徵建構吞吐壓測 (200 盤全部手, Pool 12 workers)
    df200 = pd.read_csv(TRAIN_1D_CSV, usecols=["color", "sgf_content"], dtype=str, nrows=200)
    items200 = list(zip(df200["sgf_content"].tolist(), df200["color"].tolist()))
    tc0 = time.time()
    with Pool(12, initializer=_cpu_init, initargs=(model.config,)) as pool:
        res200 = pool.map(_cpu_feat_game, items200, chunksize=8)
    dt_cpu = time.time() - tc0
    npos200 = sum(len(r[2]) for r in res200 if r is not None)
    log(f"\n[CPU 特徵壓測] 12 workers x 200 盤全部手 ({npos200:,} pos) -> {dt_cpu:.2f}s ({200/dt_cpu:.1f} games/s, {npos200/dt_cpu:,.0f} pos/s)")

    log(f"\nStep 2 設定與壓測全部完成，總耗時 {time.time()-t0:.1f}s -> {REPORT_PATH}")
    fh.close()


if __name__ == "__main__":
    main()
