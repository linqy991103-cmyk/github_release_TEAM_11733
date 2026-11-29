"""Step 4.0 shared module v2: GroupNorm-stabilized Residual 10-rank Conditional Policy Head + Bayes bag loss."""

import sys
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

PASS_POS = 361


class ResidualCondPolHead(nn.Module):
    """GroupNorm-stabilized residual 10-rank conditional policy head anchored to pristine `pl`."""

    def __init__(
        self,
        in_ch: int,
        mid: int = 192,
        n_ctx: int = 3,
        n_prec_scalars: int = 6,
        nr: int = 10,
        w_clip: float = 1.5,
        use_ctx: bool = True,
        allow_pass_delta: bool = True,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.mid = mid
        self.n_ctx = n_ctx
        self.n_prec_scalars = n_prec_scalars
        self.nr = nr
        self.w_clip = float(w_clip)
        self.use_ctx = bool(use_ctx)
        self.allow_pass_delta = bool(allow_pass_delta)

        ng = 16 if (mid % 16 == 0) else max(1, math.gcd(16, mid))
        self.c1 = nn.Conv2d(in_ch, mid, 3, padding=1)
        self.gn1 = nn.GroupNorm(ng, mid)
        self.act1 = nn.Mish()

        self.ctx_fc = nn.Linear(2 * mid + n_ctx, mid) if self.use_ctx else None
        self.c_res = nn.Conv2d(mid, mid, 3, padding=1)
        self.gn2 = nn.GroupNorm(ng, mid)
        self.act2 = nn.Mish()
        self.res_gate = nn.Parameter(torch.zeros(1))

        # Zero-initialized residual policy outputs -> step-0 output matches `pl.unsqueeze(1)` bit-exact
        if self.allow_pass_delta:
            self.c2 = nn.Conv2d(mid, nr, 1)
            self.lp_pass = nn.Linear(mid, nr)
            nn.init.zeros_(self.c2.weight)
            nn.init.zeros_(self.c2.bias)
            nn.init.zeros_(self.lp_pass.weight)
            nn.init.zeros_(self.lp_pass.bias)
        else:
            self.c2 = nn.Conv2d(mid, nr, 1, bias=False)
            self.lp_pass = None
            nn.init.zeros_(self.c2.weight)

        # Decoupled move precision head -> step-0 a_m == 0.0 and w_m == 1.0
        prec_dim = mid + nr + n_prec_scalars
        self.prec_norm = nn.LayerNorm(prec_dim)
        self.prec_fc1 = nn.Linear(prec_dim, 96)
        self.prec_act = nn.SiLU()
        self.prec_out = nn.Linear(96, 1)
        nn.init.zeros_(self.prec_out.weight)
        nn.init.zeros_(self.prec_out.bias)

    def _compute_trunk(self, f_in, ctx):
        h0 = self.act1(self.gn1(self.c1(f_in)))
        if self.use_ctx:
            h_mean = h0.mean((2, 3))
            h_max = h0.amax((2, 3))
            ctx_shift = self.ctx_fc(torch.cat([h_mean, h_max, ctx.to(h_mean.dtype)], dim=1)).unsqueeze(-1).unsqueeze(-1)
            h_in = h0 + ctx_shift
        else:
            h_in = h0
        h = h0 + self.res_gate * self.act2(self.gn2(self.c_res(h_in)))
        h_pool = h.mean((2, 3))
        d = self.c2(h).flatten(2)  # (B, NR, 361)
        dp = self.lp_pass(h_pool).unsqueeze(-1) if self.allow_pass_delta else None
        return h, h_pool, d, dp

    def forward(self, f_trunk, pl, occ_board, tgt, ctx, prec_scalars, use_amp_head: bool = False):
        bs = f_trunk.shape[0]
        use_bf16 = bool(use_amp_head and f_trunk.is_cuda)

        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h, h_pool, d, dp = self._compute_trunk(f_trunk, ctx)
        else:
            with torch.amp.autocast("cuda", enabled=False):
                h, h_pool, d, dp = self._compute_trunk(f_trunk.float(), ctx)

        with torch.amp.autocast("cuda", enabled=False):
            il = torch.zeros((bs, 362), device=d.device, dtype=torch.bool)
            il[:, :361] = occ_board > 0.5
            d_fp32 = d.float()
            if self.allow_pass_delta:
                dp_fp32 = dp.float()
            else:
                legal_f = (~il[:, :361]).float().unsqueeze(1)  # (B, 1, 361)
                d_mean = (d_fp32 * legal_f).sum(dim=2, keepdim=True) / legal_f.sum(dim=2, keepdim=True).clamp(min=1.0)
                d_fp32 = d_fp32 - d_mean
                dp_fp32 = torch.zeros((bs, self.nr, 1), device=d_fp32.device, dtype=torch.float32)

            pl_fp32 = pl.float()
            lg_raw = pl_fp32.unsqueeze(1) + torch.cat([d_fp32, dp_fp32], dim=2)
            lg_masked = lg_raw.masked_fill(il.unsqueeze(1), -1e9)
            lp = F.log_softmax(lg_masked, dim=2)  # (B, NR, 362)

            tgt_l = tgt.long()
            lpt = lp.gather(2, tgt_l.view(-1, 1, 1).expand(-1, self.nr, 1)).squeeze(2)  # (B, NR)

            lp_det = lp.detach()
            lpt_det = lpt.detach()
            lmax = lp_det.amax(dim=2)
            gap_r = lpt_det - lmax
            top1_r = (lp_det.argmax(dim=2) == tgt_l.unsqueeze(1)).float()
            ent_r = -(lp_det.exp() * lp_det.clamp(min=-30.0)).sum(dim=2)

            # Completely detached precision head inputs so weight learning cannot fight policy residuals
            h_flat_det = h.detach().float().flatten(2)
            tgt_c = tgt_l.clamp(max=360)
            h_mv = h_flat_det.gather(2, tgt_c[:, None, None].expand(-1, self.mid, 1)).squeeze(2)
            is_pass = (tgt_l == PASS_POS).unsqueeze(1)
            h_mv = torch.where(is_pass, h_pool.detach().float(), h_mv)

            lpt_c = lpt_det - lpt_det.mean(dim=1, keepdim=True)
            prec_in = torch.cat([h_mv, lpt_c, prec_scalars.float().detach()], dim=1)
            a_m = self.prec_out(self.prec_act(self.prec_fc1(self.prec_norm(prec_in)))).squeeze(1)
            w_m = torch.exp(a_m.clamp(-self.w_clip, self.w_clip))

        return lg_raw, lpt, gap_r, top1_r, ent_r, w_m, a_m


def condpol_bag_loss(
    lpt,
    a_m,
    head,
    ym,
    yb,
    bag_size: int = 8,
    unfrozen_params=None,
    ref_anchors=None,
    l2_coef: float = 1.0,
    w_disc: float = 1.0,
    w_bag_unw: float = 0.25,
    w_bag_w: float = 0.30,
):
    """Exact Bayes summed bag loss + move generative & discriminative CE + L2 backbone anchoring."""
    bs = lpt.shape[0]
    n_bags = bs // bag_size

    l_gen = -lpt[torch.arange(bs, device=lpt.device), ym].mean()
    l_disc = F.cross_entropy(lpt, ym)

    lpt_b = lpt.view(n_bags, bag_size, head.nr)
    bag_unw = lpt_b.sum(dim=1)
    l_bag_unw = F.cross_entropy(bag_unw, yb, label_smoothing=0.02)

    a_b = a_m.view(n_bags, bag_size).clamp(-2.5, 2.5)
    w_b = (bag_size * F.softmax(a_b, dim=1)).unsqueeze(-1)
    bag_w = (w_b * lpt_b.detach()).sum(dim=1)
    l_bag_w = F.cross_entropy(bag_w, yb, label_smoothing=0.02)

    total = 1.0 * l_gen + w_disc * l_disc + w_bag_unw * l_bag_unw + w_bag_w * l_bag_w
    if unfrozen_params is not None and ref_anchors is not None and len(unfrozen_params) > 0:
        l2_anc = torch.zeros((), device=lpt.device)
        for p, p0 in zip(unfrozen_params, ref_anchors):
            l2_anc = l2_anc + (p - p0).square().mean()
        l2_anc = l2_anc / len(unfrozen_params)
        total = total + l2_coef * l2_anc

    return total, {
        "gen": float(l_gen.item()),
        "disc": float(l_disc.item()),
        "bag_unw": float(l_bag_unw.item()),
        "bag_w": float(l_bag_w.item()),
        "bag_unw_acc": float((bag_unw.detach().argmax(dim=1) == yb).float().mean().item()),
        "bag_w_acc": float((bag_w.detach().argmax(dim=1) == yb).float().mean().item()),
        "w_std": float(w_b.detach().std().item()),
    }


def _test_mode(dev, bs, pl, occ, tgt, ctx, ps, use_ctx: bool, allow_pass_delta: bool):
    f = torch.randn(bs, 256, 19, 19, device=dev, requires_grad=True)
    head = ResidualCondPolHead(
        in_ch=256, mid=192, n_ctx=3, n_prec_scalars=6, nr=10,
        use_ctx=use_ctx, allow_pass_delta=allow_pass_delta,
    ).to(dev)

    lg_raw, lpt, _, _, _, w_m, a_m = head(f, pl, occ, tgt, ctx, ps, use_amp_head=False)
    max_diff = float((lg_raw - pl.unsqueeze(1)).abs().max().item())
    w_diff = float((w_m - 1.0).abs().max().item())
    a_diff = float(a_m.abs().max().item())
    print(f"[use_ctx={use_ctx}, allow_pass={allow_pass_delta}] Step-0 MaxDiff={max_diff:.2e}, max|w-1|={w_diff:.2e}, max|a|={a_diff:.2e}")
    assert max_diff == 0.0 and w_diff == 0.0 and a_diff == 0.0

    with torch.no_grad():
        lg_amp, _, _, _, _, wm_amp, _ = head(f, pl, occ, tgt, ctx, ps, use_amp_head=True)
        amp_diff = float((lg_amp - pl.unsqueeze(1)).abs().max().item())
        assert amp_diff == 0.0 and float((wm_amp - 1.0).abs().max().item()) == 0.0

    if not allow_pass_delta:
        with torch.no_grad():
            head.c2.weight.normal_(0.0, 0.05)
            lg_p, _, _, _, _, _, _ = head(f, pl, occ, tgt, ctx, ps, use_amp_head=False)
            pass_diff = float((lg_p[:, :, PASS_POS] - pl[:, PASS_POS:PASS_POS + 1]).abs().max().item())
            legal = (occ < 0.5).unsqueeze(1)
            delta_b = lg_p[:, :, :361] - pl[:, :361].unsqueeze(1)
            mean_leg = (delta_b * legal).sum(dim=2) / legal.sum(dim=2).clamp(min=1.0)
            dc_shift = float(mean_leg.abs().max().item())
            print(f"  Perturb check: max|PASS_diff|={pass_diff:.2e}, max|legal_mean_delta|={dc_shift:.2e}")
            assert pass_diff == 0.0, f"PASS logit changed: {pass_diff}"
            assert dc_shift < 1e-5, f"Non-zero DC shift on legal moves: {dc_shift}"
            head.c2.weight.zero_()
        _, lpt, _, _, _, _, a_m = head(f, pl, occ, tgt, ctx, ps, use_amp_head=False)

    yb = torch.randint(0, 10, (bs // 8,), device=dev)
    ym = yb.repeat_interleave(8)
    loss, info = condpol_bag_loss(
        lpt, a_m, head, ym, yb, bag_size=8, w_disc=0.50, w_bag_unw=0.05, w_bag_w=0.30
    )
    loss.backward()
    grad_norms = [float(p.grad.norm().item()) for p in head.parameters() if p.grad is not None]
    assert torch.isfinite(loss).item() and f.grad is not None and torch.isfinite(f.grad).all().item()
    assert head.c2.weight.grad.abs().max().item() > 0.0
    print(
        f"  Backward OK! loss={loss.item():.4f}, c2_grad_max={head.c2.weight.grad.abs().max():.4e}, "
        f"max_grad_norm={max(grad_norms):.4f}, info={info}"
    )


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    bs = 16
    pl = torch.randn(bs, 362, device=dev)
    occ = (torch.rand(bs, 361, device=dev) > 0.7).float()
    tgt = torch.randint(0, 362, (bs,), device=dev)
    for bi in range(bs):
        if tgt[bi] < 361:
            occ[bi, tgt[bi]] = 0.0
    ctx = torch.randn(bs, 3, device=dev)
    ps = torch.randn(bs, 6, device=dev)

    _test_mode(dev, bs, pl, occ, tgt, ctx, ps, use_ctx=True, allow_pass_delta=True)
    _test_mode(dev, bs, pl, occ, tgt, ctx, ps, use_ctx=False, allow_pass_delta=False)


if __name__ == "__main__":
    main()
