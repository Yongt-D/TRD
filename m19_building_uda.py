"""M19: Building-Specific UDA Baselines and TRD+MIC Hybrid for Major Revision.

Addresses:
  - Reviewer 1 C4: 4-5 building-specific UDA baselines on the exact MobileNetV2-CMCE
    backbone, splits, seeds, and starting checkpoints of M18L2_PREREG.md:
      * fda     : Fourier Domain Adaptation (Yang & Soatto, CVPR 2020) -- swaps
                  low-frequency source/target amplitude spectra + EMA self-training.
      * dacs    : Cross-Domain Building Mixing (Tranheden et al., WACV 2021) --
                  pastes source phrase-selected building footprints onto unlabeled
                  target tiles + EMA pseudo-labels.
      * mcuda   : Memory-Contrastive UDA (adapted from MDANet, Chen et al., TGRS 2023)
                  -- momentum source/target foreground & background prototypes over
                  CMCE fused decoder features + InfoNCE contrastive alignment + EMA.
      * dssuda  : Style-Semantic Decoupling UDA (adapted from Chen et al., TGRS 2024)
                  -- cross-domain AdaIN feature-style swapping on encoder features
                  (decoupling style statistics from semantic content) + consistency + EMA.
      * advent  : Adversarial Entropy Minimization (Vu et al., CVPR 2019; output-level
                  component of FDANet, Peng et al., TGRS 2022) -- lightweight PatchGAN
                  discriminator on pixel-wise binary self-information maps + EMA.
  - Reviewer 3 C1 / Discussion:
      * trd_mic : TRD rule pseudo-labels inside frozen foreground mask F_j combined
                  with MIC 64x64 masked student input (zero inference overhead).

All arms leave the deployed MobileNetV2-CMCE architecture strictly unchanged (18.7 M
params, 280 GFLOPs) and never open adaptation tile labels (ImgOnly + LABEL LEAK guard).

Usage (CPU self-test of all 6 arms on real MobileNetV2-CMCE architecture):
    python CRBS_MT/m19_building_uda.py --self_test
"""
import argparse
import copy
import glob
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m7_grounding import (
    CITIES, PHRASES, AttrSet, build_index, components, evaluate,
    fit_thresholds, iou_from_counts, neighbour_count, scan_city, select,
)
try:
    from m7_grounding import DOMAINS, target_split
except ImportError:
    DOMAINS = {}
    def target_split(held, limit, adapt_offset=None, adapt_n=None):
        return limit, (400 if adapt_offset is None else adapt_offset), (400 if adapt_n is None else adapt_n)
from m10_probe import HERE, load_model
from m15_containment import ImgOnly, fwd
from eval_extended_metrics import ExtendedMetricAccumulator

CONDS = list(PHRASES)
ARMS = ("fda", "dacs", "mcuda", "dssuda", "advent", "trd_mic")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class ImgIdx(ImgOnly):
    def __getitem__(self, i):
        return super().__getitem__(i), i


# ------------------------------------------------------------------ FDA helper
def fda_source_to_target(src_norm: torch.Tensor, tgt_norm: torch.Tensor, beta: float = 0.01) -> torch.Tensor:
    """Fourier Domain Adaptation (Yang & Soatto, CVPR 2020) in [0, 1] RGB space."""
    mean = MEAN.to(src_norm.device, src_norm.dtype)
    std = STD.to(src_norm.device, src_norm.dtype)
    src = (src_norm * std + mean).clamp(0.0, 1.0)
    tgt = (tgt_norm * std + mean).clamp(0.0, 1.0)
    # 2D FFT (fp32 for stability)
    fft_src = torch.fft.fft2(src.float(), dim=(-2, -1))
    fft_tgt = torch.fft.fft2(tgt.float(), dim=(-2, -1))
    amp_src, pha_src = torch.abs(fft_src), torch.angle(fft_src)
    amp_tgt = torch.abs(fft_tgt)

    amp_src_s = torch.fft.fftshift(amp_src, dim=(-2, -1))
    amp_tgt_s = torch.fft.fftshift(amp_tgt, dim=(-2, -1))
    _, _, H, W = src.shape
    b = max(1, int(np.floor(min(H, W) * beta)))
    ch, cw = H // 2, W // 2
    amp_src_s[:, :, ch - b:ch + b + 1, cw - b:cw + b + 1] = amp_tgt_s[:, :, ch - b:ch + b + 1, cw - b:cw + b + 1]
    amp_mut = torch.fft.ifftshift(amp_src_s, dim=(-2, -1))

    fft_mut = amp_mut * torch.exp(1j * pha_src)
    src_mut = torch.fft.ifft2(fft_mut, dim=(-2, -1)).real.clamp(0.0, 1.0).to(src_norm.dtype)
    return (src_mut - mean) / std


# ------------------------------------------------------- Memory-Contrastive bank
class PrototypeMemoryBank:
    """Momentum prototype memory bank for foreground/background contrastive UDA (MDANet-style)."""

    def __init__(self, dim: int, dev: str, momentum: float = 0.9, temp: float = 0.1):
        self.dim = dim
        self.dev = dev
        self.momentum = momentum
        self.temp = temp
        self.proto_fg = None
        self.proto_bg = None

    @torch.no_grad()
    def update(self, feat: torch.Tensor, mask: torch.Tensor):
        """feat: [B, C, h, w], mask: [B, 1, H, W] binary (1=fg, 0=bg)."""
        m = F.interpolate(mask.float(), size=feat.shape[-2:], mode="nearest")
        f = F.normalize(feat.detach(), dim=1)
        fg_w = (m > 0.5).float()
        bg_w = (m <= 0.5).float()
        if fg_w.sum() > 10:
            p_fg = F.normalize((f * fg_w).sum(dim=(0, 2, 3)) / fg_w.sum().clamp(min=1.0), dim=0)
            self.proto_fg = p_fg if self.proto_fg is None else F.normalize(
                self.momentum * self.proto_fg + (1.0 - self.momentum) * p_fg, dim=0
            )
        if bg_w.sum() > 10:
            p_bg = F.normalize((f * bg_w).sum(dim=(0, 2, 3)) / bg_w.sum().clamp(min=1.0), dim=0)
            self.proto_bg = p_bg if self.proto_bg is None else F.normalize(
                self.momentum * self.proto_bg + (1.0 - self.momentum) * p_bg, dim=0
            )

    def contrastive_loss(self, feat: torch.Tensor, pl: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Pull confident target foreground/background pixels toward source memory prototypes."""
        if self.proto_fg is None or self.proto_bg is None:
            return feat.sum() * 0.0
        pl_s = F.interpolate(pl.float(), size=feat.shape[-2:], mode="nearest")
        val_s = F.interpolate(valid.float(), size=feat.shape[-2:], mode="nearest")
        f = F.normalize(feat, dim=1)
        # prototypes [2, C]
        P = torch.stack([self.proto_bg, self.proto_fg], dim=0)  # class 0=bg, 1=fg
        # cosine logits [B, 2, h, w]
        logits = torch.einsum("bchw,kc->bkhw", f, P) / self.temp
        target = (pl_s[:, 0] > 0.5).long()
        w = (val_s[:, 0] > 0.5).float()
        if w.sum() < 1:
            return feat.sum() * 0.0
        ce = F.cross_entropy(logits, target, reduction="none")
        return (ce * w).sum() / w.sum().clamp(min=1.0)


# -------------------------------------------- Style-Semantic Decoupling (AdaIN)
def adain_swap(content_feat: torch.Tensor, style_feat: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Transfer per-channel mean/std from style_feat onto content_feat (decoupling style from semantics)."""
    c_mean = content_feat.mean(dim=(2, 3), keepdim=True)
    c_std = content_feat.var(dim=(2, 3), keepdim=True, unbiased=False).add(eps).sqrt()
    s_mean = style_feat.detach().mean(dim=(2, 3), keepdim=True)
    s_std = style_feat.detach().var(dim=(2, 3), keepdim=True, unbiased=False).add(eps).sqrt()
    return (content_feat - c_mean) / c_std * s_std + s_mean


# ------------------------------------------ AdvEnt PatchGAN Entropy Discriminator
class EntropyDiscriminator(nn.Module):
    """Lightweight 4-layer FCN discriminator on 1-channel binary entropy maps (Vu et al., CVPR 2019)."""

    def __init__(self, ndf: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, ndf, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf, ndf * 2, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 2, ndf * 4, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 4, 1, 4, stride=2, padding=1),
        )

    def forward(self, ent_map: torch.Tensor) -> torch.Tensor:
        return self.net(ent_map)


def binary_self_info(logits: torch.Tensor) -> torch.Tensor:
    """Pixel-wise binary Shannon entropy map normalized by log(2) to [0, 1]."""
    p = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
    ent = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p)) / np.log(2.0)
    return ent


# ------------------------------------------------------------------ Self-test
def self_test():
    """CPU smoke test of all 6 arms on the real MobileNetV2-CMCE architecture (synthetic tensors)."""
    import yaml
    from train import create_cleaned_model
    from m11_backbones import build_backbone

    dev = "cpu"
    cfg = yaml.safe_load(open(os.path.join(HERE, "configs/seqlen_whu.yaml"), encoding="utf-8"))
    base_model = create_cleaned_model(cfg, "cmce", "bge1")
    base_model.backbone = build_backbone("mobilenetv2", in_channels=3, out_channels=1, pretrained=False)
    base_state = copy.deepcopy(base_model.state_dict())

    B, H, W = 2, 128, 128
    xs_src = torch.randn(B, 3, H, W)
    ys_src = (torch.rand(B, 1, H, W) > 0.7).float()
    ts_src = torch.randn(B, 768)
    xt_tgt = torch.randn(B, 3, H, W)
    tt_tgt = torch.randn(B, 768)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    for arm in ARMS:
        student = copy.deepcopy(base_model).to(dev).train()
        student.load_state_dict(base_state)
        teacher = copy.deepcopy(student).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(student.parameters(), lr=5e-5, weight_decay=2.5e-4)

        hook_buf = {}
        hooks = []
        if arm == "mcuda":
            hooks.append(student.cmce_module.scale_fusion.register_forward_hook(
                lambda m, inp, out: hook_buf.__setitem__("fused", out)
            ))
            mbank = PrototypeMemoryBank(dim=64, dev=dev)
        if arm == "dssuda":
            style_state = {"mode": None, "ref": None}
            def _style_hook(m, inp, out):
                if style_state["mode"] == "capture":
                    style_state["ref"] = out.detach()
                    return out
                if style_state["mode"] == "swap" and style_state["ref"] is not None:
                    return adain_swap(out, style_state["ref"])
                return out
            hooks.append(student.backbone.p2.register_forward_hook(_style_hook))
        if arm == "advent":
            disc = EntropyDiscriminator().to(dev)
            opt_d = torch.optim.Adam(disc.parameters(), lr=1e-4, betas=(0.9, 0.99))

        for step in range(2):
            opt.zero_grad()
            with torch.no_grad():
                pt = torch.sigmoid(fwd(teacher, xt_tgt, tt_tgt, (H, W)))
                pl = torch.full_like(pt, -1.0)
                pl[pt >= 0.6] = 1.0
                pl[pt <= 0.4] = 0.0
                if arm == "trd_mic":
                    fgm = torch.zeros(B, 1, H, W, dtype=torch.bool)
                    fgm[:, :, 16:48, 16:48] = True
                    rm = torch.zeros(B, 1, H, W)
                    rm[:, :, 16:32, 16:32] = 1.0
                    pl[fgm] = rm[fgm]
            valid = (pl >= 0).float()

            if arm == "fda":
                x_in = fda_source_to_target(xs_src, xt_tgt, beta=0.05)
                l_s = bce(fwd(student, x_in, ts_src, (H, W)), ys_src).mean()
                l_t = (bce(fwd(student, xt_tgt, tt_tgt, (H, W)), pl.clamp(min=0)) * valid).sum() / valid.sum().clamp(min=1.0)
                loss = l_s + l_t
            elif arm == "dacs":
                l_s = bce(fwd(student, xs_src, ts_src, (H, W)), ys_src).mean()
                # Use matched phrase ts_src for teacher on xt_tgt so pasted source buildings match the query phrase
                with torch.no_grad():
                    pt_d = torch.sigmoid(fwd(teacher, xt_tgt, ts_src, (H, W)))
                    pl_d = torch.full_like(pt_d, -1.0)
                    pl_d[pt_d >= 0.6] = 1.0
                    pl_d[pt_d <= 0.4] = 0.0
                val_d = (pl_d >= 0).float()
                mix_x = ys_src * xs_src + (1.0 - ys_src) * xt_tgt
                mix_y = ys_src * 1.0 + (1.0 - ys_src) * pl_d.clamp(min=0)
                mix_v = torch.clamp(ys_src + val_d, max=1.0)
                l_t = (bce(fwd(student, mix_x, ts_src, (H, W)), mix_y) * mix_v).sum() / mix_v.sum().clamp(min=1.0)
                loss = l_s + l_t
            elif arm == "mcuda":
                logits_s = fwd(student, xs_src, ts_src, (H, W))
                l_s = bce(logits_s, ys_src).mean()
                mbank.update(hook_buf["fused"], ys_src)
                logits_t = fwd(student, xt_tgt, tt_tgt, (H, W))
                l_t = (bce(logits_t, pl.clamp(min=0)) * valid).sum() / valid.sum().clamp(min=1.0)
                l_c = mbank.contrastive_loss(hook_buf["fused"], pl.clamp(min=0), valid)
                loss = l_s + l_t + 0.1 * l_c
            elif arm == "dssuda":
                # Capture target style, stylize source features -> semantic invariance
                style_state["mode"] = "capture"
                logits_t = fwd(student, xt_tgt, tt_tgt, (H, W))
                l_t = (bce(logits_t, pl.clamp(min=0)) * valid).sum() / valid.sum().clamp(min=1.0)
                style_state["mode"] = "swap"
                logits_s_sty = fwd(student, xs_src, ts_src, (H, W))
                l_s = bce(logits_s_sty, ys_src).mean()
                # Capture source style, stylize target features -> semantic consistency
                style_state["mode"] = "capture"
                _ = fwd(student, xs_src, ts_src, (H, W))
                style_state["mode"] = "swap"
                logits_t_sty = fwd(student, xt_tgt, tt_tgt, (H, W))
                l_cons = F.mse_loss(torch.sigmoid(logits_t_sty), torch.sigmoid(logits_t.detach()))
                style_state["mode"] = None
                loss = l_s + l_t + 0.5 * l_cons
            elif arm == "advent":
                logits_s = fwd(student, xs_src, ts_src, (H, W))
                logits_t = fwd(student, xt_tgt, tt_tgt, (H, W))
                l_s = bce(logits_s, ys_src).mean()
                l_t = (bce(logits_t, pl.clamp(min=0)) * valid).sum() / valid.sum().clamp(min=1.0)
                # Fool discriminator on target entropy map
                ent_t = binary_self_info(logits_t)
                d_out_t = disc(ent_t)
                l_adv = F.binary_cross_entropy_with_logits(d_out_t, torch.ones_like(d_out_t))
                loss = l_s + l_t + 0.001 * l_adv
                loss.backward()
                opt.step()
                # Update discriminator
                opt_d.zero_grad()
                d_s = disc(binary_self_info(logits_s.detach()))
                d_t = disc(ent_t.detach())
                l_d = 0.5 * (
                    F.binary_cross_entropy_with_logits(d_s, torch.ones_like(d_s)) +
                    F.binary_cross_entropy_with_logits(d_t, torch.zeros_like(d_t))
                )
                l_d.backward()
                opt_d.step()
                continue
            elif arm == "trd_mic":
                l_s = bce(fwd(student, xs_src, ts_src, (H, W)), ys_src).mean()
                keep = (torch.rand(B, 1, H // 32, W // 32) >= 0.7).float()
                keep = F.interpolate(keep, size=(H, W), mode="nearest")
                l_t = (bce(fwd(student, xt_tgt * keep, tt_tgt, (H, W)), pl.clamp(min=0)) * valid).sum() / valid.sum().clamp(min=1.0)
                loss = l_s + l_t

            assert torch.isfinite(loss), f"{arm} produced non-finite loss"
            loss.backward()
            opt.step()
            with torch.no_grad():
                for ps, pt_ in zip(student.parameters(), teacher.parameters()):
                    pt_.mul_(0.999).add_(ps.detach(), alpha=0.001)

        for h in hooks:
            h.remove()
        print(f"  [OK] arm={arm:<8} final_loss={float(loss):.4f}")
    print("m19_building_uda.py SELF-TEST PASSED (all 6 arms verified on MobileNetV2-CMCE).")


# ------------------------------------------------------------------ Training main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--root", default="data/inria/train")
    ap.add_argument("--out", default=None)
    ap.add_argument("--held", default="kitsap", choices=CITIES + list(DOMAINS))
    ap.add_argument("--arm", default="fda", choices=ARMS)
    ap.add_argument("--init_cond", default=None)
    ap.add_argument("--init_fg", default=None, help="frozen foreground ckpt (required only for arm trd_mic)")
    ap.add_argument("--backbone", default="mobilenetv2")
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--min_per_cond", type=int, default=30)
    ap.add_argument("--adapt_offset", type=int, default=None)
    ap.add_argument("--adapt_n", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--tau", type=float, default=0.9)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--lambda_t", type=float, default=1.0)
    ap.add_argument("--fda_beta", type=float, default=0.01)
    ap.add_argument("--lambda_c", type=float, default=0.1)
    ap.add_argument("--lambda_cons", type=float, default=0.5)
    ap.add_argument("--lambda_adv", type=float, default=0.001)
    ap.add_argument("--mask_ratio", type=float, default=0.7)
    ap.add_argument("--mask_patch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_ckpt", action="store_true")
    ap.add_argument("--split_backward", action="store_true")
    a = ap.parse_args()

    if a.self_test:
        self_test()
        return

    assert a.out and a.init_cond, "--out and --init_cond are required"
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    limit_tgt, a.adapt_offset, a.adapt_n = target_split(a.held, a.limit, a.adapt_offset, a.adapt_n)

    src = [c for c in CITIES if c != a.held]
    scans_src = {c: scan_city(a.root, c, a.limit) for c in src}
    scans_tgt = scan_city(a.root, a.held, limit_tgt)
    thr = fit_thresholds([s for c in src for s in scans_src[c]])
    tr_items = [it for c in src for it in build_index(scans_src[c], thr, c, a.min_per_cond)]
    thr_tgt = fit_thresholds(scans_tgt)
    te_items = build_index(scans_tgt, thr_tgt, a.held, a.min_per_cond)
    random.shuffle(tr_items)
    n_val = max(1, int(0.1 * len(tr_items)))
    va_items, tr_items = tr_items[:n_val], tr_items[n_val:]

    all_tgt = sorted(glob.glob(f"{a.root}/labels/{a.held}*"))
    adapt_paths = all_tgt[a.adapt_offset:a.adapt_offset + a.adapt_n]
    assert not (set(adapt_paths) & set(all_tgt[:limit_tgt])), "adaptation tiles overlap the test tiles"

    z = np.load(os.path.join(HERE, "phrase_vecs.npz"), allow_pickle=True)
    text_vecs = {str(k): v.astype(np.float32) for k, v in zip(z["keys"], z["V"])}
    T6 = torch.stack([torch.from_numpy(text_vecs[c]) for c in CONDS]).to(dev)
    t_fg = torch.from_numpy(text_vecs["large"]).to(dev)[None]

    def mk(items, sh):
        return torch.utils.data.DataLoader(
            AttrSet(items, text_vecs), batch_size=a.bs, shuffle=sh, num_workers=a.workers,
            pin_memory=(dev == "cuda" and a.workers > 0), persistent_workers=a.workers > 0,
            prefetch_factor=4 if a.workers > 0 else None,
        )
    tr, va, te = mk(tr_items, True), mk(va_items, False), mk(te_items, False)
    adset = ImgIdx(adapt_paths)
    ad = torch.utils.data.DataLoader(
        adset, batch_size=a.bs, shuffle=True, num_workers=a.workers,
        pin_memory=(dev == "cuda" and a.workers > 0), drop_last=True,
    )

    student = load_model(a.init_cond, dev, a.backbone)
    teacher = copy.deepcopy(student).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Pre-compute frozen foreground rule if trd_mic
    rule = None
    thr_adapt = None
    if a.arm == "trd_mic":
        assert a.init_fg, "--init_fg is required for arm trd_mic"
        fg = load_model(a.init_fg, dev, a.backbone)
        for p in fg.parameters():
            p.requires_grad_(False)
        plabs, pprops, pnbrs, scans_ad = [], [], [], []
        with torch.no_grad():
            for i in range(len(adset)):
                x_i, _ = adset[i]
                pm = torch.sigmoid(fwd(fg, x_i[None].to(dev), t_fg, x_i.shape[-2:])).cpu().numpy()[0, 0] > 0.5
                plab, props = components(pm)
                nb = neighbour_count(props)
                plabs.append(plab.astype(np.int32)); pprops.append(props); pnbrs.append(nb)
                if props:
                    scans_ad.append((f"adapt{i}", plab, props, nb))
        thr_adapt = fit_thresholds(scans_ad) if scans_ad else dict(thr)
        del fg
        if dev == "cuda":
            torch.cuda.empty_cache()

        def rule(i, c):
            ids = select(pprops[i], pnbrs[i], c, thr_adapt)
            fgm = plabs[i] > 0
            return fgm, (np.isin(plabs[i], ids) if ids else np.zeros_like(fgm))

    # Arm-specific hooks & auxiliary modules
    hook_buf = {}
    hooks = []
    mbank = None
    disc = opt_d = None
    style_state = {"mode": None, "ref": None}
    if a.arm == "mcuda":
        hooks.append(student.cmce_module.scale_fusion.register_forward_hook(
            lambda m, inp, out: hook_buf.__setitem__("fused", out)
        ))
        mbank = PrototypeMemoryBank(dim=64, dev=dev)
    elif a.arm == "dssuda":
        def _style_hook(m, inp, out):
            if style_state["mode"] == "capture":
                style_state["ref"] = out.detach()
                return out
            if style_state["mode"] == "swap" and style_state["ref"] is not None:
                return adain_swap(out, style_state["ref"])
            return out
        hooks.append(student.backbone.p2.register_forward_hook(_style_hook))
    elif a.arm == "advent":
        disc = EntropyDiscriminator().to(dev)
        opt_d = torch.optim.Adam(disc.parameters(), lr=1e-4, betas=(0.9, 0.99))

    gen = torch.Generator(device="cpu").manual_seed(a.seed + 2000)
    gen_mask = torch.Generator(device="cpu").manual_seed(a.seed + 1000)
    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=2.5e-4)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    ident = lambda x: x

    def readout(model, with_extended=False):
        pc = {}
        out_iou = evaluate(model, te, dev, ident, per_cond=pc)
        res = dict(
            in_domain=evaluate(model, va, dev, ident),
            out=out_iou,
            out_per_cond={c: iou_from_counts(*v) for c, v in pc.items()},
        )
        if with_extended:
            acc = ExtendedMetricAccumulator(bf1_tol=2, compute_bf1=True)
            model.eval()
            with torch.no_grad():
                for x_e, y_e, t_e, cs_e, _ in te:
                    lg = fwd(model, x_e.to(dev), t_e.to(dev), y_e.shape[-2:])
                    pr = (torch.sigmoid(lg) > 0.5).cpu().numpy()[:, 0]
                    gt = (y_e.numpy()[:, 0] > 0.5)
                    for ii, cc in enumerate(cs_e):
                        acc.add(cc, pr[ii], gt[ii])
            res["extended"] = acc.summarize()
        return res

    res0 = readout(student, with_extended=False)
    print(f"arm={a.arm} held={a.held} seed={a.seed} init in={res0['in_domain']:.4f} out={res0['out']:.4f}", flush=True)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    stats = []
    for ep in range(a.epochs):
        student.train()
        it_ad = iter(ad)
        tot_s = tot_t = 0.0
        n_pos = n_neg = n_ign = 0.0
        for x, y, t, _, _ in tr:
            x, y, t = x.to(dev), y.to(dev), t.to(dev)
            hw = y.shape[-2:]
            try:
                xt, idx = next(it_ad)
            except StopIteration:
                it_ad = iter(ad)
                xt, idx = next(it_ad)
            xt = xt.to(dev)
            # Match batch sizes if final source batch < bs
            if xt.size(0) > x.size(0):
                xt = xt[:x.size(0)]
                idx = idx[:x.size(0)]
            ci = torch.randint(0, len(CONDS), (xt.size(0),), generator=gen)
            # For DACS, query target tiles with the source batch's phrase `t` so pasted
            # source building masks `y` and target EMA pseudo-labels share the exact same phrase.
            tt = t if a.arm == "dacs" else T6[ci.to(dev)]

            with torch.no_grad():
                pt = torch.sigmoid(fwd(teacher, xt, tt, hw))
                pl = torch.full_like(pt, -1.0)
                pl[pt >= a.tau] = 1.0
                pl[pt <= 1.0 - a.tau] = 0.0
                if rule is not None:
                    for b_i in range(xt.size(0)):
                        fgm, rm = rule(int(idx[b_i]), CONDS[int(ci[b_i])])
                        fgm_t = torch.from_numpy(fgm).to(dev)
                        rm_t = torch.from_numpy(rm).to(dev).float()
                        pl[b_i, 0][fgm_t] = rm_t[fgm_t]
                n_pos += float((pl == 1).sum())
                n_neg += float((pl == 0).sum())
                n_ign += float((pl < 0).sum())
            valid = (pl >= 0).float()

            opt.zero_grad()
            if a.arm == "fda":
                x_fda = fda_source_to_target(x, xt, beta=a.fda_beta)
                l_s = bce(fwd(student, x_fda, t, hw), y).mean()
                if a.split_backward:
                    l_s.backward()
                l_t = (bce(fwd(student, xt, tt, hw), pl.clamp(min=0)) * valid).sum() / valid.sum().clamp(min=1.0)
                if a.split_backward:
                    (a.lambda_t * l_t).backward()
                else:
                    (l_s + a.lambda_t * l_t).backward()
                opt.step()

            elif a.arm == "dacs":
                l_s = bce(fwd(student, x, t, hw), y).mean()
                if a.split_backward:
                    l_s.backward()
                # Copy-paste source phrase-selected building regions onto target tile (both share phrase `t`)
                mix_x = y * x + (1.0 - y) * xt
                mix_y = y * 1.0 + (1.0 - y) * pl.clamp(min=0)
                mix_v = torch.clamp(y + valid, max=1.0)
                l_t = (bce(fwd(student, mix_x, t, hw), mix_y) * mix_v).sum() / mix_v.sum().clamp(min=1.0)
                if a.split_backward:
                    (a.lambda_t * l_t).backward()
                else:
                    (l_s + a.lambda_t * l_t).backward()
                opt.step()

            elif a.arm == "mcuda":
                lg_s = fwd(student, x, t, hw)
                l_s = bce(lg_s, y).mean()
                mbank.update(hook_buf["fused"], y)
                if a.split_backward:
                    l_s.backward()
                lg_t = fwd(student, xt, tt, hw)
                l_t = (bce(lg_t, pl.clamp(min=0)) * valid).sum() / valid.sum().clamp(min=1.0)
                l_c = mbank.contrastive_loss(hook_buf["fused"], pl.clamp(min=0), valid)
                if a.split_backward:
                    (a.lambda_t * l_t + a.lambda_c * l_c).backward()
                else:
                    (l_s + a.lambda_t * l_t + a.lambda_c * l_c).backward()
                opt.step()

            elif a.arm == "dssuda":
                style_state["mode"] = "capture"
                lg_t = fwd(student, xt, tt, hw)
                l_t = (bce(lg_t, pl.clamp(min=0)) * valid).sum() / valid.sum().clamp(min=1.0)
                lg_t_det = lg_t.detach()
                if a.split_backward:
                    (a.lambda_t * l_t).backward()
                style_state["mode"] = "swap"
                lg_s_sty = fwd(student, x, t, hw)
                l_s = bce(lg_s_sty, y).mean()
                if a.split_backward:
                    l_s.backward()
                style_state["mode"] = "capture"
                with torch.no_grad():
                    _ = fwd(student, x, t, hw)
                style_state["mode"] = "swap"
                lg_t_sty = fwd(student, xt, tt, hw)
                l_cons = F.mse_loss(torch.sigmoid(lg_t_sty), torch.sigmoid(lg_t_det))
                style_state["mode"] = None
                if a.split_backward:
                    (a.lambda_cons * l_cons).backward()
                else:
                    (l_s + a.lambda_t * l_t + a.lambda_cons * l_cons).backward()
                opt.step()

            elif a.arm == "advent":
                lg_s = fwd(student, x, t, hw)
                l_s = bce(lg_s, y).mean()
                if a.split_backward:
                    l_s.backward()
                lg_t = fwd(student, xt, tt, hw)
                l_t = (bce(lg_t, pl.clamp(min=0)) * valid).sum() / valid.sum().clamp(min=1.0)
                ent_t = binary_self_info(lg_t)
                d_out_t = disc(ent_t)
                l_adv = F.binary_cross_entropy_with_logits(d_out_t, torch.ones_like(d_out_t))
                if a.split_backward:
                    (a.lambda_t * l_t + a.lambda_adv * l_adv).backward()
                else:
                    (l_s + a.lambda_t * l_t + a.lambda_adv * l_adv).backward()
                opt.step()
                # Discriminator step
                opt_d.zero_grad()
                d_s = disc(binary_self_info(lg_s.detach()))
                d_t = disc(ent_t.detach())
                l_d = 0.5 * (
                    F.binary_cross_entropy_with_logits(d_s, torch.ones_like(d_s)) +
                    F.binary_cross_entropy_with_logits(d_t, torch.zeros_like(d_t))
                )
                l_d.backward()
                opt_d.step()

            elif a.arm == "trd_mic":
                l_s = bce(fwd(student, x, t, hw), y).mean()
                if a.split_backward:
                    l_s.backward()
                B_t, _, H_t, W_t = xt.shape
                gh = (H_t + a.mask_patch - 1) // a.mask_patch
                gw = (W_t + a.mask_patch - 1) // a.mask_patch
                keep = (torch.rand(B_t, 1, gh, gw, generator=gen_mask) >= a.mask_ratio).float()
                keep = F.interpolate(keep, scale_factor=a.mask_patch, mode="nearest")[:, :, :H_t, :W_t].to(dev)
                l_t = (bce(fwd(student, xt * keep, tt, hw), pl.clamp(min=0)) * valid).sum() / valid.sum().clamp(min=1.0)
                if a.split_backward:
                    (a.lambda_t * l_t).backward()
                else:
                    (l_s + a.lambda_t * l_t).backward()
                opt.step()

            with torch.no_grad():
                for ps, pt_ in zip(student.parameters(), teacher.parameters()):
                    pt_.mul_(a.ema).add_(ps.detach(), alpha=1.0 - a.ema)
            tot_s += float(l_s) * x.size(0)
            tot_t += float(l_t) * x.size(0)

        tot = max(n_pos + n_neg + n_ign, 1.0)
        st_rec = dict(
            epoch=ep + 1, loss_src=tot_s / len(tr_items), loss_tgt=tot_t / len(tr_items),
            pl_pos=n_pos / tot, pl_neg=n_neg / tot, pl_ignored=n_ign / tot,
        )
        stats.append(st_rec)
        print(f"  ep{ep+1}/{a.epochs} loss_s={st_rec['loss_src']:.4f} loss_t={st_rec['loss_tgt']:.4f} "
              f"pos={st_rec['pl_pos']:.3f} ign={st_rec['pl_ignored']:.3f}", flush=True)

    for h in hooks:
        h.remove()

    res = readout(student, with_extended=True)
    res_t = readout(teacher, with_extended=False)
    peak = (torch.cuda.max_memory_allocated() / 2**30) if dev == "cuda" else 0.0
    print(f"DONE arm={a.arm} held={a.held} s{a.seed}: out={res['out']:.4f} (init {res0['out']:.4f}, "
          f"delta {res['out']-res0['out']:+.4f}) peak={peak:.1f}GB", flush=True)

    tag = f"M19{a.arm}_{a.backbone}_{a.held}_s{a.seed}"
    if a.save_ckpt:
        torch.save(student.state_dict(), os.path.join(a.out, tag + ".pt"))
    rec = dict(
        arm=a.arm, held_out=a.held, seed=a.seed, backbone=a.backbone,
        epochs=a.epochs, lr=a.lr, tau=a.tau, ema=a.ema, lambda_t=a.lambda_t,
        bs=a.bs, min_per_cond=a.min_per_cond, init_cond=os.path.basename(a.init_cond),
        init_fg=(os.path.basename(a.init_fg) if a.init_fg else None),
        thresholds=thr, thr_target_local=thr_tgt, thr_adapt_pred=thr_adapt,
        adapt=dict(offset=a.adapt_offset, n=len(adapt_paths),
                   first=os.path.basename(adapt_paths[0]), last=os.path.basename(adapt_paths[-1])),
        counts=dict(train=len(tr_items), val=len(va_items), test=len(te_items)),
        cond_iou_init=res0, cond_iou=res, cond_iou_teacher=res_t,
        peak_mem_gb=peak, split_backward=bool(a.split_backward), epochs_log=stats,
    )
    out_json = os.path.join(a.out, tag + ".json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
    print("wrote", out_json, flush=True)


if __name__ == "__main__":
    main()
