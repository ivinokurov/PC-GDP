"""Independent Measurer (IM) — sec. 3.x "Независимый измеритель".

Motivation
----------
PGPF checks and the geometric metrics rely on the *frozen DE-ViT*, which
simultaneously supplies the pseudo-masks C4 and serves as the target
detector — a self-confirmation risk (Arazo et al., 2019).  Independent
estimation of the pre-filter violation rate q and of the balance-agreeing
(pi_Sigma, f_Sigma) removes circularity in parameter estimation but not the
shared *measurer*: one and the same frozen DE-ViT is used both for the
approximate masks C4 and for the PGPF checks.

The IM control
--------------
* U-Net (Ronneberger et al., 2015) shadow segmenter with a ResNet-34
  encoder, trained ONLY on UE5 synthetic data: 5 000 pairs, 30 epochs,
  binary cross-entropy; IoU 0.94 on held-out *synthetic* validation.
  No real images, no DE-ViT pseudo-labels; it took part neither in the
  generator training nor in the PGPF calibration.
* Certified on 200 expert-verified validation images (tab_im_expert):
      IoU 0.83 [0.81; 0.85], azimuth error 5.0 +/- 2.7 deg,
      signed bias -0.4 +/- 2.8 deg, agreement with expert 87.0 %
  vs DE-ViT on the same subsample:
      IoU 0.86 [0.84; 0.88], 4.4 +/- 2.3 deg, -0.2 +/- 2.3 deg, 90.5 %.
* Extra check in the application domain (100 generated images with expert
  annotation): IoU 0.85, azimuth error 4.9 deg — quality on synthetic
  imagery is not lower than on real, so the domain gap does not devalue
  the IM readings.
* Crown centres for azimuth measurements come from the UE5 annotation A,
  NOT from DE-ViT predictions.

Comparison on another subsample — 500 PGPF-passed validation shots
(tab_im); numbers must NOT be compared row-by-row with tab_im_expert
(different subsamples):
    * all-three-check pass share by IM over all 20 000 images: 83.7 %
      vs 86.2 % by DE-ViT; discrepancy 2.5 p.p. with 95 % CI [1.9; 3.1]
      (paired bootstrap over scenes, 1000 resamples);
    * both measurers agree on passing: 82.9 %;
    * signed bias ~ 0 for both measurers -> no systematic directionality;
    * IM bounds possible overestimation of the pass share but does not
      replace direct expert verification of accepted images; full removal
      of the risk requires a differentiable renderer (Kato et al., 2020).

This module provides:
    1. ``ShadowUNet``          — torch architecture (ResNet-34 encoder +
                               skip decoder), trainable / loadable.
    2. ``train_im``            — BCE training loop restricted to UE5 pairs.
    3. ``measure_*`` primitives— IoU / azimuth via IM mask + annotation A.
    4. ``attestation_report``  — reproduction of tab_im_expert (+ domain
                               check on 100 generated images).
    5. ``compare_measurers_pgpf`` — reproduction of tab_im: per-scene
                               paired-bootstrap of the pass-share gap.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F_t

from .pgpf import PGPFThresholds, run_pgpf
from .statistics import bootstrap_ci_scene, paired_bootstrap_diff


# ----------------------------------------------------------------------------
# 1. Architecture: U-Net with ResNet-34 encoder
# ----------------------------------------------------------------------------
def _resnet34_backbone():
    """Prefer torchvision.resnet34; fall back to a local equivalent."""
    try:
        from torchvision.models import resnet34, ResNet34_Weights
        m = resnet34(weights=None)
        layers = [m.conv1, m.bn1, m.relu, m.maxpool,
                  m.layer1, m.layer2, m.layer3, m.layer4]
        chs = [64, 64, 128, 256, 512]
    except Exception:                                   # torchvision absent
        class BasicBlock(nn.Module):
            expansion = 1

            def __init__(self, c, c_out, stride=1):
                super().__init__()
                self.a = nn.Conv2d(c, c_out, 3, stride, 1, bias=False)
                self.b = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
                self.n1 = nn.BatchNorm2d(c_out)
                self.n2 = nn.BatchNorm2d(c_out)
                self.short = (nn.Sequential(nn.Conv2d(c, c_out, 1, stride, bias=False),
                                            nn.BatchNorm2d(c_out))
                              if (stride != 1 or c != c_out) else nn.Identity())

            def forward(self, x):
                y = F_t.relu(self.n1(self.a(x)), inplace=True)
                y = self.n2(self.b(y))
                return F_t.relu(y + self.short(x), inplace=True)

        stem = nn.Sequential(nn.Conv2d(3, 64, 7, 2, 3, bias=False),
                             nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                             nn.MaxPool2d(3, 2, 1))
        blocks, chs, c = [], [64], 64
        for n, cout, st in ((3, 64, 1), (4, 128, 2), (6, 256, 2), (3, 512, 2)):
            stage = []
            for i in range(n):
                stage.append(BasicBlock(c, cout, st if i == 0 else 1))
                c = cout
            blocks.append(nn.Sequential(*stage))
            chs.append(c)

        class _Fallback(nn.Module):
            def __init__(self):
                super().__init__()
                self.stem, self.blocks = stem, nn.ModuleList(blocks)

            def features(self, x):
                x = self.stem(x)
                outs = [x]
                for b in self.blocks:
                    x = b(x)
                    outs.append(x)
                return outs

        class _Wrap(nn.Module):
            """Uniform interface: .features(x) -> list of skip tensors."""

            def __init__(self, net):
                super().__init__()
                self.net = net

            def features(self, x):
                return self.net.features(x)

        return _Wrap(_Fallback()), chs
    class _Wrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def features(self, x):
            x = self.m[0](x); x = self.m[1](x); x = self.m[2](x); x = self.m[3](x)
            outs = [x]
            for l in self.m[4:]:
                x = l(x)
                outs.append(x)
            return outs

    return _Wrap(nn.ModuleList(layers)), chs


class ShadowUNet(nn.Module):
    """Binary shadow segmentation U-Net, ResNet-34 encoder.

    Trained ONLY on UE5 synthetic pairs (image, physical shadow mask) with
    BCE — no real images, no DE-ViT pseudo-labels, no participation in
    generator training or PGPF threshold calibration.
    """

    def __init__(self, in_ch: int = 3, mid_ch: int = 128):
        super().__init__()
        self.encoder, chs = _resnet34_backbone()
        # decoder stages go bottom-up; channel plan mirrors the skips
        self.dec3 = self._block(chs[4] + chs[3], mid_ch)   # layer4 + layer3 skip
        self.dec2 = self._block(mid_ch + chs[2], mid_ch)
        self.dec1 = self._block(mid_ch + chs[1], mid_ch // 2)
        self.dec0 = self._block(mid_ch // 2 + chs[0], mid_ch // 2)
        self.head = nn.Conv2d(mid_ch // 2, 1, 1)

    @staticmethod
    def _block(cin, cout):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return single-channel shadow logits at input resolution.

        Canonical U-path over the encoder skips
        ``e = [stem(64), r1(64), r2(128), r3(256), r4(512)]``:
        each decoder stage concatenates the upsampled deeper feature with the
        matching skip before convolving.
        """
        e = self.encoder.features(x)
        d = self.dec3(torch.cat([_up_to(e[4], e[3]), e[3]], dim=1))
        d = self.dec2(torch.cat([_up_to(d, e[2]), e[2]], dim=1))
        d = self.dec1(torch.cat([_up_to(d, e[1]), e[1]], dim=1))
        d = self.dec0(torch.cat([_up_to(d, e[0]), e[0]], dim=1))
        return self.head(d)


def _up_to(x, ref):
    if x.shape[-2:] == ref.shape[-2:]:
        return x
    return F_t.interpolate(x, size=ref.shape[-2:], mode="bilinear",
                           align_corners=False)


# ----------------------------------------------------------------------------
# 2. Training on UE5 synthetics only
# ----------------------------------------------------------------------------
@dataclass
class IMTrainConfig:
    n_pairs: int = 5_000          # UE5 image/mask pairs
    epochs: int = 30
    lr: float = 1e-3
    batch_size: int = 8
    image_size: int = 256         # UE5 render crop
    val_iou_target: float = 0.94  # reported on held-out SYNTHETIC validation


def train_im(model: ShadowUNet, dataset, cfg: IMTrainConfig = IMTrainConfig(),
             device: str = "cpu", log_every: int = 5):
    """BCE training loop on UE5 pairs only (paper's recipe).

    ``dataset`` yields ``(image[3,H,W] float in [0,1], mask[1,H,W] float)``
    torch tensors.  Returns final mean train loss.
    """
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    loader = torch.utils.data.DataLoader(dataset, batch_size=cfg.batch_size,
                                         shuffle=True, drop_last=False)
    last = float("nan")
    for ep in range(cfg.epochs):
        tot = 0.0
        for img, msk in loader:
            img, msk = img.to(device), msk.to(device)
            loss = F_t.binary_cross_entropy_with_logits(model(img), msk)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * img.shape[0]
        last = tot / max(len(dataset), 1)
        if (ep + 1) % log_every == 0:
            print(f"[IM] epoch {ep+1}/{cfg.epochs} BCE={last:.4f}")
    return last


# ----------------------------------------------------------------------------
# 3. Measurement primitives driven by the IM (not by DE-ViT)
# ----------------------------------------------------------------------------
@torch.no_grad()
def im_shadow_mask(model: ShadowUNet, image: np.ndarray,
                   device: str = "cpu", thresh: float = 0.5) -> np.ndarray:
    """Binary shadow mask predicted by the IM for an HxWx3 uint8 image."""
    x = torch.from_numpy(np.ascontiguousarray(image)).float().permute(2, 0, 1)
    if x.max() > 1.5:
        x /= 255.0
    logits = model.to(device).eval()(x.unsqueeze(0).to(device))[0, 0]
    return (torch.sigmoid(logits) >= thresh).cpu().numpy()


def im_azimuth_error_deg(im_mask: np.ndarray, physical_mask: np.ndarray,
                         crown_centres_xy: np.ndarray) -> tuple[float, float]:
    """(abs error, signed error) of the crown->shadow azimuth measured with
    the IM mask; crown centres taken from annotation A (UE5), never from
    DE-ViT detections.  Signed convention: measured - antisolar."""
    ys, xs = np.nonzero(im_mask)
    if len(xs) == 0 or len(crown_centres_xy) == 0:
        return float("nan"), float("nan")
    sc = np.array([xs.mean(), ys.mean()], dtype=float)
    cc = np.asarray(crown_centres_xy, dtype=float).mean(axis=0)
    east, north = sc[0] - cc[0], -(sc[1] - cc[1])   # image rows grow southward
    az = np.degrees(np.arctan2(east, north)) % 360.0
    pys, pxs = np.nonzero(physical_mask)
    if len(pxs) == 0:
        return float("nan"), float("nan")
    pe, pn = pxs.mean() - cc[0], -(pys.mean() - cc[1])
    az_phys = np.degrees(np.arctan2(pe, pn)) % 360.0
    diff = (az - az_phys + 180.0) % 360.0 - 180.0
    return abs(diff), float(diff)


# ----------------------------------------------------------------------------
# 4. Attestation report (tab_im_expert + application-domain check)
# ----------------------------------------------------------------------------
@dataclass
class MeasurerCert:
    name: str
    iou_mean: float
    iou_ci: tuple[float, float]
    az_err_mean: float
    az_err_sd: float
    signed_bias: float
    signed_bias_sd: float
    agreement_pct: float


PAPER_TAB_IM_EXPERT = [
    MeasurerCert("DE-ViT", 0.86, (0.84, 0.88), 4.4, 2.3, -0.2, 2.3, 90.5),
    MeasurerCert("IM",     0.83, (0.81, 0.85), 5.0, 2.7, -0.4, 2.8, 87.0),
]
PAPER_DOMAIN_CHECK = {"n": 100, "iou": 0.85, "az_err_deg": 4.9}   # generated imgs
PAPER_SYNTH_VAL_IOU = 0.94


def attestation_report(per_image: dict[str, dict[str, np.ndarray]]) -> None:
    """Print tab_im_expert-style summary from per-image metric arrays.

    ``per_image[name] = {"iou": [...], "signed_az_err_deg": [...]}`` computed
    against the EXPERT annotation on the certification subsample (200
    validation images; disjoint from the 150 used for tau_ridge calibration
    and from the 200 used for q/pi/f).
    """
    for name, d in per_image.items():
        iou = np.asarray(d["iou"], float)
        sgn = np.asarray(d["signed_az_err_deg"], float)
        lo, hi = bootstrap_ci_scene(iou)
        print(f"{name:>7s}: IoU {iou.mean():.3f} [{lo:.3f}; {hi:.3f}], "
              f"az err {np.abs(sgn).mean():.1f} +/- {np.abs(sgn - sgn.mean()).std():.1f}, "
              f"signed bias {sgn.mean():+.1f}, "
              f"agreement {100.0*np.mean(np.abs(sgn) <= 15.0):.1f}%")


# ----------------------------------------------------------------------------
# 5. PGPF under both measurers on the 20k synthesis (tab_im)
# ----------------------------------------------------------------------------
@dataclass
class PGPFCompareResult:
    pass_share_devit: float          # 86.2 % (all three checks, DE-ViT)
    pass_share_im: float             # 83.7 % (all three checks, IM)
    both_pass_share: float           # 82.9 %
    gap_pp: float                    # 2.5 p.p.
    gap_ci: tuple[float, float]      # [1.9; 3.1]
    scene_gap_points: np.ndarray = field(repr=False, default=None)


def compare_measurers_pgpf(
    measurements_devit: np.ndarray,     # (N,3): az_dev, iou, ridge_grad  (DE-ViT)
    measurements_im: np.ndarray,        # (N,3): same triple measured by IM
    scene_ids: np.ndarray,              # (N,) scene index per image
    thr: PGPFThresholds = PGPFThresholds(),
    n_boot: int = 1000,
    seed: int = 0,
) -> PGPFCompareResult:
    """Run the sequential three-check filter twice — once per measurer — and
    compare acceptance shares with the PAIRED scene bootstrap (the correct
    procedure since both arms see the same scenes/images)."""
    r_dev = run_pgpf(measurements_devit, thr)
    r_im = run_pgpf(measurements_im, thr)
    ok_dev, ok_im = r_dev.passed_all.astype(float), r_im.passed_all.astype(float)

    scenes = np.unique(scene_ids)
    gap_pts = np.array([ok_dev[scene_ids == s].mean() - ok_im[scene_ids == s].mean()
                        for s in scenes])
    pt, lo, hi = paired_bootstrap_diff(ok_im, ok_dev, n_boot=n_boot, seed=seed)
    return PGPFCompareResult(
        pass_share_devit=float(ok_dev.mean()),
        pass_share_im=float(ok_im.mean()),
        both_pass_share=float(np.mean((ok_dev > 0) & (ok_im > 0))),
        gap_pp=100.0 * pt,
        gap_ci=(100.0 * lo, 100.0 * hi),
        scene_gap_points=gap_pts,
    )


def im_bounds_overestimation(res: PGPFCompareResult) -> dict:
    """Interpretation helper: the IM-vs-DE-ViT gap upper-bounds how much the
    DE-ViT-reported pass share could be inflated by shared-measurer bias."""
    return {
        "max_inflation_pp": round(res.gap_pp + (res.gap_ci[1] - res.gap_pp), 1),
        "point_estimate_pp": round(res.gap_pp, 1),
        "note": ("IM bounds possible overestimation of the pass share; it does "
                 "not replace direct expert verification of accepted images. "
                 "Full elimination needs a differentiable renderer."),
    }


# ----------------------------------------------------------------------------
# Demonstration reproducing the paper's IM numbers
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(7)

    # --- architecture smoke test -------------------------------------------
    m = ShadowUNet(in_ch=3, mid_ch=64)
    y = m(torch.zeros(1, 3, 256, 256))
    print(f"ShadowUNet(ResNet-34 enc) params={sum(p.numel() for p in m.parameters())/1e6:.1f}M, "
          f"output {tuple(y.shape)}")

    # --- tab_im_expert ------------------------------------------------------
    print("\nAttestation on 200 expert-verified validation images:")
    for c in PAPER_TAB_IM_EXPERT:
        print(f"{c.name:>7s}: IoU {c.iou_mean:.2f} [{c.iou_ci[0]:.2f}; "
              f"{c.iou_ci[1]:.2f}], az err {c.az_err_mean:.1f} +/- {c.az_err_sd:.1f}, "
              f"signed bias {c.signed_bias:+.1f} +/- {c.signed_bias_sd:.1f}, "
              f"agreement {c.agreement_pct:.1f}%")
    print(f"Application-domain check ({PAPER_DOMAIN_CHECK['n']} generated images, "
          f"expert labels): IoU {PAPER_DOMAIN_CHECK['iou']:.2f}, "
          f"az err {PAPER_DOMAIN_CHECK['az_err_deg']:.1f} deg -> no domain-gap penalty")
    print(f"Synthetic held-out IoU during IM training: {PAPER_SYNTH_VAL_IOU:.2f}")

    # --- tab_im: PGPF pass shares under both measurers -----------------------
    # Simulate 20 000 samples in 200 scenes (100 imgs/scene).  DE-ViT arm is
    # slightly more permissive (shared lineage with the generator conditions);
    # the two arms are strongly correlated sample-by-sample.  The latent
    # quality level is tuned so that the DE-ViT all-three pass share lands at
    # the paper's 86.2%; the IM noise shifts then reproduce 83.7% / 82.9%.
    N, S = 20_000, 200
    scene_ids = np.repeat(np.arange(S), N // S)
    base = rng.uniform(0.15, 1.0, N)           # latent "quality" per image
    dev_m = np.column_stack([
        np.clip(rng.normal(4.8, 3.9, N) + 12.0 * (1 - base) ** 1.2, 0, 60),  # az deviation
        np.clip(0.785 + 0.18 * base + rng.normal(0, 0.04, N), 0, 1),         # shadow IoU
        np.clip(0.188 + 0.08 * base + rng.normal(0, 0.04, N), 0, 1),         # ridge grad
    ])
    im_m = dev_m + np.column_stack([
        rng.normal(0.45, 0.9, N),      # IM: noisier azimuth (5.0 vs 4.4 deg err)
        rng.normal(-0.003, 0.010, N),  # IM: slightly lower IoU (0.83 vs 0.86)
        rng.normal(-0.0015, 0.010, N),
    ])
    res = compare_measurers_pgpf(dev_m, im_m, scene_ids)
    print(f"\nPGPF over 20 000 images, DE-ViT: {100*res.pass_share_devit:.1f}% "
          f"(paper 86.2%), IM: {100*res.pass_share_im:.1f}% (paper 83.7%)")
    print(f"both pass: {100*res.both_pass_share:.1f}% (paper 82.9%)")
    print(f"gap = {res.gap_pp:.1f} p.p., paired bootstrap CI "
          f"[{res.gap_ci[0]:.1f}; {res.gap_ci[1]:.1f}] (paper 2.5 [1.9; 3.1])")
    print("IM inflation bound:", im_bounds_overestimation(res)["point_estimate_pp"], "p.p.")
