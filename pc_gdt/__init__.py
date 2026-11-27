"""PC-GDT: physics-conditioned generative digital twin.

Reproducible Python reference implementation of the experiments described in
the paper on synthesising photorealistic aerial images of cottage settlements
with physically correct shadows (PC-GDT pipeline) and using them to train a
shadow detector (DE-ViT) on pitched roofs.

Modules
-------
geometry      : scene space, sun direction vector, shadow projection onto
                roof planes, ridge break points, sun embedding.
conditions    : the six UE5 condition maps, 8-class semantics, FiLM sun
                embedding, concatenation tensor (9 channels normalised /
                16 channels one-hot).
model         : PC-ControlNet generator (SD 2.1 backbone + ControlNet branch
                + FiLM sun modulation), diffusion loss with penalty form.
pgpf          : post-generative physical filtering (three sequential checks)
                and Bayesian reliability analysis.
independent_measurer : IM control — U-Net(ResNet-34) shadow segmenter trained
                only on UE5 synthetics; attestation vs DE-ViT on expert data,
                PGPF pass-share comparison with paired scene bootstrap.
detector      : DE-ViT target detector (dynamic deformation fields, crown /
                shadow branches, cross-attention, Pairwise Link MLP).
statistics    : paired bootstrap CIs, non-inferiority test, Cohen's kappa.
experiments   : reproduction of every quantitative claim of the paper.
synth         : synthetic stand-in data so the whole suite runs without the
                real UE5 / aerial datasets.
"""

__all__ = [
    "geometry",
    "conditions",
    "model",
    "pgpf",
    "independent_measurer",
    "detector",
    "statistics",
    "experiments",
]
