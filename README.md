 # PC-GDP: Physics-Conditioned Generative Digital Pipeline
 
 [![Release](https:img.shields.io/badge/release-v1.1.0-blue)](#quick-start)
 [![License](https:img.shields.io/badge/license-Apache--2.0-green)](#license)
 [![Python](https:img.shields.io/badge/python-3.10%2B-blue)](#quick-start)
 
 Synthesis of photorealistic aerial images of cottage developments with **physically consistent tree-crown shadows** on pitched roofs, plus automatic annotation for training the [DE-ViT](https:github.com/ivinokurov/DE-ViT) deformable shadow detector.
 
 > **Note on Terminology:** Following peer-review, the term "Digital Twin" was replaced with "Digital Pipeline" (PC-GDP). The current implementation relies on manually built static UE5 scenes without a closed-loop feedback from real sensor data. Closing the loop via 3D Gaussian Splatting reconstruction is planned for future work.
 
 **Pipeline:** deterministic UE5 (+Colosseum) render → six condition maps + sun embedding → latent diffusion (SD 2.1 + ControlNet + FiLM) → Real-ESRGAN ×2 → **PGPF** physical filtering → image + inherited labels $(\hat{I}, \mathcal{A})$.
 
 This repository is a **CPU-runnable reference implementation**: exact interfaces and mathematics of the paper, with lightweight stand-ins for UE5, SD 2.1, DE-ViT, Real-ESRGAN, and the Independent Measurer (IM). Production checkpoints plug in through documented hooks. Demo metrics are **not** directly comparable to the paper's tables.
 
 ## Quick start
 
 ```bash
 pip install -r requirements.txt                  # numpy, torch, pillow
 python -m pc_gdp.pipeline demo --out runs/demo   # end-to-end, ~1–3 min on CPU
 python -m pc_gdp.tests.test_all                  # regression tests including IM
 ```
 
 Optional extras: `torchvision` (Inception FID/KID), `diffusers` (real SD 2.1), `realesrgan basicsr` (×2 SR), `lpips`, `pytest`.
 
 ## Project structure
 
 ```text
 pc_gdp/
 ├── __init__.py             # Public API re-exports
 ├── geometry.py             # Roof faces, canopies, sun vector, ray-plane shadow projection
 ├── conditions.py           # Six maps C1..C6, 9/16-channel encodings, pseudo-condition noise
 ├── violations.py           # Differentiable piecewise-linear (hinge) penalties: R_az + R_iou + R_ridge
 ├── model.py                # PC-ControlNet: latent diffusion + ControlNet + FiLM, CFG sampling
 ├── pgpf.py                 # Three-stage physical filter + Bayesian reliability estimation
 ├── im.py                   # Independent Measurer (U-Net/ResNet-34 trained on UE5 only)
 ├── render.py               # Procedural target render (UE5/photo stand-in) + labels A
 ├── dataset.py              # Scene-disjoint datasets and splits
 ├── train.py                # VAE pretraining, AdamW + cosine warmup, checkpoints
 ├── independent_measurer.py # IM implementation
 ├── generate.py             # Sampling, ×2 upscaling, label transfer, shared write_sample()
 ├── filtering.py            # Measurements from images, PGPF run, reliability report
 ├── metrics.py              # IoU / azimuth, FID / KID, bootstrap CIs
 ├── export.py               # COCO export for DE-ViT
 ├── config.py               # demo / paper presets, DE-ViT hyperparameters
 ├── pipeline.py             # CLI: python -m pc_gdp.pipeline demo|paper
 ├── baselines/              # Generative baselines for remote sensing
 │   ├── __init__.py
 │   ├── base.py             # Shared protocol: denoiser, DDPM+CFG sampler, fine-tuning
 │   ├── diffusionsat.py     # DiffusionSat: metadata-only conditioning
 │   ├── diffcr.py           # DiffCR: C4 fed as the cloud mask + optical render
 │   └── run_baselines.py    # CLI: finetune -> generate -> PGPF -> COCO -> equalization
 └── tests/
     ├── __init__.py
     ├── test_all.py         # Regression tests: geometry, conditions, model, PGPF, IM
     └── test_baselines.py   # Baseline hints, no physical-condition leak, PGPF end-to-end
 
 images/                     # Figures used in README (panels of paper Fig. 3)
 ├── fig3_panel_a.jpg        # (a) UE5 geometric render
 ├── fig3_panel_b.jpg        # (b) PC-GDP synthesis after PGPF
 └── fig3_panel_c.jpg        # (c) Real UAV image of the target domain
 
 .gitignore                  # Excludes runs/, weights/, caches and virtualenv
 README.md                   # Documentation
 requirements.txt            # numpy, torch, pillow (optional extras commented)
 ```
 
 ## Reported results (production system, A100)
 
 | Metric | Value |
 |---|---|
 | FID / KID ↓ | 12.4 / 0.008 |
 | Shadow IoU vs $C_4$ ↑ | 0.87 (0.86 after SR) |
 | Azimuth error ↓ | 4.2° ± 2.1° |
 | Signed azimuth bias | -0.2° ± 2.2° |
 | PGPF pass rate (DE-ViT) ↑ | 86.2% (17,234 of 20,000) |
 | PGPF pass rate (Independent Measurer) ↑ | 83.7% |
 | Residual defects $q_{post}$ | 1.5% (direct expert audit), 1.6% (model estimate) |
 | mAP@0.5, pitched-roof shadows | 0.612 → **0.651** (+3.9 pp) |
 | mAP@0.5 with 25% manual labels | 0.643 (non-inferior, margin 2 pp) |
 
 **Data:** 2,847 UAV images + 5,072 OAM-TCD = 7,919 (7,400 train / 519 val); test 65 geographically disjoint scenes (2,156 crowns, 1,691 shadows). Manual labeling reduced by **75%**.
 
 ## Stand-ins vs production
 
 | Component | Demo | Production | Hook |
 |---|---|---|---|
 | Conditions | numpy rasteriser | UE5 + Colosseum | `conditions.rasterise_scene` |
 | Target images | procedural render | real UAV / OAM-TCD | `dataset.SceneDataset` |
 | UNet / VAE | tiny conv stand-in | SD 2.1 checkpoints | `PCControlNet.from_pretrained_sd21` |
 | PGPF measurement | Otsu segmentation | frozen DE-ViT | `filtering.measure_image` |
 | Independent Measurer | tiny U-Net stand-in | U-Net/ResNet-34 (UE5 only) | `im.IndependentMeasurer` |
 | Super-resolution | bicubic | Real-ESRGAN x2plus | `generate.upscale_image` |
 | FID / KID | feature stand-in | InceptionV3 | `metrics.fid_kid(use_inception=True)` |
 
 ## Example
 
 <p align="center">
   <img src="images/fig3_panel_a.jpg" width="32%" alt="UE5 geometric render">
   <img src="images/fig3_panel_b.jpg" width="32%" alt="PC-GDP synthesis after PGPF">
   <img src="images/fig3_panel_c.jpg" width="32%" alt="Real UAV image of the target domain">
 </p>
 <p align="center">
   <em>(a) UE5 geometric render</em> &nbsp;&nbsp;&nbsp; <em>(b) PC-GDP synthesis (after PGPF)</em> &nbsp;&nbsp;&nbsp; <em>(c) Real UAV image</em>
 </p>
 
 Domain comparison on the same scene (Fig. 3 of the paper): **(a)** deterministic UE5 render — the source of the condition maps C₁–C₆ and the inherited annotation A; **(b)** PC-GDP synthesis after post-generative physical filtering (PGPF); **(c)** real UAV image of the target domain. Solar azimuth and elevation are identical across all panels.
 
 ## Hardware
 
 - **Demo:** any CPU, ~4 GB RAM, 128×128, ≈1–3 min.
 - **Paper scale:** 1× A100 80 GB, FP16, 512×512 → 1024×1024; 150k steps AdamW, lr 1e-4 cosine (warmup 1000), batch 8; total ≈106 h (72 train + 18 generate + 3 SR + 2 PGPF + 11 DE-ViT); inference ≈4.1 s/image.
 
 ## Limitations
 
 - **Manual UE5 scene modelling:** automation is possible via 3D Gaussian Splatting.
 - **One-time training cost:** 72h on A100, reducible via LoRA adapters or diffusion step distillation. Base resolution 512×512 with subsequent super-resolution; transition to SDXL requires separate validation.
 - **Missing modalities:** no multi-temporal generation (seasonal/daily series) and insufficient hip/multi-pitch roofs.
 - **Pseudo-condition noise:** $\max_k \xi_k \approx 0.18$, setting a precision limit.
 - **Selection bias & measurer commonality:** PGPF checks, pseudo-labels $C_4$, and the target architecture use the same frozen DE-ViT, creating a self-confirmation risk. Independent audit of 200 rejected images bounds the associated mAP@0.5 shift to ±0.4 pp; the independent measurer, attested on expert markup, bounds the pass-rate gap to 2.5 pp; direct expert audit of 200 accepted images yields a residual defect rate of 1.5%. Complete elimination requires an independent check, e.g., via a differentiable renderer.
 - **Heuristic estimates:** the nature of $\nu$ and $(1-\nu)^2$ estimate relies on equating FID/KID with total variation distance, serving as an ordinal argument; FID bias on small samples means conclusions rely on KID.
 - **Inference cost:** ~4.1s/image is acceptable for batch generation but excessive for interactive scenarios; direction of reduction is diffusion step distillation (LCM/SDXL-Turbo, not tested in this work).

## License

Code: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). OAM-TCD imagery: CC BY 4.0 / Apache 2.0 per tile. Third-party checkpoints retain their original licenses.
