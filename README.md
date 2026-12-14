# Task Rule Distillation (TRD)

Official PyTorch implementation for the ***Remote Sensing*** (MDPI, 2026) article:

> **Task Rule Distillation for Text Conditioned Building Extraction in Unseen Cities**  
> Pan Jiang, Liang Liu, Xinchen Gu, Tao Yuan, Xuefeng Gao, Ziyi Zhou, Jialun Cai, and Yongtao Deng\*  
> *Remote Sensing* **2026**, *18*(24), 4326 | Published: 14 December 2026  
> **Paper**: https://www.mdpi.com/2072-4292/18/24/4326 | **PDF**: https://www.mdpi.com/2072-4292/18/24/4326/pdf | **DOI**: https://doi.org/10.3390/rs18244326

## Overview

Text-conditioned building extraction selects specific building subsets from high-resolution aerial imagery using attribute phrases (*large*, *small*, *elongated*, *compact*, *clustered*, and *isolated*). We present:

1. **Zero-Annotation Cross-City Diagnostic Benchmark (`m7_grounding.py`, `m8_ceiling.py`, `m9_*.py`, `m10_*.py`, `m11_backbones.py`)**  
   Derives population-relative attribute-conditioned masks from binary building annotations of the [Inria Aerial Image Labeling Dataset](https://project.inria.fr/aerialimagelabeling/) at zero manual annotation cost, together with the *text-blind ceiling*, *load-bearing text audit*, *dual-definition scale decomposition*, and *mask-versus-threshold ablation*.

2. **Task Rule Distillation (`m18_ruleteach_v3.py`, `m19_building_uda.py`, `m20_ablation.py`)**  
   An unsupervised domain adaptation (UDA) framework that distills target-calibrated geometric task rules from a frozen source foreground extractor into the weights of a text-conditioned segmentation network on unlabeled target-city tiles. At deployment, the foreground extractor, connected-component rules, and target statistics are discarded, leaving the original conditioned network unchanged at **zero extra inference cost**.

## Installation

```bash
pip install -r requirements.txt
```

Tested with Python 3.10+, PyTorch 2.x, CUDA 12.x.

## Dataset Preparation

1. Download the [Inria Aerial Image Labeling Dataset](https://project.inria.fr/aerialimagelabeling/).
2. Tile the five training cities (`austin`, `chicago`, `kitsap`, `tyrol-w`, `vienna`) into $512 \times 512$ RGB images and binary building masks under `data/inria/train/images` and `data/inria/train/gt`.
3. Attribute-conditioned targets for the six population-relative phrases (*large*, *small*, *elongated*, *compact*, *clustered*, *isolated*) are derived automatically from the binary building masks using 8-connected component geometry (`m7_grounding.py`).
4. Frozen phrase embeddings are stored in `phrase_vecs.npz` (regenerable via `make_text_features.py` with `BAAI/bge-large-zh-v1.5`).

## Repository Structure

| File / Directory | Description |
| :--- | :--- |
| `models/`, `alignment/`, `utils/` | U-Net / MobileNetV2 / DINOv3 backbones, CMCE cross-modal refinement, data and loss utilities |
| `make_text_features.py`, `phrase_vecs.npz` | Frozen text encoder extraction for the six attribute phrases |
| `m7_grounding.py` | Zero-annotation attribute-conditioned label derivation and leave-one-city-out grounding audit |
| `m8_ceiling.py`, `m8_aggregate.py` | Text-blind ceiling and selectivity-adjusted retention metrics ($\rho_w$, $\rho_{\text{sel}}$) |
| `m9_threshold_check.py`, `m9_*_probe.py` | Dual-definition semantic-scale shift decomposition |
| `m10_foreground.py`, `m10_probe.py` | Mask-versus-threshold ablation and frozen foreground extractor training |
| `m11_backbones.py` | Multi-backbone sensitivity experiments (U-Net, MobileNetV2, DINOv3 ViT-B/16) |
| `m15_containment.py` | Foreground containment co-training ablation (`TRD-CoFG`) |
| `m18_ruleteach_v3.py` | Core **TRD**, plain **Self-Training**, and **MIC** adaptation training |
| `m18_tta_baselines.py` | Test-time adaptation baselines (**AdaBN**, **TENT**) |
| `m19_building_uda.py` | Building-specific UDA baselines (**FDA**, **DACS**, **MC-UDA**, **DSS-UDA**) and **TRD+MIC** |
| `m20_ablation.py` | Component ablations and hyperparameter sensitivity sweeps ($\tau$, $\lambda$) |
| `eval_extended_metrics.py` | Extended segmentation, referring ($\text{Pr}@0.5$, $\text{Pr}@0.7$), boundary (BF1), and radiometric perturbation evaluation |
| `eval_vlm_baselines.py` | Zero-shot VLM baselines (**RemoteCLIP**, **GeoRSCLIP**, **Grounding DINO**) |

## Quick Start

```bash
# 1. Train source-only conditioned model and frozen foreground model on a held-out city (e.g., kitsap, seed 42)
python m11_backbones.py --root data/inria/train --out outputs/source --held kitsap --backbone mobilenetv2 --seed 42

# 2. Run Task Rule Distillation (TRD) on unlabeled target-city tiles
python m18_ruleteach_v3.py \
    --root data/inria/train \
    --out outputs/trd \
    --held kitsap \
    --arm rk \
    --backbone mobilenetv2 \
    --init_cond outputs/source/M11_mobilenetv2_kitsap_s42.pt \
    --init_fg outputs/source/M11fg_mobilenetv2_kitsap_s42.pt \
    --seed 42

# 3. Run TRD+MIC or building-specific UDA baselines (fda, dacs, mcuda, dssuda, trd_mic)
python m19_building_uda.py --self_test

# 4. Run component and hyperparameter ablations
python m20_ablation.py --self_test
```

## Citation

If you find this code or benchmark useful in your research, please cite:

```bibtex
@article{jiang2026trd,
  title          = {Task Rule Distillation for Text Conditioned Building Extraction in Unseen Cities},
  author         = {Jiang, Pan and Liu, Liang and Gu, Xinchen and Yuan, Tao and Gao, Xuefeng and Zhou, Ziyi and Cai, Jialun and Deng, Yongtao},
  journal        = {Remote Sensing},
  volume         = {18},
  number         = {24},
  article-number = {4326},
  pages          = {4326},
  year           = {2026},
  publisher      = {MDPI},
  doi            = {10.3390/rs18244326},
  url            = {https://www.mdpi.com/2072-4292/18/24/4326}
}
```

## License

This project is released under the [MIT License](LICENSE).
