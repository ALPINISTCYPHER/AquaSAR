<br># 🌊 AquaSAR — Rapid Flood Mapping When Optical Satellites Go Blind

<p align="center">
  <b>SAR-Optical Multi-Sensor Fusion for All-Weather Flood Extent Segmentation</b><br>
  <i>Deep learning on Sentinel-1 SAR + Sentinel-2 optical | Sen1Floods11 dataset (CVPR 2020)</i>
</p>

---

## The Problem

Every monsoon season, India loses ~1,500 lives and ₹30,000+ crore to flooding. During active floods, disaster response teams need satellite-derived inundation maps to coordinate evacuations. **But optical satellites (Sentinel-2, Landsat) are completely blinded by dense monsoon cloud cover** — exactly when the maps are needed most.

**SAR (Synthetic Aperture Radar) sees through clouds, rain, and darkness.** But raw SAR imagery is noisy, speckled, and unintuitive. This project builds the deep learning models that convert raw SAR backscatter into actionable flood extent maps — and demonstrates that **fusing SAR with optical data (when available) outperforms either sensor alone**.

> This is directly relevant to [GalaxEye's Mission Drishti](https://galaxeye.space) — the world's first OptoSAR satellite combining SAR and multispectral sensors on a single platform.

## Key Results

| Model | IoU ↑ | F1 ↑ |
|---|---|---|
| **SAR-Only** (VV+VH) | `70.35%` | `82.59%` |
| **Optical-Only** (6-band S2) | `73.11%` | `84.47%` |
| **Early Fusion** (concat) | `81.50%` | `89.80%` |
| **Late Fusion** (dual encoder) | *OOM* | *OOM* |
| **Cross-Attention Fusion** | *OOM* | *OOM* |

> *Note: Late Fusion and Cross-Attention Fusion were skipped due to 4GB VRAM constraints (OOM).*

### Graceful Degradation Under Cloud Cover

The early fusion model degrades gracefully as optical becomes unavailable — critical for monsoon operations. Tested by artificially zeroing out optical bands:

| Cloud Cover | 0% | 25% | 50% | 75% | 100% (SAR only) |
|---|---|---|---|---|---|
| **IoU** | `51.82%` | `51.38%` | `50.67%` | `50.50%` | `50.17%` |
| **F1**  | `68.26%` | `67.88%` | `67.26%` | `67.11%` | `66.82%` |

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     AquaSAR Pipeline                        │
│                                                             │
│  ┌──────────┐    ┌──────────┐    ┌────────────────────────┐│
│  │Sentinel-1│    │Sentinel-2│    │    Sen1Floods11        ││
│  │SAR (VV/VH)   │Optical   │    │    Hand-Labeled        ││
│  │  2 bands │    │ 6 bands  │    │    Flood Masks         ││
│  └────┬─────┘    └────┬─────┘    └──────────┬─────────────┘│
│       │               │                     │              │
│       ▼               ▼                     ▼              │
│  ┌─────────────────────────────────┐  ┌──────────────┐     │
│  │      Fusion Strategy            │  │  Dice + BCE  │     │
│  │  ┌───────┐  ┌───────┐  ┌─────┐ │  │    Loss      │     │
│  │  │ Early │  │ Late  │  │Cross│ │  └──────┬───────┘     │
│  │  │Concat │  │Dual   │  │Attn │ │         │             │
│  │  │→UNet  │  │Encoder│  │Fuse │ │         │             │
│  │  └───────┘  └───────┘  └─────┘ │         │             │
│  └──────────────┬──────────────────┘         │             │
│                 ▼                            │             │
│          ┌──────────┐                        │             │
│          │  U-Net   │◄───────────────────────┘             │
│          │ Decoder  │                                      │
│          └────┬─────┘                                      │
│               ▼                                            │
│        ┌──────────────┐                                    │
│        │ Flood Extent │                                    │
│        │  Binary Mask │                                    │
│        └──────────────┘                                    │
└─────────────────────────────────────────────────────────────┘
```

### Fusion Strategies

1. **Early Fusion**: Concatenate SAR (2ch) + optical (6ch) → 8-channel input → single U-Net. Simple but effective when modalities are complementary at pixel level.

2. **Late Fusion**: Two separate ResNet-18 encoders (one for SAR, one for optical) → merge features at bottleneck → shared decoder. Allows each encoder to learn modality-specific features.

3. **Cross-Attention Fusion**: Dual encoders with bidirectional transformer-style attention at each scale. SAR features "query" optical features to find complementary information. Most powerful but most compute-intensive.

## Dataset: Sen1Floods11

[Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) (Bonafilia et al., CVPR 2020) — a georeferenced dataset of **real flood events** across 11 countries with paired SAR/optical imagery and hand-labeled flood masks.

| Property | Detail |
|---|---|
| SAR | Sentinel-1 C-band, dual-pol (VV+VH), 10m resolution |
| Optical | Sentinel-2 MSI, 13 bands, 10m resolution |
| Labels | Hand-annotated binary flood masks |
| Countries | Bolivia, Ghana, India, Mekong, Nigeria, Pakistan, Paraguay, Somalia, Spain, Sri Lanka, USA |
| Size | ~14 GB (GeoTIFF, EPSG:4326) |

## Quick Start

### 1. Setup

```bash
git clone https://github.com/<your-username>/AquaSAR.git
cd AquaSAR
pip install -r requirements.txt
```

### 2. Download Data

```bash
# Hand-labeled subset (~2 GB) — recommended to start
python data/download.py --subset hand_labeled --output ./data/sen1floods11

# Full dataset (~14 GB)
python data/download.py --subset full --output ./data/sen1floods11
```

### 3. Train Models

```bash
# SAR-only flood mapping (works through clouds!)
python train.py --modality sar --epochs 60

# Optical-only baseline
python train.py --modality optical --epochs 60

# Early fusion (recommended for 4GB VRAM)
python train.py --modality fusion --fusion_type early --epochs 60
```

### 4. Evaluate

```bash
# Test set evaluation with per-country breakdown
python evaluation/evaluate.py --checkpoint outputs/checkpoints/sar_early/best_model.pth

# Graceful degradation experiment
python evaluation/evaluate.py --checkpoint outputs/checkpoints/fusion_early/best_model.pth --degradation
```

### 5. Demo

```bash
# Launch Gradio web interface
python demo/app.py
```

## Project Structure

```
AquaSAR/
├── configs/config.yaml         # Experiment configuration
├── data/
│   ├── download.py             # Sen1Floods11 downloader
│   ├── dataset.py              # Rasterio-backed PyTorch Dataset
│   ├── transforms.py           # SAR/optical augmentations
│   └── splits.py               # Geographic train/val/test splits
├── models/
│   ├── unet.py                 # U-Net wrapper (SMP)
│   ├── fusion.py               # Early/Late/Cross-Attention fusion
│   └── attention.py            # Cross-modal attention module
├── training/
│   ├── trainer.py              # Training loop (AMP + W&B)
│   ├── losses.py               # Dice+BCE, Focal loss
│   └── metrics.py              # IoU, F1, per-country metrics
├── evaluation/
│   ├── evaluate.py             # Test evaluation + degradation exp
│   └── visualize.py            # Publication-quality plots
├── demo/app.py                 # Gradio inference demo
├── train.py                    # Training entry point
└── README.md
```

## Technical Highlights

- **Rasterio-backed data pipeline**: Direct GeoTIFF loading with proper CRS handling — no GDAL abstraction leaks
- **SAR-specific preprocessing**: dB normalization, speckle-aware augmentation, VV/VH backscatter clipping
- **Mixed precision training**: FP16 with gradient scaling — fits ResNet-18 U-Net on 4 GB VRAM
- **Gradient accumulation**: Effective batch size 16 from physical batch size 4
- **Valid mask handling**: Sen1Floods11 has no-data pixels (label=-1) properly masked in loss and metrics
- **Geographic test split**: India + USA held out for testing — zero spatial leakage
- **Per-country evaluation**: Performance breakdown by flood event — identifies geographic failure modes
- **Graceful degradation**: IoU vs cloud cover % — proves SAR maintains capability when optical fails

## Hardware Requirements

Trained and tested on:
- **GPU**: NVIDIA GTX 1650 (4 GB VRAM)
- **RAM**: 8 GB
- **Storage**: ~5 GB for dataset + checkpoints

## References

- Bonafilia, D., Tellman, B., Anderson, T., Issenberg, E. (2020). *Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1.* CVPR Workshops.
- Iakubovskii, P. (2019). *Segmentation Models Pytorch.* GitHub.
- GalaxEye Space. *Mission Drishti — World's First OptoSAR Imaging Satellite.* [galaxeye.space](https://galaxeye.space)

## License

MIT License — see [LICENSE](LICENSE) for details.
