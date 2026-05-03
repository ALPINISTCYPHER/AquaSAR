"""
AquaSAR — Visualization Tools
===============================
Generate publication-quality visualizations:
- Side-by-side prediction maps (SAR | Optical | GT | Pred)
- Per-country IoU bar charts
- Graceful degradation curves
- Confusion matrices
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
from typing import Dict, List, Optional
import json


# Publication-quality matplotlib settings
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def plot_prediction_grid(
    samples: List[Dict],
    save_path: str,
    title: str = "Flood Segmentation Results",
    num_samples: int = 6,
):
    """
    Plot side-by-side: SAR input | Optical RGB | Ground Truth | Prediction
    
    Args:
        samples: List of dicts with 'sar', 'optical', 'mask', 'pred', 'country'
        save_path: Where to save the figure
        title: Figure title
    """
    n = min(num_samples, len(samples))
    fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]
    
    col_titles = ["SAR (VV)", "Optical (RGB)", "Ground Truth", "Prediction"]
    
    for i in range(n):
        s = samples[i]
        
        # SAR VV band
        sar_vv = s["sar"][0] if s.get("sar") is not None else np.zeros((256, 256))
        axes[i, 0].imshow(sar_vv, cmap="gray", vmin=-3, vmax=3)
        axes[i, 0].set_ylabel(s.get("country", ""), fontsize=10, rotation=0, labelpad=50)
        
        # Optical RGB (bands 0,1,2 = B2,B3,B4)
        if s.get("optical") is not None and s["optical"].shape[0] >= 3:
            rgb = np.stack([s["optical"][2], s["optical"][1], s["optical"][0]], axis=-1)
            rgb = np.clip(rgb * 3, 0, 1)  # Brighten for visibility
        else:
            rgb = np.zeros((256, 256, 3))
        axes[i, 1].imshow(rgb)
        
        # Ground truth (blue = flood)
        axes[i, 2].imshow(s["mask"], cmap="Blues", vmin=0, vmax=1)
        
        # Prediction (blue = flood, red overlay for errors)
        pred = s["pred"]
        gt = s["mask"]
        # Green = correct flood, Red = false positive, Yellow = missed flood
        overlay = np.zeros((*pred.shape, 3))
        overlay[..., 2] = (pred == 1) & (gt == 1)  # TP: blue
        overlay[..., 0] = (pred == 1) & (gt == 0)  # FP: red
        overlay[..., 1] = (pred == 0) & (gt == 1)  # FN: green (missed)
        overlay = np.clip(overlay, 0, 1)
        axes[i, 3].imshow(overlay)
    
    for j, t in enumerate(col_titles):
        axes[0, j].set_title(t, fontweight="bold")
    
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    
    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
    print(f"  Saved: {save_path}")


def plot_per_country_iou(
    results: Dict[str, Dict],
    save_path: str,
    title: str = "Per-Country Flood IoU",
):
    """Bar chart of IoU per country."""
    countries = sorted(results.keys())
    ious = [results[c]["iou"] for c in countries]
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(countries)))
    bars = ax.bar(countries, ious, color=colors, edgecolor="black", linewidth=0.5)
    
    # Add value labels
    for bar, iou in zip(bars, ious):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{iou:.3f}", ha="center", va="bottom", fontsize=9)
    
    ax.set_ylabel("IoU (Flood Class)")
    ax.set_xlabel("Flood Event (Country)")
    ax.set_title(title, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.axhline(y=np.mean(ious), color="red", linestyle="--", alpha=0.7, label=f"Mean: {np.mean(ious):.3f}")
    ax.legend()
    
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
    print(f"  Saved: {save_path}")


def plot_degradation_curve(
    results_path: str,
    save_path: str,
):
    """
    Plot IoU vs cloud occlusion rate.
    This is the key figure that validates SAR's all-weather advantage.
    """
    with open(results_path) as f:
        results = json.load(f)
    
    rates = []
    ious = []
    f1s = []
    
    for rate_str, metrics in sorted(results.items(), key=lambda x: float(x[0].rstrip('%'))):
        rates.append(float(rate_str.rstrip('%')))
        ious.append(metrics["iou"])
        f1s.append(metrics["f1"])
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    ax.plot(rates, ious, 'o-', color="#2196F3", linewidth=2.5, markersize=8, label="IoU")
    ax.plot(rates, f1s, 's--', color="#FF9800", linewidth=2, markersize=7, label="F1")
    
    # Shade regions
    ax.axvspan(0, 25, alpha=0.05, color="green", label="Clear sky")
    ax.axvspan(75, 100, alpha=0.05, color="red", label="Heavy cloud")
    
    ax.set_xlabel("Optical Occlusion (% cloud cover)", fontsize=12)
    ax.set_ylabel("Metric Score", fontsize=12)
    ax.set_title("Graceful Degradation: Fusion Model Under Cloud Cover", fontweight="bold")
    ax.set_xlim(-5, 105)
    ax.set_ylim(0, 1.0)
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)
    
    # Annotate key points
    if len(ious) > 0:
        ax.annotate(f"Full fusion\nIoU={ious[0]:.3f}",
                    xy=(rates[0], ious[0]), xytext=(15, ious[0]-0.1),
                    arrowprops=dict(arrowstyle="->"), fontsize=9)
    if len(ious) > 1 and rates[-1] == 100:
        ax.annotate(f"SAR only\nIoU={ious[-1]:.3f}",
                    xy=(rates[-1], ious[-1]), xytext=(70, ious[-1]+0.1),
                    arrowprops=dict(arrowstyle="->"), fontsize=9)
    
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
    print(f"  Saved: {save_path}")


def plot_modality_comparison(
    results: Dict[str, Dict],
    save_path: str,
):
    """
    Bar chart comparing SAR-only vs optical-only vs fusion models.
    The key result figure for the README.
    """
    models = list(results.keys())
    metrics_names = ["iou", "f1", "precision", "recall"]
    
    x = np.arange(len(metrics_names))
    width = 0.8 / len(models)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    colors = {"sar": "#4CAF50", "optical": "#2196F3", 
              "early": "#FF9800", "late": "#9C27B0", "cross_attention": "#F44336"}
    
    for i, model_name in enumerate(models):
        values = [results[model_name].get(m, 0) for m in metrics_names]
        color = colors.get(model_name, f"C{i}")
        bars = ax.bar(x + i * width, values, width, label=model_name, color=color, edgecolor="black", linewidth=0.5)
        
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison: SAR vs Optical vs Fusion", fontweight="bold")
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels([m.upper() for m in metrics_names])
    ax.legend()
    ax.set_ylim(0, 1.1)
    
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
    print(f"  Saved: {save_path}")
