"""
AquaSAR — Preprocessing Script
================================
Compute per-band normalization statistics from the training set.
Run this once after downloading data, then update configs/config.yaml.

Usage:
    python scripts/preprocess.py --data_dir ./data/sen1floods11
"""

import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import compute_dataset_statistics
from data.splits import get_splits


def main():
    parser = argparse.ArgumentParser(description="Compute dataset normalization stats")
    parser.add_argument("--data_dir", default="./data/sen1floods11")
    parser.add_argument("--output", default="./data/stats.json")
    args = parser.parse_args()
    
    print("Computing dataset statistics...")
    print("This may take a few minutes.\n")
    
    # Get training split
    splits = get_splits(args.data_dir)
    train_ids = splits["train"]
    
    print(f"Training set: {len(train_ids)} chips\n")
    
    # Compute stats
    stats = compute_dataset_statistics(args.data_dir, train_ids)
    
    # Save
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(stats, f, indent=2)
    
    print(f"\nSaved to: {args.output}")
    print("\nUpdate your configs/config.yaml with these values:")
    print(f"  sar_mean: {stats['sar_mean']}")
    print(f"  sar_std: {stats['sar_std']}")
    print(f"  optical_mean: {stats['optical_mean']}")
    print(f"  optical_std: {stats['optical_std']}")


if __name__ == "__main__":
    main()
