"""
AquaSAR — Sen1Floods11 Train/Val/Test Splits
=============================================
Handles the official dataset splits from Sen1Floods11.
Falls back to geographic splits if official split files are not found.
"""

import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

# Official Sen1Floods11 splits (from the paper / GCS bucket)
# These are chip IDs assigned to each split
# Source: gs://sen1floods11/v1.1/splits/

# If official split files aren't downloaded, we use a geographic split:
# Train on 8 countries, Val on 1, Test on 2 (held-out geography)
GEOGRAPHIC_SPLIT = {
    "train": ["Bolivia", "Ghana", "Mekong", "Nigeria", "Pakistan", "Paraguay", "Somalia", "Spain"],
    "val":   ["Sri-Lanka"],
    "test":  ["India", "USA"],
}


def extract_country(chip_id: str) -> str:
    """Extract country name from chip ID like 'Sri-Lanka_101973' or 'India_900498'."""
    # Find the last underscore followed by digits
    import re
    match = re.match(r'^(.+?)_(\d+)$', chip_id)
    if match:
        return match.group(1)
    return chip_id


def load_official_splits(split_dir: str) -> Dict[str, List[str]]:
    """
    Load official train/val/test splits from Sen1Floods11 split files.
    
    Expected files in split_dir:
        flood_train_data.csv
        flood_valid_data.csv
        flood_test_data.csv
    
    Each CSV has lines like: S1Hand/India_900498_S1Hand.tif
    """
    splits = {}
    split_files = {
        "train": "flood_train_data.csv",
        "val":   "flood_valid_data.csv",
        "test":  "flood_test_data.csv",
    }
    
    for split_name, fname in split_files.items():
        fpath = os.path.join(split_dir, fname)
        if not os.path.exists(fpath):
            return None  # Fall back to geographic split
        
        chip_ids = []
        with open(fpath, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # Extract chip ID from path like "S1Hand/India_900498_S1Hand.tif"
                basename = os.path.basename(line)
                # Remove layer suffix: India_900498_S1Hand.tif → India_900498
                chip_id = basename.rsplit("_", 1)[0]
                if chip_id not in chip_ids:
                    chip_ids.append(chip_id)
        
        splits[split_name] = chip_ids
    
    return splits


def make_geographic_split(chip_ids: List[str]) -> Dict[str, List[str]]:
    """
    Create geographic train/val/test split.
    Ensures no geographic leakage between splits.
    """
    splits = {"train": [], "val": [], "test": []}
    
    for chip_id in chip_ids:
        # Extract country from chip ID (e.g., "India_900498" → "India")
        country = extract_country(chip_id)
        
        # Assign to split based on country
        assigned = False
        for split_name, countries in GEOGRAPHIC_SPLIT.items():
            if country in countries:
                splits[split_name].append(chip_id)
                assigned = True
                break
        
        if not assigned:
            # Unknown country → put in train
            splits["train"].append(chip_id)
    
    return splits


def get_splits(data_dir: str, split_method: str = "auto") -> Dict[str, List[str]]:
    """
    Get train/val/test splits for Sen1Floods11.
    
    Args:
        data_dir: Root directory of Sen1Floods11 data
        split_method: 'official', 'geographic', or 'auto'
    
    Returns:
        Dict with 'train', 'val', 'test' keys, each containing list of chip IDs
    """
    # Try official splits first
    if split_method in ("auto", "official"):
        split_dir = os.path.join(data_dir, "splits")
        splits = load_official_splits(split_dir)
        if splits is not None:
            print(f"[✓] Using official Sen1Floods11 splits")
            for name, ids in splits.items():
                print(f"    {name:5s}: {len(ids)} chips")
            return splits
        elif split_method == "official":
            raise FileNotFoundError(
                f"Official split files not found in {split_dir}. "
                f"Download them: gsutil rsync -r gs://sen1floods11/v1.1/splits {split_dir}"
            )
    
    # Fall back to geographic split
    print("[!] Official splits not found. Using geographic split.")
    
    # Discover all chip IDs from downloaded data
    chip_ids = set()
    data_path = Path(data_dir)
    for tif in data_path.rglob("*.tif"):
        parts = tif.stem.rsplit("_", 1)
        if len(parts) == 2:
            chip_ids.add(parts[0])
    
    chip_ids = sorted(chip_ids)
    splits = make_geographic_split(chip_ids)
    
    print(f"[v] Geographic split created:")
    for name, ids in splits.items():
        print(f"    {name:5s}: {len(ids)} chips")
    
    return splits


def print_split_stats(splits: Dict[str, List[str]]):
    """Print detailed statistics about the splits."""
    print(f"\n{'='*50}")
    print(f"  Dataset Split Statistics")
    print(f"{'='*50}")
    
    for split_name in ["train", "val", "test"]:
        ids = splits.get(split_name, [])
        
        # Count per country
        countries = {}
        for chip_id in ids:
            country = extract_country(chip_id)
            countries[country] = countries.get(country, 0) + 1
        
        print(f"\n  {split_name.upper()} ({len(ids)} chips):")
        for country, count in sorted(countries.items()):
            print(f"    {country:15s}: {count}")
    
    print(f"\n{'='*50}")


if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "./data/sen1floods11"
    splits = get_splits(data_dir)
    print_split_stats(splits)
