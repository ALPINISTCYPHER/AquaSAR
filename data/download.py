"""
AquaSAR — Sen1Floods11 Dataset Downloader
==========================================
Downloads the Sen1Floods11 dataset from Google Cloud Storage.
Supports full download or curated subset for resource-constrained training.

Dataset: Bonafilia et al., CVPR 2020 Workshop
Source:  gs://sen1floods11/
"""

import os
import argparse
import subprocess
import json
from pathlib import Path


# Sen1Floods11 bucket structure
GCS_BUCKET = "gs://sen1floods11"

# The 11 flood events in the dataset
EVENTS = [
    "Bolivia", "Ghana", "India", "Mekong", "Nigeria",
    "Pakistan", "Paraguay", "Somalia", "Spain", "SriLanka", "USA"
]

# Data layers
LAYERS = {
    "S1Hand": "SAR (Sentinel-1) with hand-labeled flood mask",
    "S2Hand": "Optical (Sentinel-2) with hand-labeled flood mask", 
    "S1Weak": "SAR (Sentinel-1) with weak/automated labels",
    "S1":     "SAR (Sentinel-1) imagery",
    "S2":     "Optical (Sentinel-2) imagery",
    "LabelHand": "Hand-annotated binary flood mask",
    "LabelWeak": "Weakly-supervised flood mask",
}


def check_gsutil():
    """Check if gsutil is available."""
    try:
        result = subprocess.run(
            ["gsutil", "--version"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            print(f"[✓] gsutil found: {result.stdout.strip().split(chr(10))[0]}")
            return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    
    print("[✗] gsutil not found.")
    print("    Install Google Cloud SDK: https://cloud.google.com/sdk/docs/install")
    print("    Or use: pip install google-cloud-storage gcsfs")
    return False


def download_with_gsutil(src, dst, dry_run=False):
    """Download from GCS using gsutil."""
    os.makedirs(dst, exist_ok=True)
    cmd = ["gsutil", "-m", "rsync", "-r", src, dst]
    
    if dry_run:
        print(f"  [DRY RUN] {' '.join(cmd)}")
        return True
    
    print(f"  Downloading: {src} → {dst}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"  [ERROR] {result.stderr[:500]}")
        return False
    return True


def download_with_gcsfs(src_prefix, dst, dry_run=False):
    """Download from GCS using gcsfs (Python-native, no gsutil needed)."""
    try:
        import gcsfs
    except ImportError:
        print("[✗] gcsfs not installed. Run: pip install gcsfs")
        return False
    
    os.makedirs(dst, exist_ok=True)
    fs = gcsfs.GCSFileSystem(token="anon")  # Public bucket
    
    # Strip gs:// prefix
    bucket_path = src_prefix.replace("gs://", "")
    
    try:
        files = fs.ls(bucket_path)
    except Exception as e:
        print(f"  [ERROR] Could not list {bucket_path}: {e}")
        return False
    
    print(f"  Found {len(files)} files in {src_prefix}")
    
    for f in files:
        fname = os.path.basename(f)
        local_path = os.path.join(dst, fname)
        
        if os.path.exists(local_path):
            continue  # Skip already downloaded
        
        if dry_run:
            print(f"  [DRY RUN] {f} → {local_path}")
            continue
        
        try:
            fs.get(f, local_path)
        except Exception as e:
            print(f"  [WARN] Failed to download {fname}: {e}")
    
    return True


def list_available_chips(data_dir):
    """List all downloaded chips and their layers."""
    chips = {}
    data_path = Path(data_dir)
    
    for tif in data_path.rglob("*.tif"):
        # Parse: Country_ChipID_Layer.tif
        parts = tif.stem.rsplit("_", 1)
        if len(parts) == 2:
            chip_id = parts[0]
            layer = parts[1]
            if chip_id not in chips:
                chips[chip_id] = {}
            chips[chip_id][layer] = str(tif)
    
    return chips


def verify_download(data_dir):
    """Verify downloaded dataset and print statistics."""
    chips = list_available_chips(data_dir)
    
    print(f"\n{'='*60}")
    print(f"  AquaSAR Dataset Verification")
    print(f"{'='*60}")
    print(f"  Total chips found: {len(chips)}")
    
    # Count by event (country)
    event_counts = {}
    for chip_id in chips:
        event = chip_id.rsplit("_", 1)[0] if "_" in chip_id else chip_id.split("_")[0]
        # Extract country name (first part before any number)
        country = ""
        for char in chip_id:
            if char.isdigit():
                break
            country += char
        country = country.rstrip("_")
        event_counts[country] = event_counts.get(country, 0) + 1
    
    print(f"\n  Chips per country:")
    for country, count in sorted(event_counts.items()):
        print(f"    {country:15s}: {count:4d} chips")
    
    # Check completeness (how many have all layers?)
    complete = 0
    sar_only = 0
    has_hand_label = 0
    
    for chip_id, layers in chips.items():
        has_s1 = any("S1" in l for l in layers)
        has_s2 = any("S2" in l for l in layers)
        has_label = "LabelHand" in layers or "LabelWeak" in layers
        
        if has_s1 and has_s2 and has_label:
            complete += 1
        if has_s1:
            sar_only += 1
        if has_label:
            has_hand_label += 1
    
    print(f"\n  Completeness:")
    print(f"    SAR available:        {sar_only:4d}")
    print(f"    Hand-labeled:         {has_hand_label:4d}")
    print(f"    Full triplet (S1+S2+Label): {complete:4d}")
    
    # Estimate disk usage
    total_size = sum(
        os.path.getsize(path) 
        for layers in chips.values() 
        for path in layers.values()
        if os.path.exists(path)
    )
    print(f"\n  Total disk usage: {total_size / (1024**3):.2f} GB")
    print(f"{'='*60}\n")
    
    return chips


def main():
    parser = argparse.ArgumentParser(
        description="AquaSAR — Sen1Floods11 Dataset Downloader",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download hand-labeled data (recommended start — ~2 GB)
  python download.py --subset hand_labeled --output ./data/sen1floods11
  
  # Download everything (~14 GB)
  python download.py --subset full --output ./data/sen1floods11
  
  # Just verify what's already downloaded
  python download.py --verify --output ./data/sen1floods11
  
  # Dry run (show what would be downloaded)
  python download.py --subset hand_labeled --dry-run
        """
    )
    
    parser.add_argument(
        "--output", "-o", type=str, default="./data/sen1floods11",
        help="Local directory to store dataset (default: ./data/sen1floods11)"
    )
    parser.add_argument(
        "--subset", type=str, default="hand_labeled",
        choices=["hand_labeled", "weak_labeled", "full"],
        help="Which subset to download (default: hand_labeled)"
    )
    parser.add_argument(
        "--method", type=str, default="auto",
        choices=["auto", "gsutil", "gcsfs"],
        help="Download method (default: auto — tries gsutil first, falls back to gcsfs)"
    )
    parser.add_argument("--dry-run", action="store_true", help="Show what would be downloaded")
    parser.add_argument("--verify", action="store_true", help="Verify existing download")
    
    args = parser.parse_args()
    
    if args.verify:
        verify_download(args.output)
        return
    
    print(f"\n{'='*60}")
    print(f"  AquaSAR — Sen1Floods11 Downloader")
    print(f"  Subset: {args.subset}")
    print(f"  Output: {args.output}")
    print(f"{'='*60}\n")
    
    # Determine download method
    use_gsutil = False
    if args.method == "gsutil" or (args.method == "auto" and check_gsutil()):
        use_gsutil = True
    elif args.method == "gcsfs" or args.method == "auto":
        use_gsutil = False
    
    download_fn = download_with_gsutil if use_gsutil else download_with_gcsfs
    method_name = "gsutil" if use_gsutil else "gcsfs"
    print(f"  Using download method: {method_name}\n")
    
    # Define what to download based on subset
    if args.subset == "hand_labeled":
        # Hand-labeled: S1 + S2 + hand labels (best quality, ~2 GB)
        folders = [
            f"{GCS_BUCKET}/v1.1/data/flood_events/HandLabeled/S1Hand",
            f"{GCS_BUCKET}/v1.1/data/flood_events/HandLabeled/S2Hand", 
            f"{GCS_BUCKET}/v1.1/data/flood_events/HandLabeled/LabelHand",
        ]
        local_dirs = [
            os.path.join(args.output, "S1Hand"),
            os.path.join(args.output, "S2Hand"),
            os.path.join(args.output, "LabelHand"),
        ]
    elif args.subset == "weak_labeled":
        folders = [
            f"{GCS_BUCKET}/v1.1/data/flood_events/HandLabeled/S1Hand",
            f"{GCS_BUCKET}/v1.1/data/flood_events/HandLabeled/S2Hand",
            f"{GCS_BUCKET}/v1.1/data/flood_events/HandLabeled/LabelHand",
            f"{GCS_BUCKET}/v1.1/data/flood_events/WeaklyLabeled/S1Weak",
            f"{GCS_BUCKET}/v1.1/data/flood_events/WeaklyLabeled/LabelWeak",
        ]
        local_dirs = [
            os.path.join(args.output, "S1Hand"),
            os.path.join(args.output, "S2Hand"),
            os.path.join(args.output, "LabelHand"),
            os.path.join(args.output, "S1Weak"),
            os.path.join(args.output, "LabelWeak"),
        ]
    else:  # full
        folders = [f"{GCS_BUCKET}/v1.1/data/flood_events"]
        local_dirs = [os.path.join(args.output)]
    
    # Download
    success = True
    for src, dst in zip(folders, local_dirs):
        ok = download_fn(src, dst, dry_run=args.dry_run)
        if not ok:
            success = False
    
    # Also download the split files
    split_src = f"{GCS_BUCKET}/v1.1/splits"
    split_dst = os.path.join(args.output, "splits")
    download_fn(split_src, split_dst, dry_run=args.dry_run)
    
    if not args.dry_run:
        verify_download(args.output)
    
    if success:
        print("[✓] Download complete!")
    else:
        print("[✗] Some downloads failed. Re-run to retry.")


if __name__ == "__main__":
    main()
