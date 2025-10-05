"""
Improved Kaggle dataset downloader.
Automatically detects kaggle.json in project folder or default ~/.kaggle path.
"""

import os
import subprocess
from pathlib import Path
import shutil

# === Paths ===
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Dataset details
KAGGLE_DATASET = "saurabh00007/diabetescsv"

def ensure_kaggle_config():
    """Ensure kaggle.json exists and is correctly placed."""
    home_kaggle = Path.home() / ".kaggle" / "kaggle.json"
    local_kaggle = PROJECT_ROOT / "kaggle.json"

    # If kaggle.json exists locally but not globally, move it
    if local_kaggle.exists() and not home_kaggle.exists():
        home_dir = Path.home() / ".kaggle"
        home_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(local_kaggle, home_kaggle)
        print(f"✅ Copied local kaggle.json to {home_kaggle}")

    # If neither exists, show a clear warning
    if not home_kaggle.exists():
        print("❌ kaggle.json not found.")
        print("Please fix it by doing one of these:")
        print("  1️⃣ Move your 'kaggle.json' to this folder:")
        print(f"     {PROJECT_ROOT}")
        print("  OR")
        print("  2️⃣ Place it here (recommended):")
        print(f"     {home_kaggle}")
        print("\nThen re-run: python src/data_download.py")
        return False

    return True


def download():
    if not ensure_kaggle_config():
        return

    print("📥 Downloading dataset from Kaggle...")
    try:
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", str(DATA_DIR), "--unzip"],
            check=True
        )
        print(f"✅ Dataset downloaded and extracted to: {DATA_DIR}")
    except Exception as e:
        print("❌ Kaggle download failed. Make sure your API key is valid.")
        print("Error:", e)


if __name__ == "__main__":
    download()
