from pathlib import Path
import os
import sys

# ==========================================
# %% 1. Mount Google Drive
# ==========================================

from google.colab import drive

drive.mount("/content/drive")

# ==========================================
# %% 2. Define Project Root
# ==========================================

PROJECT_ROOT = Path(
    "/content/drive/MyDrive/AI4I-Predictive-Maintenance"
)

# ==========================================
# %% 3. Initialize Project Structure
# ==========================================

DIRECTORIES = [
    "data/raw",
    "data/processed",
    "notebooks",
    "src/data",
    "src/preprocessing",
    "src/features",
    "src/models",
    "src/training",
    "src/evaluation",
    "src/inference",
    "artifacts/model_1",
    "artifacts/model_2",
    "reports/figures",
    "reports/evaluation",
    "experiments",
    "app/pages",
    "app/components",
    "tests",
    "presentation",
]

for directory in DIRECTORIES:
    (PROJECT_ROOT / directory).mkdir(
        parents=True,
        exist_ok=True
    )

# ==========================================
# %% 4. Configure Working Directory
# ==========================================

os.chdir(PROJECT_ROOT)

# ==========================================
# %% 5. Export Project Paths
# ==========================================

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"

# ==========================================
# %% 6. Environment Information
# ==========================================

print("=" * 50)
print("AI4I PROJECT INITIALIZED")
print("=" * 50)

print(f"Project Root: {PROJECT_ROOT}")
print(f"Python Version: {sys.version}")

try:
    import torch

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

except ImportError:
    print("PyTorch is not installed.")

print("=" * 50)
print("All directories are ready!")
print("=" * 50)