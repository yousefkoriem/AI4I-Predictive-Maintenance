"""Project paths and model-level constants."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PREP_DIR = PROJECT_ROOT / "artifacts" / "preprocessing"
MODEL_1_DIR = PROJECT_ROOT / "artifacts" / "model_1"
MODEL_2_DIR = PROJECT_ROOT / "artifacts" / "model_2"

RAW_COLS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

MACHINE_TYPES = ["L", "M", "H"]
