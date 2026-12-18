"""Read-only helpers for saved evaluation results and the reference dataset."""
import json

import pandas as pd
import torch
from sklearn.metrics import hamming_loss

from src.config import PROJECT_ROOT

EVAL_DIR = PROJECT_ROOT / "reports" / "evaluation"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
ENGINEERED_DIR = PROJECT_ROOT / "data" / "processed" / "scaled_engineered"
TARGETS_DIR = PROJECT_ROOT / "data" / "processed" / "targets"


def load_test_metrics() -> dict:
    with open(EVAL_DIR / "held_out_test_metrics.json", encoding="utf-8") as f:
        return json.load(f)


def load_config_comparison() -> dict:
    with open(EVAL_DIR / "config_comparison.json", encoding="utf-8") as f:
        return json.load(f)


def load_reference_dataset() -> pd.DataFrame:
    return pd.read_csv(RAW_CSV)


def model_2_hamming_loss(predictor) -> float:
    """Hamming loss of Model 2 on the held-out Test set with the tuned per-mode thresholds."""
    x = pd.read_csv(ENGINEERED_DIR / "X_test.csv")
    y = pd.read_csv(TARGETS_DIR / "y_modes_test.csv")[predictor.failure_modes]
    with torch.no_grad():
        t = torch.tensor(x.values, dtype=torch.float32, device=predictor.device)
        probs = torch.sigmoid(predictor.model_2(t)).cpu().numpy()
    thr = [predictor.m2_thresholds[m] for m in predictor.failure_modes]
    return float(hamming_loss(y.values, (probs >= thr).astype(int)))


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters())
