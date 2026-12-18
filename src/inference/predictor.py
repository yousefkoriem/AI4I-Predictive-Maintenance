"""End-to-end predictor: raw sensors -> Model 1 (failure) + Model 2 (failure modes)."""
import json

import numpy as np
import pandas as pd
import torch

from src.config import MODEL_1_DIR, MODEL_2_DIR
from src.models.tabular_mlp import TabularMLP
from src.inference.risk import risk_level
from src.preprocessing.preprocessor import Preprocessor


def _load_model(cfg: dict, weights_path, device) -> TabularMLP:
    model = TabularMLP(
        cfg["in_dim"], tuple(cfg["hidden_dims"]), cfg["dropout"], cfg["out_dim"]
    ).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()
    return model


class MaintenancePredictor:
    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self.preprocessor = Preprocessor()

        with open(MODEL_1_DIR / "model_1_config.json", encoding="utf-8") as f:
            self.m1_cfg = json.load(f)
        with open(MODEL_2_DIR / "model_2_config.json", encoding="utf-8") as f:
            self.m2_cfg = json.load(f)

        self.failure_modes = self.m2_cfg["failure_modes"]
        self.m1_threshold = self.m1_cfg["best_threshold"]
        self.m2_thresholds = self.m2_cfg["best_thresholds"]

        self.model_1 = _load_model(self.m1_cfg, MODEL_1_DIR / "model_1_best.pth", self.device)
        self.model_2 = _load_model(self.m2_cfg, MODEL_2_DIR / "model_2_best.pth", self.device)

    def predict(self, samples: list[dict]) -> pd.DataFrame:
        """One row per sample: failure prob, per-mode probs, alert, predicted modes."""
        x = torch.tensor(
            self.preprocessor.transform(samples).values, dtype=torch.float32, device=self.device
        )
        with torch.no_grad():
            p_fail = torch.sigmoid(self.model_1(x)).cpu().numpy().ravel()
            p_modes = torch.sigmoid(self.model_2(x)).cpu().numpy()

        out = pd.DataFrame(p_modes, columns=self.failure_modes)
        out.insert(0, "Failure Prob", p_fail)
        out["Alert"] = np.where(p_fail >= self.m1_threshold, "FAILURE", "HEALTHY")
        out["Risk"] = [risk_level(p, self.m1_threshold) for p in p_fail]
        out["Predicted Modes"] = [
            ", ".join(m for m in self.failure_modes if row[m] >= self.m2_thresholds[m]) or "None"
            for _, row in out.iterrows()
        ]
        return out
