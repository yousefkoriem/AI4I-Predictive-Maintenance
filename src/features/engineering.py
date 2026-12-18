"""Physics-driven feature engineering (mirrors notebook 04)."""
import numpy as np
import pandas as pd

TIER_LIMITS = {"L": 11000, "M": 12000, "H": 13000}


def add_FE(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features to a frame that already has Type_L/M/H columns."""
    df = df.copy()
    df["Temp_Diff [K]"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    df["Power [W]"] = (df["Torque [Nm]"] * df["Rotational speed [rpm]"] * 2 * np.pi) / 60
    df["Overstrain [min*Nm]"] = df["Tool wear [min]"] * df["Torque [Nm]"]
    tier_limit = df["Type_L"] * 11000 + df["Type_M"] * 12000 + df["Type_H"] * 13000
    df["Overstrain_Ratio"] = df["Overstrain [min*Nm]"] / tier_limit
    return df


def physics_features(raw: dict) -> dict:
    """Unscaled, human-readable physics quantities for one raw sample (for display)."""
    overstrain = raw["Tool wear [min]"] * raw["Torque [Nm]"]
    limit = TIER_LIMITS[raw["Type"]]
    return {
        "Temp_Diff [K]": raw["Process temperature [K]"] - raw["Air temperature [K]"],
        "Power [W]": raw["Torque [Nm]"] * raw["Rotational speed [rpm]"] * 2 * np.pi / 60,
        "Overstrain [min*Nm]": overstrain,
        "Overstrain limit": limit,
        "Overstrain_Ratio": overstrain / limit,
    }
