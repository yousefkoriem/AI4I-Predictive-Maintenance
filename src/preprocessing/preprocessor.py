"""Load and apply the saved preprocessing artifacts (encoder, scaler, schema)."""
import json

import joblib
import pandas as pd

from src.config import PREP_DIR, RAW_COLS
from src.features.engineering import add_FE


class Preprocessor:
    def __init__(self):
        self.type_encoder = joblib.load(PREP_DIR / "type_onehot_encoder.joblib")
        self.scaler = joblib.load(PREP_DIR / "engineered_standard_scaler.joblib")
        with open(PREP_DIR / "engineered_feature_schema.json", encoding="utf-8") as f:
            self.schema = json.load(f)

    def transform(self, samples: list[dict]) -> pd.DataFrame:
        """Raw sensor dicts -> scaled 12-column model input."""
        df = self.type_encoder.transform(pd.DataFrame(samples)[RAW_COLS])
        df = add_FE(df)
        cont = self.schema["continuous_features"]
        df[cont] = self.scaler.transform(df[cont])
        return df[self.schema["all_features"]]
