"""Makes `src` importable and provides the cached predictor shared by every page."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from src.inference.predictor import MaintenancePredictor  # noqa: E402


@st.cache_resource
def get_predictor() -> MaintenancePredictor:
    return MaintenancePredictor()
