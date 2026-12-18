"""Telemetry input widgets (numeric inputs + presets)."""
import streamlit as st

from app.settings import DEFAULT_VALUES, PRESETS, RANGES
from src.config import MACHINE_TYPES

_KEYS = {"Type": "in_type", "air": "in_air", "proc": "in_proc", "rpm": "in_rpm", "torque": "in_torque", "wear": "in_wear"}


def _apply_preset() -> None:
    values = PRESETS.get(st.session_state["in_preset"])
    if values:
        for k, key in _KEYS.items():
            st.session_state[key] = values[k]


def _init_state() -> None:
    for k, key in _KEYS.items():
        st.session_state.setdefault(key, DEFAULT_VALUES[k])
    st.session_state.setdefault("in_preset", "Normal Healthy")


def render_input_form() -> dict:
    """Render the inputs and return the current raw sample."""
    _init_state()
    st.selectbox("Load a preset", list(PRESETS), key="in_preset", on_change=_apply_preset)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.selectbox("Product type", MACHINE_TYPES, key="in_type")
        st.number_input("Air temperature [K]", *RANGES["air"][:2], step=RANGES["air"][2],
                        format="%.1f", key="in_air")
    with c2:
        st.number_input("Process temperature [K]", *RANGES["proc"][:2], step=RANGES["proc"][2],
                        format="%.1f", key="in_proc")
        st.number_input("Rotational speed [rpm]", *RANGES["rpm"][:2], step=RANGES["rpm"][2], key="in_rpm")
    with c3:
        st.number_input("Torque [Nm]", *RANGES["torque"][:2], step=RANGES["torque"][2],
                        format="%.1f", key="in_torque")
        st.number_input("Tool wear [min]", *RANGES["wear"][:2], step=RANGES["wear"][2], key="in_wear")

    return {
        "Type": st.session_state["in_type"],
        "Air temperature [K]": float(st.session_state["in_air"]),
        "Process temperature [K]": float(st.session_state["in_proc"]),
        "Rotational speed [rpm]": float(st.session_state["in_rpm"]),
        "Torque [Nm]": float(st.session_state["in_torque"]),
        "Tool wear [min]": float(st.session_state["in_wear"]),
    }
