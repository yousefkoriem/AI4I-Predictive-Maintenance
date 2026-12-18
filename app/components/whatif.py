"""What-if analysis: change operating conditions and compare model outputs."""
import pandas as pd
import streamlit as st

from app.settings import RANGES
from src.config import MACHINE_TYPES

_FIELDS = [
    ("Type", "wi_type"),
    ("Air temperature [K]", "wi_air"),
    ("Process temperature [K]", "wi_proc"),
    ("Rotational speed [rpm]", "wi_rpm"),
    ("Torque [Nm]", "wi_torque"),
    ("Tool wear [min]", "wi_wear"),
]


def _reset_to(base: dict) -> None:
    for col, key in _FIELDS:
        st.session_state[key] = base[col]


def render_whatif(base_sample: dict, base_res: pd.Series, predictor) -> None:
    st.write("Change one or more operating conditions and compare the model's output with the baseline.")

    # re-seed the scenario widgets whenever a new baseline prediction is run
    if st.session_state.get("wi_base") != base_sample:
        _reset_to(base_sample)
        st.session_state["wi_base"] = dict(base_sample)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.selectbox("Product type", MACHINE_TYPES, key="wi_type")
        st.number_input("Air temperature [K]", *RANGES["air"][:2], step=RANGES["air"][2], format="%.1f", key="wi_air")
    with c2:
        st.number_input("Process temperature [K]", *RANGES["proc"][:2], step=RANGES["proc"][2], format="%.1f", key="wi_proc")
        st.number_input("Rotational speed [rpm]", *RANGES["rpm"][:2], step=RANGES["rpm"][2], key="wi_rpm")
    with c3:
        st.number_input("Torque [Nm]", *RANGES["torque"][:2], step=RANGES["torque"][2], format="%.1f", key="wi_torque")
        st.number_input("Tool wear [min]", *RANGES["wear"][:2], step=RANGES["wear"][2], key="wi_wear")
    st.button("Reset to baseline", on_click=_reset_to, args=(base_sample,))

    scenario = {col: (st.session_state[key] if col == "Type" else float(st.session_state[key]))
                for col, key in _FIELDS}
    changed = [c for c, _ in _FIELDS if scenario[c] != base_sample[c]]
    if not changed:
        st.info("Scenario equals the baseline. Change an input above.")
        return

    new = predictor.predict([scenario]).iloc[0]
    st.markdown("**Changed inputs:** " + ", ".join(f"{c}: {base_sample[c]} → {scenario[c]}" for c in changed))

    rows = [("Failure probability", float(base_res["Failure Prob"]), float(new["Failure Prob"]))]
    rows += [(f"P({m})", float(base_res[m]), float(new[m])) for m in predictor.failure_modes]
    table = pd.DataFrame(rows, columns=["Output", "Baseline", "Scenario"]).set_index("Output")
    table["Change"] = table["Scenario"] - table["Baseline"]
    st.dataframe(table.style.format("{:.3f}").format("{:+.3f}", subset=["Change"]), width="stretch")

    m1, m2 = st.columns(2)
    m1.metric("Risk level", new["Risk"], delta=f"was {base_res['Risk']}", delta_color="off")
    m2.metric("Predicted modes", new["Predicted Modes"], delta=f"was {base_res['Predicted Modes']}",
              delta_color="off")

    st.caption(
        "This is a **model-based scenario**: it shows how the trained model's output responds to different "
        "inputs. It is not evidence that changing a variable would cause or prevent a real failure."
    )
