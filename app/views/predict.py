"""Predict page: Model 1 prediction + Model 2 diagnosis + what-if."""
import pandas as pd
import streamlit as st

from app.bootstrap import get_predictor
from app.components.inputs import render_input_form
from app.components.results import render_diagnosis, render_input_summary, render_summary
from app.components.whatif import render_whatif
from src.history import store


def render() -> None:
    st.title("🔍 Machine Failure Prediction")
    st.caption("Model 1 predicts whether the machine will fail; Model 2 estimates the failure mechanisms.")
    predictor = get_predictor()

    sample = render_input_form()
    if st.button("Run prediction", type="primary"):
        res = predictor.predict([sample])
        store.log_predictions(pd.DataFrame([sample]), res, source="single")
        st.session_state["last"] = {"sample": sample, "res": res.iloc[0]}

    last = st.session_state.get("last")
    if not last:
        st.info("Set the operating conditions and click **Run prediction**.")
        return

    st.divider()
    tab_pred, tab_diag, tab_what = st.tabs(["Failure prediction", "Failure diagnosis", "What-if analysis"])
    with tab_pred:
        render_summary(last["res"], predictor)
        render_input_summary(last["sample"])
    with tab_diag:
        render_diagnosis(last["res"], predictor)
    with tab_what:
        render_whatif(last["sample"], last["res"], predictor)
