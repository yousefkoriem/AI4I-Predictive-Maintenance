"""Batch prediction page."""
import streamlit as st

from app.bootstrap import get_predictor
from app.components.batch import render_batch


def render() -> None:
    st.title("📄 Batch Prediction")
    st.caption("Score many machines at once from a CSV file.")
    render_batch(get_predictor())
