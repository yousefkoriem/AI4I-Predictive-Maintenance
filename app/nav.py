"""Page registry and navigation (grouped sidebar)."""
import streamlit as st

from app.views import about, batch, dashboard, history, performance, predict

PAGES: dict = {}


def build_pages() -> dict:
    PAGES.update({
        "dashboard": st.Page(dashboard.render, title="Dashboard", icon="🏠", url_path="dashboard", default=True),
        "predict": st.Page(predict.render, title="Machine Failure", icon="🔍", url_path="predict"),
        "batch": st.Page(batch.render, title="Batch Prediction", icon="📄", url_path="batch"),
        "performance": st.Page(performance.render, title="Model Performance", icon="📊", url_path="performance"),
        "history": st.Page(history.render, title="Prediction History", icon="🕘", url_path="history"),
        "about": st.Page(about.render, title="About", icon="ℹ️", url_path="about"),
    })
    return PAGES


def build_navigation():
    p = build_pages()
    return st.navigation({
        "": [p["dashboard"]],
        "🔍 Predictions": [p["predict"], p["batch"]],
        "📊 Analytics": [p["performance"], p["history"]],
        "ℹ️ About": [p["about"]],
    })
