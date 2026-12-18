"""Dashboard: system overview."""
import pandas as pd
import streamlit as st

import nav
from app.bootstrap import get_predictor
from app.components import charts
from app.settings import MODE_NAMES
from src.evaluation.report import load_reference_dataset
from src.history import store


@st.cache_data
def _reference() -> pd.DataFrame:
    return load_reference_dataset()


def render() -> None:
    st.title("🏠 Dashboard")
    st.caption("Overview of the predictive maintenance system.")

    # ---- model status ----
    try:
        predictor = get_predictor()
        st.success(f"Models loaded: Model 1 (failure, threshold {predictor.m1_threshold:.2f}) and "
                   f"Model 2 ({len(predictor.failure_modes)} failure mechanisms).")
        loaded = True
    except Exception as exc:  # artifacts missing or corrupt
        st.error(f"Models unavailable: {exc}")
        loaded = False

    # ---- quick navigation ----
    st.markdown("**Quick actions**")
    c1, c2, c3, c4 = st.columns(4)
    c1.page_link(nav.PAGES["predict"], label="Predict a machine", icon="🔍")
    c2.page_link(nav.PAGES["batch"], label="Batch prediction", icon="📄")
    c3.page_link(nav.PAGES["performance"], label="Model performance", icon="📊")
    c4.page_link(nav.PAGES["history"], label="Prediction history", icon="🕘")

    st.divider()
    _render_activity(predictor if loaded else None)
    st.divider()
    _render_reference()


def _render_activity(predictor) -> None:
    st.subheader("Your predictions (this app)")
    hist = store.read_history()
    if hist.empty:
        st.info("No predictions yet. Run one on the **Predict** or **Batch** page and it will show up here.")
        return

    n_fail = int((hist["Alert"] == "FAILURE").sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Machines analyzed", f"{len(hist):,}")
    c2.metric("Predicted failures", f"{n_fail:,}")
    c3.metric("Predicted failure rate", f"{n_fail / len(hist):.1%}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Normal vs. failure**")
        nf = pd.DataFrame({"Class": ["Normal", "Failure"], "Count": [len(hist) - n_fail, n_fail]})
        st.altair_chart(charts.category_bar(nf, "Class", "Count"), width="stretch")
    with right:
        st.markdown("**Predicted failure mechanisms**")
        modes = list(MODE_NAMES)
        counts = [int(sum(m in str(s).split(", ") for s in hist["Predicted Modes"])) for m in modes]
        st.altair_chart(charts.category_bar(pd.DataFrame({"Mode": modes, "Count": counts}), "Mode", "Count"),
                        width="stretch")

    left, right = st.columns(2)
    thr = predictor.m1_threshold if predictor else None
    with left:
        st.markdown("**Failure risk distribution**")
        st.altair_chart(charts.histogram(hist, "Failure Prob", thr), width="stretch")
    with right:
        st.markdown("**Prediction history over time**")
        st.altair_chart(charts.time_line(hist.sort_values("timestamp")), width="stretch")

    st.markdown("**Latest predictions**")
    cols = ["timestamp", "source", "Failure Prob", "Alert", "Risk", "Predicted Modes"]
    st.dataframe(hist[cols].head(8).style.format({"Failure Prob": "{:.3f}"}), width="stretch", hide_index=True)


def _render_reference() -> None:
    st.subheader("Reference dataset (AI4I 2020, synthetic)")
    ref = _reference()
    n = len(ref)
    n_fail = int(ref["Machine failure"].sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Machines in dataset", f"{n:,}")
    c2.metric("Failures", f"{n_fail:,}")
    c3.metric("Failure rate", f"{n_fail / n:.2%}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Normal vs. failure (dataset)**")
        nf = pd.DataFrame({"Class": ["Normal", "Failure"], "Count": [n - n_fail, n_fail]})
        st.altair_chart(charts.category_bar(nf, "Class", "Count"), width="stretch")
    with right:
        st.markdown("**Failure mechanisms (dataset)**")
        modes = list(MODE_NAMES)
        st.altair_chart(charts.category_bar(
            pd.DataFrame({"Mode": modes, "Count": [int(ref[m].sum()) for m in modes]}), "Mode", "Count"),
            width="stretch")
