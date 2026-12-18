"""Prediction history page."""
import streamlit as st

from src.history import store


def render() -> None:
    st.title("🕘 Prediction History")
    st.caption("Predictions made in this app, stored locally in SQLite (`data/app/history.db`).")
    hist = store.read_history()
    if hist.empty:
        st.info("No predictions saved yet.")
        return

    c1, c2, c3, c4 = st.columns(4)
    alert = c1.multiselect("Alert", ["FAILURE", "HEALTHY"])
    risk = c2.multiselect("Risk", ["Low", "Medium", "High"])
    source = c3.multiselect("Source", sorted(hist["source"].unique()))
    search = c4.text_input("Search predicted modes / type", placeholder="e.g. OSF or M")

    d1, d2 = st.columns(2)
    dmin, dmax = hist["timestamp"].min().date(), hist["timestamp"].max().date()
    start = d1.date_input("From", dmin, min_value=dmin, max_value=dmax)
    end = d2.date_input("To", dmax, min_value=dmin, max_value=dmax)

    df = hist[(hist["timestamp"].dt.date >= start) & (hist["timestamp"].dt.date <= end)]
    if alert:
        df = df[df["Alert"].isin(alert)]
    if risk:
        df = df[df["Risk"].isin(risk)]
    if source:
        df = df[df["source"].isin(source)]
    if search:
        s = search.lower()
        df = df[df["Predicted Modes"].str.lower().str.contains(s) | df["Type"].str.lower().eq(s)]

    st.write(f"Showing **{len(df):,}** of {len(hist):,} predictions")
    st.dataframe(df.drop(columns=["id"]), width="stretch", hide_index=True)
    st.download_button("Export history (CSV)", df.to_csv(index=False), "prediction_history.csv", "text/csv")

    with st.expander("Danger zone"):
        if st.checkbox("I understand this permanently deletes all saved predictions"):
            if st.button("Clear history"):
                store.clear_history()
                st.rerun()
