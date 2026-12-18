"""Batch CSV upload, validation, prediction and summary."""
import pandas as pd
import streamlit as st

from app.components import charts
from src.config import MACHINE_TYPES, RAW_COLS
from src.history import store

NUMERIC_COLS = RAW_COLS[1:]


def _validate(df: pd.DataFrame) -> tuple[pd.DataFrame | None, list[str]]:
    missing = [c for c in RAW_COLS if c not in df.columns]
    if missing:
        return None, [f"Missing columns: {missing}"]
    df = df[RAW_COLS].copy()
    errors = []
    for c in NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    bad_num = df[NUMERIC_COLS].isna().any(axis=1)
    if bad_num.any():
        errors.append(f"{int(bad_num.sum())} row(s) have missing or non-numeric sensor values "
                      f"(first rows: {df.index[bad_num][:5].tolist()}).")
    bad_type = ~df["Type"].isin(MACHINE_TYPES)
    if bad_type.any():
        errors.append(f"{int(bad_type.sum())} row(s) have an invalid `Type` (must be L, M or H).")
    if df.empty:
        errors.append("The file has no rows.")
    return (None if errors else df), errors


def render_batch(predictor) -> None:
    st.write("Upload a CSV with columns: " + ", ".join(f"`{c}`" for c in RAW_COLS))
    template = pd.DataFrame([dict(zip(RAW_COLS, ["M", 300.0, 310.5, 1550, 38.0, 65]))])
    st.download_button("Download template CSV", template.to_csv(index=False), "template.csv", "text/csv")

    upload = st.file_uploader("CSV file", type="csv")
    if upload is None:
        return

    raw = pd.read_csv(upload)
    st.markdown(f"**Preview** ({len(raw):,} rows)")
    st.dataframe(raw.head(20), width="stretch")

    df, errors = _validate(raw)
    for e in errors:
        st.error(e)
    if df is None:
        return

    save = st.checkbox("Save these predictions to history", value=True)
    if st.button("Run batch prediction", type="primary"):
        preds = predictor.predict(df.to_dict("records"))
        if save:
            store.log_predictions(df, preds, source="batch")
        # keep results in session state so the download buttons do not wipe them on rerun
        st.session_state["batch_result"] = (upload.name, pd.concat([df.reset_index(drop=True), preds], axis=1), save)

    stored = st.session_state.get("batch_result")
    if not stored or stored[0] != upload.name:
        return
    _, out, save = stored
    _show_results(out, predictor, save)


def _show_results(out: pd.DataFrame, predictor, save: bool) -> None:
    n_fail = int((out["Alert"] == "FAILURE").sum())

    c1, c2, c3 = st.columns(3)
    c1.metric("Machines", f"{len(out):,}")
    c2.metric("Predicted failures", f"{n_fail:,}")
    c3.metric("Failure rate", f"{n_fail / len(out):.1%}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Risk levels**")
        risk = out["Risk"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
        st.altair_chart(charts.risk_bar(risk.rename_axis("Risk").reset_index(name="Count")), width="stretch")
    with right:
        st.markdown("**Predicted mechanisms (above threshold)**")
        counts = {m: int(sum(m in s.split(", ") for s in out["Predicted Modes"])) for m in predictor.failure_modes}
        st.altair_chart(charts.category_bar(pd.DataFrame({"Mode": list(counts), "Count": list(counts.values())}),
                                            "Mode", "Count"), width="stretch")

    st.dataframe(out, width="stretch")
    st.download_button("Download results CSV", out.to_csv(index=False), "predictions.csv", "text/csv")
    if save:
        st.caption("Saved to prediction history.")
