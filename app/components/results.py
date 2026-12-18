"""Result widgets for one prediction: summary, input summary, diagnosis."""
import pandas as pd
import streamlit as st

from app.components import charts
from app.settings import MODE_CAVEAT, MODE_DESCRIPTIONS, MODE_NAMES, PHYSICS_HINTS
from src.features.engineering import physics_features


def render_summary(res: pd.Series, predictor) -> None:
    thr = predictor.m1_threshold
    prob = float(res["Failure Prob"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Failure predicted", "Yes" if res["Alert"] == "FAILURE" else "No")
    c2.metric("Model score (failure probability)", f"{prob:.1%}")
    c3.metric("Risk level", res["Risk"])
    c4.metric("Distance from threshold", f"{prob - thr:+.2f}", help=f"Decision threshold = {thr:.2f}")

    if res["Alert"] == "FAILURE":
        st.error("Failure predicted - this machine would be flagged for maintenance review.")
    else:
        st.success("No failure predicted for these operating conditions.")

    st.altair_chart(charts.probability_gauge(prob, thr), width="stretch")
    st.caption(
        f"Black marker = tuned decision threshold ({thr:.2f}). The score is the model's output probability, "
        "**not** a calibrated confidence. Risk buckets are a UI convention: Low < 0.30, "
        f"Medium 0.30 to {thr:.2f}, High >= {thr:.2f}."
    )


def render_input_summary(sample: dict) -> None:
    st.markdown("**Input summary**")
    c1, c2 = st.columns(2)
    c1.dataframe(pd.DataFrame({"Value": {k: str(v) for k, v in sample.items()}}), width="stretch")
    phys = physics_features(sample)
    hints = dict(PHYSICS_HINTS)
    hints["Overstrain [min*Nm]"] = f"OSF risk above {phys['Overstrain limit']:,}"
    names = list(PHYSICS_HINTS)
    c2.dataframe(
        pd.DataFrame({"Value": [round(phys[n], 3) for n in names],
                      "Rule of thumb": [hints[n] for n in names]}, index=names),
        width="stretch",
    )


def render_diagnosis(res: pd.Series, predictor) -> None:
    df = pd.DataFrame({
        "Mode": predictor.failure_modes,
        "Name": [MODE_NAMES[m] for m in predictor.failure_modes],
        "Probability": [float(res[m]) for m in predictor.failure_modes],
        "Threshold": [predictor.m2_thresholds[m] for m in predictor.failure_modes],
    })
    df["Flagged"] = df["Probability"] >= df["Threshold"]
    ranked = df.sort_values("Probability", ascending=False).reset_index(drop=True)
    ranked.index += 1

    left, right = st.columns([3, 2])
    with left:
        st.altair_chart(charts.mode_probability_chart(df), width="stretch")
        st.caption("Red bars exceed their mechanism's tuned threshold (black tick).")
    with right:
        st.markdown("**Ranked mechanisms**")
        st.dataframe(
            ranked[["Mode", "Name", "Probability", "Threshold", "Flagged"]]
            .style.format({"Probability": "{:.3f}", "Threshold": "{:.2f}"}),
            width="stretch",
        )

    flagged = df[df["Flagged"]]["Mode"].tolist()
    if flagged:
        st.warning("Mechanisms above threshold: " + ", ".join(f"**{m}**" for m in flagged))
    else:
        st.info("No mechanism exceeds its threshold.")

    st.info(MODE_CAVEAT)
    with st.expander("What do the mechanisms mean?"):
        for m in predictor.failure_modes:
            st.markdown(f"**{m} - {MODE_NAMES[m]}**: {MODE_DESCRIPTIONS[m]}")
