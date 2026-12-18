"""Model performance & insights page."""
import pandas as pd
import streamlit as st

from app.bootstrap import get_predictor
from src.evaluation.report import (FIGURES_DIR, count_parameters, load_config_comparison,
                                   load_test_metrics, model_2_hamming_loss)


@st.cache_data
def _metrics() -> dict:
    return load_test_metrics()


@st.cache_data
def _comparison() -> dict:
    return load_config_comparison()


@st.cache_data
def _hamming(_predictor) -> float:
    return model_2_hamming_loss(_predictor)


def _figure(name: str, caption: str) -> None:
    path = FIGURES_DIR / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.warning(f"Figure not found: {name}")


def render() -> None:
    st.title("📊 Model Performance & Insights")
    st.caption("All numbers are on the held-out Test set (n = 1,500), evaluated once after model selection.")
    predictor = get_predictor()
    m = _metrics()

    t1, t2, t3, t4 = st.tabs(["Model 1: failure", "Model 2: mechanisms", "Training curves", "Architecture & configs"])

    with t1:
        m1 = m["model_1_binary_test"]
        cols = st.columns(6)
        for col, key in zip(cols, ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]):
            col.metric(key, f"{m1[key]:.4f}")
        st.caption(f"Decision threshold {m1['Threshold']} (tuned on the validation set). "
                   "With only 3.4% failures, PR-AUC and F1 are more informative than accuracy.")
        _figure("model_1_test_confusion_matrix.png", "Confusion matrix")
        c1, c2 = st.columns(2)
        with c1:
            _figure("model_1_test_roc_curve.png", "ROC curve")
        with c2:
            _figure("model_1_test_pr_curve.png", "Precision-recall curve")

    with t2:
        o = m["model_2_overall_test"]
        cols = st.columns(5)
        cols[0].metric("Macro F1", f"{o['Macro F1 (5 modes)']:.4f}")
        cols[1].metric("Micro F1", f"{o['Micro F1 (5 modes)']:.4f}")
        cols[2].metric("Hamming loss", f"{_hamming(predictor):.4f}")
        cols[3].metric("Macro PR-AUC", f"{o['Macro PR-AUC (5 modes)']:.4f}")
        cols[4].metric("4-mode PR-AUC", f"{o['4-Mode PR-AUC (excl RNF)']:.4f}")
        per = pd.DataFrame(m["model_2_per_mode_test"]).T
        st.dataframe(per.style.format({c: "{:.4f}" for c in per.columns if c != "Support"}), width="stretch")
        st.caption("Hamming loss is the fraction of wrong mode labels (lower is better); it is dominated by true negatives. "
                   "RNF is random by design and TWF is weak, so judge Model 2 mainly on HDF, PWF and OSF.")
        _figure("model_2_test_per_mode_metrics.png", "Per-mode F1 and PR-AUC")
        _figure("model_2_test_confusion_matrices.png", "Per-mode confusion matrices")

    with t3:
        c1, c2 = st.columns(2)
        with c1:
            _figure("model_1_loss_curves.png", "Model 1 training / validation loss")
        with c2:
            _figure("model_2_loss_curves.png", "Model 2 training / validation loss")
        _figure("model_1_threshold_tuning.png", "Model 1 threshold tuning (validation)")

    with t4:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Model 1**")
            st.write(f"TabularMLP: {predictor.m1_cfg['in_dim']} → {' → '.join(map(str, predictor.m1_cfg['hidden_dims']))}"
                     f" → {predictor.m1_cfg['out_dim']} (BatchNorm, ReLU, dropout {predictor.m1_cfg['dropout']})")
            st.write(f"Parameters: {count_parameters(predictor.model_1):,}")
        with c2:
            st.markdown("**Model 2**")
            st.write(f"TabularMLP: {predictor.m2_cfg['in_dim']} → {' → '.join(map(str, predictor.m2_cfg['hidden_dims']))}"
                     f" → {predictor.m2_cfg['out_dim']}, backbone fine-tuned from Model 1")
            st.write(f"Parameters: {count_parameters(predictor.model_2):,}")

        comp = _comparison()
        st.markdown("**Training configuration**")
        st.table(pd.Series({k: str(v) for k, v in comp["training_setup"].items()}, name="Value"))
        st.markdown("**Model 1: configuration comparison (validation)**")
        st.dataframe(pd.DataFrame(comp["model_1"]), width="stretch", hide_index=True)
        st.markdown("**Model 2: transfer-learning comparison (validation)**")
        st.dataframe(pd.DataFrame(comp["model_2"]), width="stretch", hide_index=True)
        st.info("Feature importance / SHAP explanations are not included in this release.")
