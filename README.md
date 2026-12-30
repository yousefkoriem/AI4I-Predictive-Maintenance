# AI4I 2020 Predictive Maintenance (PyTorch & Streamlit)

<p align="left">
  <a href="https://github.com/yousefkoriem/AI4I-Predictive-Maintenance"><img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub Repository" /></a>
  <a href="https://yousefkoriem.github.io/AI4I-Predictive-Maintenance/"><img src="https://img.shields.io/badge/Project_Site-GitHub_Pages-222222?style=for-the-badge&logo=githubpages&logoColor=38bdf8" alt="Project Site" /></a>
  <a href="https://github.com/yousefkoriem/AI4I-Predictive-Maintenance/blob/master/presentation/AI4I_Predictive_Maintenance_IEEE_Paper.pdf"><img src="https://img.shields.io/badge/Paper-IEEE_PDF-00629b?style=for-the-badge&logo=ieee&logoColor=white" alt="IEEE Paper PDF" /></a>
  <img src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-ff4b4b?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <a href="https://github.com/yousefkoriem/AI4I-Predictive-Maintenance/blob/master/LICENSE"><img src="https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge" alt="MIT License" /></a>
</p>

End-to-end **PyTorch** deep learning platform for industrial predictive maintenance on the **UCI AI4I 2020 Predictive Maintenance Dataset**, combining **binary machine failure detection**, **transfer-learning multi-label failure mode diagnosis**, and a modular **Streamlit** web application with live What-if analysis, batch CSV scoring, and SQLite prediction history.

> **Disclaimer:** This project is an academic prototype built on the synthetic AI4I 2020 dataset and is **not** a validated industrial or safety system.

---

## 1. Team Members

| Name | Student ID |
| :--- | :---: |
| **Yousef Koriem (Yousef Khaled)** | `230399` |
| **Ahmed Maher** | `230429` |
| **Yousef Rady** | `230400` |
| **Farah Ahmed** | `230238` |
| **Hajer Fathi** | `230423` |

---

## 2. Problem Definition

- **Objective:** Predict whether an industrial milling machine will fail (`Machine failure`) and diagnose **which physical failure mechanism(s)** are likely (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) from sensor telemetry.
- **Inputs (6 raw telemetry features):**
  - Product quality tier: `Type` (`L`, `M`, `H`)
  - Continuous sensors: `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`
- **Engineered Physics Features (+4):**
  - `Temp_Diff [K]` = Process temperature − Air temperature
  - `Power [W]` = Torque × Rotational speed × (2π / 60)
  - `Overstrain [min*Nm]` = Tool wear × Torque
  - `Overstrain_Ratio` = Overstrain divided by product-tier limit (`L = 11,000`, `M = 12,000`, `H = 13,000`)
- **Outputs:**
  - **Model 1 (Binary Classifier):** Failure probability `P(Machine failure = 1)` + alert (`HEALTHY` / `FAILURE` at Validation-tuned threshold `t = 0.80`).
  - **Model 2 (Multi-Label Classifier via Transfer Learning):** Independent mechanism probabilities for `TWF`, `HDF`, `PWF`, `OSF`, and `RNF` with per-mode tuned thresholds.

---

## 3. Dataset Access

- **Source:** [UCI Machine Learning Repository — AI4I 2020 Predictive Maintenance Dataset (ID 601)](https://archive.ics.uci.edu/dataset/601/ai4i)
- **Size & Imbalance:** `10,000` observations, `0` missing values, `339` machine failures (`3.39%`, `~28.5:1` class imbalance).
- **Download & Preparation:**
  1. Download `ai4i2020.csv` from the [UCI repository](https://archive.ics.uci.edu/dataset/601/ai4i).
  2. Place it at `data/raw/ai4i2020.csv`.
  3. Run notebooks `01` through `07` in order (leakage-free stratified `70% / 15% / 15%` Train / Validation / Test split; all encoders and scalers are fit on Train only).

---

## 4. Notebook Pipeline

| Notebook | Purpose |
| :--- | :--- |
| [`01_data_understanding.ipynb`](https://github.com/yousefkoriem/AI4I-Predictive-Maintenance/blob/master/notebooks/01_data_understanding.ipynb) | Problem definition, schema inspection, data quality checks, outlier & imbalance analysis |
| [`02_eda.ipynb`](https://github.com/yousefkoriem/AI4I-Predictive-Maintenance/blob/master/notebooks/02_eda.ipynb) | Failure-mode sensor profiles, physics boundaries (`HDF`, `PWF`, `OSF`), Mann-Whitney U & Chi-Square tests, mode co-occurrence |
| [`03_preprocessing.ipynb`](https://github.com/yousefkoriem/AI4I-Predictive-Maintenance/blob/master/notebooks/03_preprocessing.ipynb) | Leakage-free `70/15/15` stratified split, `OneHotEncoder` (`Type`), `StandardScaler`, saved preprocessing `.joblib` artifacts |
| [`04_feature_engineering.ipynb`](https://github.com/yousefkoriem/AI4I-Predictive-Maintenance/blob/master/notebooks/04_feature_engineering.ipynb) | Physics-driven feature creation (`8 → 12` features), engineered scaler & schema export |
| [`05_model_1_training.ipynb`](https://github.com/yousefkoriem/AI4I-Predictive-Maintenance/blob/master/notebooks/05_model_1_training.ipynb) | PyTorch `TensorDataset`/`DataLoader`, 3-config validation comparison (`TabularMLP` Baseline vs Engineered vs `TabularResNet`), threshold tuning, export `.pth` weights & backbone |
| [`06_model_2_training.ipynb`](https://github.com/yousefkoriem/AI4I-Predictive-Maintenance/blob/master/notebooks/06_model_2_training.ipynb) | Multi-label `TabularMLP` (`out_dim=5`), 3-way Transfer Learning comparison (From Scratch vs Frozen Backbone vs Fine-Tuned Backbone), per-mode threshold tuning, export `.pth` weights |
| [`07_model_evaluation.ipynb`](https://github.com/yousefkoriem/AI4I-Predictive-Maintenance/blob/master/notebooks/07_model_evaluation.ipynb) | Final held-out Test evaluation (`n = 1,500`), Confusion Matrices, ROC/PR curves, and reloaded end-to-end live inference demo without retraining |

---

## 5. Model Selection & Validation Comparisons

### Model 1 — Binary Failure Detection (Validation, `n = 1,500`)

| Configuration | Architecture | Features | `pos_weight` | Val PR-AUC | Val ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Config A (Baseline) | `TabularMLP` (`64→32→1`) | 8 (raw) | 28.5 | 0.6330 | 0.9710 |
| **Config B (Winner)** | **`TabularMLP` (`64→32→1`, 3,137 params)** | **12 (engineered)** | **10.0** | **0.7306** | **0.9786** |
| Config C | `TabularResNet` (`64→64→1`, 18,177 params) | 12 (engineered) | 10.0 | 0.7248 | 0.9778 |

- Physics features boosted Validation PR-AUC by **`+0.0976`** over raw sensors.
- Threshold tuning on Validation (`t = 0.80`) improved Model 1 F1 from `0.5811` → **`0.7451`** (`Accuracy = 98.27%`).

### Model 2 — Multi-Label Failure Diagnosis via Transfer Learning (Validation, `n = 1,500`)

| Configuration | Strategy | Val Macro PR-AUC (5 modes) | Val 4-Mode PR-AUC (excl. RNF) |
| :--- | :--- | :---: | :---: |
| Baseline | Trained from Scratch | 0.4830 | 0.5970 |
| Transfer A | Frozen Model 1 Backbone (`165` trainable params) | 0.4092 | 0.5102 |
| **Transfer B (Winner)** | **Fine-Tuned Model 1 Backbone** | **0.5216** | **0.6477** |

---

## 6. Final Held-Out Test Results (`n = 1,500`, Touched Once)

### Model 1 — Binary Machine Failure (`t = 0.80`)

| Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0.9787** | **0.6667** | **0.7451** | **0.7037** | **0.7978** | **0.9801** |

### Model 2 — Multi-Label Failure Modes (Fine-Tuned Transfer Learning)

**Overall:** `Macro PR-AUC (5 modes) = 0.5758` | **`4-Mode PR-AUC (excl. RNF) = 0.7184`** | `Macro F1 = 0.4877` | `Micro F1 = 0.3241`

| Failure Mode | Support | Threshold | Precision | Recall | F1 | PR-AUC | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OSF** (Overstrain) | 15 | 0.82 | 0.8235 | 0.9333 | **0.8750** | **0.9506** | 0.9986 |
| **PWF** (Power) | 13 | 0.82 | 0.7692 | 0.7692 | **0.7692** | **0.8829** | 0.9990 |
| **HDF** (Heat Dissipation) | 18 | 0.88 | 1.0000 | 0.5556 | **0.7143** | **0.8632** | 0.9972 |
| **TWF** (Tool Wear) | 8 | 0.58 | 0.0588 | 0.1250 | 0.0800 | 0.1771 | 0.9445 |
| **RNF** (Random Failure) | 2 | 0.10 | 0.0000 | 0.0000 | 0.0000 | 0.0050 | 0.7046 |

### Reloaded End-to-End Inference Demo (4/4 Unseen Scenarios)

- **Normal Healthy Operation** → `0.0001` (`HEALTHY`, `None`)
- **Overheating** → `0.9889` (`FAILURE`, `HDF (0.99)`)
- **High-Power Surge** → `0.9842` (`FAILURE`, `PWF (1.00)`)
- **Heavy Overstrain** → `0.9820` (`FAILURE`, `OSF (0.99)`)

---

## 7. Interactive Streamlit Platform (`app/`)

The Streamlit web application wraps the reloaded `.joblib` preprocessors and `.pth` PyTorch models into a multi-page predictive maintenance dashboard styled with a custom **beige & forest-green** theme (`.streamlit/config.toml`):

- **Dashboard:** System status, quick links, live app prediction analytics (from SQLite), and UCI reference dataset overview.
- **Machine Failure Prediction, Diagnosis & What-If Analysis:** Numeric telemetry inputs with presets, Model 1 failure score + risk level (`Low / Medium / High`), Model 2 ranked mechanism probabilities & thresholds, engineered physics table, and interactive before/after **What-If** scenario testing.
- **Batch Prediction:** CSV upload with schema/value validation, batch scoring, risk/mechanism charts, and CSV export.
- **Model Performance & Insights:** Held-out Test metrics, Hamming loss, confusion matrices, ROC/PR curves, loss curves, and validation configuration comparisons.
- **Prediction History:** Local SQLite persistence (`data/app/history.db`, auto-created on startup) with filtering, search, CSV export, and reset controls.
- **About & Documentation:** Architecture diagram, failure mechanism guide, limitations, and team info.

---

## 8. Limitations

- **Random Failures (`RNF`):** Synthesized as a sensor-independent `0.1%` coin flip (`2` positives in Test), so `PR-AUC ≈ 0.005` reflects the theoretical noise floor.
- **Stochastic Tool Wear (`TWF`):** Fails stochastically inside `200–240 min`; Model 2 flags the high-risk window well (`ROC-AUC = 0.9445`), but exact-step precision is inherently limited without sequential degradation history.
- **Unexplained Binary Rows:** `9` dataset rows have `Machine failure = 1` with all 5 failure mode flags equal to `0`.

---

## 9. Repository Structure

```text
AI4I-Predictive-Maintenance/
├── .streamlit/
│   └── config.toml              # Beige & forest-green Streamlit theme
├── app/
│   ├── streamlit_app.py         # App entrypoint (st.navigation)
│   ├── bootstrap.py             # Path setup & cached MaintenancePredictor
│   ├── nav.py                   # Grouped sidebar navigation registry
│   ├── settings.py              # UI constants, presets, team & repo config
│   ├── components/              # Reusable UI modules (inputs, results, whatif, batch, charts)
│   └── views/                   # Pages (dashboard, predict, batch, performance, history, about)
├── src/
│   ├── config.py                # Paths, RAW_COLS, machine types
│   ├── models/tabular_mlp.py    # PyTorch TabularMLP architecture
│   ├── features/engineering.py  # Physics feature engineering
│   ├── preprocessing/           # Reloaded OneHotEncoder + StandardScaler wrapper
│   ├── inference/               # MaintenancePredictor & risk bucketing
│   ├── evaluation/              # Held-out test report & Hamming loss helpers
│   └── history/store.py         # Local SQLite persistence (data/app/history.db)
├── artifacts/
│   ├── model_1/                 # model_1_best.pth, model_1_backbone.pth, model_1_config.json
│   ├── model_2/                 # model_2_best.pth, model_2_config.json
│   └── preprocessing/           # type_onehot_encoder.joblib, scalers, engineered_feature_schema.json
├── data/                        # raw/, processed/ splits, and runtime app/history.db
├── notebooks/                   # 01_data_understanding.ipynb → 07_model_evaluation.ipynb
├── presentation/                # IEEE Student Paper PDF & presentation slides
├── reports/
│   ├── evaluation/              # held_out_test_metrics.json, config_comparison.json
│   └── figures/                 # EDA, training curves, confusion matrices, ROC & PR plots
├── tests/
│   └── smoke_app.py             # Headless Streamlit AppTest smoke test
├── pyproject.toml               # uv project dependencies
└── requirements.txt             # pip-compatible dependencies
```

---

## 10. Setup & Running Locally

```bash
# 1. Install dependencies (uv recommended)
uv sync
# Or with pip:
pip install -r requirements.txt

# 2. Launch the Streamlit application
streamlit run app/streamlit_app.py

# 3. Run the headless app smoke test
.venv/Scripts/python.exe tests/smoke_app.py
```

---

## License

This project is licensed under the [MIT License](https://github.com/yousefkoriem/AI4I-Predictive-Maintenance/blob/master/LICENSE).
