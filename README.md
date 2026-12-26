# StudentPass AI

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.69.0-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-4f46e5.svg)](LICENSE)

An educational machine learning application that estimates examination pass probability using a **Logistic Regression** pipeline, paired with an interactive **Streamlit** dashboard, model evaluation analytics, and responsible AI documentation.

> **Disclaimer:** This application is an educational demonstration trained on synthetic student data. It is not validated for real-world academic decisions. Never use its predictions to punish students, deny opportunities, determine admissions, or replace human judgement.

---

## Product Overview

**StudentPass AI** demonstrates how to take a transparent, reproducible binary classification model from raw CSV data to a polished interactive web application. Users can explore five study-habit and prior-score indicators, inspect estimated pass/fail probabilities, view non-causal standardized feature contributions, and examine real held-out test metrics alongside fairness and limitation notes.

## Application Screenshots

![StudentPass AI — Prediction Studio](assets/screenshots/prediction_studio.png)

*Genuine browser capture of the **Prediction Studio** (`1280×800`), showing the validated input panel, stacked action buttons, responsive KPI cards (`PASSING`, `FAILING`, `CATEGORY`), probability bar chart, and non-causal feature contribution chart.*

## Key Features

- **Overview Dashboard:** Executive KPI cards (`Test Accuracy`, `Fail Recall`, `ROC-AUC`, `Dataset Size`), product snapshot, and side-by-side baseline vs. model and confusion matrix charts.
- **Prediction Studio:** Two-column interactive workspace with validated input controls, `Reset Defaults`, predicted pass/fail probabilities, risk-tier interpretation, and a standardized feature contribution chart (`z_score × LogisticRegression.coef_`).
- **Model Intelligence:** 3+3 KPI grid, confusion matrix heatmap, majority-class baseline comparison, precision vs. recall by class chart, standardized Logistic Regression weights chart, and false-negative analysis.
- **Model Details:** Plain-language methodology documentation with expandable pipeline explanations and a feature summary table.
- **Responsible AI:** Synthetic data warning, concrete limitations, fairness considerations, and safe-use guidelines.
- **Clean Architecture:** Strict separation between offline model training (`train_model.py`) and cached inference (`app.py`).

## Architecture

```mermaid
flowchart LR
    A["ml_student_scores_v1.csv<br/>(400 synthetic rows)"] --> B["train_model.py<br/>80/20 Stratified Split"]
    B --> C["scikit-learn Pipeline<br/>SimpleImputer → StandardScaler → LogisticRegression"]
    C --> D["model.joblib<br/>(Saved Pipeline)"]
    C --> E["model_info.json<br/>(Verified Metrics & Metadata)"]
    D --> F["app.py (Streamlit)<br/>Cached Inference & UI"]
    E --> F
    E --> G["MODEL_REPORT.md &<br/>model-report.pdf"]
```

## Technology Stack

- **Language:** Python 3.11+
- **Frontend:** Streamlit (`1.69.0`)
- **ML & Data:** scikit-learn (`1.9.1`), pandas (`3.1.2`), numpy (`2.4.6`), joblib (`1.6.0`)
- **Visualization & PDF:** matplotlib (`3.11.2`)
- **Testing:** pytest (`9.2.0`)

## Dataset Description

- **File:** `ml_student_scores_v1.csv` (synthetic Workora educational practice dataset)
- **Size:** 400 student records, 0 duplicate rows
- **Class Balance:** 310 Pass (`77.5%`) / 90 Fail (`22.5%`)

## Input Features and Target Definition

| Feature | Missing Values | Description |
| --- | ---: | --- |
| `study_hours_per_week` | 15 | Average hours spent studying each week |
| `attendance_pct` | 4 | Percentage of classes attended |
| `sleep_hours` | 14 | Average hours of sleep per night |
| `practice_tests_taken` | 0 | Number of practice tests completed |
| `previous_score` | 0 | Most recent prior exam score |

- **Target:** `Pass (1)` if `final_score >= 40`, `Fail (0)` if `final_score < 40`.

## ML Preprocessing & Training Methodology

- **Split:** Stratified 80/20 train/test split (`320` training / `80` test), `random_state=42`.
- **Pipeline:** `SimpleImputer(strategy="median")` → `StandardScaler()` → `LogisticRegression(max_iter=1000)`.
- **Serialization:** Complete pipeline saved to `model.joblib`; evaluation metrics, feature bounds, medians, and coefficients saved to `model_info.json`.

## Actual Model Evaluation Metrics

All values below are computed from the held-out test set (`n = 80`) and loaded dynamically from `model_info.json`:

| Metric | Value | Notes |
| --- | ---: | --- |
| **Accuracy** | **0.9000** | 72 / 80 correct |
| **Majority-Class Baseline** | **0.7750** | Always predicting `Pass` (62 / 80) |
| **Precision (Fail = 0)** | **0.8571** | 12 / 14 predicted Fails were true Fails |
| **Recall (Fail = 0)** | **0.6667** | 12 / 18 true Fails detected (**6 missed**) |
| **F1 Score (Fail = 0)** | **0.7500** | Balance of Fail precision and recall |
| **F1 Score (Pass = 1)** | **0.9375** | Majority-class F1 |
| **F1 Score (Weighted)** | **0.8953** | Support-weighted F1 |
| **ROC-AUC** | **0.9382** | Overall class separation |

## Confusion Matrix & Interpretation

```text
                Predicted Fail (0)   Predicted Pass (1)
Actual Fail (0)        12                    6
Actual Pass (1)         2                   60
```

- **True Negatives (12):** Failing students correctly flagged.
- **False Positives (6):** Failing students **missed** by the model (predicted as passing).
- **False Negatives (2):** Passing students incorrectly flagged as failing.
- **True Positives (60):** Passing students correctly predicted.

## Responsible AI & Model Limitations

- **Synthetic Data Only:** Artificially generated data cannot represent the diversity of real classrooms.
- **Missed At-Risk Students:** Fail recall is `0.6667`, meaning **1 in 3 failing students** (6 of 18 in the test set) are misclassified as passing.
- **Unobserved Factors:** Study indicators exclude health, disabilities, long commutes, caregiving, financial stress, and teaching quality.
- **Correlation ≠ Causation:** Feature contributions reflect statistical associations, not guaranteed interventions.
- **Safe Use:** Never use this model for admissions, grading, punishment, or denying educational opportunities.

See [`MODEL_REPORT.md`](MODEL_REPORT.md) and [`model-report.pdf`](model-report.pdf) for the full one-page model report.

## Project Structure

```text
StudentPass-AI/
│
├── app.py                     # Streamlit frontend (5-page product experience)
├── train_model.py             # Offline ML training, evaluation & inference helpers
├── requirements.txt           # Pinned Python dependencies
├── README.md                  # Portfolio documentation
├── LICENSE                    # MIT License
├── MODEL_REPORT.md            # One-page Markdown model report
├── model-report.pdf           # One-page PDF model report
├── model_info.json            # Verified test metrics & metadata
├── model.joblib               # Serialized scikit-learn pipeline
├── ml_student_scores_v1.csv   # Synthetic training dataset (400 rows)
│
├── assets/
│   └── screenshots/
│       └── prediction_studio.png
│
├── tests/
│   └── test_workflow.py       # Automated pytest suite
│
└── .gitignore                 # Excludes .venv, caches, and secrets
```

## Installation (Windows)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Training

```powershell
python train_model.py
```

This trains the pipeline on `ml_student_scores_v1.csv`, prints actual test metrics, and saves `model.joblib` and `model_info.json`.

## Running the Application

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`).

## Testing & Verification

```powershell
python -m py_compile app.py train_model.py tests/test_workflow.py
pytest -v
```

Latest verified test result: **6 passed** (`tests/test_workflow.py`).

## Future Improvements

- Evaluate with ethically collected, anonymized real-world educational datasets.
- Add threshold tuning to improve recall for at-risk students.
- Add subgroup fairness audits and interactive calibration curves.

## Internship Context

Built as part of **Workora AI/ML Internship — Task 7** (AI Mini-App with Model Report), preserving the evaluation methodology established in Task 3.

## 🌐 Live Demo

**StudentPass AI** is deployed and publicly accessible!

Try the interactive application:

**[🚀 Launch StudentPass AI](https://studentpass-ai.streamlit.app/)**

**Source Code:** [GitHub Repository](https://github.com/Renukaprasad-dev/Workora_StudentPassAI)

Explore the application features:
- Academic pass/fail probability prediction.
- Interactive student input profiles.
- Model performance and evaluation dashboard.
- Model methodology and explainability.
- Responsible AI and fairness considerations.

*Note: This is an educational demonstration trained on synthetic student data, not a validated real-world academic decision system.*
