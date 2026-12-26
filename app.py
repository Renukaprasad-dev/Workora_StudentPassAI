"""StudentPass AI — Product Experience Edition (Streamlit).

Educational demonstration predicting exam pass probability from five study
indicators using the saved Logistic Regression pipeline (model.joblib) and
verified evaluation metadata (model_info.json).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from train_model import (
    DEFAULT_INFO_PATH,
    DEFAULT_MODEL_PATH,
    FEATURES,
    load_model,
    load_model_info,
    predict_student,
)

DISCLAIMER_TEXT = (
    "This application is an educational demonstration trained on synthetic "
    "student data. It is not validated for real-world academic decisions. "
    "Never use its predictions to punish students, deny opportunities, "
    "determine admissions, or replace human judgement."
)

ESTIMATE_NOTE = (
    "Predictions are estimates based on patterns in synthetic training data, "
    "not guarantees of academic outcomes."
)

NAV_PAGES = [
    "Overview",
    "Prediction Studio",
    "Model Intelligence",
    "Model Details",
    "Responsible AI",
]


def inject_saas_theme() -> None:
    """Apply the StudentPass AI deep navy + refined indigo design system."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #f8fafc;
            color: #0f172a;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.75rem;
            padding-left: 2.25rem;
            padding-right: 2.25rem;
            max-width: 100%;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background-color: #0f172a;
            border-right: 1px solid #1e293b;
        }
        section[data-testid="stSidebar"] * {
            color: #e2e8f0;
        }
        section[data-testid="stSidebar"] .stRadio > label {
            color: #94a3b8 !important;
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            padding: 0.48rem 0.75rem;
            border-radius: 0.5rem;
            margin-bottom: 0.2rem;
            transition: background-color 0.15s ease;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background-color: #1e293b;
        }

        .brand-box {
            padding: 0.4rem 0 1.2rem 0;
            border-bottom: 1px solid #1e293b;
            margin-bottom: 1rem;
        }
        .brand-title {
            font-size: 1.25rem;
            font-weight: 700;
            color: #ffffff;
            letter-spacing: -0.02em;
            margin: 0;
        }
        .brand-sub {
            font-size: 0.78rem;
            color: #94a3b8;
            margin: 0.2rem 0 0 0;
        }
        .brand-badge {
            display: inline-block;
            margin-top: 0.55rem;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            background: rgba(79, 70, 229, 0.24);
            border: 1px solid rgba(129, 140, 248, 0.4);
            color: #c7d2fe !important;
            font-size: 0.7rem;
            font-weight: 600;
        }

        /* Header & Hero */
        .hero-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
            margin-bottom: 0.9rem;
        }
        .page-eyebrow {
            font-size: 0.74rem;
            font-weight: 600;
            color: #4f46e5;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin: 0 0 0.25rem 0;
        }
        .page-title {
            font-size: 1.75rem;
            font-weight: 700;
            color: #0f172a;
            letter-spacing: -0.025em;
            margin: 0;
        }
        .page-desc {
            font-size: 0.94rem;
            color: #475569;
            margin: 0.3rem 0 0 0;
        }
        .demo-pill {
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            background: #eef2ff;
            border: 1px solid #c7d2fe;
            color: #4338ca;
            font-size: 0.75rem;
            font-weight: 600;
        }

        /* Cards */
        .saas-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 0.85rem;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.9rem;
            min-height: 108px;
        }
        .kpi-label {
            font-size: 0.73rem;
            font-weight: 600;
            color: #64748b;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.3rem;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0f172a;
            letter-spacing: -0.02em;
            line-height: 1.15;
            white-space: nowrap;
        }
        .kpi-note {
            font-size: 0.78rem;
            color: #64748b;
            margin-top: 0.28rem;
        }

        /* Banners */
        .banner-disclaimer {
            background: #fffbeb;
            border: 1px solid #fde68a;
            border-left: 4px solid #d97706;
            border-radius: 0.65rem;
            padding: 0.85rem 1rem;
            font-size: 0.87rem;
            color: #92400e;
            margin-bottom: 1.2rem;
        }
        .result-banner-low {
            background: #f0fdf4;
            border: 1px solid #bbf7d0;
            border-left: 4px solid #16a34a;
            border-radius: 0.65rem;
            padding: 0.95rem 1.1rem;
            color: #166534;
            font-size: 0.9rem;
            margin-top: 0.65rem;
        }
        .result-banner-mod {
            background: #fffbeb;
            border: 1px solid #fde68a;
            border-left: 4px solid #d97706;
            border-radius: 0.65rem;
            padding: 0.95rem 1.1rem;
            color: #92400e;
            font-size: 0.9rem;
            margin-top: 0.65rem;
        }
        .result-banner-high {
            background: #fef2f2;
            border: 1px solid #fecaca;
            border-left: 4px solid #dc2626;
            border-radius: 0.65rem;
            padding: 0.95rem 1.1rem;
            color: #991b1b;
            font-size: 0.9rem;
            margin-top: 0.65rem;
        }

        /* Primary button */
        div.stButton > button[kind="primary"] {
            background-color: #4f46e5;
            color: #ffffff;
            border: none;
            border-radius: 0.55rem;
            font-weight: 600;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #4338ca;
            color: #ffffff;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_cached_model():
    """Load the serialized scikit-learn pipeline once and cache it."""
    return load_model(DEFAULT_MODEL_PATH)


@st.cache_data(show_spinner=False)
def get_cached_model_info() -> dict:
    """Load saved model metadata and real test metrics from model_info.json."""
    return load_model_info(DEFAULT_INFO_PATH)


def compute_feature_contributions(model, inputs: dict, info: dict) -> pd.DataFrame:
    """Compute standardized Logistic Regression log-odds contributions for one input.

    contribution_i = z_score_i * coef_i
    where z_score_i is produced by the saved pipeline's imputer + scaler.
    """
    row = pd.DataFrame([{col: float(inputs[col]) for col in FEATURES}], columns=FEATURES)
    imputed = model.named_steps["imputer"].transform(row)
    scaled = model.named_steps["scaler"].transform(imputed)[0]
    coefs = model.named_steps["model"].coef_[0]
    contributions = scaled * coefs

    meta = info["feature_metadata"]
    df = pd.DataFrame(
        [
            {
                "Feature": meta[feat]["label"],
                "Contribution": float(contrib),
            }
            for feat, contrib in zip(FEATURES, contributions)
        ]
    )
    return df.sort_values("Contribution", ascending=True)


def render_page_header(eyebrow: str, title: str, description: str, show_badge: bool = False) -> None:
    badge_html = '<span class="demo-pill">Educational Demo &bull; Synthetic Data</span>' if show_badge else ""
    st.markdown(
        f"""
        <div class="hero-row">
            <div>
                <p class="page-eyebrow">{eyebrow}</p>
                <h1 class="page-title">{title}</h1>
                <p class="page-desc">{description}</p>
            </div>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, note: str = "", accent: str = "#0f172a") -> None:
    note_html = f'<div class="kpi-note">{note}</div>' if note else ""
    st.markdown(
        f"""
        <div class="saas-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="color:{accent};">{value}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer_banner() -> None:
    st.markdown(
        f'<div class="banner-disclaimer"><strong>Educational Use Only:</strong> {DISCLAIMER_TEXT}</div>',
        unsafe_allow_html=True,
    )


def render_probability_chart(pass_prob: float, fail_prob: float):
    fig, ax = plt.subplots(figsize=(5.2, 2.0))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    fig.subplots_adjust(left=0.22, right=0.95, top=0.88, bottom=0.26)

    categories = ["Fail (< 40)", "Pass (≥ 40)"]
    values = [fail_prob * 100.0, pass_prob * 100.0]
    colors = ["#dc2626", "#16a34a"]

    bars = ax.barh(categories, values, color=colors, height=0.52)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Estimated Probability (%)", fontsize=9, color="#475569")
    ax.tick_params(axis="both", labelsize=9, colors="#334155")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#cbd5e1")
    ax.set_axisbelow(True)

    for bar, val in zip(bars, values):
        ax.text(
            min(val + 1.8, 86.0),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#0f172a",
        )
    return fig


def render_contribution_chart(contrib_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    fig.subplots_adjust(left=0.36, right=0.94, top=0.86, bottom=0.2)

    colors = ["#16a34a" if v >= 0 else "#dc2626" for v in contrib_df["Contribution"]]
    ax.barh(contrib_df["Feature"], contrib_df["Contribution"], color=colors, height=0.55)
    ax.axvline(0, color="#64748b", linewidth=0.9)
    ax.set_xlabel("Standardized Log-Odds Contribution", fontsize=8.5, color="#475569")
    ax.set_title("Input Feature Contributions (Non-Causal)", fontsize=10, fontweight="bold", color="#0f172a", pad=8)
    ax.tick_params(axis="both", labelsize=8.5, colors="#334155")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#cbd5e1")
    ax.set_axisbelow(True)
    return fig


def render_confusion_matrix_figure(cm_matrix: list[list[int]]):
    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    fig.patch.set_facecolor("#ffffff")
    fig.subplots_adjust(left=0.18, right=0.88, top=0.86, bottom=0.18)

    data = np.array(cm_matrix)
    im = ax.imshow(data, cmap="Blues")
    labels = ["Fail (0)", "Pass (1)"]
    ax.set_xticks([0, 1], labels=labels, fontsize=9, color="#334155")
    ax.set_yticks([0, 1], labels=labels, fontsize=9, color="#334155")
    ax.set_xlabel("Predicted Label", fontsize=9.5, color="#334155", labelpad=8)
    ax.set_ylabel("Actual Label", fontsize=9.5, color="#334155", labelpad=8)
    ax.set_title("Test Set Confusion Matrix (n = 80)", fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)

    threshold = data.max() / 2.0 if data.size else 0
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            color = "white" if data[i, j] > threshold else "#0f172a"
            ax.text(j, i, str(data[i, j]), ha="center", va="center", color=color, fontsize=14, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return fig


def render_baseline_comparison_chart(accuracy: float, baseline: float):
    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    fig.subplots_adjust(left=0.15, right=0.95, top=0.86, bottom=0.18)

    labels = ["Majority\nBaseline", "StudentPass AI\n(Logistic Reg.)"]
    vals = [baseline * 100.0, accuracy * 100.0]
    colors = ["#94a3b8", "#4f46e5"]

    bars = ax.bar(labels, vals, color=colors, width=0.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Accuracy (%)", fontsize=9, color="#475569")
    ax.set_title("Accuracy vs. Majority Baseline", fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
    ax.tick_params(axis="both", labelsize=9, colors="#334155")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#cbd5e1")
    ax.set_axisbelow(True)

    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.2f}%", ha="center", fontsize=9.5, fontweight="bold", color="#0f172a")
    return fig


def render_precision_recall_chart(metrics: dict):
    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    fig.subplots_adjust(left=0.15, right=0.95, top=0.86, bottom=0.18)

    classes = ["Fail (0)", "Pass (1)"]
    precision_vals = [metrics["precision_fail"] * 100.0, metrics["precision_pass"] * 100.0]
    recall_vals = [metrics["recall_fail"] * 100.0, metrics["recall_pass"] * 100.0]

    x = np.arange(len(classes))
    w = 0.34
    b1 = ax.bar(x - w / 2, precision_vals, w, label="Precision", color="#4f46e5")
    b2 = ax.bar(x + w / 2, recall_vals, w, label="Recall", color="#0ea5e9")
    ax.set_ylim(0, 112)
    ax.set_xticks(x, classes, fontsize=9, color="#334155")
    ax.set_ylabel("Score (%)", fontsize=9, color="#475569")
    ax.set_title("Precision vs. Recall by Class", fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#cbd5e1")
    ax.set_axisbelow(True)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color="#0f172a")
    return fig


def render_coefficient_chart(info: dict):
    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    fig.subplots_adjust(left=0.36, right=0.94, top=0.86, bottom=0.18)

    items = sorted(info["model_coefficients"].items(), key=lambda kv: kv[1])
    labels = [info["feature_metadata"][k]["label"] for k, _ in items]
    vals = [v for _, v in items]

    bars = ax.barh(labels, vals, color="#4f46e5", height=0.52)
    ax.set_xlabel("Standardized Coefficient", fontsize=9, color="#475569")
    ax.set_title("Logistic Regression Weights", fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
    ax.tick_params(axis="both", labelsize=8.5, colors="#334155")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#cbd5e1")
    ax.set_axisbelow(True)

    for bar, v in zip(bars, vals):
        ax.text(v + 0.03, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.2, fontweight="bold", color="#0f172a")
    return fig


def render_overview_page(info: dict) -> None:
    render_page_header(
        "Executive Overview",
        "StudentPass AI",
        "Academic-risk prediction studio powered by a transparent Logistic Regression pipeline.",
        show_badge=True,
    )
    render_disclaimer_banner()

    m = info["metrics"]
    ds = info["dataset_summary"]
    cm = m["confusion_matrix"]
    total_fails = cm["tn_fail_correct"] + cm["fp_fail_predicted_pass"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Test Accuracy", f"{m['accuracy'] * 100:.2f}%", f"{info['test_size']} held-out records", "#4f46e5")
    with c2:
        render_kpi_card("Fail Recall", f"{m['recall_fail'] * 100:.2f}%", f"{cm['tn_fail_correct']} of {total_fails} failing caught", "#d97706")
    with c3:
        render_kpi_card("ROC-AUC", f"{m['roc_auc']:.4f}", "Class separation score", "#16a34a")
    with c4:
        render_kpi_card("Dataset Size", str(ds["rows"]), f"{ds['class_balance']['pass_count']} Pass / {ds['class_balance']['fail_count']} Fail")

    left, right = st.columns([1.25, 1])
    with left:
        st.markdown(
            """
            <div class="saas-card">
                <h3 style="margin:0 0 0.5rem 0; font-size:1.02rem; color:#0f172a;">Product Overview</h3>
                <p style="margin:0 0 0.55rem 0; font-size:0.9rem; color:#475569; line-height:1.58;">
                    StudentPass AI estimates the probability of passing an exam (<code>final_score &ge; 40</code>)
                    from five study-habit and prior-score indicators. All metrics are loaded directly from
                    <code>model_info.json</code>.
                </p>
                <p style="margin:0; font-size:0.86rem; color:#475569;">
                    Navigate to <strong>Prediction Studio</strong> to test student profiles with live feature
                    contribution charts, or <strong>Model Intelligence</strong> for evaluation diagnostics.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            f"""
            <div class="saas-card">
                <h3 style="margin:0 0 0.5rem 0; font-size:1.02rem; color:#0f172a;">Model Snapshot</h3>
                <ul style="margin:0; padding-left:1.15rem; font-size:0.88rem; color:#475569; line-height:1.72;">
                    <li><strong>Algorithm:</strong> Logistic Regression (<code>max_iter=1000</code>)</li>
                    <li><strong>Pipeline:</strong> Median Imputer &rarr; StandardScaler</li>
                    <li><strong>Split:</strong> 80/20 Stratified ({info['train_size']} / {info['test_size']})</li>
                    <li><strong>Baseline:</strong> {m['majority_baseline_accuracy'] * 100:.2f}% (always Pass)</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    a_left, a_right = st.columns(2)
    with a_left:
        with st.container(border=True):
            fig_base = render_baseline_comparison_chart(m["accuracy"], m["majority_baseline_accuracy"])
            st.pyplot(fig_base)
            plt.close(fig_base)
    with a_right:
        with st.container(border=True):
            fig_cm = render_confusion_matrix_figure(cm["matrix"])
            st.pyplot(fig_cm)
            plt.close(fig_cm)


def render_prediction_studio(model, info: dict) -> None:
    render_page_header(
        "Interactive Workspace",
        "Prediction Studio",
        "Adjust student indicators on the left to inspect estimated probabilities and standardized feature contributions on the right.",
    )
    render_disclaimer_banner()

    ranges = info["input_ranges"]
    medians = info["median_values"]
    meta = info["feature_metadata"]

    defaults = {
        "study_hours_per_week": float(round(medians["study_hours_per_week"], 1)),
        "attendance_pct": float(round(medians["attendance_pct"], 0)),
        "sleep_hours": float(round(medians["sleep_hours"], 1)),
        "practice_tests_taken": int(round(medians["practice_tests_taken"])),
        "previous_score": float(round(medians["previous_score"], 0)),
    }

    for k, v in defaults.items():
        key = f"studio_{k}"
        if key not in st.session_state:
            st.session_state[key] = v

    left_col, right_col = st.columns([1.0, 1.15])

    with left_col:
        with st.container(border=True):
            st.markdown("#### Student Input Profile")
            study_hours = st.number_input(
                f"{meta['study_hours_per_week']['label']} ({meta['study_hours_per_week']['unit']})",
                min_value=float(ranges["study_hours_per_week"]["min"]),
                max_value=float(ranges["study_hours_per_week"]["max"]),
                step=0.5,
                key="studio_study_hours_per_week",
                help=meta["study_hours_per_week"]["description"],
            )
            attendance_pct = st.number_input(
                f"{meta['attendance_pct']['label']} ({meta['attendance_pct']['unit']})",
                min_value=float(ranges["attendance_pct"]["min"]),
                max_value=float(ranges["attendance_pct"]["max"]),
                step=1.0,
                key="studio_attendance_pct",
                help=meta["attendance_pct"]["description"],
            )
            sleep_hours = st.number_input(
                f"{meta['sleep_hours']['label']} ({meta['sleep_hours']['unit']})",
                min_value=float(ranges["sleep_hours"]["min"]),
                max_value=float(ranges["sleep_hours"]["max"]),
                step=0.1,
                key="studio_sleep_hours",
                help=meta["sleep_hours"]["description"],
            )
            practice_tests = st.number_input(
                f"{meta['practice_tests_taken']['label']} ({meta['practice_tests_taken']['unit']})",
                min_value=int(ranges["practice_tests_taken"]["min"]),
                max_value=int(ranges["practice_tests_taken"]["max"]),
                step=1,
                key="studio_practice_tests_taken",
                help=meta["practice_tests_taken"]["description"],
            )
            previous_score = st.number_input(
                f"{meta['previous_score']['label']} ({meta['previous_score']['unit']})",
                min_value=float(ranges["previous_score"]["min"]),
                max_value=float(ranges["previous_score"]["max"]),
                step=1.0,
                key="studio_previous_score",
                help=meta["previous_score"]["description"],
            )

            predict_clicked = st.button("Predict Pass Probability", type="primary", use_container_width=True)
            if st.button("Reset Defaults", use_container_width=True):
                for k, v in defaults.items():
                    st.session_state[f"studio_{k}"] = v
                st.session_state.pop("last_prediction", None)
                st.rerun()

    student_inputs = {
        "study_hours_per_week": study_hours,
        "attendance_pct": attendance_pct,
        "sleep_hours": sleep_hours,
        "practice_tests_taken": practice_tests,
        "previous_score": previous_score,
    }

    if predict_clicked:
        with st.spinner("Computing prediction..."):
            try:
                result = predict_student(student_inputs, model, info)
                contrib_df = compute_feature_contributions(model, student_inputs, info)
                st.session_state["last_prediction"] = {
                    "result": result,
                    "inputs": student_inputs,
                    "contrib_df": contrib_df,
                }
            except ValueError as exc:
                st.error(f"Please check your inputs: {exc}")
            except Exception:
                st.error("Unable to generate a prediction right now. Please try again.")

    with right_col:
        if "last_prediction" not in st.session_state:
            with st.container(border=True):
                st.markdown("#### Prediction Output")
                st.info("Configure the student profile on the left and click **Predict Pass Probability** to view results and feature contributions.")
        else:
            payload = st.session_state["last_prediction"]
            result = payload["result"]
            contrib_df = payload["contrib_df"]

            pass_pct = result["pass_probability"] * 100.0
            fail_pct = result["fail_probability"] * 100.0
            cat_color = "#16a34a" if result["predicted_class"] == 1 else "#dc2626"

            st.markdown(
                f"""
                <div style="display:flex; gap:0.7rem; flex-wrap:wrap; margin-bottom:0.85rem;">
                    <div class="saas-card" style="flex:1 1 130px; min-height:auto; margin-bottom:0; padding:0.9rem 1rem;">
                        <div class="kpi-label">Passing</div>
                        <div class="kpi-value" style="color:#16a34a; font-size:1.35rem;">{pass_pct:.1f}%</div>
                        <div class="kpi-note">score &ge; 40</div>
                    </div>
                    <div class="saas-card" style="flex:1 1 130px; min-height:auto; margin-bottom:0; padding:0.9rem 1rem;">
                        <div class="kpi-label">Failing</div>
                        <div class="kpi-value" style="color:#dc2626; font-size:1.35rem;">{fail_pct:.1f}%</div>
                        <div class="kpi-note">score &lt; 40</div>
                    </div>
                    <div class="saas-card" style="flex:1 1 130px; min-height:auto; margin-bottom:0; padding:0.9rem 1rem;">
                        <div class="kpi-label">Category</div>
                        <div class="kpi-value" style="color:{cat_color}; font-size:1.35rem;">{result["predicted_label"]}</div>
                        <div class="kpi-note">Threshold 50%</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.container(border=True):
                fig_prob = render_probability_chart(result["pass_probability"], result["fail_probability"])
                st.pyplot(fig_prob)
                plt.close(fig_prob)

            if result["pass_probability"] >= 0.80:
                banner_cls = "result-banner-low"
            elif result["pass_probability"] >= 0.50:
                banner_cls = "result-banner-mod"
            else:
                banner_cls = "result-banner-high"

            st.markdown(
                f'<div class="{banner_cls}"><strong>{result["risk_level"]}:</strong> {result["interpretation"]}</div>',
                unsafe_allow_html=True,
            )

            with st.container(border=True):
                fig_contrib = render_contribution_chart(contrib_df)
                st.pyplot(fig_contrib)
                plt.close(fig_contrib)
                st.caption(
                    "Contribution values show standardized feature × Logistic Regression coefficient. "
                    "They describe statistical associations, **not** causal explanations. "
                    + ESTIMATE_NOTE
                )


def render_model_intelligence_page(info: dict) -> None:
    render_page_header(
        "Evaluation Analytics",
        "Model Intelligence",
        f"Comprehensive diagnostics computed on the held-out stratified test set ({info['test_size']} students).",
    )

    m = info["metrics"]
    cm = m["confusion_matrix"]
    missed_fails = cm["fp_fail_predicted_pass"]
    total_fails = cm["tn_fail_correct"] + missed_fails

    r1_c1, r1_c2, r1_c3 = st.columns(3)
    with r1_c1:
        render_kpi_card("Accuracy", f"{m['accuracy'] * 100:.2f}%", "Held-out test set", "#4f46e5")
    with r1_c2:
        render_kpi_card("Fail Precision", f"{m['precision_fail'] * 100:.2f}%", "Predicted Fail accuracy", "#0f172a")
    with r1_c3:
        render_kpi_card("Fail Recall", f"{m['recall_fail'] * 100:.2f}%", f"{cm['tn_fail_correct']} of {total_fails} failing caught", "#d97706")

    r2_c1, r2_c2, r2_c3 = st.columns(3)
    with r2_c1:
        render_kpi_card("F1 Score (Fail)", f"{m['f1_fail']:.4f}", "Fail precision/recall balance", "#0f172a")
    with r2_c2:
        render_kpi_card("ROC-AUC", f"{m['roc_auc']:.4f}", "Class separation score", "#16a34a")
    with r2_c3:
        render_kpi_card("Majority Baseline", f"{m['majority_baseline_accuracy'] * 100:.2f}%", "Always predicting Pass", "#64748b")

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            fig_cm = render_confusion_matrix_figure(cm["matrix"])
            st.pyplot(fig_cm)
            plt.close(fig_cm)
    with col2:
        with st.container(border=True):
            fig_base = render_baseline_comparison_chart(m["accuracy"], m["majority_baseline_accuracy"])
            st.pyplot(fig_base)
            plt.close(fig_base)

    col3, col4 = st.columns(2)
    with col3:
        with st.container(border=True):
            fig_pr = render_precision_recall_chart(m)
            st.pyplot(fig_pr)
            plt.close(fig_pr)
    with col4:
        with st.container(border=True):
            fig_coef = render_coefficient_chart(info)
            st.pyplot(fig_coef)
            plt.close(fig_coef)

    st.markdown(
        f"""
        <div class="saas-card">
            <h3 style="margin:0 0 0.45rem 0; font-size:1.02rem; color:#991b1b;">False-Negative Analysis</h3>
            <p style="margin:0; font-size:0.9rem; color:#475569; line-height:1.6;">
                Out of <strong>{total_fails}</strong> students who actually failed in the held-out test set,
                the model correctly flagged <strong>{cm['tn_fail_correct']}</strong> and missed
                <strong>{missed_fails}</strong> (predicted Pass). In real academic settings, false negatives
                could cause at-risk students to miss timely support.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_model_details_page(info: dict) -> None:
    render_page_header(
        "Methodology & Data",
        "Model Details",
        "Plain-language documentation of the training pipeline, preprocessing steps, and dataset.",
    )

    c1, c2 = st.columns(2)
    with c1:
        render_kpi_card("Dataset & Target", f"{info['dataset_size']} rows", "Pass: final_score ≥ 40 | Fail: < 40")
    with c2:
        render_kpi_card("Train / Test Split", f"{info['train_size']} / {info['test_size']}", "80/20 stratified, random_state=42")

    with st.expander("What is Logistic Regression?", expanded=True):
        st.write(
            "Logistic Regression is an interpretable binary classifier. It multiplies each "
            "standardized input feature by a learned weight, sums them with an intercept, and "
            "applies the sigmoid function to produce a probability between 0% and 100%."
        )

    with st.expander("How Input Data Is Processed", expanded=True):
        st.markdown(
            "1. **Input Validation:** Verifies all five numeric inputs are present and within observed bounds.\n"
            "2. **Median Imputation (`SimpleImputer`):** Fills missing values using training-set medians.\n"
            "3. **Standard Scaling (`StandardScaler`):** Centers and scales features to comparable units.\n"
            "4. **Prediction (`LogisticRegression`):** Outputs calibrated Pass vs. Fail probabilities."
        )

    st.subheader("Features Used")
    rows = []
    for feat in FEATURES:
        ds_r = info["dataset_summary"]["numeric_ranges"][feat]
        rows.append(
            {
                "Feature": info["feature_metadata"][feat]["label"],
                "Min": ds_r["min"],
                "Median": ds_r["median"],
                "Max": ds_r["max"],
                "Missing Values": info["dataset_summary"]["missing_values"][feat],
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def render_responsible_ai_page(info: dict) -> None:
    render_page_header(
        "Governance & Ethics",
        "Responsible AI",
        "Limitations, fairness risks, and safe-use boundaries for StudentPass AI.",
    )
    render_disclaimer_banner()

    cm = info["metrics"]["confusion_matrix"]
    missed_fails = cm["fp_fail_predicted_pass"]
    total_fails = cm["tn_fail_correct"] + missed_fails

    st.markdown(
        f"""
        <div class="saas-card">
            <h3 style="margin:0 0 0.45rem 0; font-size:1.02rem; color:#0f172a;">Known Limitations</h3>
            <ul style="margin:0; padding-left:1.2rem; font-size:0.9rem; color:#475569; line-height:1.7;">
                <li><strong>Synthetic data only:</strong> Does not reflect the diversity or complexity of real classrooms.</li>
                <li><strong>False negatives:</strong> Fail recall is <strong>{info['metrics']['recall_fail'] * 100:.2f}%</strong> — {missed_fails} of {total_fails} failing students were predicted as passing.</li>
                <li><strong>Missing context:</strong> Five numeric indicators cannot capture health, exam anxiety, or teaching quality.</li>
                <li><strong>Correlation ≠ causation:</strong> Feature weights reflect statistical patterns, not proven interventions.</li>
            </ul>
        </div>
        <div class="saas-card">
            <h3 style="margin:0 0 0.45rem 0; font-size:1.02rem; color:#0f172a;">Fairness Considerations</h3>
            <ul style="margin:0; padding-left:1.2rem; font-size:0.9rem; color:#475569; line-height:1.7;">
                <li><strong>Long commutes:</strong> Travel time can reduce study and sleep hours unrelated to effort or ability.</li>
                <li><strong>Illness &amp; disabilities:</strong> Health conditions or accessibility barriers can affect attendance and scores.</li>
                <li><strong>Family &amp; financial responsibilities:</strong> Caregiving or part-time work limits discretionary study time.</li>
                <li><strong>Underrepresented groups:</strong> Synthetic data may underrepresent diverse populations, risking uneven error rates.</li>
            </ul>
        </div>
        <div class="saas-card">
            <h3 style="margin:0 0 0.45rem 0; font-size:1.02rem; color:#0f172a;">Safe-Use Guidelines</h3>
            <ul style="margin:0; padding-left:1.2rem; font-size:0.9rem; color:#475569; line-height:1.7;">
                <li>Must <strong>not</strong> be used for admissions, punishment, grading, or denying educational opportunities.</li>
                <li>Keep <strong>human educators in the loop</strong> for every student-support decision.</li>
                <li>Use risk estimates solely for educational exploration and demonstrating ML workflows.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="StudentPass AI",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_saas_theme()

    try:
        model = get_cached_model()
        info = get_cached_model_info()
    except Exception:
        st.error(
            "The model files could not be loaded right now. Please make sure the "
            "application setup has been completed and try again."
        )
        st.stop()

    with st.sidebar:
        st.markdown(
            """
            <div class="brand-box">
                <p class="brand-title">StudentPass AI</p>
                <p class="brand-sub">Academic Risk Studio</p>
                <span class="brand-badge">Educational Demo</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio("Navigation", NAV_PAGES)
        st.markdown("---")
        st.caption(
            f"Accuracy: {info['metrics']['accuracy'] * 100:.2f}%  \n"
            f"Fail Recall: {info['metrics']['recall_fail'] * 100:.2f}%  \n"
            f"Dataset: {info['dataset_size']} synthetic rows"
        )

    if page == "Overview":
        render_overview_page(info)
    elif page == "Prediction Studio":
        render_prediction_studio(model, info)
    elif page == "Model Intelligence":
        render_model_intelligence_page(info)
    elif page == "Model Details":
        render_model_details_page(info)
    else:
        render_responsible_ai_page(info)


if __name__ == "__main__":
    main()
