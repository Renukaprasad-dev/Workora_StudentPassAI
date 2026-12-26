# Model Report — StudentPass AI

> **Disclaimer:** This application is an educational demonstration trained on synthetic student data. It is not validated for real-world academic decisions. Never use its predictions to punish students, deny opportunities, determine admissions, or replace human judgement.

## 1. Model Name and Purpose
- **Name:** StudentPass AI — Pass/Fail Logistic Regression Pipeline
- **Purpose:** Predict the probability that a student passes an exam (`final_score >= 40`) from five study-habit and prior-score indicators to demonstrate an end-to-end, responsible ML workflow.

## 2. Dataset, Features, and Target
- **Source:** `ml_student_scores_v1.csv` (Workora synthetic educational dataset; 400 student records, 0 duplicate rows).
- **Class Balance:** 310 Pass (77.5%) / 90 Fail (22.5%).
- **Input Features (5):**
  - `study_hours_per_week` (15 missing values)
  - `attendance_pct` (4 missing values)
  - `sleep_hours` (14 missing values)
  - `practice_tests_taken` (0 missing values)
  - `previous_score` (0 missing values)
- **Target Definition:** Binary label from `final_score` — `Pass (1)` if `final_score >= 40`, `Fail (0)` if `final_score < 40`.

## 3. Preprocessing & Split Methodology
- **Train/Test Split:** Stratified 80/20 split (`320` train / `80` test), `random_state=42`.
- **Pipeline:** `SimpleImputer(strategy="median")` → `StandardScaler()` → `LogisticRegression(max_iter=1000)` saved as `model.joblib`.
- **Environment:** `scikit-learn==1.9.1`.

## 4. Test Set Evaluation Metrics
Computed from actual predictions on the 80 held-out test records (`model_info.json`):

| Metric | Value | Notes |
| --- | ---: | --- |
| **Accuracy** | **0.9000** | 72 / 80 correct |
| **Majority-Class Baseline Accuracy** | **0.7750** | Always predicting `Pass` (62 / 80) |
| **Precision (Fail = 0)** | **0.8571** | 12 / 14 predicted Fails were true Fails |
| **Recall (Fail = 0)** | **0.6667** | 12 / 18 true Fails detected (**6 missed**) |
| **F1 Score (Fail = 0)** | **0.7500** | Balance of Fail precision and recall |
| **F1 Score (Pass = 1)** | **0.9375** | Strong majority-class performance |
| **F1 Score (Weighted)** | **0.8953** | Support-weighted F1 |
| **ROC-AUC** | **0.9382** | Overall ranking separation |

**Confusion Matrix** (rows = actual, columns = predicted):
- Actual Fail (`18`): **12** predicted Fail (TN), **6** predicted Pass (FP)
- Actual Pass (`62`): **2** predicted Fail (FN), **60** predicted Pass (TP)

These results match the Workora Task 3 benchmark (`Accuracy 0.900`, `Fail Precision 0.857`, `Fail Recall 0.667`).

## 5. Limitations & Weaknesses
1. **Synthetic Data Only:** The dataset is artificially generated and does not capture the complexity or diversity of real student populations.
2. **Missed At-Risk Students:** Recall for Fail is `0.6667`, meaning **1 in 3 failing students** (6 of 18 in the test set) are misclassified as passing.
3. **Missing Real-World Context:** Five numeric study indicators cannot capture physical or mental health, family obligations, teaching quality, or exam anxiety.
4. **Correlation Is Not Causation:** Coefficients reflect statistical associations in the synthetic data rather than proven causal interventions.
5. **Distribution Shift:** Accuracy may change substantially across different schools, courses, cohorts, or grading policies.

## 6. Fairness Concerns
- **Long Commutes:** Students with long commutes may report lower sleep or study hours unrelated to academic capability or effort.
- **Illness or Disabilities:** Chronic illness, neurodivergence, or accessibility barriers can reduce attendance and scores without reflecting potential.
- **Family & Financial Responsibilities:** Caregiving or part-time employment limits discretionary study time.
- **Underrepresented Groups:** Synthetic data may underrepresent specific demographic or socioeconomic groups, risking uneven error rates.

## 7. Safe-Use Recommendations
- Use **only** for educational exploration and demonstrating ML concepts.
- Never automate academic standing, admissions, scholarships, or disciplinary actions.
- Keep **qualified human educators in the loop** for every student-support decision.
- Interpret higher failure risk as a prompt for **supportive check-ins and resources**, never punishment.
