# 🎯 Candidate-Job Suitability Matcher

> **Production-Grade, 100% Local Machine Learning System for Automated Resume-Job Description Suitability Evaluation**  
> *Zero Paid APIs | Completely Reproducible | Sub-Millisecond Inference Latency*

---

## 📌 Table of Contents
- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Quickstart & Setup](#quickstart--setup)
- [Dataset Methodology & Assumptions](#dataset-methodology--assumptions)
- [Exploratory Data Analysis (EDA) & Key Findings](#exploratory-data-analysis-eda--key-findings)
- [Feature Engineering Pipeline](#feature-engineering-pipeline)
- [Model Training & Benchmark Comparison](#model-training--benchmark-comparison)
- [Error & Borderline Case Analysis](#error--borderline-case-analysis)
- [Interactive Streamlit Application](#interactive-streamlit-application)
- [Limitations & Failure Modes](#limitations--failure-modes)
- [AI Tool Usage Disclosure](#ai-tool-usage-disclosure)

---

## 🔍 Overview

The **Candidate-Job Suitability Matcher** is a machine learning pipeline and interactive web tool designed to evaluate the degree of match between candidate resumes and job descriptions (JDs). It classifies suitability into three documented ground-truth tiers:
- **`0` — Unsuitable**: Critical skill deficits, major negative experience gap, or cross-domain mismatch.
- **`1` — Partially Suitable**: Meets core requirements with minor gaps, or has missing/unstated attributes.
- **`2` — Suitable**: Strong multi-faceted alignment across required technical competencies, experience duration, and education.

### Key Architectural Strengths
1. **Zero External API Dependencies**: Built using open-source Python ML libraries (`scikit-learn`, `lightgbm`, `sentence-transformers`) running entirely locally.
2. **Leakage-Free Validation**: Data is partitioned with a strict two-stage `GroupShuffleSplit` on `job_id`, ensuring no job descriptions leak between training, validation, and test splits.
3. **Keyword-Stuffing Robustness**: Resumes packed with unverified buzzwords are neutralized by feature gating on experience duration and semantic sentence embeddings.
4. **Sub-Millisecond Inference**: Model inference latency is **0.19 ms** per sample.

---

## 📂 Repository Structure

```
campuspe-candidate-job-matcher/
├── data/
│   ├── DATASET_NOTES.md                 # Assumptions, edge case distributions, and labeling rules
│   ├── processed/
│   │   ├── dataset.csv                  # 1,500 labeled resume-JD pairs with group IDs
│   │   └── features.csv                 # 18-column extracted feature matrix
│   └── raw/
├── models/
│   └── best_model.joblib                # Serialized best model pipeline (Logistic Regression + Scaler + TF-IDF)
├── reports/
│   ├── figures/
│   │   ├── 01_class_distribution.png    # Class balance across 6 technical domains
│   │   ├── 02_skill_overlap_vs_suitability.png # Skill overlap distributions per label
│   │   ├── 03_experience_gap_boxplot.png       # Experience deficit boxplots
│   │   ├── 04_missing_vs_mismatch.png          # Missing info vs confirmed mismatch counts
│   │   ├── 05_text_length_anomaly.png          # Resume word count vs suitability anomaly plot
│   │   └── 06_confusion_matrix.png             # Test set confusion matrix
│   ├── CRITICAL_THINKING.md             # In-depth architectural, fairness, and synthetic analysis
│   ├── eda_findings.md                  # Statistical summary of dataset distributions
│   ├── error_analysis.json              # Detailed failure & borderline case root cause analysis
│   └── experiment_log.csv               # Multi-model evaluation benchmark metrics
├── src/
│   ├── __init__.py
│   ├── dataset_builder.py               # Synthetic dataset generator with injected edge cases
│   ├── eda.py                           # Exploratory analysis & automated figure generator
│   ├── features.py                      # Leakage-free feature extraction engine
│   └── train.py                         # GroupShuffleSplit training and model evaluation
├── tests/
│   └── test_predict.py                  # Pytest test suite for predict() API contract
├── .streamlit/
│   └── config.toml                      # Headless local Streamlit configuration
├── app.py                               # Interactive Streamlit Web UI (PDF upload + sample presets)
├── predict.py                           # Standalone production inference module
├── requirements.txt                     # Pinned project dependencies
└── README.md
```

---

## ⚡ Quickstart & Setup

### 1. Environment Creation & Dependencies
Ensure Python 3.10+ (tested on Python 3.12) is installed:

```bash
# Clone or navigate to the repository directory
cd campuspe-candidate-job-matcher

# Create and activate virtual environment
python -m venv venv

# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# Linux / macOS
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Reproduce Pipeline from Scratch
To regenerate data, produce figures, and train models:

```bash
# Step 1: Generate 1,500 resume-JD pairs and dataset documentation
python src/dataset_builder.py

# Step 2: Run Exploratory Data Analysis & generate 5 figures
python src/eda.py

# Step 3: Extract features, train 4 models, evaluate, and save best_model.joblib
python src/train.py
```

### 3. Run Test Suite
```bash
python -m pytest tests/test_predict.py
```
*(All 5 test suites pass: schema validation, JSON serializability, score boundaries, missing-vs-mismatch logic, and unseen role generalization).*

### 4. Launch the Interactive Web Application
```bash
streamlit run app.py
```
Access the application in your browser at `http://localhost:8501`.

---

## 📊 Dataset Methodology & Assumptions

The dataset was programmatically constructed to simulate real-world hiring distributions and subtle edge cases across **6 core technology domains**:
- **AI/ML**: Machine Learning, Deep Learning, PyTorch, TensorFlow, NLP, Computer Vision.
- **Backend**: Python, SQL, REST APIs, Git, PostgreSQL, Docker, Microservices.
- **Frontend**: JavaScript, HTML, CSS, React, TypeScript, Next.js, Redux.
- **Data Analyst**: SQL, Excel, Python, Data Visualization, Tableau, Power BI.
- **DevOps**: Linux, Docker, CI/CD, AWS, Kubernetes, Terraform.
- **Product/QA**: Agile, JIRA, Test Planning, Communication, Selenium, Cypress.

### Injected Edge Cases (24.8% of dataset)
- **`keyword_stuff` (78 samples)**: Resumes packed with 12–20 buzzwords but 0 years experience applying to senior roles $\rightarrow$ Ground-truth label `0` (Unsuitable).
- **`cross_domain` (78 samples)**: Highly experienced candidates in unrelated domains (e.g., Senior Frontend developer applying for DevOps SRE role) $\rightarrow$ `0` (Unsuitable).
- **`missing_exp` (72 samples)**: Candidate experience duration omitted $\rightarrow$ `1` (Partially Suitable). *Absence of information is not treated as confirmed failure.*
- **`missing_edu` (72 samples)**: Candidate educational degree omitted $\rightarrow$ `1` (Partially Suitable).
- **`overqualified` (72 samples)**: Experience far exceeding requirement (+5 to +12 years) with advanced degrees $\rightarrow$ `2` (Suitable).

For complete documentation, see [`data/DATASET_NOTES.md`](data/DATASET_NOTES.md).

---

## 📈 Exploratory Data Analysis (EDA) & Key Findings

Running `python src/eda.py` produces 5 high-resolution figures in `reports/figures/`:

### Finding 1: Balanced Class & Domain Distribution
![Class Distribution](reports/figures/01_class_distribution.png)
- **Class Breakdown**: Unsuitable = 534 (35.6%), Partially Suitable = 522 (34.8%), Suitable = 444 (29.6%).
- Roughly 250 samples per technical domain, preventing domain-specific class imbalance.

### Finding 2: Skill Overlap Ratio Separability
![Skill Overlap](reports/figures/02_skill_overlap_vs_suitability.png)
- **Mean Overlap**: Unsuitable = 0.24, Partial = 0.64, Suitable = 1.00.
- Clear statistical separation confirms that normalized skill overlap provides strong linear separability for suitability classification.

### Finding 3: Experience Gap Discrepancies
![Experience Gap](reports/figures/03_experience_gap_boxplot.png)
- **Median Gap**: Unsuitable = -3.0 years, Partial = -2.0 years, Suitable = +2.0 years.
- Unsuitable candidates exhibit large negative deficits relative to job requirements.

### Finding 4: Absence of Info vs. Confirmed Mismatch
![Missing vs Mismatch](reports/figures/04_missing_vs_mismatch.png)
- **360 samples** with missing fields are assigned to Partially Suitable (`1`) rather than Unsuitable (`0`), preserving early-career and non-traditional candidates.
- **318 samples** with verified deficits are confirmed Unsuitable (`0`).

### Finding 5: Exposing Keyword-Stuffing Anomalies
![Text Length Anomaly](reports/figures/05_text_length_anomaly.png)
- Keyword-stuffed resumes exhibit high word counts (mean = 47 words vs. normal = 25 words) and artificially elevated skill matches ($> 0.70$), but are reliably mapped to Unsuitable by conditioning on candidate experience years.

---

## 🛠 Feature Engineering Pipeline

The feature extractor ([`src/features.py`](src/features.py)) produces an **18-dimensional feature vector** derived entirely per `(resume, job_description)` pair without cross-sample contamination:

1. **Structured Skill Overlap**: `n_matched_skills`, `n_missing_mandatory`, `skill_overlap_ratio`, `mandatory_coverage`, `optional_coverage`, `total_skill_coverage`.
2. **Experience Features**: `candidate_exp_years_feat`, `required_exp_years_feat`, `experience_gap`, and explicit `missing_experience_flag`.
3. **Education Encoding**: Ordinal scale (`None=0`, `Diploma=1`, `Bachelor=2`, `Master=3`, `PhD=4`), `education_gap`, and `missing_education_flag`.
4. **Length & Density**: `resume_word_count`, `jd_word_count`.
5. **Lexical Cosine Similarity**: TF-IDF cosine similarity fit on combined corpus vocabulary.
6. **Dense Semantic Cosine Similarity**: 384-dimensional contextual sentence embeddings from the local `all-MiniLM-L6-v2` transformer.

---

## 🏆 Model Training & Benchmark Comparison

Models were trained on 1,050 samples and evaluated on a holdout test set of 225 samples using `GroupShuffleSplit` by `job_id`:

| Model Architecture | Macro-F1 | Weighted-F1 | Precision | Recall | ROC-AUC (OVR) | Single Inference Latency | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Best)** | **0.9915** | **0.9911** | **0.9911** | **0.9911** | **0.9999** | **0.186 ms** | **0.01 s** |
| **LightGBM Classifier** | 0.9915 | 0.9911 | 0.9913 | 0.9911 | 0.9998 | 3.742 ms | 0.72 s |
| **Random Forest Classifier** | 0.9873 | 0.9867 | 0.9871 | 0.9867 | 0.9997 | 29.627 ms | 0.26 s |
| **MLPClassifier (Neural Net)** | 0.9831 | 0.9822 | 0.9822 | 0.9822 | 0.9996 | 0.291 ms | 0.23 s |

![Confusion Matrix](reports/figures/06_confusion_matrix.png)

### Model Selection Rationale
**Logistic Regression** (with `StandardScaler`) was chosen as the production model artifact:
- Equal top Macro-F1 score (**0.992**).
- Lowest single-sample inference latency (**0.186 ms**, 20x faster than LightGBM and 150x faster than Random Forest).
- Fully transparent, auditable linear weights ensuring compliance with automated hiring audit guidelines.

---

## 🔬 Error & Borderline Case Analysis

Detailed analysis on test set misclassifications and borderline samples is logged in [`reports/error_analysis.json`](reports/error_analysis.json):

1. **`RES_1074` (DevOps, Test Index 97)**:
   - *True Label*: `1` (Partially Suitable) | *Predicted*: `0` (Unsuitable) | *Confidence Margin*: 0.055
   - *Root Cause*: Candidate had 50% skill overlap but an experience gap of -1.0 year. The minor experience deficit barely tipped the linear decision boundary toward Unsuitable.
2. **`RES_0675` (Frontend, Test Index 108)**:
   - *True Label*: `0` (Unsuitable) | *Predicted*: `1` (Partially Suitable) | *Confidence Margin*: 0.157
   - *Root Cause*: Candidate possessed 2 of 4 core skills, pulling the classifier toward Partial despite a 2-year experience deficit.
3. **`RES_0977` (Data Analyst, Test Index 125)**:
   - *True Label*: `1` (Partially Suitable) | *Predicted*: `1` (Partially Suitable) | *Confidence Margin*: 0.590
   - *Root Cause*: Candidate had 100% skill overlap and +3 years experience, but degree was missing. The model correctly classified the candidate as Partial due to unstated qualifications.

---

## 💻 Interactive Streamlit Application

The interactive web UI ([`app.py`](app.py)) provides an intuitive recruiter screening interface:
- **Dual Input Modes**: Upload raw `.pdf` resumes (parsed using `pypdf`) or paste text directly.
- **3 One-Click Presets**:
  1. *Strong Match*: Demonstrates high score ($\approx 99\%$) and "Suitable" classification.
  2. *Partial / Missing Experience*: Demonstrates handling unstated experience.
  3. *Keyword-Stuffed Senior Mismatch*: Demonstrates rejection of 0-year applicants applying to principal roles despite buzzword stuffing.
- **Visual Score Cards**: Real-time Matching Score (0–100), Suitability Badge, Skills breakdown, Experience & Qualification audits, and raw JSON output.

To launch:
```bash
streamlit run app.py
```

---

## ⚠️ Limitations & Failure Modes

1. **Synthetic Data Homogeneity**: The 0.992 Macro-F1 reflects clean synthetic templates. On wild, unstructured human resumes with typos and non-standard layouts, real-world accuracy will experience a distribution gap.
2. **Deterministic Years Regex**: Candidates with complex non-linear chronologies (freelance, parallel roles, career breaks) may not have their total experience captured accurately by single-number regex heuristics.
3. **Implicit Skills**: The model relies on explicit lexical and semantic matching. Implicit skills (e.g., knowing CSS implies understanding responsive layouts) require full ontology graphs or deeper semantic encoders.

---

## 🤖 AI Tool Usage Disclosure

In compliance with academic and professional transparency guidelines:
- **Architecture & System Design**: Collaborative system design for directory structure, feature selection, and GroupShuffleSplit validation strategy.
- **Code Generation & Boilerplate**: AI assistant was utilized to generate synthetic dataset templates in `dataset_builder.py`, feature calculation functions in `features.py`, Streamlit UI components in `app.py`, and test cases in `test_predict.py`.
- **Manual Verification & Testing**: All code was executed locally within the isolated virtual environment (`venv`), validated against strict unit test suites, and verified with zero runtime warnings or failures.
