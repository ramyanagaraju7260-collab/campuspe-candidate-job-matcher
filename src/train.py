"""
train.py
========
Train and compare 4 models for candidate-job suitability classification.
Uses GroupShuffleSplit (grouped by job_id) to prevent data leakage.
Saves the best model, experiment log, confusion matrix, and error analysis.
"""

import os, sys, json, time, warnings

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score,
    classification_report, confusion_matrix,
)
import lightgbm as lgb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SEED = 42


def load_data():
    """Load dataset and extract features (import from features.py)."""
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from features import FeatureExtractor

    df = pd.read_csv(os.path.join(ROOT, "data", "processed", "dataset.csv"))
    print(f"Loaded {len(df)} rows")

    fe = FeatureExtractor(use_sentence_transformer=True)
    feat_csv_path = os.path.join(ROOT, "data", "processed", "features.csv")
    if os.path.exists(feat_csv_path):
        print(f"  Loading precomputed features from {feat_csv_path} …")
        feat_df = pd.read_csv(feat_csv_path)
        combined = df["resume_text"].fillna("") + " " + df["job_description"].fillna("")
        fe.tfidf.fit(combined)
    else:
        feat_df = fe.extract_all(df)
        feat_df.to_csv(feat_csv_path, index=False)

    feature_cols = [c for c in feat_df.columns]
    X = feat_df[feature_cols].values.astype(np.float32)
    y = df["suitability_label"].values
    groups = df["job_id"].values

    return X, y, groups, feature_cols, df, fe


def split_data(X, y, groups):
    """70/15/15 GroupShuffleSplit by job_id."""
    # First split: 70% train, 30% temp
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_idx, temp_idx = next(gss1.split(X, y, groups))

    # Second split: 50/50 of temp → 15% val, 15% test
    X_temp, y_temp, g_temp = X[temp_idx], y[temp_idx], groups[temp_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_idx_rel, test_idx_rel = next(gss2.split(X_temp, y_temp, g_temp))

    val_idx = temp_idx[val_idx_rel]
    test_idx = temp_idx[test_idx_rel]

    print(f"  Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")

    # Verify no group leakage
    train_groups = set(groups[train_idx])
    val_groups = set(groups[val_idx])
    test_groups = set(groups[test_idx])
    assert train_groups.isdisjoint(val_groups), "Group leakage: train ∩ val"
    assert train_groups.isdisjoint(test_groups), "Group leakage: train ∩ test"
    assert val_groups.isdisjoint(test_groups), "Group leakage: val ∩ test"
    print("  ✓ No group leakage detected")

    return train_idx, val_idx, test_idx


def get_models():
    """Return dict of model_name → (pipeline, needs_proba)."""
    return {
        "Logistic Regression": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
            ]),
            True,
        ),
        "Random Forest": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", RandomForestClassifier(n_estimators=200, max_depth=15,
                                               random_state=SEED, n_jobs=-1)),
            ]),
            True,
        ),
        "LightGBM": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", lgb.LGBMClassifier(n_estimators=300, max_depth=8,
                                            learning_rate=0.05, num_leaves=31,
                                            random_state=SEED, verbose=-1,
                                            n_jobs=-1)),
            ]),
            True,
        ),
        "MLPClassifier": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", MLPClassifier(hidden_layer_sizes=(128, 64),
                                      max_iter=500, random_state=SEED,
                                      early_stopping=True,
                                      validation_fraction=0.15)),
            ]),
            True,
        ),
    }


def evaluate(model, X_test, y_test):
    """Return dict of evaluation metrics + inference latency."""
    y_pred = model.predict(X_test)

    # Probabilities for ROC-AUC
    try:
        y_proba = model.predict_proba(X_test)
        roc_auc = roc_auc_score(y_test, y_proba, multi_class="ovr",
                                average="weighted")
    except Exception:
        roc_auc = float("nan")

    # Single-sample latency
    sample = X_test[:1]
    times = []
    for _ in range(50):
        t0 = time.perf_counter()
        model.predict(sample)
        times.append((time.perf_counter() - t0) * 1000)
    latency_ms = np.median(times)

    return {
        "macro_f1": f1_score(y_test, y_pred, average="macro"),
        "weighted_f1": f1_score(y_test, y_pred, average="weighted"),
        "precision": precision_score(y_test, y_pred, average="weighted"),
        "recall": recall_score(y_test, y_pred, average="weighted"),
        "roc_auc_ovr": roc_auc,
        "latency_ms": round(latency_ms, 3),
        "y_pred": y_pred,
    }


def plot_confusion_matrix(y_true, y_pred, model_name, path):
    """Save confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Unsuitable", "Partial", "Suitable"],
                yticklabels=["Unsuitable", "Partial", "Suitable"])
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  [✓] Confusion matrix → {path}")


def error_analysis(df, y_true, y_pred, model, X_test, test_idx, n=6):
    """Find misclassified + borderline cases (lowest confidence margin) and annotate root causes."""
    errors = []
    
    # 1. Misclassified samples
    mismatched_test_idx = np.where(y_true != y_pred)[0]
    
    # 2. Probability margins for borderline detection
    try:
        probas = model.predict_proba(X_test)
        sorted_probas = np.sort(probas, axis=1)
        margins = sorted_probas[:, -1] - sorted_probas[:, -2]  # smaller margin = more borderline
    except Exception:
        margins = np.ones(len(y_true))
    
    # Borderline sorted indices
    borderline_test_idx = np.argsort(margins)
    
    # Select indices: all misclassified first, then fill up with most borderline cases
    selected_test_idx = list(mismatched_test_idx)
    for b_idx in borderline_test_idx:
        if len(selected_test_idx) >= max(n, 6):
            break
        if b_idx not in selected_test_idx:
            selected_test_idx.append(b_idx)

    for idx in selected_test_idx:
        dataset_row_idx = test_idx[idx]
        row = df.iloc[dataset_row_idx]
        true_label = int(y_true[idx])
        pred_label = int(y_pred[idx])
        conf_margin = float(margins[idx]) if idx < len(margins) else 0.0

        # Root cause analysis
        notes = []
        is_misclassified = (true_label != pred_label)
        if is_misclassified:
            notes.append("Misclassified sample")
        else:
            notes.append(f"Borderline correct prediction (confidence margin: {conf_margin:.3f})")

        edge_case = row.get("edge_case_type", "normal")
        if edge_case != "normal":
            notes.append(f"Injected edge case: {edge_case}")
        if pd.isna(row.get("candidate_exp_years")):
            notes.append("Missing candidate experience field (absence vs mismatch test)")
        if pd.isna(row.get("candidate_education")) or str(row.get("candidate_education")).strip() == "":
            notes.append("Missing candidate education field")

        skill_overlap = float(row.get("skill_overlap_ratio", 0))
        if skill_overlap > 0.6 and true_label == 0:
            notes.append(f"High skill overlap ({skill_overlap:.2f}) but labeled Unsuitable (likely 0 exp or domain mismatch)")
        elif skill_overlap < 0.4 and true_label == 2:
            notes.append(f"Low skill overlap ({skill_overlap:.2f}) but labeled Suitable")

        exp_gap = None
        if pd.notna(row.get("candidate_exp_years")) and pd.notna(row.get("required_exp_years")):
            exp_gap = float(row["candidate_exp_years"] - row["required_exp_years"])
            if exp_gap > 5:
                notes.append(f"Overqualified candidate (exp gap +{exp_gap:.0f} yrs)")
            elif exp_gap < -3:
                notes.append(f"Significant experience deficit (exp gap {exp_gap:.0f} yrs)")

        errors.append({
            "test_sample_idx": int(idx),
            "resume_id": str(row.get("resume_id", "")),
            "job_id": str(row.get("job_id", "")),
            "role_category": str(row.get("role_category", "")),
            "true_label": true_label,
            "predicted_label": pred_label,
            "confidence_margin": round(conf_margin, 4),
            "skill_overlap_ratio": round(skill_overlap, 3),
            "experience_gap": exp_gap,
            "edge_case_type": edge_case,
            "root_cause_notes": "; ".join(notes),
        })

    return errors


def main():
    print("=" * 60)
    print("  CANDIDATE-JOB SUITABILITY — MODEL TRAINING")
    print("=" * 60)

    # Load & extract features
    print("\n1. Loading data & extracting features …")
    X, y, groups, feature_cols, df, fe = load_data()

    # Split
    print("\n2. Splitting data (GroupShuffleSplit by job_id) …")
    train_idx, val_idx, test_idx = split_data(X, y, groups)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # Train & evaluate
    print("\n3. Training models …")
    models = get_models()
    results = []
    best_name, best_model, best_f1 = None, None, -1
    best_y_pred = None

    for name, (pipeline, _) in models.items():
        print(f"\n  ── {name} ──")
        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_time = time.perf_counter() - t0
        print(f"    Train time: {train_time:.1f}s")

        metrics = evaluate(pipeline, X_test, y_test)
        y_pred = metrics.pop("y_pred")
        metrics["model"] = name
        metrics["train_time_s"] = round(train_time, 2)
        results.append(metrics)

        print(f"    Macro-F1={metrics['macro_f1']:.3f}  "
              f"Weighted-F1={metrics['weighted_f1']:.3f}  "
              f"ROC-AUC={metrics['roc_auc_ovr']:.3f}  "
              f"Latency={metrics['latency_ms']:.2f}ms")

        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_name = name
            best_model = pipeline
            best_y_pred = y_pred

    # Save experiment log
    print("\n4. Saving results …")
    fig_dir = os.path.join(ROOT, "reports", "figures")
    os.makedirs(fig_dir, exist_ok=True)
    reports_dir = os.path.join(ROOT, "reports")
    models_dir = os.path.join(ROOT, "models")
    os.makedirs(models_dir, exist_ok=True)

    result_df = pd.DataFrame(results)
    cols_order = ["model", "macro_f1", "weighted_f1", "precision", "recall",
                  "roc_auc_ovr", "latency_ms", "train_time_s"]
    result_df = result_df[cols_order]
    exp_log_path = os.path.join(reports_dir, "experiment_log.csv")
    result_df.to_csv(exp_log_path, index=False)
    print(f"  [✓] Experiment log → {exp_log_path}")
    print(result_df.to_string(index=False))

    # Confusion matrix for best model
    cm_path = os.path.join(fig_dir, "06_confusion_matrix.png")
    plot_confusion_matrix(y_test, best_y_pred, best_name, cm_path)

    # Error analysis
    print("\n5. Error analysis …")
    errors = error_analysis(df, y_test, best_y_pred, best_model,
                            X_test, test_idx, n=8)
    ea_path = os.path.join(reports_dir, "error_analysis.json")
    with open(ea_path, "w", encoding="utf-8") as f:
        json.dump(errors, f, indent=2)
    print(f"  [✓] Error analysis ({len(errors)} cases) → {ea_path}")

    # Save best model
    model_path = os.path.join(models_dir, "best_model.joblib")
    # Save model + feature metadata
    artifact = {
        "model": best_model,
        "model_name": best_name,
        "feature_columns": feature_cols,
        "tfidf_vectorizer": fe.tfidf,
        "macro_f1": best_f1,
    }
    joblib.dump(artifact, model_path)
    print(f"  [✓] Best model ({best_name}, Macro-F1={best_f1:.3f}) → {model_path}")

    # Classification report
    print(f"\n── Classification Report ({best_name}) ──")
    print(classification_report(y_test, best_y_pred,
                                target_names=["Unsuitable", "Partial", "Suitable"]))
    print("Training complete ✓")


if __name__ == "__main__":
    main()
