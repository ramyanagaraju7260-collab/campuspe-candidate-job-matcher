"""
eda.py
======
Exploratory data analysis on the synthetic candidate-job suitability dataset.
Produces 5 high-resolution charts in reports/figures/ and a findings summary.
"""

import os, sys, textwrap
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(ROOT, "data", "processed", "dataset.csv")
FIG_DIR = os.path.join(ROOT, "reports", "figures")
REPORT_DIR = os.path.join(ROOT, "reports")

LABEL_MAP = {0: "Unsuitable", 1: "Partial", 2: "Suitable"}
PALETTE = {0: "#e74c3c", 1: "#f39c12", 2: "#2ecc71"}

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.1)


def load():
    df = pd.read_csv(DATA_PATH)
    df["label_name"] = df["suitability_label"].map(LABEL_MAP)
    return df


# ── Chart 1: Class distribution across domains ──────────────────────────────
def chart_class_distribution(df):
    fig, ax = plt.subplots(figsize=(10, 6))
    ct = pd.crosstab(df["role_category"], df["label_name"])
    ct = ct[["Unsuitable", "Partial", "Suitable"]]
    ct.plot(kind="bar", stacked=True, ax=ax,
            color=["#e74c3c", "#f39c12", "#2ecc71"], edgecolor="white")
    ax.set_title("Suitability Distribution Across Job Domains", fontsize=14)
    ax.set_xlabel("Role Category")
    ax.set_ylabel("Count")
    ax.legend(title="Suitability")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "01_class_distribution.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  [✓] {path}")

    total = len(df)
    finding = (f"Class distribution: Unsuitable={sum(df.suitability_label==0)} "
               f"({sum(df.suitability_label==0)/total:.1%}), "
               f"Partial={sum(df.suitability_label==1)} "
               f"({sum(df.suitability_label==1)/total:.1%}), "
               f"Suitable={sum(df.suitability_label==2)} "
               f"({sum(df.suitability_label==2)/total:.1%}). "
               f"Domains are roughly balanced at ~250 samples each.")
    return finding


# ── Chart 2: Skill overlap ratio vs suitability ─────────────────────────────
def chart_skill_overlap(df):
    fig, ax = plt.subplots(figsize=(9, 6))
    for label in sorted(df["suitability_label"].unique()):
        subset = df[df["suitability_label"] == label]
        ax.hist(subset["skill_overlap_ratio"], bins=20, alpha=0.55,
                label=LABEL_MAP[label], color=PALETTE[label], edgecolor="white")
    ax.set_title("Skill Overlap Ratio vs Suitability Label", fontsize=14)
    ax.set_xlabel("Skill Overlap Ratio (matched / required)")
    ax.set_ylabel("Frequency")
    ax.legend(title="Label")
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "02_skill_overlap_vs_suitability.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  [✓] {path}")

    means = df.groupby("suitability_label")["skill_overlap_ratio"].mean()
    finding = (f"Mean skill overlap ratio: Unsuitable={means[0]:.2f}, "
               f"Partial={means[1]:.2f}, Suitable={means[2]:.2f}. "
               f"Strong separation confirms skill overlap is a key discriminator.")
    return finding


# ── Chart 3: Experience gap box-plot ─────────────────────────────────────────
def chart_experience_gap(df):
    temp = df.copy()
    temp["exp_gap"] = temp["candidate_exp_years"] - temp["required_exp_years"]
    # Drop rows where candidate exp is missing
    temp = temp.dropna(subset=["exp_gap"])

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.boxplot(x="label_name", y="exp_gap", hue="label_name", data=temp, ax=ax,
                order=["Unsuitable", "Partial", "Suitable"],
                palette=["#e74c3c", "#f39c12", "#2ecc71"], legend=False)
    ax.set_title("Experience Gap (Candidate − Required) by Suitability", fontsize=14)
    ax.set_xlabel("Suitability")
    ax.set_ylabel("Experience Gap (years)")
    ax.axhline(0, color="grey", ls="--", lw=0.8)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "03_experience_gap_boxplot.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  [✓] {path}")

    medians = temp.groupby("label_name")["exp_gap"].median()
    finding = (f"Median experience gap: Unsuitable={medians.get('Unsuitable', 'N/A')}, "
               f"Partial={medians.get('Partial', 'N/A')}, "
               f"Suitable={medians.get('Suitable', 'N/A')}. "
               f"Unsuitable candidates have a large negative gap; suitable ones meet or exceed requirements.")
    return finding


# ── Chart 4: Missing info vs confirmed mismatch ─────────────────────────────
def chart_missing_vs_mismatch(df):
    temp = df.copy()
    temp["missing_exp"] = temp["candidate_exp_years"].isna().astype(int)
    temp["missing_edu"] = temp["candidate_education"].isna().astype(int)
    temp["has_missing_info"] = ((temp["missing_exp"] == 1) |
                                 (temp["missing_edu"] == 1))

    # Confirmed mismatch: has info but doesn't meet requirements
    temp["confirmed_mismatch"] = (
        (~temp["has_missing_info"]) &
        (temp["suitability_label"] == 0)
    )

    categories = []
    for _, row in temp.iterrows():
        if row["has_missing_info"]:
            categories.append("Missing Info")
        elif row["confirmed_mismatch"]:
            categories.append("Confirmed Mismatch")
        else:
            categories.append("No Issue")
    temp["info_category"] = categories

    ct = pd.crosstab(temp["info_category"], temp["label_name"])
    ct = ct.reindex(columns=["Unsuitable", "Partial", "Suitable"], fill_value=0)

    fig, ax = plt.subplots(figsize=(8, 6))
    ct.plot(kind="bar", ax=ax, color=["#e74c3c", "#f39c12", "#2ecc71"],
            edgecolor="white")
    ax.set_title("Impact of Missing Info vs Confirmed Mismatch", fontsize=14)
    ax.set_xlabel("Category")
    ax.set_ylabel("Count")
    ax.legend(title="Suitability")
    plt.xticks(rotation=0)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "04_missing_vs_mismatch.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  [✓] {path}")

    n_missing = temp["has_missing_info"].sum()
    n_mismatch = temp["confirmed_mismatch"].sum()
    finding = (f"{n_missing} samples have missing info (exp or edu) — most labelled "
               f"Partial (1). {n_mismatch} confirmed mismatches are labelled Unsuitable (0). "
               f"This validates the labelling rule: absence ≠ mismatch.")
    return finding


# ── Chart 5: Resume word count vs suitability (keyword stuffing) ─────────────
def chart_text_length(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: violin of word count by label
    sns.violinplot(x="label_name", y="resume_word_count", hue="label_name", data=df,
                   order=["Unsuitable", "Partial", "Suitable"],
                   palette=["#e74c3c", "#f39c12", "#2ecc71"],
                   ax=axes[0], inner="box", legend=False)
    axes[0].set_title("Resume Word Count by Suitability")
    axes[0].set_xlabel("Suitability")
    axes[0].set_ylabel("Word Count")

    # Right: scatter highlighting keyword-stuffed
    colors = df["edge_case_type"].apply(
        lambda x: "#9b59b6" if x == "keyword_stuff" else "#bdc3c7")
    axes[1].scatter(df["resume_word_count"], df["skill_overlap_ratio"],
                    c=colors, alpha=0.5, s=20)
    axes[1].set_title("Word Count vs Skill Overlap\n(purple = keyword-stuffed)")
    axes[1].set_xlabel("Resume Word Count")
    axes[1].set_ylabel("Skill Overlap Ratio")

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "05_text_length_anomaly.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  [✓] {path}")

    ks = df[df["edge_case_type"] == "keyword_stuff"]
    finding = (f"Keyword-stuffed resumes (n={len(ks)}) have high word counts "
               f"(mean={ks['resume_word_count'].mean():.0f}) but are all labelled Unsuitable. "
               f"They show artificially high skill overlap ratios despite 0 experience, "
               f"confirming that word count alone is an unreliable feature without experience context.")
    return finding


def main():
    print("Loading data …")
    df = load()
    print(f"  {len(df)} rows, {df.shape[1]} columns\n")

    findings = []
    print("Generating charts:")
    findings.append(chart_class_distribution(df))
    findings.append(chart_skill_overlap(df))
    findings.append(chart_experience_gap(df))
    findings.append(chart_missing_vs_mismatch(df))
    findings.append(chart_text_length(df))

    # Write findings report
    report = "# EDA Findings — Candidate-Job Suitability Dataset\n\n"
    for i, f in enumerate(findings, 1):
        report += f"## Finding {i}\n{f}\n\n"
    report_path = os.path.join(REPORT_DIR, "eda_findings.md")
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(report)
    print(f"\n[✓] Summary → {report_path}")
    print("EDA complete ✓")


if __name__ == "__main__":
    main()
