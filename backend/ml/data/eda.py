"""Phase 1.2: Exploratory Data Analysis with saved plots and interpretations."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ml.config import FIGURES_DIR, RESULTS_DIR, TARGET_COL, ensure_dirs
from ml.data.load_data import load_raw_data

sns.set_theme(style="whitegrid", context="notebook")


def _save(fig, name: str) -> str:
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def run_eda(df: pd.DataFrame) -> dict:
    ensure_dirs()
    outputs = []
    class_counts = df[TARGET_COL].value_counts().sort_index()
    total = len(df)
    fraud_rate = class_counts.get(1, 0) / total * 100

    # 1. Class counts
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(["Legitimate (0)", "Fraudulent (1)"], [class_counts.get(0, 0), class_counts.get(1, 0)],
                  color=["#2E86AB", "#C73E1D"])
    ax.set_title("Transaction Class Counts")
    ax.set_ylabel("Count")
    for bar, val in zip(bars, [class_counts.get(0, 0), class_counts.get(1, 0)]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:,}", ha="center", va="bottom", fontsize=9)
    p1 = _save(fig, "01_class_counts.png")
    outputs.append({
        "figure": p1,
        "title": "Class counts",
        "interpretation": (
            f"The dataset contains {class_counts.get(0,0):,} legitimate and {class_counts.get(1,0):,} fraudulent transactions "
            f"({fraud_rate:.3f}% fraud). This severe class imbalance means accuracy alone is misleading; "
            "precision, recall, F1, ROC-AUC, and PR-AUC are required."
        ),
    })

    # 2. Class percentages
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.pie([class_counts.get(0, 0), class_counts.get(1, 0)], labels=["Legitimate", "Fraudulent"],
           autopct="%1.3f%%", colors=["#2E86AB", "#C73E1D"], startangle=90)
    ax.set_title("Class Distribution (%)")
    p2 = _save(fig, "02_class_percentage.png")
    outputs.append({
        "figure": p2,
        "title": "Class percentages",
        "interpretation": (
            f"Fraudulent transactions are only {fraud_rate:.3f}% of the data. Models must be evaluated with imbalance-aware "
            "metrics and trained with leakage-safe imbalance handling (class weights or training-fold resampling)."
        ),
    })

    # 3. Amount distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col, title in [(axes[0], "Amount", "Transaction Amount Distribution"),
                           (axes[1], "Amount", "Transaction Amount Distribution (log1p)")]:
        vals = df[col] if "log" not in title else np.log1p(df[col])
        ax.hist(vals[df[TARGET_COL] == 0], bins=60, alpha=0.6, label="Legitimate", color="#2E86AB", density=True)
        ax.hist(vals[df[TARGET_COL] == 1], bins=60, alpha=0.6, label="Fraudulent", color="#C73E1D", density=True)
        ax.set_title(title)
        ax.set_xlabel("log1p(Amount)" if "log" in title else "Amount")
        ax.set_ylabel("Density")
        ax.legend()
    p3 = _save(fig, "03_amount_distribution.png")
    amt_leg = df.loc[df[TARGET_COL] == 0, "Amount"]
    amt_fraud = df.loc[df[TARGET_COL] == 1, "Amount"]
    outputs.append({
        "figure": p3,
        "title": "Amount distribution",
        "interpretation": (
            f"Amounts are right-skewed (legitimate median={amt_leg.median():.2f}, fraud median={amt_fraud.median():.2f}; "
            f"legitimate mean={amt_leg.mean():.2f}, fraud mean={amt_fraud.mean():.2f}). "
            "A log1p view helps visualize skew. Amount scaling/transformation is evaluated during preprocessing; "
            "no causal claim is made."
        ),
    })

    # 4. Time distribution
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(df.loc[df[TARGET_COL] == 0, "Time"], bins=80, alpha=0.6, label="Legitimate", color="#2E86AB", density=True)
    ax.hist(df.loc[df[TARGET_COL] == 1, "Time"], bins=80, alpha=0.6, label="Fraudulent", color="#C73E1D", density=True)
    ax.set_title("Transaction Time Distribution by Class")
    ax.set_xlabel("Time (seconds since first transaction in dataset)")
    ax.set_ylabel("Density")
    ax.legend()
    p4 = _save(fig, "04_time_distribution.png")
    outputs.append({
        "figure": p4,
        "title": "Time distribution",
        "interpretation": (
            "Time shows the dataset's temporal span and varying transaction density. Because Time is sequential, "
            "split strategy must be documented; this project uses a stratified random split for class-balance stability "
            "and documents the time-aware alternative as a limitation/future improvement."
        ),
    })

    # 5. Selected feature distributions by class
    features = ["V1", "V2", "V3", "V4", "V10", "V14", "V17"]
    features = [f for f in features if f in df.columns]
    fig, axes = plt.subplots(len(features), 1, figsize=(10, 2.6 * len(features)), sharex=False)
    if len(features) == 1:
        axes = [axes]
    for ax, feat in zip(axes, features):
        for cls, label, color in [(0, "Legitimate", "#2E86AB"), (1, "Fraudulent", "#C73E1D")]:
            sample = df.loc[df[TARGET_COL] == cls, feat]
            if len(sample) > 5000:
                sample = sample.sample(5000, random_state=42)
            ax.hist(sample, bins=60, alpha=0.5, label=label, color=color, density=True)
        ax.set_title(f"{feat} distribution by class")
        ax.legend()
    p5 = _save(fig, "05_feature_distributions_by_class.png")
    outputs.append({
        "figure": p5,
        "title": "Selected feature distributions by class",
        "interpretation": (
            "Several anonymized V-features show different distributions for fraudulent vs legitimate transactions "
            "(visible separation in density). These are observed associations in this dataset, not causal explanations."
        ),
    })

    # 6. Correlation heatmap
    corr_cols = [c for c in df.columns if c != TARGET_COL]
    corr = df[corr_cols + [TARGET_COL]].corr()
    fig, ax = plt.subplots(figsize=(14, 10))
    sns.heatmap(corr, cmap="RdBu_r", center=0, ax=ax, square=False, cbar_kws={"shrink": 0.6})
    ax.set_title("Correlation Heatmap (features and Class)")
    p6 = _save(fig, "06_correlation_heatmap.png")
    class_corr = corr[TARGET_COL].drop(TARGET_COL).abs().sort_values(ascending=False).head(5)
    outputs.append({
        "figure": p6,
        "title": "Correlation heatmap",
        "interpretation": (
            "Most V-features have low pairwise correlation due to PCA origin. "
            f"Highest absolute correlations with Class: {', '.join([f'{k}={v:.3f}' for k,v in class_corr.items()])}. "
            "Correlation is not causation and does not capture nonlinear relationships."
        ),
    })

    # 7. Amount by class boxplot (log1p)
    fig, ax = plt.subplots(figsize=(7, 4))
    plot_df = df[["Amount", TARGET_COL]].copy()
    plot_df["log1p_amount"] = np.log1p(plot_df["Amount"])
    sns.boxplot(data=plot_df, x=TARGET_COL, y="log1p_amount", hue=TARGET_COL, palette={0: "#2E86AB", 1: "#C73E1D"}, legend=False, ax=ax)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Legitimate (0)", "Fraudulent (1)"])
    ax.set_title("Log1p(Amount) by Class")
    p7 = _save(fig, "07_amount_boxplot_by_class.png")
    outputs.append({
        "figure": p7,
        "title": "Amount boxplot by class",
        "interpretation": (
            "The log-transformed amount boxplot shows overlap between classes; amount alone is not sufficient for fraud detection. "
            "It may still contribute when combined with other features."
        ),
    })

    report = {
        "figures": outputs,
        "class_counts": {str(k): int(v) for k, v in class_counts.to_dict().items()},
        "fraud_rate_pct": round(fraud_rate, 6),
    }
    out = RESULTS_DIR / "eda_summary.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved EDA summary: {out}")
    for o in outputs:
        print(f" - {o['title']}: {o['figure']}")
    return report


def main() -> dict:
    df = load_raw_data()
    return run_eda(df)


if __name__ == "__main__":
    main()
