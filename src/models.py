"""
Trains and evaluates Random Forest and Logistic Regression models
for predicting successful pet-adopter matches.

Outputs:
  - outputs/model_comparison.png   – side-by-side metric bars
  - outputs/roc_curves.png         – ROC curves for both models
  - outputs/feature_importance.png – top-20 RF feature importances
  - outputs/confusion_matrices.png – confusion matrices
  - outputs/model_report.txt       – text summary
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
)

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.feature_engineering import (
    load_raw, merge_tables, engineer_features,
    get_feature_matrix, scale_features, FEATURE_COLS,
)

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
COLORS = {"Random Forest": "#2196F3", "Logistic Regression": "#FF5722"}


# ── train / evaluate ──────────────────────────────────────────────────────────

def evaluate(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "model":     name,
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall":    recall_score(y_test, y_pred),
        "f1":        f1_score(y_test, y_pred),
        "roc_auc":   roc_auc_score(y_test, y_prob),
        "y_pred":    y_pred,
        "y_prob":    y_prob,
    }


def train_models(X_train_sc, X_train, y_train):
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    lr = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        C=0.5,
        random_state=42,
    )

    rf.fit(X_train, y_train)       # RF uses raw features (handles scale itself)
    lr.fit(X_train_sc, y_train)    # LR uses scaled features

    return rf, lr


# ── plots ─────────────────────────────────────────────────────────────────────

def plot_model_comparison(results):
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels  = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
    x       = np.arange(len(metrics))
    width   = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (name, color) in enumerate(COLORS.items()):
        vals = [results[name][m] for m in metrics]
        bars = ax.bar(x + i * width, vals, width, label=name,
                      color=color, alpha=0.85, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT / "model_comparison.png", dpi=150)
    plt.close()
    print("  Saved model_comparison.png")


def plot_roc_curves(results, y_test):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random baseline")
    for name, color in COLORS.items():
        fpr, tpr, _ = roc_curve(y_test, results[name]["y_prob"])
        auc = results[name]["roc_auc"]
        ax.plot(fpr, tpr, color=color, lw=2.2,
                label=f"{name}  (AUC = {auc:.4f})")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(OUT / "roc_curves.png", dpi=150)
    plt.close()
    print("  Saved roc_curves.png")


def plot_feature_importance(rf, feature_names):
    importances = pd.Series(rf.feature_importances_, index=feature_names)
    top20 = importances.nlargest(20).sort_values()

    fig, ax = plt.subplots(figsize=(9, 7))
    bars = ax.barh(top20.index, top20.values, color="#2196F3", alpha=0.85)
    ax.set_xlabel("Importance (Mean Decrease in Impurity)")
    ax.set_title("Top 20 Feature Importances — Random Forest",
                 fontsize=13, fontweight="bold")
    for bar, v in zip(bars, top20.values):
        ax.text(v + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{v:.4f}", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "feature_importance.png", dpi=150)
    plt.close()
    print("  Saved feature_importance.png")


def plot_confusion_matrices(results, y_test):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (name, color) in zip(axes, COLORS.items()):
        cm = confusion_matrix(y_test, results[name]["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Not Adopted", "Adopted"],
                    yticklabels=["Not Adopted", "Adopted"],
                    linewidths=0.5)
        ax.set_title(f"{name}", fontsize=12, fontweight="bold")
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")
    plt.suptitle("Confusion Matrices", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(OUT / "confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved confusion_matrices.png")


def save_text_report(results, cv_scores, y_test):
    lines = []
    lines.append("=" * 60)
    lines.append("  PET ADOPTION MATCHMAKING — MODEL REPORT")
    lines.append("=" * 60)
    for name in COLORS:
        r = results[name]
        lines.append(f"\n{'─'*40}")
        lines.append(f"  {name}")
        lines.append(f"{'─'*40}")
        lines.append(f"  Accuracy  : {r['accuracy']:.4f}")
        lines.append(f"  Precision : {r['precision']:.4f}")
        lines.append(f"  Recall    : {r['recall']:.4f}")
        lines.append(f"  F1 Score  : {r['f1']:.4f}")
        lines.append(f"  ROC-AUC   : {r['roc_auc']:.4f}")
        if name in cv_scores:
            cv = cv_scores[name]
            lines.append(f"  CV F1 (5-fold): {cv.mean():.4f} ± {cv.std():.4f}")
        lines.append("")
        lines.append(classification_report(y_test, r["y_pred"],
                                           target_names=["Not Adopted", "Adopted"]))
    (OUT / "model_report.txt").write_text("\n".join(lines))
    print("  Saved model_report.txt")


# ── main ──────────────────────────────────────────────────────────────────────

def run():
    print("Loading data …")
    pets, adopters, records = load_raw()
    df = engineer_features(merge_tables(pets, adopters, records))
    X, y = get_feature_matrix(df)
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train_sc, X_test_sc, _ = scale_features(X_train, X_test)

    print("Training models …")
    rf, lr = train_models(X_train_sc, X_train, y_train)

    print("Evaluating …")
    results = {
        "Random Forest":       evaluate("Random Forest",       rf, X_test,    y_test),
        "Logistic Regression": evaluate("Logistic Regression", lr, X_test_sc, y_test),
    }

    # 5-fold cross-validation on F1
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = {
        "Random Forest":       cross_val_score(rf, X_train, y_train, cv=skf, scoring="f1"),
        "Logistic Regression": cross_val_score(lr, X_train_sc, y_train, cv=skf, scoring="f1"),
    }

    print("Generating plots …")
    plot_model_comparison(results)
    plot_roc_curves(results, y_test)
    plot_feature_importance(rf, feature_names)
    plot_confusion_matrices(results, y_test)
    save_text_report(results, cv_scores, y_test)

    for name, r in results.items():
        print(f"\n{name}: F1={r['f1']:.4f}  AUC={r['roc_auc']:.4f}")

    return rf, lr, results


if __name__ == "__main__":
    run()
