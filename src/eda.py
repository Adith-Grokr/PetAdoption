"""
Exploratory Data Analysis
=========================
Generates key charts used for understanding the dataset before modelling.

Outputs (all in outputs/):
  eda_species_distribution.png
  eda_adoption_by_species.png
  eda_age_vs_adoption.png
  eda_shelter_stay.png
  eda_correlation_heatmap.png
  eda_compatibility_vs_outcome.png
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.feature_engineering import load_raw, merge_tables, engineer_features, get_feature_matrix

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)


def run():
    pets, adopters, records = load_raw()
    df = engineer_features(merge_tables(pets, adopters, records))

    print("Running EDA …")

    # ── 1. Species distribution ───────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    species_counts = pets["species"].value_counts()
    axes[0].pie(species_counts, labels=species_counts.index,
                autopct="%1.1f%%", startangle=140,
                colors=["#42A5F5", "#EF5350", "#66BB6A"])
    axes[0].set_title("Pet Species in Shelter", fontweight="bold")

    rec_merged = records.merge(pets[["pet_id", "species"]], on="pet_id")
    spec_rates = rec_merged.groupby("species")["adopted"].mean().sort_values()
    spec_rates.plot(kind="barh", ax=axes[1],
                    color=["#66BB6A", "#EF5350", "#42A5F5"])
    for i, v in enumerate(spec_rates):
        axes[1].text(v + 0.002, i, f"{v:.2%}", va="center", fontsize=10)
    axes[1].set_xlabel("Adoption Rate")
    axes[1].set_title("Adoption Rate by Species", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT / "eda_species_distribution.png", dpi=150)
    plt.close()
    print("  Saved eda_species_distribution.png")

    # ── 2. Age distribution vs adoption outcome ────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for outcome, label, color in [(1, "Adopted", "#4CAF50"), (0, "Not Adopted", "#F44336")]:
        subset = df[df["adopted"] == outcome]["pet_age_years"]
        axes[0].hist(subset, bins=30, alpha=0.6, label=label, color=color, edgecolor="white")
    axes[0].set_xlabel("Pet Age (years)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Pet Age Distribution by Outcome", fontweight="bold")
    axes[0].legend()

    age_bins = pd.cut(df["pet_age_years"], bins=[0, 1, 3, 7, 15], labels=["Puppy/Kitten", "Young", "Adult", "Senior"])
    age_rate = df.groupby(age_bins)["adopted"].mean()
    age_rate.plot(kind="bar", ax=axes[1], color=["#FFEB3B", "#8BC34A", "#2196F3", "#9E9E9E"],
                  edgecolor="white", rot=0)
    for i, v in enumerate(age_rate):
        axes[1].text(i, v + 0.005, f"{v:.2%}", ha="center", fontsize=10)
    axes[1].set_xlabel("Age Group")
    axes[1].set_ylabel("Adoption Rate")
    axes[1].set_title("Adoption Rate by Age Group", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT / "eda_age_vs_adoption.png", dpi=150)
    plt.close()
    print("  Saved eda_age_vs_adoption.png")

    # ── 3. Shelter stay vs adoption ────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for outcome, label, color in [(1, "Adopted", "#4CAF50"), (0, "Not Adopted", "#F44336")]:
        subset = df[df["adopted"] == outcome]["shelter_stay_weeks"]
        axes[0].hist(subset.clip(0, 52), bins=26, alpha=0.6,
                     label=label, color=color, edgecolor="white")
    axes[0].set_xlabel("Weeks in Shelter")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Shelter Stay by Outcome", fontweight="bold")
    axes[0].legend()

    stay_rate = df.groupby(df["long_stay_flag"].map({0: "< 90 days", 1: "≥ 90 days"}))["adopted"].mean()
    stay_rate.plot(kind="bar", ax=axes[1], color=["#29B6F6", "#EF5350"],
                   edgecolor="white", rot=0)
    for i, v in enumerate(stay_rate):
        axes[1].text(i, v + 0.003, f"{v:.2%}", ha="center", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Adoption Rate")
    axes[1].set_title("Long-Stay Pets vs Short-Stay Pets", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT / "eda_shelter_stay.png", dpi=150)
    plt.close()
    print("  Saved eda_shelter_stay.png")

    # ── 4. Compatibility score vs outcome ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    for outcome, label, color in [(1, "Adopted", "#4CAF50"), (0, "Not Adopted", "#F44336")]:
        subset = df[df["adopted"] == outcome]["compatibility_score"]
        ax.hist(subset, bins=40, alpha=0.65, label=label, color=color, edgecolor="white", density=True)
    ax.set_xlabel("Compatibility Score")
    ax.set_ylabel("Density")
    ax.set_title("Compatibility Score Distribution by Outcome", fontweight="bold", fontsize=13)
    ax.legend()
    ax.axvline(df[df["adopted"] == 1]["compatibility_score"].mean(),
               color="#2E7D32", linestyle="--", lw=2, label="Adopted mean")
    ax.axvline(df[df["adopted"] == 0]["compatibility_score"].mean(),
               color="#B71C1C", linestyle="--", lw=2, label="Not adopted mean")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT / "eda_compatibility_vs_outcome.png", dpi=150)
    plt.close()
    print("  Saved eda_compatibility_vs_outcome.png")

    # ── 5. Correlation heatmap (numeric features) ─────────────────────────────
    X, y = get_feature_matrix(df)
    numeric_df = X.copy()
    numeric_df["adopted"] = y.values
    corr = numeric_df.corr()[["adopted"]].drop("adopted").sort_values("adopted", ascending=False)

    fig, ax = plt.subplots(figsize=(5, 9))
    sns.heatmap(corr, annot=True, fmt=".3f", cmap="RdYlGn",
                center=0, linewidths=0.5, ax=ax,
                vmin=-0.5, vmax=0.5)
    ax.set_title("Feature Correlation with\nAdoption Outcome", fontweight="bold", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUT / "eda_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved eda_correlation_heatmap.png")

    print("EDA complete.")


if __name__ == "__main__":
    run()
