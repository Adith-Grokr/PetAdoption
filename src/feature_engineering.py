"""
Feature engineering pipeline.
Merges the three raw tables, encodes categoricals, derives new features,
and returns a clean feature matrix ready for modelling.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from pathlib import Path


# ── encoding maps ─────────────────────────────────────────────────────────────

SIZE_ORDER       = {"Small": 0, "Medium": 1, "Large": 2, "XLarge": 3}
ACTIVITY_ORDER   = {"Low": 0, "Medium": 1, "High": 2}
EXPERIENCE_ORDER = {"None": 0, "Some": 1, "Experienced": 2}
INCOME_ORDER     = {"Low": 0, "Medium": 1, "High": 2}


def load_raw(data_dir: str = "data") -> tuple[pd.DataFrame, ...]:
    d = Path(data_dir)
    pets     = pd.read_csv(d / "pets.csv")
    adopters = pd.read_csv(d / "adopters.csv")
    records  = pd.read_csv(d / "adoption_records.csv",
                           parse_dates=["application_date"])
    return pets, adopters, records


def merge_tables(pets, adopters, records) -> pd.DataFrame:
    df = records.merge(pets,     on="pet_id",     how="left", suffixes=("", "_pet"))
    df = df.merge(adopters, on="adopter_id", how="left", suffixes=("", "_adopter"))
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # ── derived pet features ──────────────────────────────────────────────────
    out["pet_age_years"]       = (out["age_months"] / 12).round(2)
    out["is_senior_pet"]       = (out["age_months"] > 84).astype(int)
    out["is_young_pet"]        = (out["age_months"] < 12).astype(int)
    out["shelter_stay_weeks"]  = (out["days_in_shelter"] / 7).round(1)
    out["long_stay_flag"]      = (out["days_in_shelter"] > 90).astype(int)
    out["fully_vetted"]        = (out["neutered"] & out["vaccinated"]).astype(int)
    out["health_x_temperament"] = (out["health_score"] * out["temperament_score"]).round(2)

    # ── derived adopter features ──────────────────────────────────────────────
    out["free_time_proxy"]     = 14 - out["work_hours_per_day"]   # higher = more available
    out["family_complexity"]   = out["has_children"] + out["has_other_pets"]

    # ── compatibility / match features ────────────────────────────────────────
    out["species_match"] = (
        (out["preferred_species"] == out["species"]) |
        (out["preferred_species"] == "Any")
    ).astype(int)

    out["size_match"] = (
        (out["preferred_size"] == out["size"]) |
        (out["preferred_size"] == "Any")
    ).astype(int)

    out["activity_ok"] = np.where(
        (out["species"] == "Dog") & (out["age_months"] < 24),
        (out["activity_level"] == "High").astype(int),
        1   # non-puppies are fine with any activity level
    )

    out["housing_ok"] = np.where(
        (out["size"].isin(["Large", "XLarge"])) & (out["species"] == "Dog"),
        ((out["housing_type"] == "House") & (out["has_yard"] == 1)).astype(int),
        1
    )

    # ── ordinal encoding ──────────────────────────────────────────────────────
    out["size_enc"]       = out["size"].map(SIZE_ORDER)
    out["activity_enc"]   = out["activity_level"].map(ACTIVITY_ORDER)
    out["experience_enc"] = out["pet_experience"].map(EXPERIENCE_ORDER)
    out["income_enc"]     = out["income_level"].map(INCOME_ORDER)

    # ── one-hot encoding ──────────────────────────────────────────────────────
    out = pd.get_dummies(out, columns=["species", "housing_type", "gender"], drop_first=True)

    # ── temporal features ─────────────────────────────────────────────────────
    out["application_month"]    = out["application_date"].dt.month
    out["application_dayofweek"] = out["application_date"].dt.dayofweek
    out["is_weekend"]           = out["application_dayofweek"].isin([5, 6]).astype(int)

    return out


FEATURE_COLS = [
    # pet
    "pet_age_years", "is_senior_pet", "is_young_pet",
    "shelter_stay_weeks", "long_stay_flag", "fully_vetted",
    "health_score", "temperament_score", "health_x_temperament",
    "size_enc", "adoption_fee",
    # adopter
    "age", "free_time_proxy", "family_complexity",
    "has_yard", "experience_enc", "activity_enc", "income_enc",
    # match
    "species_match", "size_match", "activity_ok", "housing_ok",
    "compatibility_score",
    # engagement
    "time_on_page_sec", "clicked_match_score",
    # temporal
    "application_month", "is_weekend",
]

TARGET_COL = "adopted"


def get_feature_matrix(df: pd.DataFrame):
    cols = [c for c in FEATURE_COLS if c in df.columns]
    X = df[cols].fillna(0)
    y = df[TARGET_COL]
    return X, y


def scale_features(X_train, X_test):
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)
    return X_train_sc, X_test_sc, scaler


if __name__ == "__main__":
    pets, adopters, records = load_raw()
    merged = merge_tables(pets, adopters, records)
    engineered = engineer_features(merged)
    X, y = get_feature_matrix(engineered)
    print(f"Feature matrix: {X.shape}  |  Target: {y.value_counts().to_dict()}")
