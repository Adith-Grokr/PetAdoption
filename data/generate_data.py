"""
Generates 50,000+ synthetic pet adoption records that mirror real-world shelter data.
Each record captures pet attributes, adopter profile, and the match outcome.
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

N_PETS      = 3_000
N_ADOPTERS  = 20_000
N_RECORDS   = 52_000   # applications / interactions

# ── helpers ──────────────────────────────────────────────────────────────────

def _clip(arr, lo, hi):
    return np.clip(arr, lo, hi)


# ── 1. PET TABLE ─────────────────────────────────────────────────────────────

def generate_pets(n=N_PETS):
    species_pool = np.random.choice(["Dog", "Cat", "Rabbit"], n,
                                    p=[0.55, 0.38, 0.07])

    breed_map = {
        "Dog":    ["Labrador", "German Shepherd", "Poodle", "Bulldog",
                   "Beagle", "Golden Retriever", "Mixed Breed", "Chihuahua"],
        "Cat":    ["Domestic Shorthair", "Siamese", "Persian",
                   "Maine Coon", "Ragdoll", "Mixed Breed", "Bengal"],
        "Rabbit": ["Holland Lop", "Mini Rex", "Lionhead", "Mixed Breed"],
    }

    breeds = [np.random.choice(breed_map[s]) for s in species_pool]

    age_months = np.where(
        species_pool == "Dog",
        np.random.exponential(36, n),
        np.where(species_pool == "Cat",
                 np.random.exponential(30, n),
                 np.random.exponential(18, n))
    ).astype(int)
    age_months = _clip(age_months, 1, 180)

    size_map = {"Dog": [0.15, 0.30, 0.35, 0.20],
                "Cat": [0.50, 0.40, 0.09, 0.01],
                "Rabbit": [0.60, 0.35, 0.05, 0.00]}
    sizes = [np.random.choice(["Small", "Medium", "Large", "XLarge"],
                               p=size_map[s]) for s in species_pool]

    health_score = _clip(np.random.normal(7.5, 1.5, n), 1, 10).round(1)
    temperament  = _clip(np.random.normal(7.0, 1.8, n), 1, 10).round(1)
    days_in_shelter = _clip(np.random.exponential(45, n), 1, 730).astype(int)

    pets = pd.DataFrame({
        "pet_id":          range(1, n + 1),
        "species":         species_pool,
        "breed":           breeds,
        "age_months":      age_months,
        "size":            sizes,
        "gender":          np.random.choice(["Male", "Female"], n),
        "color":           np.random.choice(["Black", "Brown", "White",
                                             "Gray", "Orange", "Mixed"], n),
        "neutered":        np.random.choice([0, 1], n, p=[0.20, 0.80]),
        "vaccinated":      np.random.choice([0, 1], n, p=[0.15, 0.85]),
        "health_score":    health_score,
        "temperament_score": temperament,
        "days_in_shelter": days_in_shelter,
        "adoption_fee":    np.where(species_pool == "Dog",
                                    np.random.randint(50, 250, n),
                                    np.random.randint(30, 150, n)),
    })
    return pets


# ── 2. ADOPTER TABLE ─────────────────────────────────────────────────────────

def generate_adopters(n=N_ADOPTERS):
    adopters = pd.DataFrame({
        "adopter_id":        range(1, n + 1),
        "age":               _clip(np.random.normal(35, 12, n), 18, 80).astype(int),
        "housing_type":      np.random.choice(["House", "Apartment", "Condo", "Townhouse"],
                                               n, p=[0.45, 0.35, 0.12, 0.08]),
        "has_yard":          np.random.choice([0, 1], n, p=[0.40, 0.60]),
        "has_children":      np.random.choice([0, 1], n, p=[0.55, 0.45]),
        "num_children":      np.random.randint(0, 4, n),
        "has_other_pets":    np.random.choice([0, 1], n, p=[0.60, 0.40]),
        "pet_experience":    np.random.choice(["None", "Some", "Experienced"],
                                               n, p=[0.25, 0.40, 0.35]),
        "activity_level":    np.random.choice(["Low", "Medium", "High"],
                                               n, p=[0.30, 0.45, 0.25]),
        "work_hours_per_day": np.random.randint(0, 14, n),
        "preferred_species": np.random.choice(["Dog", "Cat", "Rabbit", "Any"],
                                               n, p=[0.40, 0.30, 0.05, 0.25]),
        "preferred_size":    np.random.choice(["Small", "Medium", "Large", "Any"],
                                               n, p=[0.25, 0.35, 0.20, 0.20]),
        "income_level":      np.random.choice(["Low", "Medium", "High"],
                                               n, p=[0.25, 0.50, 0.25]),
    })
    return adopters


# ── 3. COMPUTE COMPATIBILITY SCORE ───────────────────────────────────────────

def compute_compatibility(pets_row, adopters_row):
    score = 0.0

    # species preference match
    if (adopters_row["preferred_species"] == "Any" or
            adopters_row["preferred_species"] == pets_row["species"]):
        score += 2.0

    # size preference match
    if (adopters_row["preferred_size"] == "Any" or
            adopters_row["preferred_size"] == pets_row["size"]):
        score += 1.5

    # activity level vs dog energy (young dogs need active owners)
    if pets_row["species"] == "Dog" and pets_row["age_months"] < 24:
        if adopters_row["activity_level"] == "High":
            score += 1.5
        elif adopters_row["activity_level"] == "Medium":
            score += 0.5
        else:
            score -= 1.0

    # housing vs large dog
    if pets_row["size"] in ["Large", "XLarge"] and pets_row["species"] == "Dog":
        if adopters_row["housing_type"] == "House" and adopters_row["has_yard"]:
            score += 1.5
        elif adopters_row["housing_type"] == "Apartment":
            score -= 1.0

    # experience level
    exp_map = {"None": 0, "Some": 1, "Experienced": 2}
    score += exp_map[adopters_row["pet_experience"]] * 0.5

    # health / temperament bonus
    score += (pets_row["health_score"] - 5) * 0.2
    score += (pets_row["temperament_score"] - 5) * 0.3

    # children safety flag
    if adopters_row["has_children"] and pets_row["temperament_score"] < 5:
        score -= 1.5

    return score


# ── 4. INTERACTION / APPLICATION TABLE ───────────────────────────────────────

def generate_records(pets, adopters, n=N_RECORDS):
    pet_ids     = np.random.choice(pets["pet_id"].values, n)
    adopter_ids = np.random.choice(adopters["adopter_id"].values, n)

    ui_layouts       = np.random.choice(["A", "B"], n, p=[0.50, 0.50])
    application_date = pd.date_range("2024-01-01", periods=n, freq="2h")

    # merge pet and adopter rows for vectorised compat score
    p_df = pets.set_index("pet_id").loc[pet_ids].reset_index(drop=True)
    a_df = adopters.set_index("adopter_id").loc[adopter_ids].reset_index(drop=True)

    compat_scores = np.array([
        compute_compatibility(p_df.iloc[i], a_df.iloc[i])
        for i in range(n)
    ])
    compat_scores = _clip(compat_scores, -5, 10)

    # Layout B gives slightly higher engagement (the A/B test signal)
    layout_boost = np.where(ui_layouts == "B", 0.4, 0.0)

    # logistic adoption probability
    log_odds = -1.0 + 0.35 * compat_scores + layout_boost
    prob     = 1 / (1 + np.exp(-log_odds))
    prob    += np.random.normal(0, 0.04, n)
    prob     = _clip(prob, 0.01, 0.99)

    adopted = (np.random.uniform(0, 1, n) < prob).astype(int)

    # engagement signals (Layout B keeps users ~12 s longer)
    time_on_page = np.where(
        ui_layouts == "B",
        _clip(np.random.normal(180, 60, n), 30, 600),
        _clip(np.random.normal(145, 55, n), 30, 600),
    ).astype(int)

    clicked_match_score = np.where(
        ui_layouts == "B",
        np.random.choice([0, 1], n, p=[0.35, 0.65]),
        np.random.choice([0, 1], n, p=[0.55, 0.45]),
    )

    days_to_decision = np.where(
        adopted == 1,
        _clip(np.random.exponential(7, n), 1, 60),
        _clip(np.random.exponential(14, n), 1, 90),
    ).astype(int)

    records = pd.DataFrame({
        "record_id":          range(1, n + 1),
        "pet_id":             pet_ids,
        "adopter_id":         adopter_ids,
        "application_date":   application_date,
        "ui_layout":          ui_layouts,
        "compatibility_score": compat_scores.round(3),
        "time_on_page_sec":   time_on_page,
        "clicked_match_score": clicked_match_score,
        "days_to_decision":   days_to_decision,
        "adopted":            adopted,
    })
    return records


# ── 5. SAVE TO CSV ────────────────────────────────────────────────────────────

def main():
    out = Path(__file__).parent
    pets     = generate_pets()
    adopters = generate_adopters()
    records  = generate_records(pets, adopters)

    pets.to_csv(out / "pets.csv", index=False)
    adopters.to_csv(out / "adopters.csv", index=False)
    records.to_csv(out / "adoption_records.csv", index=False)

    print(f"Pets:     {len(pets):,} rows  → pets.csv")
    print(f"Adopters: {len(adopters):,} rows  → adopters.csv")
    print(f"Records:  {len(records):,} rows  → adoption_records.csv")
    print(f"Overall adoption rate: {records['adopted'].mean():.1%}")


if __name__ == "__main__":
    main()
