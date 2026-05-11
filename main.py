"""
Pet Adoption Matchmaking & Conversion Analysis
===============================================
Run this file to execute the full pipeline end-to-end:
  1. Generate synthetic data  (50,000+ records)
  2. Exploratory Data Analysis
  3. Feature engineering
  4. Train & evaluate ML models (Random Forest, Logistic Regression)
  5. A/B testing analysis
  6. Business intelligence dashboard

Usage:
  python main.py
"""

import sys
from pathlib import Path

# make sure src/ is importable
sys.path.insert(0, str(Path(__file__).parent))


def main():
    print("\n" + "=" * 60)
    print("  PET ADOPTION MATCHMAKING PIPELINE")
    print("=" * 60)

    # ── Step 1: Data generation ───────────────────────────────────────────────
    print("\n[1/5] Generating synthetic data …")
    import data.generate_data as gen
    gen.main()

    # ── Step 2: EDA ───────────────────────────────────────────────────────────
    print("\n[2/5] Running Exploratory Data Analysis …")
    from src.eda import run as run_eda
    run_eda()

    # ── Step 3 & 4: Models ────────────────────────────────────────────────────
    print("\n[3/5] Training ML models …")
    from src.models import run as run_models
    rf, lr, model_results = run_models()

    # ── Step 5: A/B testing ───────────────────────────────────────────────────
    print("\n[4/5] Running A/B test analysis …")
    from src.ab_testing import run as run_ab
    ab_results = run_ab()

    # ── Step 6: Dashboard ─────────────────────────────────────────────────────
    print("\n[5/5] Building BI dashboard …")
    from src.dashboard import run as run_dashboard
    run_dashboard(ab_results=ab_results, model_results=model_results)

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("  All outputs saved to:  outputs/")
    print("=" * 60)
    print("\nGenerated files:")
    for f in sorted(Path("outputs").iterdir()):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
