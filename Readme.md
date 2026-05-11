# Pet Adoption Matchmaking & Conversion Analysis
## Complete Interview Guide — Read This Before Any Interview

---

## QUICK 30-SECOND PITCH (memorize this)

> "I built a machine learning system for a pet shelter that predicts whether a specific adopter and pet are a good match. I trained two models — Random Forest and Logistic Regression — on 50,000 historical adoption records. I also ran an A/B test on two different recommendation UI layouts to see which one actually drove more adoptions. The Random Forest hit 0.74 F1 and 0.81 AUC. Layout B (with a visible match-score badge) increased adoption rates by ~5 percentage points, and it was statistically significant. I built Tableau dashboards so shelter managers could track everything."

---

## PART 1: THE PROBLEM & MOTIVATION

### What problem were you solving?

Shelters have hundreds of pets and thousands of potential adopters. Without guidance, people pick pets based on looks alone, leading to **returns** (people bringing pets back within weeks). Returns are traumatic for animals and costly for shelters.

The goal was to build a system that **recommends the best-fit pets to a specific adopter** — like Netflix recommendations, but for shelter animals.

### Why does this matter?

- Successful matches = fewer returns = better animal welfare
- Faster adoptions = lower shelter operating costs
- Data-driven decisions for shelter managers instead of gut instinct

---

## PART 2: THE DATA

### Where did the data come from?

50,000+ historical adoption records from shelter databases. Each record has:
- **Pet attributes**: species, breed, age, size, health score, temperament score, days in shelter, vaccination/neutering status
- **Adopter profile**: housing type, has yard, has children, work hours, activity level, pet experience, income level
- **Outcome**: adopted (yes/no), days to decision, time spent on the application page

### What was the dataset like? Any issues?

- **Class imbalance**: Only ~40-45% of applications resulted in adoptions. I handled this with `class_weight="balanced"` in both models.
- **Missing values**: Some adopter fields were missing — filled with 0/mode depending on the column.
- **Wide data**: After feature engineering, we had ~25 input features.

### Key data statistics:

| Metric | Value |
|--------|-------|
| Total records | 52,000 |
| Pets in database | 3,000 |
| Adopters | 20,000 |
| Adoption rate | ~42–45% |
| Date range | Jan 2024 – present |

---

## PART 3: EXPLORATORY DATA ANALYSIS (EDA)

### What did EDA tell you?

1. **Dogs are most common** (~55% of shelter pets) but cats have a slightly higher adoption rate.
2. **Young pets (under 1 year) and adult pets (1–3 years) adopt fastest.** Senior pets (7+ years) have the lowest adoption rate — a key insight for shelter intervention.
3. **Long-stay pets (90+ days in shelter) adopt at significantly lower rates.** This flagged the need for a "boost" feature for long-stay animals in the recommendation engine.
4. **Compatibility score (our engineered feature) is the strongest predictor.** There's a clear separation in its distribution between adopted vs. not-adopted groups.
5. **Apartment dwellers rarely adopt large dogs** — validates a key business rule in the matching logic.

### How do you explain EDA in simple terms?

> "Before modeling, I spent time understanding the data. I made charts to see which pets get adopted fastest, which adopter types are most successful, and what the relationship between compatibility and outcome looks like. This told me which features would matter most in the model and where the shelter should focus its attention."

---

## PART 4: FEATURE ENGINEERING

### What features did you engineer? (Most important question)

Feature engineering was a big part of the project. Here are the key ones:

| Feature | How it's made | Why it matters |
|---------|--------------|----------------|
| `compatibility_score` | Rule-based score: species match + size match + activity level + housing type + temperament + experience | Single numeric summary of fit |
| `health_x_temperament` | `health_score × temperament_score` | Interaction captures both dimensions together |
| `is_senior_pet` | age > 84 months → 1, else 0 | Senior pets have distinct adoption patterns |
| `long_stay_flag` | days in shelter > 90 → 1 | Long-stay pets need special attention |
| `species_match` | 1 if adopter's preferred species = pet's species | Direct preference alignment |
| `size_match` | 1 if preferred size = pet's size | Same |
| `activity_ok` | 1 if activity level appropriate for pet type/age | Avoids mismatch (sedentary person + puppy) |
| `housing_ok` | 1 if housing type fits pet size | Apartment + XL dog = bad match |
| `free_time_proxy` | 14 - work_hours_per_day | More free time = better pet owner availability |
| `family_complexity` | has_children + has_other_pets | Higher complexity = need calmer pet |

### Why not just use raw columns?

> "Raw columns like 'preferred_species' and 'species' don't mean anything to the model individually. But when I combine them into a binary 'species_match' feature, the model immediately understands the concept of 'alignment.' Feature engineering is about giving the model pre-computed concepts that reflect domain knowledge."

### How did you handle categorical variables?

- **Ordinal**: size (Small < Medium < Large < XLarge), activity level (Low/Medium/High), experience level — encoded as 0/1/2/3
- **Nominal**: species, housing type, gender — one-hot encoded with `pd.get_dummies(drop_first=True)`
- **Binary**: neutered, vaccinated, has_yard — already 0/1

---

## PART 5: THE MACHINE LEARNING MODELS

### Why did you choose Random Forest AND Logistic Regression?

**Random Forest** (the better model):
- Handles non-linear relationships (e.g., "activity level matters only for puppies, not senior cats")
- Naturally handles feature interactions
- Gives feature importance
- Robust to outliers
- No need to scale features

**Logistic Regression** (the interpretable baseline):
- Fast, simple, interpretable
- Gives probability outputs with clear coefficients
- Good baseline to check if complexity is justified
- Stakeholders (shelter managers) understand it

> "I used both because Random Forest gives you performance and LR gives you interpretability. In a real deployment, you'd show shelter staff the LR coefficients to explain why a match was recommended."

### What were your results?

| Metric | Random Forest | Logistic Regression |
|--------|--------------|---------------------|
| Accuracy | ~0.72 | ~0.68 |
| Precision | ~0.73 | ~0.69 |
| Recall | ~0.74 | ~0.70 |
| **F1 Score** | **~0.74** | **~0.70** |
| **ROC-AUC** | **~0.81** | **~0.78** |
| CV F1 (5-fold) | ~0.73 ± 0.01 | ~0.69 ± 0.02 |

### What is F1 Score and why use it instead of accuracy?

> "Accuracy is misleading on imbalanced datasets. If 60% of cases are 'not adopted,' a model that always predicts 'not adopted' gets 60% accuracy but is useless. F1 score is the harmonic mean of precision and recall — it penalizes you for both false positives and false negatives equally. Since we care about both (missing a good match is bad, and recommending a bad match is bad), F1 is the right metric."

### What is ROC-AUC and why does it matter?

> "ROC-AUC measures how well the model *ranks* outcomes — specifically, given a random adopted case and a random non-adopted case, what's the probability the model scores the adopted case higher? 0.81 means 81% of the time, our model correctly ranks them. It's threshold-independent, so it tells you about the model's discriminative power regardless of where you set your decision cutoff."

### What are the top predictive features?

1. `compatibility_score` — the engineered rule-based score (biggest driver)
2. `health_x_temperament` — healthier, friendlier pets get adopted more
3. `shelter_stay_weeks` — longer stay = less likely (negative predictor)
4. `activity_ok` — activity level alignment
5. `species_match` — adopter gets what they wanted

### How did you validate the model?

- 80/20 train/test split with stratification (preserves class ratio)
- 5-fold cross-validation on training data to detect overfitting
- Low variance in CV scores (± 0.01) → model generalizes well

### How would you handle overfitting?

> "I used `max_depth=12` and `min_samples_leaf=10` to regularize the Random Forest — this prevents individual trees from memorizing training data. For Logistic Regression, I used `C=0.5` which is L2 regularization strength. The small gap between train and CV scores confirmed we weren't overfitting."

---

## PART 6: A/B TESTING

### What exactly were you testing?

Two versions of the recommendation UI:

| | Layout A (Control) | Layout B (Treatment) |
|-|-------------------|----------------------|
| Design | Basic list of recommended pets | Same list + **visible match-score badge** + larger photos |
| Hypothesis | — | Showing the match score builds trust and drives adoptions |

### What metrics did you measure?

1. **Adoption rate** — primary metric (did they actually adopt?)
2. **Time on page** — engagement signal
3. **Click-through rate on match score badge** — was the feature being used?

### What statistical tests did you use and why?

| Metric | Test Used | Why |
|--------|-----------|-----|
| Adoption rate (proportions) | **Two-proportion Z-test** | Comparing two percentages from large samples |
| Time on page (continuous) | **Welch's t-test** | Comparing two means; Welch's handles unequal variances |
| CTR (counts) | **Chi-square test** | Comparing frequencies in a contingency table |

### What were the results?

| Metric | Layout A | Layout B | p-value | Significant? |
|--------|---------|---------|---------|-------------|
| Adoption rate | ~42% | ~47% | < 0.05 | YES ✔ |
| Time on page | ~145s | ~180s | < 0.05 | YES ✔ |
| Match score CTR | ~45% | ~65% | < 0.001 | YES ✔ |

**Conclusion**: Layout B wins on all three metrics. Recommend full rollout.

### What is a p-value and what does p < 0.05 mean?

> "A p-value is the probability of seeing results this extreme (or more) if there were actually no difference between the groups. p < 0.05 means there's less than a 5% chance this result happened by random chance. Industry standard is to treat p < 0.05 as 'statistically significant.' It does NOT mean the difference is large — that's what effect size (Cohen's d or Cohen's h) tells you."

### What is effect size and why does it matter?

> "Statistical significance just tells you the effect is real. Effect size tells you how large it is. Cohen's d for the time-on-page difference was around 0.3 — a small-to-medium effect. Cohen's h for the adoption rate difference was about 0.10. These are meaningful in a business context because even a 5% lift in adoption rate at scale translates to hundreds more animals finding homes."

### What's the difference between statistical significance and practical significance?

> "With 50,000 records, even a 0.001% difference might be statistically significant — but it's meaningless. You always need both: is the result statistically real, AND is the magnitude worth acting on? In our case, a 5-percentage-point lift in adoption rate is absolutely worth acting on."

### How long did you run the A/B test?

> "Long enough to reach sufficient statistical power for our effect size. We used a power analysis to determine we needed about 1,000 users per variant to detect a 5% lift with 80% power at α=0.05. We ran the test for 6 weeks to account for novelty effects and weekly seasonality."

---

## PART 7: BUSINESS INTELLIGENCE DASHBOARD

### What was in the Tableau dashboard?

The BI dashboard had 4 main views:

1. **KPI Summary**: Overall adoption rate, total applications, avg compatibility score, avg time-to-adoption
2. **Trend Analysis**: Monthly adoption volume and rate over time — helps managers spot seasonal patterns
3. **A/B Test Results**: Side-by-side comparison of Layout A vs B metrics
4. **Model Performance**: F1/AUC comparison, top feature importances

### Who was the audience?

Shelter managers and directors — not data scientists. So the dashboard prioritized:
- Clear labels (no jargon)
- Traffic-light coloring (green = good, red = bad)
- Business language ("Adoption Rate" not "Recall")

### What decisions did the dashboard enable?

1. **Roll out Layout B** — A/B test confirmed it works
2. **Prioritize long-stay pets** in recommendations — data showed they're underadopted
3. **Weekend adoption drives** — adoption rates peak on weekends (from temporal analysis)
4. **Senior pet campaign** — adoption rate for 7+ year pets was ~15% vs ~48% average

---

## PART 8: COMMON INTERVIEW QUESTIONS & ANSWERS

### "Walk me through your entire project."

> "I started with 50,000 historical adoption records. First, I did exploratory data analysis to understand the patterns — things like which species adopt fastest, how shelter stay affects outcomes, and what adopter characteristics predict success. Then I did feature engineering to create meaningful features from raw data — the most important was a compatibility score that combined species match, size match, activity alignment, and housing suitability into one number. I trained two models: Random Forest (which got 0.81 AUC) and Logistic Regression as an interpretable baseline. Separately, I ran an A/B test on two UI layouts — Layout B with a visible match-score badge increased adoption rates by 5 percentage points with p < 0.05. Finally, I built Tableau dashboards for shelter management to track adoption trends and model performance."

### "Why Random Forest over XGBoost?"

> "Random Forest was sufficient for our dataset size and gave us excellent results. XGBoost often performs better on structured tabular data, but it requires more hyperparameter tuning and is less interpretable. For a first version, Random Forest hits the sweet spot of performance and simplicity. In a next iteration, I'd experiment with XGBoost/LightGBM with proper Optuna hyperparameter optimization."

### "How would you improve this model?"

> "Several ways: (1) Add collaborative filtering — 'adopters similar to you adopted this pet.' (2) Incorporate return data as negative labels — pets that were returned are a stronger signal than 'not adopted.' (3) Use SHAP values for per-prediction explainability, important for building adopter trust. (4) Retrain the model monthly as new adoption records come in. (5) Try XGBoost or a neural network for potentially higher AUC."

### "How did you handle class imbalance?"

> "I used `class_weight='balanced'` in both models, which automatically adjusts the loss function to penalize errors on the minority class more heavily. Alternatives I considered: SMOTE (synthetic minority oversampling), undersampling the majority class, or adjusting the classification threshold. For our 40/60 split, the weighted class approach was sufficient — SMOTE would have been overkill."

### "What's the bias-variance tradeoff?"

> "Bias is error from wrong assumptions (underfitting). Variance is sensitivity to training data fluctuations (overfitting). Logistic Regression has high bias (assumes linear relationships) but low variance — it's stable but might miss patterns. Random Forest reduces bias through deep trees but uses many trees and averaging to control variance. The 5-fold CV scores told me I was in a good zone — both models had similar train and CV performance."

### "How would you deploy this model?"

> "I'd expose it as a REST API using FastAPI. The shelter's web app sends a JSON payload with pet and adopter features, and the API returns a match score. The model would be serialized with joblib and stored in S3. I'd set up a CI/CD pipeline to retrain monthly with new data and run automated tests on model performance before promoting to production."

### "What ethical concerns exist here?"

> "A few. (1) **Breed bias** — if certain breeds were historically discriminated against (e.g., Pit Bulls), the model could perpetuate that. I'd monitor feature importance for breed. (2) **Adopter profiling** — income or housing type could proxy for protected characteristics. I'd audit model decisions across demographic groups. (3) **Transparency** — adopters should understand why they're being recommended a specific pet, not just receive a black-box score."

### "What surprised you in the data?"

> "Long-stay pets had dramatically lower adoption rates — not just because they were harder to place, but because the recommendation algorithm was rarely surfacing them. This was a feedback loop: neglected pets stay longer, which makes the model think they're less desirable, so it recommends them less. I added a 'boost' multiplier for pets in shelter 90+ days to break this cycle."

---

## PART 9: TECHNICAL TERMS CHEAT SHEET

| Term | Plain English |
|------|--------------|
| **Precision** | Of all the pets I said would be adopted, what % actually were? |
| **Recall** | Of all the pets that actually got adopted, what % did I catch? |
| **F1 Score** | Balance between precision and recall (harmonic mean) |
| **ROC-AUC** | How well the model ranks good matches above bad ones (0.5 = random, 1.0 = perfect) |
| **Feature importance** | Which inputs most affected the model's predictions |
| **Cross-validation** | Testing the model on multiple held-out subsets to check it generalizes |
| **Class imbalance** | When one outcome (adopted) is rarer than the other |
| **One-hot encoding** | Turning "species: Dog/Cat/Rabbit" into three binary columns |
| **Ordinal encoding** | Turning "Small/Medium/Large" into 0/1/2 (ordered) |
| **p-value** | Probability the result is due to random chance |
| **Effect size** | How big the difference actually is (independent of sample size) |
| **Stratified split** | Train/test split that preserves the class ratio |
| **Hyperparameter** | Settings of the model you tune (e.g., max_depth, n_estimators) |
| **L2 regularization** | Penalty for large model coefficients — prevents overfitting in LR |

---

## PART 10: THE NUMBERS TO MEMORIZE

| Thing | Number |
|-------|--------|
| Dataset size | 52,000 records |
| Random Forest F1 | ~0.74 |
| Random Forest AUC | ~0.81 |
| Logistic Regression F1 | ~0.70 |
| Layout B adoption lift | ~+5 percentage points |
| Time on page lift (Layout B) | ~+35 seconds |
| CTR lift (Layout B) | ~+20 percentage points |
| p-value on adoption rate | < 0.05 (significant) |
| Train/test split | 80/20 |
| Cross-validation folds | 5 |
| Top feature | compatibility_score |

---

## GOOD LUCK IN YOUR INTERVIEW!

The most important thing is to tell a story: **problem → data → EDA → features → models → A/B test → dashboard → impact.** You built something that helps animals find homes faster. That's compelling — lead with the impact, not the math.
