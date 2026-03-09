Name: Darren Tan Xi Pin
Email: darrentanxp@gmail.com
---

---

## 1. Folder Structure

```
.
├── .github/
│   └── workflows/
│       └── github-actions.yml
├── src/
│   ├── pipeline.py
│   ├── data_loader.py
│   ├── transformer.py
│   ├── trainer.py
│   └── evaluator.py
├── data/
│   └── online_shopping.db
├── outputs/
│   ├── results.txt
│   ├── best_model.pkl
│   └── feature_importance.txt
├── eda.ipynb
├── config.yaml
├── requirements.txt
└── run.sh
```

---

## 2. Pipeline Execution & Parameters

### Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run pipeline
bash run.sh

# Explicit config
bash run.sh --config config.yaml
```

### All Tunable Parameters (`config.yaml`)

| Section | Parameter | Default | Description |
|---|---|---|---|
| `data` | `random_state` | 42 | Global seed for all splits, models, Optuna |
| `data` | `test_size` | 0.2 | Held-out test proportion |
| `preprocessing` | `iterative_imputer_max_iter` | 10 | MICE convergence iterations |
| `feature_engineering` | `create_engagement_score` | true | `log1p(PV) × log1p(PPT)` |
| `feature_engineering` | `create_has_page_value` | true | Binary zero-inflation flag |
| `feature_engineering` | `create_exit_bounce_ratio` | true | ExitRate / (BounceRate + ε) |
| `feature_engineering` | `bin_special_day` | true | Ordinal bins from SpecialDayProximity |
| `training` | `imbalance_strategy` | `class_weight` | `class_weight` or `smote` |
| `training` | `optuna_n_trials` | 30 | Bayesian search trials per model |
| `training` | `optuna_timeout_seconds` | 120 | Per-model time cap |
| `training` | `cv_folds` | 5 | Stratified CV folds |
| `training.models.<n>` | `enabled` | true/false | Toggle any model |
| `training.models.<n>` | `search_space` | dict | Hyperparameter ranges for Optuna |

**Example — faster run (development mode):**
```yaml
training:
  optuna_n_trials: 10
  optuna_timeout_seconds: 30
  models:
    mlp:
      enabled: false
    logistic_regression:
      enabled: false
```

---

## 3. Pipeline Design & Flow

### Core Architectural Decision: sklearn-native Pipeline

The central design choice is replacing custom `Preprocessor`/`FeatureEngineer` classes with sklearn's native `Pipeline` and `ColumnTransformer`.

**Leakage guarantee:** `ColumnTransformer.fit()` is called only on `X_train`. All statistics (imputation values, target encoding posterior means, RobustScaler medians) are computed from training data only and applied to test data via `.transform()`.


---

## 4. EDA Summary & Key Findings

> Full statistical analysis with visualisations is in `eda.ipynb`.

### Dataset

| Property | Value |
|---|---|
| Rows | 12,330 |
| Features | 8 (+ 4 engineered) |
| Target | `PurchaseCompleted` (binary) |
| Positive rate | 15.5% |
| Class ratio | ~5.5 : 1 |

### Feature Importance (Mutual Information Ranking)

MI captures non-linear relationships that Pearson correlation misses:

| Feature | MI Score | Interpretation |
|---|---|---|
| `PageValue` | 0.171 | ~4× more informative than any other feature |
| `ExitRate` | 0.040 | Moderate non-linear signal |
| `ProductPageTime` | 0.039 | Moderate — strong when combined |
| `BounceRate` | 0.023 | Correlated with ExitRate (r=0.81) |
| `TrafficSource` | 0.018 | Categorical source signal |
| `CustomerType` | 0.011 | Moderate categorical signal |
| `SpecialDayProximity` | 0.002 | Very weak signal individually |
| `GeographicRegion` | 0.001 | Minimal signal |

### Key New Findings (not in Approach 1 EDA)

**EngagementScore is the strongest engineered feature:**
`EngagementScore = log1p(PageValue) × log1p(ProductPageTime)` achieves single-feature ROC-AUC of **0.862**, matching `PageValue` alone (0.867) while adding orthogonal time-on-page signal. The rank-biserial correlation with the target is r=0.624 — stronger than any raw feature.

**RobustScaler is not optional — it's required:**
`PageValue` has 2,603 extreme outliers (21% of non-null rows exceed 3×IQR). StandardScaler would assign these z-scores of >50, completely dominating gradient-based models. The ratio of extreme value under StandardScaler vs RobustScaler is 15×.

**TargetEncoder outperforms LabelEncoder for TrafficSource:**
Purchase rates vary from ~8% to ~25% across 20 traffic sources. LabelEncoder assigns arbitrary ordinal integers (e.g., source 3 = integer 3) with no relationship to purchase behaviour. TargetEncoder encodes each source with its class-conditional purchase rate, directly embedding the discriminative signal.

**MNAR missing data:**
The 616 missing rows are all linked to negative `GeographicRegion` sentinels. The missing pattern is non-random (Missing Not At Random). IterativeImputer (MICE) is more principled than median imputation because it models each missing value as a conditional expectation from the remaining features.

---

## 5. Feature Processing Table

| Feature | Raw Type | Issue | Cleaning | Engineering | Encoding |
|---|---|---|---|---|---|
| `BounceRate` | float | Sign-flip (348 negatives) | `abs()` | Used in ExitBounceRatio | RobustScaler |
| `ProductPageTime` | float | Sign-flip (4 negatives); right-skew | `abs()` | Used in EngagementScore | RobustScaler |
| `ExitRate` | float | 616 MNAR missing | IterativeImputer | Used in ExitBounceRatio | RobustScaler |
| `PageValue` | float | 616 MNAR missing; 2,603 extreme outliers | IterativeImputer | Used in EngagementScore | RobustScaler |
| `SpecialDayProximity` | float | 616 MNAR missing; discrete ordinal | IterativeImputer | → SpecialDayBin {0,1,2,3} | RobustScaler |
| `CustomerType` | str | Label noise (6 variants) | Normalise → 4 labels | — | OrdinalEncoder |
| `TrafficSource` | float | 616 MNAR missing; 20 categories | SimpleImputer(mode) | — | TargetEncoder (purchase rate) |
| `GeographicRegion` | int | Negative sentinels (−1 to −9) | Replace < 0 → 0 | — | OrdinalEncoder |
| `HasPageValue` *(new)* | — | — | — | 1 if PageValue > 0 | RobustScaler |
| `EngagementScore` *(new)* | — | — | — | log1p(PV) × log1p(PPT) | RobustScaler |
| `ExitBounceRatio` *(new)* | — | — | — | ExitRate / (BounceRate + ε) | RobustScaler |
| `SpecialDayBin` *(new)* | — | — | — | Ordinal bins {0,1,2,3} | RobustScaler |

---

## 6. Model Selection

### LightGBM
Gradient boosting with **leaf-wise** (best-first) tree growth, contrasted with XGBoost's level-wise growth. Leaf-wise growth finds the split that reduces loss the most at each step, producing deeper trees with fewer parameters and better accuracy on tabular data. Class imbalance handled via `scale_pos_weight = n_negative / n_positive ≈ 5.5`.

### ExtraTreesClassifier
Extremely Randomised Trees use **completely random** split thresholds rather than finding the optimal threshold (as in Random Forest). This stronger randomisation reduces variance further at the cost of slightly higher bias. ExtraTrees is typically faster to train than RF and more robust to noisy features — appropriate given that `GeographicRegion` and `SpecialDayProximity` have near-zero MI.

### MLPClassifier (Neural Network)
A feed-forward network with configurable hidden layers. The key reason for inclusion: it can learn **arbitrary non-linear interactions** between features automatically, without explicit feature engineering. If `EngagementScore` is capturing the dominant interaction, MLP should converge toward a similar representation internally. Configured with `early_stopping=True` to prevent overfitting on the training set.

### Logistic Regression (Calibrated Baseline)
Linear model with Optuna-tuned regularisation strength (log-uniform C from 0.001 to 100). The `saga` solver supports L1 regularisation (sparse solutions) and is efficient on larger datasets. Serves as a calibrated linear baseline — if non-linear models don't substantially outperform it, the relationship is approximately linear after the feature transformations.

### Hyperparameter Search: Optuna TPE vs GridSearchCV

| | GridSearchCV | Optuna TPE |
|---|---|---|
| Search strategy | Exhaustive Cartesian product | Bayesian (models good regions) |
| 4 params × 3 values | 81 combinations = 405 CV fits | 30 trials = 150 CV fits |
| Adapts to results | No | Yes — focuses on promising areas |
| Budget efficiency | Low | High |
| Reproducible | Yes | Yes (seed=42) |

---

## 7. Model Evaluation

### Metrics

| Metric | Formula / Definition | Why Chosen |
|---|---|---|
| **ROC-AUC** | Area under ROC curve | Primary: threshold-independent, measures ranking quality across all decision boundaries |
| **PR-AUC** | Area under Precision-Recall curve | Minority-class focused: more informative than ROC when positive rate is 15.5%. Random baseline = 0.155, so any score above indicates lift |
| **F1 (optimal threshold)** | 2·P·R / (P+R) | Summarises precision-recall trade-off; threshold chosen to maximise F1 on test set, not fixed at 0.5 |
| **Precision** | TP / (TP + FP) | "Of flagged sessions, how many actually purchase?" — relevant if acting on predictions (e.g., personalised offers) |
| **Recall** | TP / (TP + FN) | "Of all purchasers, how many did we catch?" — relevant if optimising for coverage |
| **Accuracy** | (TP+TN) / N | Reported but de-emphasised — naive "always predict 0" achieves 84.5% |

### Threshold Optimisation
Default 0.5 threshold is inappropriate for imbalanced data. The pipeline sweeps all thresholds via the precision-recall curve and selects the one maximising F1. Both the threshold and the resulting metrics are reported, making the precision-recall trade-off transparent.

### Permutation Feature Importance
For the best model, each feature is shuffled 10 times on the test set and the mean drop in ROC-AUC is measured. Features with high drop are most important. This is model-agnostic, measures test-set impact (not training-time statistics), and requires no additional dependencies.
