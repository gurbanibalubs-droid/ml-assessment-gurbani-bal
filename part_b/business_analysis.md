# Part B: Business Case Analysis
## Scenario: Promotion Effectiveness at a Fashion Retail Chain

---

## B1. Problem Formulation — 8 marks

### (a) Machine Learning Problem Formulation (3 marks)

**Target Variable:** `items_sold` (sales volume / number of items sold per store per month)

**Candidate Input Features:**
- Store attributes: `store_size`, `location_type`, `store_id`
- Temporal features: `month`, `year`, `day_of_week`, `is_month_end`, `is_weekend`, `is_festival`
- Promotion attributes: `promotion_type` (Flat Discount, BOGO, Free Gift, Category-Specific Offer, Loyalty Points Bonus)
- Market context: `competition_density` (local competitive pressure)
- Customer demographics (if available): average age bracket, income level of catchment area

**Type of ML Problem:** This is a **supervised regression problem**. The target variable (`items_sold`) is a continuous numerical outcome. The goal is to learn a mapping from store and context features to the expected sales volume under a given promotion. Once trained, the model can rank the five promotion types for each store-month combination and recommend the one predicted to maximise items sold.

**Justification:** Since we have labelled historical records (each row contains the actual items_sold for a specific promotion deployed at a specific store), supervised learning is appropriate. Regression is chosen over classification because the target is a continuous quantity, not a discrete category. If the objective were simply "did this promotion succeed or not?" a binary classifier would suffice, but maximising a continuous quantity requires regression.

---

### (b) Why Items Sold is a Better Target than Revenue (3 marks)

**Explanation:** Total sales revenue is the product of items sold × price. Promotions like BOGO or Flat Discount directly reduce the selling price, which mechanically depresses revenue even if the store sells far more units. A model trained to predict revenue would conflate the price-reduction effect of a promotion with its ability to drive actual footfall and purchase behaviour.

**Items sold (sales volume)** captures true promotional lift — the degree to which a promotion induces additional purchases, irrespective of the margin sacrifice. A promotion that drives 40% more units but at a 20% lower price may appear worse by revenue yet be far superior for inventory turnover, customer acquisition, and long-term loyalty.

**Broader Principle — Target Variable Selection:** In real-world ML projects, the choice of target variable must align with the true business objective, not the most conveniently available metric. When an input feature (promotion type, price) has a direct mathematical relationship with the outcome metric (revenue = price × volume), including that feature introduces a leakage-like confound. Decoupling the target (volume) from the feature (promotion/price) gives the model a cleaner signal to learn from. This is an instance of the broader principle: **select targets that reflect independent business outcomes, not derived aggregations of your own features**.

---

### (c) Alternative to a Single Global Model (2 marks)

**Problem with a Single Global Model:** A single global model trained across all 50 stores assumes that the relationship between promotion type and sales is uniform across locations. In practice, urban stores respond differently to BOGO deals than rural stores, and semi-urban stores may be more price-sensitive than loyalty-driven. Pooling all stores together averages out these structural differences, resulting in poor predictions for stores at the extremes.

**Proposed Alternative: Stratified or Hierarchical Modelling**

Two viable strategies:

1. **Location-Type Stratified Models:** Train a separate model for each location type (urban, semi-urban, rural). Each model learns promotion effectiveness specific to its customer demographic and competitive context. This is simple to implement and interpretable.

2. **Mixed-Effects / Hierarchical Model:** Train a single model but include store-level fixed effects (store ID embeddings) and interaction features (`promotion_type × location_type`, `promotion_type × store_size`). This allows the model to learn global patterns while adapting its recommendations to each store's specific context — balancing data efficiency with localisation. This approach is preferred when individual store datasets are small, as it enables sharing of statistical strength across stores.

---

## B2. Data and EDA Strategy — 10 marks

### (a) Joining Tables and Defining the Modelling Grain (4 marks)

**Table Join Strategy:**

The four source tables should be joined as follows:

| Join | Key(s) | Purpose |
|------|--------|---------|
| `transactions` ← `store_attributes` | `store_id` | Enrich each transaction with store size, location type |
| `transactions` ← `promotion_details` | `promotion_id` / `promotion_type` | Attach promotion metadata (discount %, mechanism) |
| `transactions` ← `calendar` | `date` | Attach weekend flag, festival flag, week number |

The final join should be a **left join from transactions** to preserve all transaction records, even if some promotion or calendar metadata is temporarily missing.

**Grain of the Final Modelling Dataset:**

One row = one store × one date (or one store × one month, depending on the aggregation level). At the daily grain, each row represents a single store's sales on a given day under a given promotion. At the monthly grain, transactions are aggregated: `items_sold` is summed, and `promotion_type` is the promotion active for that store-month (assuming one promotion per store per month, as stated in the scenario).

**Recommended grain: store × month**, because:
- The business decision is made monthly (which promotion to deploy per store per month)
- Aggregating to monthly level reduces noise from day-to-day volatility
- It aligns with the deployment unit of the model

**Pre-Modelling Aggregations:**
- Sum `items_sold` across all transactions for that store-month
- Compute average `competition_density` for the month
- Extract `month`, `year` from the date
- Join store attributes (static, one row per store)
- Join calendar flags (aggregate: count of weekend days, festival days in the month)

---

### (b) EDA Before Modelling (4 marks)

**Four Key EDA Analyses:**

**1. Promotion Type vs Mean Items Sold (Bar Chart)**
- *What to look for:* Which promotion types yield the highest average sales volume overall
- *Influence on modelling:* Identifies dominant promotions; reveals whether the signal is strong enough to model. A promotion with near-identical mean across all types would suggest promotion choice matters less than other factors.

**2. Sales Volume by Location Type and Promotion Type (Heatmap or Grouped Bar)**
- *What to look for:* Interaction effects — does BOGO work better in urban vs rural stores? Does Loyalty Points drive more sales in semi-urban areas?
- *Influence on modelling:* If strong interactions exist, include `promotion_type × location_type` as a feature or opt for stratified models. This directly informs the feature engineering step.

**3. Monthly Sales Trend (Line Chart)**
- *What to look for:* Seasonality patterns — peaks in festive months (October–December), dips in off-season
- *Influence on modelling:* Confirms whether `month` and `is_festival` are important features. Strong seasonality means temporal features must be included. May also reveal data quality issues (e.g., unusually low sales in one month due to missing records).

**4. Sales Distribution by Store Size (Box Plot)**
- *What to look for:* Whether large stores consistently outsell small stores, or whether the size effect varies by promotion type
- *Influence on modelling:* If store size has a strong main effect, it will be a high-importance feature. If it interacts with promotion type, interaction terms or stratified models are warranted.

---

### (c) Handling 80% No-Promotion Transactions (2 marks)

**Impact of Imbalance:** If 80% of records are "no promotion" (or a single default promotion type), the model will be trained predominantly on non-promotional behaviour and may fail to learn the nuanced effects of each of the five promotion types. Predictions for promoted store-months will be unreliable because the model has seen far fewer examples of those conditions.

**Steps to Address It:**

1. **Separate modelling of promotional and non-promotional periods:** Train the recommendation model only on records where a promotion was active. The "no promotion" baseline can be modelled separately or used as a reference category.

2. **Oversampling (SMOTE for regression / upsampling):** Increase the representation of under-represented promotion types in training by duplicating or synthetically generating records for rare promotion-store combinations.

3. **Class-weighted loss:** When using tree-based models, apply `sample_weight` to give higher weight to promotion-active records, forcing the model to pay more attention to those cases.

4. **Stratified sampling in train-test split:** Ensure the test set contains representative proportions of each promotion type so evaluation metrics are not dominated by the "no promotion" majority.

---

## B3. Model Evaluation and Deployment — 12 marks

### (a) Train-Test Split and Evaluation Metrics (4 marks)

**Setting Up the Train-Test Split:**

With three years of monthly store-level data (≈ 36 months × 50 stores = 1,800 store-month records), the data must be split **temporally** — not randomly.

- **Training set:** First 24–27 months (years 1 and 2, roughly)
- **Validation set:** Next 6 months (for hyperparameter tuning)
- **Test set:** Final 6 months (year 3 holdout — never seen during training or tuning)

**Why Random Split is Inappropriate:**

Random splitting allows the model to train on future months and evaluate on past months. This constitutes **temporal data leakage** — the model implicitly learns future patterns (e.g., a promotional strategy that was only introduced in month 30 leaks into earlier evaluation). In deployment, the model always predicts future store promotions using past data only. The evaluation must mimic this asymmetry.

**Evaluation Metrics:**

| Metric | Formula | Interpretation in Context |
|--------|---------|--------------------------|
| **RMSE** (Root Mean Squared Error) | √(mean of (ŷ - y)²) | Average prediction error in items. Sensitive to large errors — useful since a large mis-prediction for a flagship store matters operationally. |
| **MAE** (Mean Absolute Error) | mean(\|ŷ - y\|) | Average absolute error in items. More robust to outliers than RMSE. Directly interpretable: "on average, the model is off by X items." |
| **MAPE** (Mean Absolute Percentage Error) | mean(\|ŷ - y\| / y) × 100 | Useful for comparing performance across stores of different sizes (avoids large stores dominating the error metric). |
| **Top-1 Promotion Accuracy** | % of store-months where the model correctly identifies the best promotion | Directly measures the business value: how often does the recommendation match the empirically best promotion? |

The **Top-1 Promotion Accuracy** is the most business-relevant metric because the ultimate task is ranking promotions and selecting the best one, not predicting exact sales volume.

---

### (b) Explaining Different Recommendations via Feature Importance (4 marks)

**Scenario:** The model recommends Loyalty Points Bonus for Store 12 in December, but Flat Discount in March.

**Investigation Using Feature Importance:**

Feature importance from the Random Forest or Gradient Boosting model shows which features most influence the prediction. To explain store-specific, month-specific recommendations:

1. **Global Feature Importance:** Identify the top features overall (e.g., `month`, `promotion_type`, `is_festival`, `competition_density`). This establishes which factors the model relies on most heavily.

2. **Local Explanation (SHAP values):** Apply SHAP (SHapley Additive exPlanations) to decompose the specific prediction for Store 12 in December vs March. SHAP values show the exact contribution of each feature to the predicted `items_sold` for each promotion type. For December, the `is_festival=1`, `month=12`, and `loyalty_points` interaction may jointly push the Loyalty Points prediction higher. For March, there is no festival effect, and `flat_discount` may outperform because Store 12's local competition density increases, making price sensitivity the dominant driver.

3. **Partial Dependence Plots:** Show how the predicted `items_sold` for each promotion type changes as `month` varies (holding other features constant). This reveals seasonal promotion effectiveness curves — Loyalty Points may peak in Q4 (gifting season) while Flat Discount peaks in low-season months when price sensitivity rises.

**Communication to Marketing Team:**

> *"In December, Store 12 is located near a festival shopping corridor (is_festival=1) and its customers respond strongly to reward accumulation during the gifting season — the model has learned this pattern from historical data. In March, the festive effect is absent, competition from nearby stores increases, and price sensitivity rises — making a straightforward Flat Discount the most effective lever to drive footfall. The model is not making arbitrary decisions; it is identifying which contextual factors dominate each month and recommending the promotion best matched to that context."*

---

### (c) End-to-End Deployment Process (4 marks)

**1. Saving the Model:**

After training, serialise the complete scikit-learn pipeline (including the `ColumnTransformer` preprocessor) using `joblib`:

```python
import joblib
joblib.dump(full_pipeline, 'promotion_recommender_v1.pkl')
```

Saving the full pipeline ensures preprocessing (OneHotEncoder, StandardScaler) is bundled with the model — the same transformations that were fit on training data will be applied identically at inference time, preventing preprocessing drift.

**2. Preparing and Feeding Monthly Data:**

At the start of each month, a data preparation script assembles the feature row for each of the 50 stores × 5 promotion types (250 rows total):

- Pull current store attributes from the store database
- Fetch the calendar flags for the upcoming month (weekend count, festival flag, month number)
- Set `competition_density` using the most recent available market data
- Generate one row per (store, promotion_type) combination

The prepared feature table is fed to the loaded pipeline:

```python
pipeline = joblib.load('promotion_recommender_v1.pkl')
predictions = pipeline.predict(monthly_features_df)
```

The promotion type with the highest predicted `items_sold` is selected for each store.

**3. Monitoring for Performance Degradation:**

| Monitoring Check | Frequency | Alert Condition |
|-----------------|-----------|-----------------|
| **Prediction vs Actual RMSE** | Monthly (after actuals arrive) | RMSE increases > 20% vs trailing 3-month average |
| **Feature Distribution Drift** (PSI / KS test) | Monthly | Population Stability Index > 0.2 for any key feature (e.g., competition_density, store_size) |
| **Recommendation Distribution** | Monthly | If one promotion is recommended for >80% of stores (model collapse) |
| **Top-1 Accuracy on holdout** | Quarterly | Accuracy drops > 10 percentage points vs initial test set performance |

**Retraining Trigger:** If any alert fires for two consecutive months, a full retraining run is initiated using all available historical data up to the current month. A champion-challenger framework is used — the retrained model is evaluated on the last 3 months before replacing the production model. This ensures continuous adaptation to evolving consumer behaviour without disrupting live operations.

---

*End of Business Case Analysis*
