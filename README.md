# tataplay-retention-copilot101
## Part A — Data Foundation: Audit, Clean, Store, Query

### Raw Data Audit
- **Subscribers (`subscribers.csv`)**: Started with 2,415 rows, including 15 exact duplicates and 2,400 unique `subscriber_id`s. Found 22 different raw spellings for `city` and 6 for `auto_renew`. Missing or odd values included 99 blank `age` entries, 6 ages outside 10–100, 116 blank `payment_mode` entries, and 516 blank `next_cycle_recharge_inr` entries.
- **Recharges (`recharges.csv`)**: Started with 13,055 rows, including 60 exact duplicates and 12,995 unique `recharge_id`s. Spotted 366 `amount_inr` values that weren't plain numbers, 6 raw `status` spellings, and 10 rows pointing to a `subscriber_id` missing from `subscribers.csv`.

### Cleaning Rules & Counts
- **Why no values were filled in Part A**: Left missing values untouched here because filling them belongs inside the Part B pipeline after splitting the data—otherwise test rows could leak into and skew training calculations.
- **Subscribers (`data/clean/subscribers.csv`)**:
  - Dropped the 15 exact duplicate rows, leaving 2,400 rows.
  - Trimmed extra spaces, lowercased, and mapped city variants to 7 standard cities: Mumbai (524), Delhi (436), Chennai (391), Bengaluru (386), Hyderabad (262), Pune (245), and Kolkata (156).
  - Standardised `auto_renew` to `Yes` (1,045) and `No` (1,355).
  - Converted `age` to numbers and cleared values outside 10–100 to missing, leaving 104 missing `age` values and 114 missing `payment_mode` values.
- **Recharges (`data/clean/recharges.csv`)**:
  - Removed exact duplicates and dropped rows whose `subscriber_id` didn't match a cleaned subscriber, leaving 12,985 rows.
  - Lowercased `status` (`success`: 11,442, `failed`: 1,422, `pending`: 121).
  - Converted `amount_inr` to numbers and filled in 364 non-numeric entries using each subscriber's `monthly_recharge_inr` (bringing total successful recharge value to INR 6,457,573).
  - Parsed `recharge_date` as a proper date, and copied `plans.csv` over without changes to `data/clean/plans.csv`.

### SQLite Database & Queries (`data/tataplay.db`, `sql/queries.sql`)
- **Q1 — Revenue by plan (successful recharges only)**:
  - Premium: INR 1,471,199 total | INR 860.35 avg | 339 distinct subscribers
  - Standard: INR 1,323,622 total | INR 492.60 avg | 559 distinct subscribers
  - Standard HD: INR 1,283,471 total | INR 645.61 avg | 407 distinct subscribers
  - Premium Plus: INR 1,262,398 total | INR 1,075.30 avg | 228 distinct subscribers
  - Basic: INR 782,554 total | INR 326.61 avg | 493 distinct subscribers
  - Basic Lite: INR 334,329 total | INR 224.83 avg | 298 distinct subscribers
- **Q2 — Subscribers who never successfully recharged**:
  - Found 76 subscribers (68 with `tenure_months == 0`) by using a `LEFT JOIN` and filtering for `r.recharge_id IS NULL`.
  - An `INNER JOIN` would quietly drop these 76 subscribers because they have no matching successful recharge row to pair with. That would make it look like every subscriber had at least one successful recharge when 76 of them never did.
- **Q3 — Ranking within a city**:
  - Rank-1 counts per city: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4 (`ROW_NUMBER() = 1` gives just 1 per city).
  - First four rows for Kolkata: `TP00074` (6,876; ranks 1 / 1 / 1), `TP00917` (6,876; 1 / 1 / 2), `TP00143` (6,582; 3 / 2 / 3), `TP01355` (6,582; 3 / 2 / 4).
  - Pick `RANK()` for the "top spender per city" so everyone tied for first place stays at rank 1, whereas `DENSE_RANK()` skips no numbers after ties (throwing off later rank numbers) and `ROW_NUMBER()` arbitrarily picks one row on a tie instead of returning all true top spenders.
- **Q4 — Running total for `TP00010`**:
  - Lists 5 successful recharges in `recharge_date, recharge_id` order, with the running total reaching 2,490.

## Part B — Churn Prediction You Can Trust

### Problem Framing
| Framing Question | Answer |
| --- | --- |
| Decision driven by prediction | Spot subscribers likely to cancel in April 2026 so the retention team can step in early. |
| Who acts and what they do differently | The retention team reaches out to high-risk subscribers with targeted retention offers instead of messaging everyone. |
| Exact target column & type | Binary target column (`churn` / April 2026 cancellation indicator) — a binary category (`0` or `1`). |
| Cost of a wrong prediction | Missing a subscriber who cancels (false negative) costs **INR 1,200** in lost revenue, while giving a retention deal to someone who would have stayed (false positive) costs **INR 300**. |
| Class balance | **514 out of 2,400 subscribers churn (21.42%)**, with the remaining 1,886 (78.58%) staying. |

### Split Roles & Leakage Check
- **Why we split three ways (`1,440 / 480 / 480` rows; `308 / 103 / 103` churners):** We fit preprocessing and models on the training set, compare choices on the validation set, and touch the held-out test set only once at the very end for an unbiased final check.
- **Columns we kept out (`closure_request_logged`, `next_cycle_recharge_inr`):** Neither column would reliably exist at prediction time ahead of April 2026 cancellations, so keeping them as features leaks future or post-event signal.
- **What the experiment showed on validation:**
  - **With leakage:** Accuracy **0.9833** (~0.983) and churn F1 **0.9612** (~0.961).
  - **Without leakage:** Accuracy **0.8229** (~0.82) and churn F1 **0.5087** (~0.51).
- **Why you can't ship the leaky model:** Those columns reflect closure requests or next-cycle billing outcomes that aren't available when scoring active subscribers early. Shipping that score would either fail at inference time or simply echo cancellation activity instead of warning the retention desk ahead of time.

## Part C — Segments, Spend Model and Revenue at Risk
### Task 1 — K-Means Clustering (K = 2 to 8)

| K | Inertia | Silhouette Score |
|---|---|---|
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| 4 | 2193.9 | 0.340 |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

- **Chosen K:** **K = 4** (it sits right around the bend/elbow of the inertia curve, keeps a good silhouette score, and divides subscribers into four clear groups that a business can easily act on).
- **Explanation:** When we increase the number of clusters from 2 to 8, every point gets closer to a cluster centre, so inertia always goes down. K = 2 gets the highest silhouette score because splitting the data into just two big groups keeps them far apart, even though it mixes different types of users together. Neither number alone can pick the best K because inertia keeps dropping all the way to K = N, while silhouette prefers very few broad groups—so we look at the elbow, silhouette score, and business usefulness together.



### Task 2 — Segment Profiles, Naming & New Subscriber Assignment (K = 4)

*(Note: Cluster numbers in K-means are just random labels and do not have any order.)*

- **At-Risk** (784 subscribers): Average tenure is around 6.3 months, with the highest churn rate (~33%). *Recommended action:* Reach out early with small renewal discounts or a quick support check-in.
- **Premium** (480 subscribers): Highest average monthly recharge (~INR 942) and a low churn rate (~11%). *Recommended action:* Give priority customer support and loyalty rewards so they stay happy.
- **Core / Engaged** (593 subscribers) & **Steady / Long-Tenure** (543 subscribers): Medium monthly recharge and low churn. *Recommended action:* Offer HD or sports add-on packs and auto-renew benefits.

**New Subscriber Assignment (`tenure = 4`, `hours = 15`, `recharge = 520`):**
- After scaling these values with the fitted `StandardScaler` and calculating the straight-line (Euclidean) distance to every cluster centre, the new subscriber is closest to the **At-Risk** group at a distance of **~0.15** (the second closest is at **~1.7**). This matches `kmeans.predict()`.
- Saved all 2,400 subscriber segments to `outputs/segments.csv`.

---

### Task 3 — Collinearity & Spend Model (Ridge and Lasso)

**(a) Strongly Correlated Pairs ($|r| > 0.9$):**
- `hours_watched_per_week` & `hd_hours_per_week`: **0.979**
- `hours_watched_per_week` & `sports_hours_per_week`: **0.947**
- `hours_watched_per_week` & `channels_watched`: **0.938**
- `hd_hours_per_week` & `sports_hours_per_week`: **0.927**
- `hd_hours_per_week` & `channels_watched`: **0.921**
*(Note: `sports_hours_per_week` & `channels_watched` is 0.891, which is just below 0.9.)*

**(b) Model Results (`churned == 0`, 1,508 train rows / 378 test rows):**
- **LinearRegression:** Test $R^2 \approx 0.993$, MAE $\approx 20$, RMSE $\approx 25$
- **Ridge (`alpha = 0.01`):** CV $R^2 \approx 0.993$, Test $R^2 \approx 0.993$, MAE $\approx 20$, RMSE $\approx 25$
- **Lasso (`alpha = 0.1`):** CV $R^2 \approx 0.993$, Test $R^2 \approx 0.993$, MAE $\approx 20$, RMSE $\approx 25$

**(c) Features Dropped by Lasso:**
- **Zeroed features:** `tenure_months`, `hours_watched_per_week`, `channels_watched`.
- **Explanation:** Since `hours_watched_per_week` and `channels_watched` move almost identically with `hd_hours_per_week` and `sports_hours_per_week` ($r > 0.92$), their information is already covered by those other columns. Lasso shrinks extra, repeated features all the way to zero because removing them barely changes the prediction accuracy.

**(d) Stability Experiment (5 × 80% subsamples, `ddof=0`):**
- **LinearRegression** std of `hours_watched_per_week` coefficient: **1.9451**
- **Ridge (`alpha = 50`)** std of `hours_watched_per_week` coefficient: **0.7351**
- **Explanation:** When input features are heavily correlated, normal linear regression can swing their weights up and down wildly whenever the training sample changes slightly, so we cannot trust individual feature weights even if the overall $R^2$ is high. Ridge controls this jumping around and keeps the weights much steadier.


### Task 4 — Revenue at Risk (480 Test Subscribers)

- **Top 15 Sum of Revenue at Risk:** **INR 8,716.53**
- **Actual Churned in Top 15:** **12 out of 15**
- Saved the top 15 subscribers to `outputs/retention_priority.csv` and added a note in `README.md` explaining that this list uses test-set subscribers whose churn outcomes are already known, so it shows how the method works rather than acting as a live future prediction.

## Part D — LLM Client, Tickets, Policy RAG & Retention Copilot

### Task 5: Retention Briefs (`outputs/retention_briefs.jsonl`)
All **15 out of 15** briefs passed Pydantic validation and consistency checks.

- **Risk bands:** 14 High, 1 Medium, 0 Low
- **Actions:**
  - Offer auto-renew setup call and grace extension: 4
  - Offer loyalty discount of 15%: 4
  - Offer free add-on pack for 2 months: 6
  - No retention offer applies: 1
- **Policy file used:** `retention_offers_policy.txt`

### How the Retention Offer Rule Works
| Risk band | Subscriber condition | Offer / Action | Policy source |
| :--- | :--- | :--- | :--- |
| `High` | 3 or more failed recharges in 6 months | Offer auto-renew setup call and grace extension | `retention_offers_policy.txt` |
| `High` | Fewer than 3 failed recharges and tenure of 12+ months | Offer loyalty discount of 15% | `retention_offers_policy.txt` |
| `High` | Fewer than 3 failed recharges and tenure under 12 months | Offer free add-on pack for 2 months | `retention_offers_policy.txt` |
| `Medium` or `Low` | Any | No retention offer applies | `retention_offers_policy.txt` |

## Limitations and Next Steps
- **Synthetic dataset:** Subscriber records, recharges, and plans are synthetic and may not reflect all production edge cases.
- **Single time window:** Analysis is based on a single snapshot window rather than rolling multi-period tracking.
- **Test-set priority list:** The top-15 priority list is drawn from the test split rather than live incoming traffic.
- **Thin retrieval margin:** In-memory Chroma retrieval relies on compact embeddings and fixed top-`k` chunks, which can have a narrow score margin on borderline queries.

