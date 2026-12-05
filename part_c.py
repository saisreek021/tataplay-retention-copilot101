import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

os.makedirs("outputs", exist_ok=True)

# Load data
df = pd.read_csv("data/clean/subscribers.csv")
test_scores = pd.read_csv("outputs/test_scores.csv")

## Task 1: K-Means Clustering (K = 2..8)

cluster_cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
scaler_c1 = StandardScaler()
X_scaled = scaler_c1.fit_transform(df[cluster_cols])

print("=== TASK 1: K-Means Inertia & Silhouette ===")
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    print(f"K={k}: inertia={km.inertia_:.2f}, silhouette={sil:.4f}")

# Choose K = 4 (change to 3 or 5 if you prefer)
CHOSEN_K = 4
km_final = KMeans(n_clusters=CHOSEN_K, n_init=10, random_state=42)
df["cluster_id"] = km_final.fit_predict(X_scaled)

## Task 2: Profile, Name, Assign & New Subscriber

print(f"\n=== TASK 2: Cluster Profiles (K={CHOSEN_K}) ===")
summary = df.groupby("cluster_id").agg(
    size=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_hours=("hours_watched_per_week", "mean"),
    mean_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean"),
)
print(summary.round(3))

# Assign business names: Premium (highest recharge), At-Risk (highest churn)
premium_id = summary["mean_recharge"].idxmax()
at_risk_id = summary["churn_rate"].idxmax()

segment_names = {}
for cid in summary.index:
    if cid == premium_id:
        segment_names[cid] = "Premium"
    elif cid == at_risk_id:
        segment_names[cid] = "At-Risk"
    else:
        segment_names[cid] = f"Standard-{cid}"

df["segment_id"] = df["cluster_id"]
df["segment_name"] = df["cluster_id"].map(segment_names)
print("\nAssigned Segment Names:", segment_names)

# New subscriber: tenure=4, hours=15, recharge=520

new_sub = pd.DataFrame([[4, 15, 520]], columns=cluster_cols)
new_sub_scaled = scaler_c1.transform(new_sub)[0]
centroids = km_final.cluster_centers_

print("\nNew subscriber scaled:", np.round(new_sub_scaled, 4))
for idx, c in enumerate(centroids):
    dist = np.linalg.norm(new_sub_scaled - c)
    print(f"  Distance to cluster {idx} ({segment_names[idx]}): {dist:.4f}")

print("kmeans.predict():", km_final.predict([new_sub_scaled])[0])

segments_out = df[["subscriber_id", "segment_id", "segment_name"]]
segments_out.to_csv("outputs/segments.csv", index=False)
print("Saved outputs/segments.csv with shape:", segments_out.shape)


## Task 3: Collinearity & Ridge / Lasso Spend Model

print("\n=== TASK 3a: Correlation Matrix ===")
corr_cols = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]
corr_matrix = df[corr_cols].corr()
print(corr_matrix.round(4))

print("\nPairs with |r| > 0.9:")
for i in range(len(corr_cols)):
    for j in range(i + 1, len(corr_cols)):
        r = corr_matrix.iloc[i, j]
        if abs(r) > 0.9:
            print(f"  {corr_cols[i]} & {corr_cols[j]}: r = {r:.4f}")

print("\n=== TASK 3b: Regression Models (churned == 0) ===")
active_df = df[df["churned"] == 0].copy()
feature_cols = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]
target_col = "next_cycle_recharge_inr"

X_train, X_test, y_train, y_test = train_test_split(
    active_df[feature_cols],
    active_df[target_col],
    test_size=0.2,
    random_state=42,
)
print(f"Train rows: {len(X_train)}, Test rows: {len(X_test)}")

alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 5, 10, 50, 100]

# Linear Regression
lr_pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
lr_pipe.fit(X_train, y_train)
lr_pred = lr_pipe.predict(X_test)
print(
    f"LinearRegression -> Test R2: {lr_pipe.score(X_test, y_test):.4f}, "
    f"MAE: {mean_absolute_error(y_test, lr_pred):.2f}, "
    f"RMSE: {root_mean_squared_error(y_test, lr_pred):.2f}"
)

# Ridge & Lasso with GridSearchCV
for name, est in [
    ("Ridge", Ridge()),
    ("Lasso", Lasso(max_iter=10000)),
]:
    pipe = Pipeline([("scaler", StandardScaler()), ("model", est)])
    grid = GridSearchCV(pipe, param_grid={"model__alpha": alphas}, cv=5, scoring="r2")
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    if name == "Ridge":
     best_ridge_pipe = best_model
    preds = best_model.predict(X_test)
    print(
        f"{name} -> best alpha: {grid.best_params_['model__alpha']}, "
        f"CV R2: {grid.best_score_:.4f}, "
        f"Test R2: {best_model.score(X_test, y_test):.4f}, "
        f"MAE: {mean_absolute_error(y_test, preds):.2f}, "
        f"RMSE: {root_mean_squared_error(y_test, preds):.2f}"
    )
    if name == "Lasso":
        coefs = best_model.named_steps["model"].coef_
        zero_feats = [f for f, c in zip(feature_cols, coefs) if c == 0]
        print("  Lasso coefficients:", dict(zip(feature_cols, np.round(coefs, 4))))
        print("  Exact zero features:", zero_feats)

print("\n=== TASK 3d: Stability Experiment (k = 0..4) ===")
lr_hw_coefs = []
ridge50_hw_coefs = []
hw_idx = feature_cols.index("hours_watched_per_week")

for k in range(5):
    X_sub = X_train.sample(frac=0.8, random_state=k)
    y_sub = y_train.loc[X_sub.index]

    lr_s = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    lr_s.fit(X_sub, y_sub)
    lr_hw_coefs.append(lr_s.named_steps["model"].coef_[hw_idx])

    r50_s = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=50))])
    r50_s.fit(X_sub, y_sub)
    ridge50_hw_coefs.append(r50_s.named_steps["model"].coef_[hw_idx])

print(f"LinearRegression hours_watched_per_week std (ddof=0): {np.std(lr_hw_coefs, ddof=0):.4f}")
print(f"Ridge(alpha=50)  hours_watched_per_week std (ddof=0): {np.std(ridge50_hw_coefs, ddof=0):.4f}")

## Task 4: Revenue at Risk (480 test subscribers)

print("\n=== TASK 4: Revenue at Risk ===")
print("test_scores columns:", list(test_scores.columns))

# Identify churn probability column in test_scores.csv
prob_candidates = [c for c in test_scores.columns if c != "subscriber_id" and "churn" in c.lower()]
if not prob_candidates:
    prob_candidates = [c for c in test_scores.columns if c != "subscriber_id" and "prob" in c.lower()]
prob_col = prob_candidates[0] if prob_candidates else test_scores.columns[1]

test_df = test_scores.merge(df, on="subscriber_id", how="left")
test_df["churn_probability"] = test_df[prob_col]
test_df["predicted_next_recharge_inr"] = best_ridge_pipe.predict(test_df[feature_cols])
test_df["revenue_at_risk_inr"] = (
    test_df["churn_probability"] * test_df["predicted_next_recharge_inr"]
)

churn_map = df.set_index("subscriber_id")["churned"]
test_df["churned"] = test_df["subscriber_id"].map(churn_map)

top15 = test_df.sort_values("revenue_at_risk_inr", ascending=False).head(15)
priority_out = top15[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned",
    ]
]
priority_out.to_csv("outputs/retention_priority.csv", index=False)

print("Top 15 sum of revenue_at_risk_inr:", round(top15["revenue_at_risk_inr"].sum(), 2))
print("Top 15 actual churned count:", int(top15["churned"].sum()))
print("Saved outputs/retention_priority.csv with shape:", priority_out.shape)
