import os
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
#T-1:PROBLEM FRAMING & DATA AUDIT

#--- T-2: MODELLING TABLE, SPLIT & LEAKAGE CHECK ---
subs = pd.read_csv(os.path.join("data", "clean", "subscribers.csv"))
rech = pd.read_csv(os.path.join("data", "clean", "recharges.csv"))
rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])

cutoff = pd.Timestamp("2026-03-31")
rech_pre = rech[rech["recharge_date"] <= cutoff].copy()

success_6m = rech_pre[rech_pre["status"] == "success"].groupby("subscriber_id").size()
failed_6m = rech_pre[rech_pre["status"] == "failed"].groupby("subscriber_id").size()
last_success_dt = (
    rech_pre[rech_pre["status"] == "success"]
    .groupby("subscriber_id")["recharge_date"]
    .max()
)

df = subs.copy()
df["n_success_6m"] = df["subscriber_id"].map(success_6m).fillna(0).astype(int)
df["n_failed_6m"] = df["subscriber_id"].map(failed_6m).fillna(0).astype(int)
last_dt_mapped = df["subscriber_id"].map(last_success_dt)
df["recency_days"] = (cutoff - last_dt_mapped).dt.days

print("Missing recency_days:", df["recency_days"].isna().sum())

target_candidates = ["churn", "churned", "is_churn", "target"]
target_col = next((c for c in target_candidates if c in df.columns), None)
if target_col is None:
    raise ValueError(f"Target column not found. Available columns: {list(df.columns)}")

y = df[target_col].astype(int)

num_cols = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
    "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d", "n_success_6m",
    "n_failed_6m", "recency_days"
]
cat_cols = ["city", "plan_id", "payment_mode", "auto_renew"]

X_base = df[num_cols + cat_cols].copy()
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X_base, y, test_size=0.20, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.25, stratify=y_trainval, random_state=42
)

print(
    f"Splits (train/val/test): {len(X_train)} / {len(X_val)} / {len(X_test)} | "
    f"Churners: {y_train.sum()} / {y_val.sum()} / {y_test.sum()}"
)

def eval_model(tr_df, val_df, num_list, cat_list, label):
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_list),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_list),
    ])
    clf = Pipeline([
        ("pre", pre),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    clf.fit(tr_df[num_list + cat_list], y_train)
    preds = clf.predict(val_df[num_list + cat_list])
    acc = accuracy_score(y_val, preds)
    f1 = f1_score(y_val, preds, pos_label=1)
    print(f"{label} -> Val Accuracy: {acc:.4f} | Churn F1: {f1:.4f}")

eval_model(X_train, X_val, num_cols, cat_cols, "WITHOUT leakage")

leaky_num = num_cols + ["next_cycle_recharge_inr"]
leaky_cat = cat_cols + ["closure_request_logged"]
X_train_leaky = X_train.copy()
X_val_leaky = X_val.copy()
X_train_leaky["next_cycle_recharge_inr"] = pd.to_numeric(
    df.loc[X_train.index, "next_cycle_recharge_inr"], errors="coerce"
)
X_val_leaky["next_cycle_recharge_inr"] = pd.to_numeric(
    df.loc[X_val.index, "next_cycle_recharge_inr"], errors="coerce"
)
X_train_leaky["closure_request_logged"] = df.loc[X_train.index, "closure_request_logged"]
X_val_leaky["closure_request_logged"] = df.loc[X_val.index, "closure_request_logged"]

eval_model(X_train_leaky, X_val_leaky, leaky_num, leaky_cat, "WITH leakage")


import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# --- T-3 PREPROCESS WITHOUT LEAKAGE:---
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            num_cols,
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]),
            cat_cols,
        ),
    ]
)

X_train_t3 = preprocessor.fit_transform(X_train)
X_val_t3 = preprocessor.transform(X_val)
X_test_t3 = preprocessor.transform(X_test)

age_idx = num_cols.index("age")
tenure_idx = num_cols.index("tenure_months")
median_age = preprocessor.named_transformers_["num"].named_steps["imputer"].statistics_[age_idx]
scaler_mean_tenure = preprocessor.named_transformers_["num"].named_steps["scaler"].mean_[tenure_idx]
full_data_mean_tenure = df["tenure_months"].mean()
has_missing_after_transform = (
    np.isnan(X_train_t3).any() or np.isnan(X_val_t3).any() or np.isnan(X_test_t3).any()
)

print("\n=== TASK 3 ===")
print("Output columns:", X_train_t3.shape[1])
print(f"Median age learned: {median_age:.2f}")
print(f"Scaler mean tenure_months: {scaler_mean_tenure:.2f} | Full-data mean: {full_data_mean_tenure:.2f}")
print("Any missing values after transform?:", has_missing_after_transform)

# --- T-4: BASELINE, SIMPLE MODELS & OVERFITTING ---
print("\n=== TASK 4 ===")
dummy_pipe = Pipeline([("pre", preprocessor), ("clf", DummyClassifier(strategy="most_frequent"))])
dummy_pipe.fit(X_train, y_train)
dummy_val_pred = dummy_pipe.predict(X_val)
print(
    f"Majority baseline -> Val Acc: {accuracy_score(y_val, dummy_val_pred):.4f} | "
    f"Churn F1: {f1_score(y_val, dummy_val_pred, pos_label=1):.4f}"
)

logreg_pipe = Pipeline([("pre", preprocessor), ("clf", LogisticRegression(max_iter=1000))])
logreg_pipe.fit(X_train, y_train)
lr_val_pred = logreg_pipe.predict(X_val)
print(
    f"LogisticRegression -> Val Acc: {accuracy_score(y_val, lr_val_pred):.4f} | "
    f"Prec: {precision_score(y_val, lr_val_pred, pos_label=1):.4f} | "
    f"Rec: {recall_score(y_val, lr_val_pred, pos_label=1):.4f} | "
    f"F1: {f1_score(y_val, lr_val_pred, pos_label=1):.4f}"
)

for name, est in [
    ("Unrestricted DecisionTree", DecisionTreeClassifier(random_state=42)),
    ("Default RandomForest", RandomForestClassifier(n_estimators=100, random_state=42)),
]:
    pipe = Pipeline([("pre", preprocessor), ("clf", est)])
    pipe.fit(X_train, y_train)
    tr_pred = pipe.predict(X_train)
    val_pred = pipe.predict(X_val)
    print(
        f"{name} -> Train Acc: {accuracy_score(y_train, tr_pred):.4f} | "
        f"Val Acc: {accuracy_score(y_val, val_pred):.4f} | "
        f"Val Churn F1: {f1_score(y_val, val_pred, pos_label=1):.4f}"
    )

print("\nDecisionTree max_depth sweep (1 to 10):")
for d in range(1, 11):
    dt_pipe = Pipeline([("pre", preprocessor), ("clf", DecisionTreeClassifier(max_depth=d, random_state=42))])
    dt_pipe.fit(X_train, y_train)
    tr_acc = accuracy_score(y_train, dt_pipe.predict(X_train))
    val_f1 = f1_score(y_val, dt_pipe.predict(X_val), pos_label=1)
    print(f"  depth={d:2d} -> train_acc={tr_acc:.4f}, val_f1={val_f1:.4f}")

# --- T-5 :TUNE WITH CROSS-VALIDATION ---
print("\n=== TASK 5 ===")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

lr_grid = GridSearchCV(
    Pipeline([("pre", preprocessor), ("clf", LogisticRegression(max_iter=1000))]),
    param_grid={"clf__C": [0.01, 0.1, 1, 10, 100]},
    scoring="f1",
    cv=cv,
    n_jobs=-1,
)
lr_grid.fit(X_train, y_train)
lr_best_idx = lr_grid.best_index_
print(
    f"LogReg CV ({len(lr_grid.cv_results_['params'])} combos, {len(lr_grid.cv_results_['params']) * 5} fits) -> "
    f"best={lr_grid.best_params_}, mean_F1={lr_grid.cv_results_['mean_test_score'][lr_best_idx]:.4f}, "
    f"std_F1={lr_grid.cv_results_['std_test_score'][lr_best_idx]:.4f}"
)

rf_grid = GridSearchCV(
    Pipeline([("pre", preprocessor), ("clf", RandomForestClassifier(random_state=42))]),
    param_grid={
        "clf__n_estimators": [50, 100, 150],
        "clf__max_depth": [3, 4, 5, 6, 8],
        "clf__max_features": [3, 4, 5],
    },
    scoring="f1",
    cv=cv,
    n_jobs=-1,
)
rf_grid.fit(X_train, y_train)
rf_best_idx = rf_grid.best_index_
print(
    f"RF CV ({len(rf_grid.cv_results_['params'])} combos, {len(rf_grid.cv_results_['params']) * 5} fits) -> "
    f"best={rf_grid.best_params_}, mean_F1={rf_grid.cv_results_['mean_test_score'][rf_best_idx]:.4f}, "
    f"std_F1={rf_grid.cv_results_['std_test_score'][rf_best_idx]:.4f}"
)

# --- T-6 :THRESHOLD SELECTION BY COST & TEST EVALUATION ---
print("\n=== TASK 6 ===")
thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)

def best_threshold_by_cost(model, X_split, y_split):
    probs = model.predict_proba(X_split)[:, 1]
    best_th, best_cost = None, float("inf")
    for th in thresholds:
        preds = (probs >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_split, preds, labels=[0, 1]).ravel()
        cost = 1200 * fn + 300 * fp
        if cost < best_cost:
            best_cost = cost
            best_th = th
    return best_th, best_cost

def eval_on_test(model, th, label):
    probs_test = model.predict_proba(X_test)[:, 1]
    preds_test = (probs_test >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds_test, labels=[0, 1]).ravel()
    total_cost = 1200 * fn + 300 * fp
    print(
        f"{label} (th={th:.2f}) -> TN={tn}, FP={fp}, FN={fn}, TP={tp} | "
        f"Prec={precision_score(y_test, preds_test, zero_division=0):.4f}, "
        f"Rec={recall_score(y_test, preds_test, zero_division=0):.4f}, "
        f"F1={f1_score(y_test, preds_test, zero_division=0):.4f}, "
        f"Cost=INR {total_cost:,}"
    )
    return probs_test, preds_test

rf_th, rf_val_cost = best_threshold_by_cost(rf_grid.best_estimator_, X_val, y_val)
lr_th, lr_val_cost = best_threshold_by_cost(lr_grid.best_estimator_, X_val, y_val)
no_action_cost = 1200 * int(y_test.sum())
offer_all_cost = 300 * len(y_test)

print(f"Val min cost -> RF: INR {rf_val_cost:,} (th={rf_th:.2f}) | LogReg: INR {lr_val_cost:,} (th={lr_th:.2f})")
print(f"Test reference costs -> No action: INR {no_action_cost:,} | Offer everyone: INR {offer_all_cost:,}")

rf_test_probs, rf_test_preds = eval_on_test(rf_grid.best_estimator_, rf_th, "Tuned RF on Test")
lr_test_probs, lr_test_preds = eval_on_test(lr_grid.best_estimator_, lr_th, "Tuned LogReg on Test")

if rf_val_cost <= lr_val_cost:
    chosen_name = "RandomForest"
    chosen_model = rf_grid.best_estimator_
    chosen_th = rf_th
    chosen_test_probs = rf_test_probs
    chosen_test_preds = rf_test_preds
else:
    chosen_name = "LogisticRegression"
    chosen_model = lr_grid.best_estimator_
    chosen_th = lr_th
    chosen_test_probs = lr_test_probs
    chosen_test_preds = lr_test_preds

print("Chosen model from validation cost:", chosen_name)

# --- TASK 7: EXPLAIN, PERSIST & SCORE ---
print("\n=== TASK 7 ===")
feat_names = chosen_model.named_steps["pre"].get_feature_names_out()
if hasattr(chosen_model.named_steps["clf"], "feature_importances_"):
    imps = chosen_model.named_steps["clf"].feature_importances_
    top_idx = np.argsort(imps)[::-1][:5]
    print("Top 5 RF features:")
    for i in top_idx:
        print(f"  {feat_names[i]}: {imps[i]:.4f}")

lr_coefs = lr_grid.best_estimator_.named_steps["clf"].coef_[0]
lr_feat_names = lr_grid.best_estimator_.named_steps["pre"].get_feature_names_out()
top_lr_idx = np.argsort(np.abs(lr_coefs))[::-1][:5]
print("Top LogReg coefficients:")
for i in top_lr_idx:
    print(f"  {lr_feat_names[i]}: {lr_coefs[i]:+.4f}")

os.makedirs("outputs", exist_ok=True)
model_path = os.path.join("outputs", "churn_model.joblib")
joblib.dump(chosen_model, model_path)
reloaded_model = joblib.load(model_path)

orig_test_preds = chosen_model.predict(X_test)
reloaded_test_preds = reloaded_model.predict(X_test)
print("Reloaded model matches original test predictions exactly?:", np.array_equal(orig_test_preds, reloaded_test_preds))

test_scores_df = pd.DataFrame({
    "subscriber_id": df.loc[X_test.index, "subscriber_id"].values,
    "churn_probability": chosen_test_probs,
    "churned": chosen_test_preds,
})
scores_path = os.path.join("outputs", "test_scores.csv")
test_scores_df.to_csv(scores_path, index=False)
print(f"Saved {scores_path} with shape {test_scores_df.shape}")

