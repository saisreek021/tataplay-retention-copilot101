import os
import pandas as pd
import numpy as np
import shutil
import sqlite3


RAW_DIR = os.path.join("data", "raw") if os.path.exists(os.path.join("data", "raw")) else "data"
CLEAN_DIR = os.path.join("data", "clean")
os.makedirs(CLEAN_DIR, exist_ok=True)

subs_raw = pd.read_csv(os.path.join(RAW_DIR, "subscribers.csv"))
rech_raw = pd.read_csv(os.path.join(RAW_DIR, "recharges.csv"))

print("=== AUDIT: SUBSCRIBERS ===")
print("Shape:", subs_raw.shape)
print("Dtypes:\n", subs_raw.dtypes)
print("Missing count & %:\n", pd.DataFrame({
    "missing": subs_raw.isna().sum(),
    "pct": (subs_raw.isna().mean() * 100).round(2)
}))
print("Exact duplicates:", subs_raw.duplicated().sum())
print("Distinct subscriber_id:", subs_raw["subscriber_id"].nunique())
print("Distinct raw city spellings:", subs_raw["city"].dropna().nunique())
print("Distinct raw auto_renew spellings:", subs_raw["auto_renew"].dropna().nunique())

print("\n=== AUDIT: RECHARGES ===")
print("Shape:", rech_raw.shape)
print("Dtypes:\n", rech_raw.dtypes)
print("Missing count & %:\n", pd.DataFrame({
    "missing": rech_raw.isna().sum(),
    "pct": (rech_raw.isna().mean() * 100).round(2)
}))
print("Exact duplicates:", rech_raw.duplicated().sum())
print("Distinct recharge_id:", rech_raw["recharge_id"].nunique())
non_numeric_amt = pd.to_numeric(rech_raw["amount_inr"], errors="coerce").isna() & rech_raw["amount_inr"].notna()
print("Non-plain-number amount_inr count:", non_numeric_amt.sum())
print("Distinct raw status spellings:", rech_raw["status"].dropna().nunique())
orphan_mask = ~rech_raw["subscriber_id"].isin(subs_raw["subscriber_id"])
print("Orphan subscriber_id rows:", orphan_mask.sum())

subs = subs_raw.drop_duplicates().copy()

city_map = {
    "bangalore": "Bengaluru", "bengaluru": "Bengaluru",
    "bombay": "Mumbai", "mumbai": "Mumbai",
    "madras": "Chennai", "chennai": "Chennai",
    "calcutta": "Kolkata", "kolkata": "Kolkata",
    "new delhi": "Delhi", "delhi": "Delhi",
    "hyd": "Hyderabad", "hyderabad": "Hyderabad",
    "pune": "Pune"
}
subs["city"] = subs["city"].astype(str).str.strip().str.lower().map(city_map)

auto_map = {
    "yes": "Yes", "y": "Yes", "1": "Yes", "true": "Yes",
    "no": "No", "n": "No", "0": "No", "false": "No"
}
subs["auto_renew"] = subs["auto_renew"].astype(str).str.strip().str.lower().map(auto_map)

subs["age"] = pd.to_numeric(subs["age"], errors="coerce")
subs.loc[(subs["age"] < 10) | (subs["age"] > 100), "age"] = np.nan

print("\n=== CLEAN SUBSCRIBERS CHECK ===")
print("Rows remaining:", len(subs))
print("City counts:\n", subs["city"].value_counts())
print("auto_renew counts:\n", subs["auto_renew"].value_counts())
print("Missing age:", subs["age"].isna().sum(), "| Missing payment_mode:", subs["payment_mode"].isna().sum())

rech = rech_raw.drop_duplicates().copy()
rech = rech[rech["subscriber_id"].isin(subs["subscriber_id"])].copy()
rech["status"] = rech["status"].astype(str).str.strip().str.lower()

numeric_amt = pd.to_numeric(rech["amount_inr"], errors="coerce")
rebuilt_count = numeric_amt.isna().sum()
monthly_lookup = subs.set_index("subscriber_id")["monthly_recharge_inr"]
rech["amount_inr"] = numeric_amt.fillna(rech["subscriber_id"].map(monthly_lookup))
rech["recharge_date"] = pd.to_datetime(rech["recharge_date"]).dt.strftime("%Y-%m-%d")

print("\n=== CLEAN RECHARGES CHECK ===")
print("Rows remaining:", len(rech))
print("Rebuilt amount_inr rows:", rebuilt_count)

subs.to_csv(os.path.join(CLEAN_DIR, "subscribers_clean.csv"), index=False)
rech.to_csv(os.path.join(CLEAN_DIR, "recharges_clean.csv"), index=False)

plans_src = os.path.join(RAW_DIR, "plans.csv")
plans_dst = os.path.join(CLEAN_DIR, "plans.csv")
shutil.copyfile(plans_src, plans_dst)
plans = pd.read_csv(plans_dst)

db_path = os.path.join("data", "tataplay.db")
with sqlite3.connect(db_path) as conn:
    subs.to_sql("subscribers", conn, if_exists="replace", index=False)
    rech.to_sql("recharges", conn, if_exists="replace", index=False)
    plans.to_sql("plans", conn, if_exists="replace", index=False)

    with open(os.path.join("sql", "queries.sql"), "r", encoding="utf-8") as f:
        queries = [q.strip() for q in f.read().split(";") if q.strip()]

    for idx, query in enumerate(queries, start=1):
        print(f"\n=== Q{idx} RESULT ===")
        df_res = pd.read_sql_query(query, conn)
        if idx == 2:
            print("Count:", len(df_res), "| tenure_months == 0:", (df_res["tenure_months"] == 0).sum())
        elif idx == 3:
            print("Rank 1 counts by city:\n", df_res[df_res["rnk"] == 1]["city"].value_counts())
            print("Kolkata first 4 rows:\n", df_res[df_res["city"] == "Kolkata"].head(4))
        else:
            print(df_res.to_string(index=False))