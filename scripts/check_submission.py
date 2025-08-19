import pandas as pd
import numpy as np
from scipy.stats import spearmanr

# Load files
sub = pd.read_csv("data/data/submissions/submission_v2+v1_features.csv")
test_df = pd.read_parquet("data/data/processed/test_features.parquet")

# Ensure 'Id' exists in test_df
if "Id" not in test_df.columns:
    if "id" in test_df.columns:
        test_df = test_df.rename(columns={"id": "Id"})
    else:
        raise ValueError("Neither 'Id' nor 'id' found in test features.")

print("Submission cols:", sub.columns.tolist())  # expect ['Id','ranker_id','selected']

# Choose ONLY feature columns from test_df (no 'Id', no 'ranker_id' to avoid collisions)
feature_probe = [
    "is_direct", "is_cheapest", "num_connections",
    "totalPrice", "price_vs_cheapest", "price_vs_median", "price_rank"
]
probe_cols = [c for c in feature_probe if c in test_df.columns]

# Merge features onto submission by Id
df = sub.merge(test_df[["Id"] + probe_cols], on="Id", how="left", validate="one_to_one")

# Check join success on the feature columns only
missing = df[probe_cols].isna().any(axis=1).sum()
print(f"Rows with missing joined features: {missing} (should be 0)")

# Sanity: ranks are 1..N within each group (using ranker_id from submission)
g = df.groupby("ranker_id")["selected"].agg(["min","max","count"])
ok = (g["min"] == 1).all() and (g["max"] == g["count"]).all()
print("Ranking integrity 1..N per group:", ok)

# Cheapest vs non-cheapest
if "is_cheapest" in df.columns:
    cheapest = df[df["is_cheapest"] == 1]["selected"]
    not_cheapest = df[df["is_cheapest"] == 0]["selected"]
    print("\nCheapest flights:")
    print(f"  mean rank:   {cheapest.mean():.2f}")
    print(f"  median rank: {cheapest.median():.2f}")
    print(f"  top-3 rate:  {(cheapest <= 3).mean()*100:.1f}%")
    print("Non-cheapest flights:")
    print(f"  mean rank:   {not_cheapest.mean():.2f}")
    print(f"  top-3 rate:  {(not_cheapest <= 3).mean()*100:.1f}%")

# Direct vs connecting
if "is_direct" in df.columns:
    direct = df[df["is_direct"] == 1]["selected"]
    connect = df[df["is_direct"] == 0]["selected"]
    print("\nDirect flights:")
    print(f"  mean rank:   {direct.mean():.2f}")
    print(f"  top-3 rate:  {(direct <= 3).mean()*100:.1f}%")
    print("Connecting flights:")
    print(f"  mean rank:   {connect.mean():.2f}")
    print(f"  top-3 rate:  {(connect <= 3).mean()*100:.1f}%")

# Correlations (lower rank is better → use -rank)
df["neg_rank"] = -df["selected"].astype(float)
def safe_spearman(col):
    if col in df.columns and df[col].notna().any():
        rho, p = spearmanr(df.loc[df[col].notna(), "neg_rank"], df.loc[df[col].notna(), col])
        print(f"Spearman(neg_rank, {col}): rho={rho:.3f}, p={p:.3g}")

for col in ["price_vs_cheapest", "price_vs_median", "num_connections"]:
    safe_spearman(col)

# 4) Spot-check: composition of the very top ranks
for k in (1, 2, 3):
    mask = df["selected"] <= k
    n = int(mask.sum())
    if n == 0:
        continue
    print(f"\nTop-{k} coverage: {n:,} rows ({n/len(df):.1%})")
    if "is_direct" in df.columns:
        direct_share = df.loc[mask, "is_direct"].astype(float).mean()
        print(f"  direct share:   {direct_share:.1%}")
    if "is_cheapest" in df.columns:
        cheapest_share = df.loc[mask, "is_cheapest"].astype(float).mean()
        print(f"  cheapest share: {cheapest_share:.1%}")

if "is_direct" in df.columns:
    print("\nRank-1 direct share:", df.loc[df["selected"]==1, "is_direct"].astype(float).mean())
if "is_cheapest" in df.columns:
    print("Rank-1 cheapest share:", df.loc[df["selected"]==1, "is_cheapest"].astype(float).mean())
