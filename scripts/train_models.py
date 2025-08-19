import pandas as pd
import numpy as np
import xgboost as xgb
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
import time
import pickle
from oof_priors import add_oof_priors
# Set up paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data/data'
MODEL_DIR = PROJECT_ROOT / 'experiments' / 'best_models'
MODEL_DIR.mkdir(parents=True, exist_ok=True)

def load_data():
    """Load the processed training data"""
    print("Loading training data...")
    path = DATA_DIR / 'processed' / 'train_features.parquet'
    print(f"Reading: {path}")
    train_df = pd.read_parquet(path)
    
    # Data overview
    print("\n=== Data Overview ===")
    print(f"Total rows: {len(train_df):,}")
    print(f"Unique search sessions: {train_df['ranker_id'].nunique():,}")
    print(f"Avg flights per search: {train_df.groupby('ranker_id').size().mean():.1f}")
    
    return train_df

def prepare_ranking_data(train_df, feature_cols):
    """Prepare data in the format needed for ranking"""
    print("\n=== Preparing Data for Ranking ===")
    
    # Extract features and target
    X = train_df[feature_cols].values
    y = train_df['selected'].values
    
    # CRITICAL: Create group information for ranking
    groups = train_df.groupby('ranker_id').size().values
    print(f"Total groups: {len(groups):,}")
    print(f"Group sizes - Min: {groups.min()}, Max: {groups.max()}, Mean: {groups.mean():.1f}")
    
    # Verify groups sum to total rows
    assert sum(groups) == len(train_df), "Group sizes don't match total rows!"
    
    return X, y, groups, train_df['ranker_id'].values

def create_train_val_split(X, y, groups, ranker_ids, test_size=0.2, seed=42):
    print("\n=== Creating Train/Validation Split ===")
    rng = np.random.RandomState(seed)
    unique_rankers = np.unique(ranker_ids)
    rng.shuffle(unique_rankers)
    cut = int((1 - test_size) * len(unique_rankers))
    tr_ids = set(unique_rankers[:cut])
    va_ids = set(unique_rankers[cut:])
    
    # Build train and val frames, then sort by ranker_id to make groups contiguous
    idx = np.arange(len(y))
    tr_mask = np.array([rid in tr_ids for rid in ranker_ids])
    va_mask = ~tr_mask
    
    def pack(Xm, ym, rids):
        order = np.argsort(rids, kind="stable")               # contiguity
        Xs, ys, rs = Xm[order], ym[order], rids[order]
        # group sizes in this exact order
        _, counts = np.unique(rs, return_counts=True)
        return Xs, ys, counts

    X_train, y_train, train_groups = pack(X[tr_mask], y[tr_mask], ranker_ids[tr_mask])
    X_val,   y_val,   val_groups   = pack(X[va_mask], y[va_mask], ranker_ids[va_mask])

    print(f"Train samples: {len(y_train):,} | Train groups: {len(train_groups):,}")
    print(f"Val samples:   {len(y_val):,}   | Val groups:   {len(val_groups):,}")
    return X_train, y_train, train_groups, X_val, y_val, val_groups

def build_monotone_constraints(feature_cols):
    must_neg = {"totalPrice","price_vs_cheapest","price_rank","num_connections","duration_hours","total_journey_hours"}
    must_pos = {"is_direct","is_cheapest","is_reasonably_priced"}
    return "(" + ",".join(str(-1 if f in must_neg else 1 if f in must_pos else 0) for f in feature_cols) + ")"

def cap_candidates(df, group_col="ranker_id", k=1200):
    sort_cols = ["is_direct","price_vs_cheapest","num_connections","duration_hours"]
    asc = [False, True, True, True]

    out = (
        df.sort_values(sort_cols, ascending=asc, kind="mergesort")
          .groupby(group_col, sort=False).head(k)
    )
    if "selected" in df.columns:
        keep = df.loc[df["selected"] == 1]
        out = pd.concat([out, keep], ignore_index=True)

        # de-dupe by Id if present, otherwise by all columns
        subset = ["Id"] if "Id" in df.columns else None
        out = out.drop_duplicates(subset=subset, keep="first")

    return out


def add_group_ranks_and_percentiles(df, group_col, cols, asc_map=None):
    if asc_map is None:
        asc_map = {c: True for c in cols}
    g = df.groupby(group_col, sort=False)

    for c in cols:
        asc = asc_map[c]

        # ranks
        df[f"{c}_rank"] = g[c].rank(method="min", ascending=asc)

        size = g[c].transform("count").clip(lower=1)
        if asc:
            df[f"{c}_rank_pct"] = ((df[f"{c}_rank"] - 1) / (size - 1)).fillna(0).astype(np.float32)
        else:
            df[f"{c}_rank_pct"] = ((size - df[f"{c}_rank"]) / (size - 1)).fillna(0).astype(np.float32)

        # vs_min (NaN/inf-safe)
        grp_min = g[c].transform("min")
        safe_min = grp_min.where(grp_min > 0, np.nan)
        ratio = df[c] / safe_min
        df[f"{c}_vs_min"] = (
            ratio.replace([np.inf, -np.inf], np.nan)
                 .fillna(1.0)
                 .astype(np.float32)
        )

    return df


def train_xgboost_ranker(X_train, y_train, train_groups, X_val, y_val, val_groups, feature_cols, apply_monotones=True):
    print("\n=== Training XGBoost Ranker ===")

    dtrain = xgb.DMatrix(X_train, label=y_train); dtrain.set_group(train_groups)
    dval   = xgb.DMatrix(X_val,   label=y_val);   dval.set_group(val_groups)
    
    params = {
        "objective": "rank:ndcg",
        "eval_metric": ["map@3", "ndcg@3"],  # early stop uses *last* → ndcg@3
        "eta": 0.05,
        "max_depth": 8,
        "subsample": 1.0,            # don’t row-bag for ranking
        "colsample_bytree": 0.8,
        "colsample_bynode": 0.8,
        "min_child_weight": 50,
        "lambda": 2.0,
        "alpha": 0.1,
        "tree_method": "hist",
        "seed": 42,
    }
    if apply_monotones:
        mono = build_monotone_constraints(feature_cols)
        assert mono.count(",") + 1 == len(feature_cols), "monotone length mismatch"
        params["monotone_constraints"] = mono
    print("Training model (early-stopping on ndcg@3)...")
    evals_result = {}
    bst = xgb.train(
        params,
        dtrain,
        num_boost_round=350, 
        evals=[(dtrain, "train"), (dval, "val")],
        evals_result=evals_result,
        verbose_eval=25,
        early_stopping_rounds=100,
        maximize=True,
    )
    print("best_iter:", bst.best_iteration, "best_ndcg3:", bst.best_score)
    
    return bst, evals_result


def analyze_feature_importance(model, feature_cols):
    """Analyze and display feature importance"""
    print("\n=== Feature Importance ===")
    
    # Get feature importance
    importance = model.get_score(importance_type='gain')
    
    # Create importance dataframe
    importance_df = pd.DataFrame([
        {'feature': feature_cols[int(k[1:])], 'importance': v}
        for k, v in importance.items()
    ]).sort_values('importance', ascending=False)
    
    print("\nTop features by importance:")
    for idx, row in importance_df.iterrows():
        print(f"{row['feature']:20s}: {row['importance']:8.2f}")
    
    return importance_df
import numpy as np

def hitrate_at_3(scores, y, groups, min_group=1):
    """Compute Hit@3 over groups; ignore groups smaller than min_group."""
    hits = []
    i = 0
    for g in groups:
        if g >= min_group:
            s = scores[i:i+g]
            t = y[i:i+g]
            # faster than full argsort for top-k
            k = min(3, g)
            topk_idx = np.argpartition(-s, k-1)[:k]
            hits.append(1 if t[topk_idx].max() == 1 else 0)
        i += g
    return float(np.mean(hits)) if hits else float("nan")


def save_model(model, model_name='xgboost_ranker_k1200_oof'):  
    model_path = MODEL_DIR / f'{model_name}.json'
    model.save_model(model_path)
    print(f"\nModel saved to: {model_path}")
    return model_path


def main():
    """Minimal, stable training pipeline (no OOF priors)"""
    print("="*50)
    print("FLIGHT RANKING MODEL TRAINING")
    print("="*50)

    # ---- Load + cap ----
    train_df = load_data()
    train_df = cap_candidates(train_df, k=1200)

    # ---- Lean per-query relatives (rank_pct, vs_min) ----
    rel_cols = []
    if "totalPrice" in train_df.columns:
        rel_cols.append("totalPrice")
    if "total_journey_hours" in train_df.columns:
        rel_cols.append("total_journey_hours")
    elif "duration_hours" in train_df.columns:
        rel_cols.append("duration_hours")

    asc_map = {c: True for c in rel_cols}  # lower = better
    train_df = add_group_ranks_and_percentiles(train_df, "ranker_id", rel_cols, asc_map)
    print("Added relative features for:", rel_cols)

    # ---- Drop redundant relatives if present ----
    drop_rel_dupes = [
        "price_vs_cheapest_rank",
        "price_vs_cheapest_rank_pct",
        "price_vs_cheapest_vs_min",
        "total_journey_hours_rank",
    ]
    present = [c for c in drop_rel_dupes if c in train_df.columns]
    if present:
        train_df.drop(columns=present, inplace=True)
    print("Dropped redundant relative features:", present)

    # ---- Numeric coercion / feature selection ----
    drop_cols = {"id", "Id", "ranker_id", "ranker_Id", "selected", "searchRoute"}
    candidate_cols = [c for c in train_df.columns if c not in drop_cols]

    train_df[candidate_cols] = train_df[candidate_cols].apply(pd.to_numeric, errors="coerce")
    feature_cols = [c for c in candidate_cols if pd.api.types.is_numeric_dtype(train_df[c])]

    train_df[feature_cols] = train_df[feature_cols].astype(np.float32, copy=False)
    train_df[feature_cols] = train_df[feature_cols].replace([np.inf, -np.inf], np.nan)
    train_df["selected"] = pd.to_numeric(train_df["selected"], errors="raise").astype(np.int8)

    # ---- Prepare ranking data + split ----
    X, y, groups, ranker_ids = prepare_ranking_data(train_df, feature_cols)
    X_train, y_train, train_groups, X_val, y_val, val_groups = create_train_val_split(
        X, y, groups, ranker_ids
    )

    # ---- Train ----
    USE_MONOTONES = False
    model, evals_result = train_xgboost_ranker(
        X_train, y_train, train_groups,
        X_val, y_val, val_groups,
        feature_cols=feature_cols,
        apply_monotones=USE_MONOTONES
    )

    # ---- Evaluate Hit@3 on validation ----
    dval_scored = xgb.DMatrix(X_val)
    use_iter = model.best_iteration if hasattr(model, "best_iteration") else len(evals_result["val"]["ndcg@3"]) - 1
    val_scores = model.predict(dval_scored, iteration_range=(0, use_iter + 1))

    val_hit3_all  = hitrate_at_3(val_scores, y_val, val_groups, min_group=1)
    val_hit3_ge11 = hitrate_at_3(val_scores, y_val, val_groups, min_group=11)
    print(f"Validation Hit@3 (all groups): {val_hit3_all:.4f}")
    print(f"Validation Hit@3 (groups>=11): {val_hit3_ge11:.4f}")

    # ---- Importance + save ----
    importance_df = analyze_feature_importance(model, feature_cols)
    with open(MODEL_DIR / "feature_cols.pkl", "wb") as f:
        pickle.dump(feature_cols, f)
    save_model(model, model_name="xgb_ranker_k1200_lean")

    print("\n" + "="*50)
    print("TRAINING COMPLETE!")
    print("="*50)
    return model, importance_df


if __name__ == "__main__":      
    model, importance = main()
