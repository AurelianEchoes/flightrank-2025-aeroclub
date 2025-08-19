import pandas as pd
import numpy as np
import xgboost as xgb
from pathlib import Path
import pickle

# Set up paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data' / 'data'  # FIXED: data/data path
MODEL_DIR = PROJECT_ROOT / 'experiments' / 'best_models'
SUBMISSION_DIR = DATA_DIR / 'submissions'
SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)


def add_group_ranks_and_percentiles(df, group_col, cols, asc_map=None):
    
    if asc_map is None:
        asc_map = {c: True for c in cols}

    # ensure numeric
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float32)

    g = df.groupby(group_col, sort=False)
    for c in cols:
        asc = asc_map.get(c, True)

        df[f"{c}_rank"] = g[c].rank(method="min", ascending=asc)

        size = g[c].transform("count")
        denom = (size - 1).clip(lower=1)
        if asc:
            pct = (df[f"{c}_rank"] - 1) / denom
        else:
            pct = (size - df[f"{c}_rank"]) / denom
        df[f"{c}_rank_pct"] = pct.fillna(0.0).astype(np.float32)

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


def load_test_data():
    """Load the test data"""
    print("Loading test data...")
    test_df = pd.read_parquet(DATA_DIR / 'processed' / 'test_features.parquet')
    print(f"Test data shape: {test_df.shape}")
    print(f"Unique search sessions: {test_df['ranker_id'].nunique():,}")
     # Ensure we have 'Id'
    if "Id" not in test_df.columns:
        if "id" in test_df.columns:
            test_df = test_df.rename(columns={"id": "Id"})
        else:
            raise ValueError("No Id or id column found in test features.")

    print(f"Test data shape: {test_df.shape}")
    print(f"Unique search sessions: {test_df['ranker_id'].nunique():,}")
    return test_df

def load_model(model_name='xgboost_ranker_k1200_full.json'):
    """Load the trained model"""
    print(f"\nLoading model: {model_name}")
    model_path = MODEL_DIR / model_name
    
    # Load XGBoost model from JSON
    model = xgb.Booster()
    model.load_model(str(model_path))
    
    return model

def create_predictions(model, test_df, feature_cols):
    """Generate predictions for test data"""
    print("\nGenerating predictions...")

    missing = [f for f in feature_cols if f not in test_df.columns]
    if missing:
        raise RuntimeError(
            f"{len(missing)} model features missing in test. "
            f"Rebuild test features. Examples: {missing[:10]}"
        )

    # Prepare features
    X_test = (
        test_df[feature_cols]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .astype(np.float32)
    )
    assert list(X_test.columns) == list(feature_cols), "Feature order mismatch"

    dtest = xgb.DMatrix(X_test)

    # Use best_iteration if saved; else fall back to full model
    it_range = (0, 0)  # placeholder, will switch to None if unknown
    best_iter = None
    try:
        attrs = model.attributes() or {}
        if "best_iteration" in attrs:
            # XGBoost stores attributes as strings
            best_iter = int(float(attrs["best_iteration"]))
        elif "best_ntree_limit" in attrs:  # rare, older saves
            best_iter = int(float(attrs["best_ntree_limit"])) - 1
        else:
            # last-resort: length of dump (number of trees) - 1
            best_iter = len(model.get_dump(dump_format="text")) - 1
    except Exception:
        best_iter = None

    if best_iter is not None and best_iter >= 0:
        it_range = (0, best_iter + 1)
        scores = model.predict(dtest, iteration_range=it_range)
        print(f"Using best_iteration={best_iter}")
    else:
        scores = model.predict(dtest)
        print("best_iteration not found; using full model.")

    test_df["score"] = scores
    print(f"Score range: [{scores.min():.4f}, {scores.max():.4f}]")
    print(f"Score mean: {scores.mean():.4f}")
    return test_df


def scores_to_ranks(test_df):
    """Convert prediction scores to ranks within each search session"""
    print("\nConverting scores to ranks...")
    
    test_df['selected'] = test_df.groupby('ranker_id')['score'].rank(
        method='first',
        ascending = False  
    ).astype(int)
    
    # Verify ranking
    print("\nRanking verification:")
    print(f"Rank range: [{test_df['selected'].min()}, {test_df['selected'].max()}]")
    
    # Check a sample group
    sample_ranker = test_df['ranker_id'].iloc[0]
    sample_group = test_df[test_df['ranker_id'] == sample_ranker][['Id', 'score', 'selected']].sort_values('selected')
    print(f"\nSample ranking for ranker_id {sample_ranker}:")
    print(sample_group.head())
    
    # Additional verification
    print(f"\nChecking ranking logic:")
    print("Best rank (1) has score:", sample_group.iloc[0]['score'])
    print("Worst rank has score:", sample_group.iloc[-1]['score'])
    print("Scores should INCREASE from best to worst rank")
    
    return test_df

def validate_submission(submission_df):
    """Validate the submission format"""
    print("\nValidating submission...")
    
    # Check required columns
    required_cols = ['Id', 'ranker_id', 'selected']
    if list(submission_df.columns) != required_cols:
        print(f"❌ Wrong columns! Expected {required_cols}, got {list(submission_df.columns)}")
        return False
    
    # Check all ranks are valid within each group
    issues = []
    
    for ranker_id, group in submission_df.groupby('ranker_id'):
        ranks = group['selected'].values
        expected_ranks = list(range(1, len(ranks) + 1))
        
        if sorted(ranks) != expected_ranks:
            issues.append(f"Invalid ranks for ranker_id {ranker_id}")
    
    if issues:
        print(f"❌ Found {len(issues)} issues!")
        print(issues[:5])  # Show first 5
    else:
        print("✅ All rankings are valid!")
    
    # Check submission statistics
    print(f"\nSubmission stats:")
    print(f"Total rows: {len(submission_df):,}")
    print(f"Unique search sessions: {submission_df['ranker_id'].nunique():,}")
    print(f"Avg flights per search: {submission_df.groupby('ranker_id').size().mean():.1f}")
    
    return len(issues) == 0

def save_submission(submission_df, version='nomono_cap800_rel4'):
    """Save submission file"""
    # Ensure correct column order: Id, ranker_id, selected
    submission_df = submission_df[['Id', 'ranker_id', 'selected']]
    
    # Save as CSV (more reliable for Kaggle)
    filename = f'submission_{version}.csv'
    filepath = SUBMISSION_DIR / filename
    submission_df.to_csv(filepath, index=False)
    
    print(f"\n✅ Submission saved to: {filepath}")
    print(f"File size: {filepath.stat().st_size / 1024 / 1024:.1f} MB")
    
    # Show sample of the file
    print(f"\nFirst 5 rows of submission:")
    print(submission_df.head())
    
    return filepath

def load_feature_cols():
    with open(MODEL_DIR / 'feature_cols.pkl', 'rb') as f:
        feature_cols = pickle.load(f)
    print(f"Loaded {len(feature_cols)} features. First 10: {feature_cols[:10]}")
    return feature_cols


def main():
    print("="*50)
    print("CREATING SUBMISSION FOR FLIGHT RANKING - FIXED")
    print("="*50)

    feature_cols = load_feature_cols()

    # 1) Load test
    test_df = load_test_data()

    # 2) Build the SAME relative features used in training
    def _base_from_rel(name: str):
        for suf in ("_rank_pct", "_vs_min", "_rank"):
            if name.endswith(suf):
                return name[: -len(suf)]
        return None

    base_cols = sorted({_base_from_rel(c) for c in feature_cols if _base_from_rel(c)})
    base_cols = [c for c in base_cols if c in test_df.columns]  # only those present
    if base_cols:
        asc_map = {c: True for c in base_cols}  # lower is better
        test_df = add_group_ranks_and_percentiles(test_df, "ranker_id", base_cols, asc_map)
        test_df.replace([np.inf, -np.inf], np.nan, inplace=True)
        print(f"Added relative features for test: {base_cols}")

    # 3) Load model
    model = load_model(model_name="xgboost_ranker_k1200_full.json")

    # 4) Predict → Rank → Validate → Save
    test_df = create_predictions(model, test_df, feature_cols)
    test_df = scores_to_ranks(test_df)
    submission_df = test_df[['Id', 'ranker_id', 'selected']].copy()

    if validate_submission(submission_df):
        save_submission(submission_df, version='full_test')
        print("\n" + "="*50)
        print("SUBMISSION CREATED SUCCESSFULLY!")
        print("="*50)
    return submission_df
if __name__ == "__main__":
    submission_df = main()
