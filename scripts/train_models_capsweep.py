# scripts/train_models_capsweep.py
import argparse
import time
from datetime import datetime
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import xgboost as xgb

# ---------- Paths ----------
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data/data"
MODEL_DIR = PROJECT_ROOT / "experiments" / "best_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ---------- IO / Prep ----------
def load_data():
    print("Loading training data...")
    path = DATA_DIR / "processed" / "train_features.parquet"
    print(f"Reading: {path}")
    df = pd.read_parquet(path)
    print("\n=== Data Overview ===")
    print(f"Total rows: {len(df):,}")
    print(f"Unique search sessions: {df['ranker_id'].nunique():,}")
    print(f"Avg flights per search: {df.groupby('ranker_id').size().mean():.1f}")
    return df

def cap_candidates(df, group_col="ranker_id", k=800):
    """Train-time cap per query; always keep positives; no test capping."""
    sort_cols = ["is_direct", "price_vs_cheapest", "num_connections", "duration_hours"]
    asc = [False, True, True, True]

    out = (
        df.sort_values(sort_cols, ascending=asc, kind="mergesort")
          .groupby(group_col, sort=False)
          .head(k)
    )
    if "selected" in df.columns:
        keep = df.loc[df["selected"] == 1]
        out = pd.concat([out, keep], ignore_index=True)
        subset = ["Id"] if "Id" in df.columns else None
        out = out.drop_duplicates(subset=subset, keep="first")
    return out

def add_group_ranks_and_percentiles(df, group_col, cols, asc_map=None):
    """Adds *_rank, *_rank_pct, *_vs_min for each col (fixed indentation)."""
    if asc_map is None:
        asc_map = {c: True for c in cols}
    g = df.groupby(group_col, sort=False)

    for c in cols:
        asc = bool(asc_map.get(c, True))

        # rank and percentile
        df[f"{c}_rank"] = g[c].rank(method="min", ascending=asc)
        size = g[c].transform("count").clip(lower=1)
        if asc:
            df[f"{c}_rank_pct"] = ((df[f"{c}_rank"] - 1) / (size - 1)).fillna(0).astype(np.float32)
        else:
            df[f"{c}_rank_pct"] = ((size - df[f"{c}_rank"]) / (size - 1)).fillna(0).astype(np.float32)

        # vs_min with safe guards
        grp_min = g[c].transform("min")
        safe_min = grp_min.where(grp_min > 0, np.nan)
        ratio = df[c] / safe_min
        df[f"{c}_vs_min"] = (
            ratio.replace([np.inf, -np.inf], np.nan)
                 .fillna(1.0)
                 .astype(np.float32)
        )
    return df

def prepare_ranking_data(train_df, feature_cols):
    print("\n=== Preparing Data for Ranking ===")
    X = train_df[feature_cols].values
    y = train_df["selected"].values
    groups = train_df.groupby("ranker_id").size().values
    print(f"Total groups: {len(groups):,}")
    print(f"Group sizes - Min: {groups.min()}, Max: {groups.max()}, Mean: {groups.mean():.1f}")
    assert int(groups.sum()) == len(train_df), "Group sizes don't match total rows!"
    return X, y, groups, train_df["ranker_id"].values

def create_train_val_split(X, y, groups, ranker_ids, test_size=0.2, seed=42):
    print("\n=== Creating Train/Validation Split ===")
    rng = np.random.RandomState(seed)
    unique_rankers = np.unique(ranker_ids)
    rng.shuffle(unique_rankers)
    cut = int((1 - test_size) * len(unique_rankers))
    tr_ids = set(unique_rankers[:cut])

    idx = np.arange(len(y))
    tr_mask = np.array([rid in tr_ids for rid in ranker_ids])
    va_mask = ~tr_mask

    def pack(Xm, ym, rids):
        order = np.argsort(rids, kind="stable")
        Xs, ys, rs = Xm[order], ym[order], rids[order]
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

# ---------- Model ----------
def train_xgboost_ranker(X_train, y_train, train_groups, X_val, y_val, val_groups, feature_cols, apply_monotones=False):
    print("\n=== Training XGBoost Ranker ===")
    dtrain = xgb.DMatrix(X_train, label=y_train); dtrain.set_group(train_groups)
    dval   = xgb.DMatrix(X_val,   label=y_val);   dval.set_group(val_groups)

    params = {
        "objective": "rank:ndcg",
        "eval_metric": ["map@3", "ndcg@3"],  # early-stop uses last → ndcg@3
        "eta": 0.05,
        "max_depth": 8,
        "subsample": 1.0,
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

def hitrate_at_3(scores, y, groups, min_group=1):
    hits = []; i = 0
    for g in groups:
        if g >= min_group:
            s = scores[i:i+g]; t = y[i:i+g]
            k = min(3, g)
            topk = np.argpartition(-s, k-1)[:k]
            hits.append(1 if t[topk].max() == 1 else 0)
        i += g
    return float(np.mean(hits)) if hits else float("nan")

def save_model(model, model_name):
    model_path = MODEL_DIR / f"{model_name}.json"
    model.save_model(model_path)
    print(f"Model saved to: {model_path}")
    return model_path

# ---------- One run ----------
def run_once(cap_k=800, use_monotones=False, seed=42):
    print("\n" + "="*50)
    print(f"RUN with cap_k={cap_k} | monotones={use_monotones}")
    print("="*50)

    # Load fresh each run (avoid cascading caps)
    df = load_data()
    df = cap_candidates(df, k=cap_k)

    # Lean relatives
    rel_cols = []
    if "totalPrice" in df.columns: rel_cols.append("totalPrice")
    if "total_journey_hours" in df.columns:
        rel_cols.append("total_journey_hours")
    elif "duration_hours" in df.columns:
        rel_cols.append("duration_hours")

    df = add_group_ranks_and_percentiles(df, "ranker_id", rel_cols, {c: True for c in rel_cols})
    print("Added relative features for:", rel_cols)

    # Drop redundant variants if present
    drop_rel_dupes = [
        "price_vs_cheapest_rank","price_vs_cheapest_rank_pct",
        "price_vs_cheapest_vs_min","total_journey_hours_rank",
    ]
    present = [c for c in drop_rel_dupes if c in df.columns]
    if present:
        df.drop(columns=present, inplace=True)
        print("Dropped redundant relatives:", present)

    # Feature selection / coercion
    drop_cols = {"id","Id","ranker_id","ranker_Id","selected"}
    candidate_cols = [c for c in df.columns if c not in drop_cols]
    df[candidate_cols] = df[candidate_cols].apply(pd.to_numeric, errors="coerce")
    feature_cols = [c for c in candidate_cols if pd.api.types.is_numeric_dtype(df[c])]
    df[feature_cols] = df[feature_cols].astype(np.float32, copy=False)
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    df["selected"] = pd.to_numeric(df["selected"], errors="raise").astype(np.int8)

    # Prep + split (seed fixed → consistent split)
    X, y, groups, rids = prepare_ranking_data(df, feature_cols)
    X_tr, y_tr, g_tr, X_va, y_va, g_va = create_train_val_split(X, y, groups, rids, seed=seed)

    # Train
    model, evals_result = train_xgboost_ranker(
        X_tr, y_tr, g_tr, X_va, y_va, g_va,
        feature_cols=feature_cols, apply_monotones=use_monotones
    )

    # Validate Hit@3
    dval = xgb.DMatrix(X_va)
    use_iter = model.best_iteration if hasattr(model, "best_iteration") else len(evals_result["val"]["ndcg@3"]) - 1
    val_scores = model.predict(dval, iteration_range=(0, use_iter + 1))
    hit3_all  = hitrate_at_3(val_scores, y_va, g_va, min_group=1)
    hit3_ge11 = hitrate_at_3(val_scores, y_va, g_va, min_group=11)

    # Save model + feature cols
    tag = f"xgb_ranker_k{cap_k}"
    with open(MODEL_DIR / f"feature_cols_{tag}.pkl", "wb") as f:
        pickle.dump(feature_cols, f)
    model_path = save_model(model, model_name=tag)

    print(f"[cap_k={cap_k}]  Hit@3(all)={hit3_all:.4f}   Hit@3(g>=11)={hit3_ge11:.4f}")
    return {
        "cap_k": cap_k,
        "hit3_all": float(hit3_all),
        "hit3_ge11": float(hit3_ge11),
        "best_iter": getattr(model, "best_iteration", None),
        "best_ndcg3": getattr(model, "best_score", None),
        "model_path": str(model_path),
    }

# ---------- Main (sweep) ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--caps", type=int, nargs="+", default=[800, 1000, 1200],
                        help="Train-time candidate caps to sweep")
    parser.add_argument("--monotones", action="store_true", help="Enable monotone constraints")
    parser.add_argument("--seed", type=int, default=42, help="Seed for group split")
    args = parser.parse_args()

    t0 = time.time()
    results = []
    for k in args.caps:
        results.append(run_once(cap_k=k, use_monotones=args.monotones, seed=args.seed))

    # Print summary
    print("\n=== Cap sweep summary ===")
    for r in results:
        print(f"k={r['cap_k']:4d} | Hit@3(all)={r['hit3_all']:.4f} | Hit@3(g>=11)={r['hit3_ge11']:.4f} | "
              f"best_ndcg3={r['best_ndcg3']} | model={r['model_path']}")

    # Save CSV summary
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = MODEL_DIR / f"capsweep_results_{ts}.csv"
    pd.DataFrame(results).to_csv(summary_path, index=False)
    print(f"\nSaved sweep summary to: {summary_path}")

    # Best by Hit@3(all)
    best = max(results, key=lambda r: r["hit3_all"])
    print(f"\nBest by Hit@3(all): k={best['cap_k']}  -> {best['model_path']}")
    print(f"Total runtime: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
