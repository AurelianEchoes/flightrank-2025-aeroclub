# FlightRank 2025 — Learning-to-Rank for Flight Itineraries

This repo contains my end-to-end pipeline for the Kaggle **FlightRank 2025: Aeroclub RecSys Cup**.

## What’s inside
- `scripts/` — feature generation, training (XGBoost ranker), prediction.
- `src/` — feature utilities, metrics (Hit@3, NDCG@3), validation split helpers.
- `configs/` — model and feature toggles (YAML).
- `docs/` — retrospective and notes.

## Results (competition run)
- Best Public LB: **0.37223** (XGBoost; unweighted per-query Hit@3 alignment; k=800 candidate cap).
- Key experiments: weighting schemes, monotonic constraints, relative features.

## Reproducibility
- Data are **not** included. Use Kaggle CLI to download locally.
- Python `requirements.txt` provided. 

## Roadmap & Learnings
Key takeaways from this project: aligning validation to the leaderboard mattered most—unweighted per-query Hit@3/NDCG@3 tracked best, while group-size weighting misled decisions; trimming long candidate tails (k≈800) improved speed and stability; lean per-query relatives beat heavier stacks; and monotonic constraints consistently hurt generalisation. Next steps (v2) focus on production-safe lifts: add a duplicate-aware `flight_hash` and use it for dual-granularity ranks plus a tiny rule-based re-rank to win tie-breaks; normalise time in UTC and add cyclical hour/DOW features; include a distance baseline (`direct_price_per_km`) to contextualise fares; introduce train-only or expanding-window history stats for `uid`/`companyID` (past-only to avoid leakage); and stabilise with a small equal-weight ensemble across XGBoost objectives (`rank:ndcg`, `rank:map`, `pairwise`) with optional LightGBM diversity. I’ll implement these in short PRs, track local Hit@3/NDCG@3 deltas, and tag a `v1.1` release once the improvements are reproducible.


Run:
```bash
make setup
make features
make train
make predict
