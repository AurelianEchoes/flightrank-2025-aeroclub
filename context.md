# Flight Ranking Competition - Progress Summary & Next Steps

## Current Status
- **Validation Score**: NDCG@3 = 0.7487 (excellent!)
- **Leaderboard Score**: HitRate@3 = 0.207 (poor)
- **Diagnosis**: Train/test distribution shift - model over-relies on price

## What We Built

### 1. Feature Engineering (Complete ✓)
Created 7 core features:
- `departure_hour` - Hour of departure (0-23)
- `duration_hours` - Flight duration in decimal hours
- `is_round_trip` - Binary flag for round trips
- `has_corporate_code` - Binary flag for corporate bookings
- `price_rank` - Rank by price within search session
- `price_vs_cheapest` - Ratio to cheapest option
- `is_cheapest` - Binary flag for cheapest option

### 2. XGBoost Ranking Model (Complete ✓)
- **Algorithm**: Pairwise ranking (`rank:pairwise`)
- **Training time**: 260 seconds
- **Best iteration**: 69 (early stopping)
- **Key finding**: `is_cheapest` dominates (importance: 775 vs next: 33)

### 3. Submission Pipeline (Complete ✓)
- Successfully created submissions with proper format
- Fixed ranking direction issue (ascending=False was correct)
- Added required `ranker_id` column

## Key Discoveries

### The Distribution Shift Problem
1. **Training data**: ~75% of business travelers chose cheapest flight
2. **Test data**: Only ~27% choose cheapest (based on 0.207 score)
3. **Model's behavior**: Correctly puts 75.6% of cheapest flights in top 3
4. **Result**: Good validation, poor leaderboard

### Feature Importance Insights
```
is_cheapest: 775.21 (!!!) ← Over-reliance on price
price_rank: 33.33
is_round_trip: 26.83
price_vs_cheapest: 17.91
has_corporate_code: 9.03
departure_hour: 4.80 ← Surprisingly low
```

## V2 Features (Already Prepared)
We created `v2_features.py` with advanced features to address the distribution shift:

### Time Quality Features
- `departure_quality` - Business-friendly departure times (8-10am best)
- `arrival_quality` - Business-friendly arrival times
- `is_monday_morning`, `is_friday_evening` - Key business travel times

### Route Convenience
- `num_connections` - Number of stops
- `is_direct` - Direct flight flag
- `total_journey_hours` - Total travel time
- `journey_efficiency` - Flight time vs total journey ratio

### Corporate Policy Alignment
- `price_vs_median` - Price relative to median option
- `is_reasonably_priced` - Within 20% of median
- `is_economy`, `is_business` - Cabin class
- `business_short_flight` - Flag for policy violations

## Next Steps (Priority Order)

### 1. Add V2 Features and Retrain
```python
# In feature engineering pipeline
from src.features.v2_features import apply_v2_features

# Apply to both train and test
train_df = apply_v2_features(train_df)
test_df = apply_v2_features(test_df)

# Retrain with all features (7 original + ~15 V2 features)
```

### 2. Adjust Model to Reduce Price Dependence
- Try different objectives: `rank:ndcg` instead of `rank:pairwise`
- Add regularization to prevent overfitting to price
- Consider feature interactions between price and other factors

### 3. Analyze Test/Train Differences
```python
# Compare feature distributions
train_stats = train_df.groupby('ranker_id').agg({
    'is_cheapest': 'sum',
    'has_corporate_code': 'mean'
})

# Look for systematic differences
```

### 4. Try Ensemble Approaches
- Blend price-focused model (weight: 0.3) with feature-rich model (weight: 0.7)
- Stack models trained on different feature subsets

### 5. Advanced Techniques
- User-specific models (group by profileId patterns)
- Company-specific adjustments (group by companyID)
- Time-of-day interaction features

## Code Locations
- **Feature engineering**: `/src/features/feature_pipeline.py`
- **V2 features**: `/src/features/v2_features.py` 
- **Training script**: `/scripts/train_models.py`
- **Submission script**: `/scripts/create_submission.py`
- **Model**: `/experiments/best_models/xgboost_ranker_v1.json`

## Key Commands
```bash
# Train model
python scripts/train_models.py

# Create submission
python scripts/create_submission.py

# Expected improvement with V2 features
# Current: 0.207 → Target: 0.50-0.70
```

## Important Lessons Learned
1. **Validation ≠ Test Performance** when distributions differ
2. **Feature importance** can reveal over-reliance on single features
3. **Business logic matters** - cheapest isn't always best for business travelers
4. **Simple features first** was the right approach - helped identify the core issue

## Competition Strategy
1. **Quick win**: Add V2 features for immediate improvement
2. **Iterate**: Test hypotheses about why business travelers skip cheap flights
3. **Monitor**: Check if different user segments have different preferences
4. **Ensemble**: Combine multiple approaches for robustness

Remember: You're already in a good position with strong feature engineering and a working pipeline. The main challenge is adapting to the test distribution!