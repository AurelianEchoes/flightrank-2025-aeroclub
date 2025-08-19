import pandas as pd

# Load your test data to get ranker_id
test_df = pd.read_parquet('/Users/jt/Documents/Kaggle_competition/data/data/processed/test_features.parquet')

# Load your current submission
sub = pd.read_csv('/Users/jt/Documents/Kaggle_competition/data/data/submissions/submission_v1_baseline.csv')

# Merge to add ranker_id
sub_with_ranker = sub.merge(test_df[['Id', 'ranker_id']], on='Id', how='left')

# Reorder columns to match requirement
submission_fixed = sub_with_ranker[['Id', 'ranker_id', 'selected']]

# Save the corrected submission
submission_fixed.to_csv('/Users/jt/Documents/Kaggle_competition/data/data/submissions/submission_v1_fixed.csv', index=False)

print("Fixed submission shape:", submission_fixed.shape)
print("Columns:", submission_fixed.columns.tolist())
print("\nFirst 5 rows:")
print(submission_fixed.head())
print("\nSaved as: submission_v1_fixed.csv")