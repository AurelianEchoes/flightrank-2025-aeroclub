# scripts/generate_features.py - CHUNKED VERSION (FIXED)
import sys
sys.path.append('..')
import pandas as pd
from src.features.feature_pipeline import create_all_features

# Load only the RAW columns we need (not the created features)
print("Loading data...")

needed_columns = [
    # Core identifiers & targets
    'Id',
    'ranker_id',
    'selected',
    
    # Price & routing (RAW columns)
    'totalPrice',
    'legs0_departureAt',
    'legs0_duration', 
    'searchRoute',
    
    # Corporate/policy inputs (RAW columns)
    'corporateTariffCode',
    'pricingInfo_isAccessTP',
    
    # NEW: Raw columns needed for V2 features
    'legs0_arrivalAt',                               # for arrival_quality & total_journey_hours
    'legs0_segments0_departureFrom_airport_iata',    # for connection counting
    'legs0_segments1_departureFrom_airport_iata',    # for connection counting
    'legs0_segments2_departureFrom_airport_iata',    # for connection counting
    'legs0_segments3_departureFrom_airport_iata',    # for connection counting (if exists)
    'legs0_segments0_cabinClass',                    # for is_economy/is_business flags
]

print("Loading training data with selected columns...")
try:
    train = pd.read_parquet('data/data/raw/train.parquet', columns=needed_columns)
    print(f"✓ Train loaded successfully: {train.shape}")
except Exception as e:
    print(f"Error loading train data: {e}")
    print("Available columns check needed...")
    # Load a small sample to see available columns
    sample = pd.read_parquet('data/data/raw/train.parquet', nrows=5)
    print("Available columns:", list(sample.columns))
    sys.exit(1)

# Load test data (exclude 'selected' column)
test_columns = [col for col in needed_columns if col != 'selected']
try:
    test = pd.read_parquet('../data/data/raw/test.parquet', columns=test_columns)
    print(f"✓ Test loaded successfully: {test.shape}")
except Exception as e:
    print(f"Error loading test data: {e}")
    sys.exit(1)

# CHUNKED PROCESSING FOR TRAINING DATA
print("\n" + "="*50)
print("CREATING FEATURES FOR TRAINING DATA IN CHUNKS...")
print("="*50)
chunk_size = 1_000_000
processed_chunks = []

for i in range(0, len(train), chunk_size):
    chunk_num = i//chunk_size + 1
    total_chunks = len(train)//chunk_size + 1
    print(f"\nProcessing chunk {chunk_num} of {total_chunks}...")
    
    chunk = train.iloc[i:i+chunk_size].copy()
    print(f"  Chunk size: {len(chunk):,} rows")
    
    # Apply feature engineering
    chunk_with_features = create_all_features(chunk)
    processed_chunks.append(chunk_with_features)
    
    print(f"  ✓ Chunk {chunk_num} complete! Now has {len(chunk_with_features.columns)} columns")

# Combine all chunks
print(f"\nCombining {len(processed_chunks)} chunks...")
train_with_features = pd.concat(processed_chunks, ignore_index=True)
print(f"✓ Training data combined: {train_with_features.shape}")

# CHUNKED PROCESSING FOR TEST DATA
print("\n" + "="*50)
print("CREATING FEATURES FOR TEST DATA IN CHUNKS...")
print("="*50)
test_chunks = []

for i in range(0, len(test), chunk_size):
    chunk_num = i//chunk_size + 1
    total_chunks = len(test)//chunk_size + 1
    print(f"\nProcessing chunk {chunk_num} of {total_chunks}...")
    
    chunk = test.iloc[i:i+chunk_size].copy()
    print(f"  Chunk size: {len(chunk):,} rows")
    
    # Apply feature engineering  
    chunk_with_features = create_all_features(chunk)
    test_chunks.append(chunk_with_features)
    
    print(f"  ✓ Chunk {chunk_num} complete! Now has {len(chunk_with_features.columns)} columns")

# Combine test chunks
print(f"\nCombining {len(test_chunks)} test chunks...")
test_with_features = pd.concat(test_chunks, ignore_index=True)
print(f"✓ Test data combined: {test_with_features.shape}")

# Save processed data
print("\n" + "="*50)
print("SAVING PROCESSED DATA...")
print("="*50)
try:
    train_with_features.to_parquet('../data/data/processed/train_features.parquet')
    print("✓ Training features saved to train_features.parquet")
    
    test_with_features.to_parquet('../data/data/processed/test_features.parquet')
    print("✓ Test features saved to test_features.parquet")
except Exception as e:
    print(f"Error saving data: {e}")
    sys.exit(1)

# Show what features were created
print("\n" + "="*50)
print("FEATURE CREATION SUMMARY")
print("="*50)
print(f"Started with {len(needed_columns)} raw columns")
print(f"Ended with {len(train_with_features.columns)} total columns")

original_columns = set(needed_columns)
new_columns = [col for col in train_with_features.columns if col not in original_columns]
print(f"\nCreated {len(new_columns)} new features:")

# Group features by type for better readability
v1_features = ['departure_hour', 'duration_hours', 'is_round_trip', 'has_corporate_code', 
               'price_rank', 'price_vs_cheapest', 'is_cheapest']
v2_features = [col for col in new_columns if col not in v1_features]

print("\nV1 Features (original):")
for col in new_columns:
    if col in v1_features:
        print(f"  ✓ {col}")

print("\nV2 Features (new):")
for col in new_columns:
    if col in v2_features:
        print(f"  ✓ {col}")

print(f" Feature engineering complete.")