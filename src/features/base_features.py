import pandas as pd

def create_base_features(df):
    """Extract simple features from raw data"""
    print("Creating base features...")
    
    df = df.copy()

    # 1. Extract hour from departure time
    df['departure_hour'] = pd.to_datetime(df['legs0_departureAt']).dt.hour
    # debug statements::
    print(f"Duration sample values: {df['legs0_duration'].head()}")
    print(f"Duration data type: {df['legs0_duration'].dtype}")
    
    # 2. Convert duration to hours (easier to understand than seconds)
    df['duration_hours'] = pd.to_numeric(df['legs0_duration'], errors='coerce') / 3600
    
    # 3. Is this a round trip?
    df['is_round_trip'] = df['searchRoute'].str.contains('/').astype(int)
    
    # 4. Does user have corporate code?
    df['has_corporate_code'] = df['corporateTariffCode'].notna().astype(int)
    
    return df