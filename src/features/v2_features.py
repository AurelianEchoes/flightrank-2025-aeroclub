import pandas as pd
import numpy as np

def create_departure_quality(hours: pd.Series) -> pd.Series:
    return hours.apply(
        lambda h: 1.0 if 8 <= h <= 10 
                  else 0.7 if 6 <= h <= 12 
                  else 0.3
    )

def create_arrival_quality(df: pd.DataFrame) -> pd.Series:
    hours = pd.to_datetime(df['legs0_arrivalAt']).dt.hour
    return hours.apply(
        lambda h: 1.0 if 9 <= h <= 18 
                  else 0.7 if 7 <= h <= 20 
                  else 0.3
    )

def create_monday_morning_flag(df):
    dow = pd.to_datetime(df['legs0_departureAt']).dt.dayofweek
    return ((dow == 0) & (df['departure_hour'] < 12)).astype(int)

def create_friday_evening_flag(df):
    dow = pd.to_datetime(df['legs0_departureAt']).dt.dayofweek
    return ((dow == 4) & (df['departure_hour'] >= 15)).astype(int)

def create_connection_count(df):
    count = pd.Series(0, index=df.index)  
    
    # Rest of your logic is fine, just need to initialize properly
    if 'legs0_segments1_departureFrom_airport_iata' in df.columns:
        count += df['legs0_segments1_departureFrom_airport_iata'].notna().astype(int)
    if 'legs0_segments2_departureFrom_airport_iata' in df.columns:
        count += df['legs0_segments2_departureFrom_airport_iata'].notna().astype(int)
    
    return count

def create_total_journey_time(df):
    # computes (arrival - departure) in hours
    arr = pd.to_datetime(df['legs0_arrivalAt'])
    dep = pd.to_datetime(df['legs0_departureAt'])
    return (arr - dep) / np.timedelta64(1, 'h')

def create_reasonable_price_flag(df):
    """
    Create flag for reasonably priced flights within corporate policy
    Reasonable = within 20% of median price in the same search session
    """
    group_medians = df.groupby('ranker_id')['totalPrice'].transform('median')
    price_vs_median = df['totalPrice'] / group_medians
    
    # Reasonable if within 20% of median (1.2x or less)
    return (price_vs_median <= 1.2).astype(int)

def create_corporate_policy_features(df):
    """Features related to corporate travel policies"""
    print("    - Creating corporate policy features...")
    
    # Economy/Business class detection
    if 'legs0_segments0_cabinClass' in df.columns:
        df['is_economy'] = (df['legs0_segments0_cabinClass'] == 1.0).astype(int)
        df['is_business'] = (df['legs0_segments0_cabinClass'] == 2.0).astype(int)
    else:
        print("      Warning: cabinClass column not found, setting defaults")
        df['is_economy'] = 0
        df['is_business'] = 0
    
    # Policy compliance - reasonable pricing
    df['is_reasonably_priced'] = create_reasonable_price_flag(df)
    
    # Policy violation: business class on short flights (usually not allowed)
    df['business_short_flight'] = (
        (df['is_business'] == 1) & 
        (df['duration_hours'] < 3)
    ).astype(int)
    
    return df

def create_enhanced_price_features(df):
    """Create price features relative to median, not just minimum"""
    print("    - Computing enhanced price comparisons...")
    
    group_medians = df.groupby('ranker_id')['totalPrice'].transform('median')
    df['price_vs_median'] = df['totalPrice'] / group_medians
    df['is_reasonably_priced'] = (df['price_vs_median'] <= 1.2).astype(int)
    
    return df


def create_v2_features(df):

    print("creating v2 features")

    df = df.copy()

    # Time Quality Features
    print("  - Creating time quality features...")
    df['departure_quality'] = create_departure_quality(df['departure_hour'])
    df['arrival_quality'] = create_arrival_quality(df)  # Will need arrival time
    df['is_monday_morning'] = create_monday_morning_flag(df)
    df['is_friday_evening'] = create_friday_evening_flag(df)
    
    # Route Convenience Features  
    print("  - Creating route convenience features...")
    df['num_connections'] = create_connection_count(df)
    df['is_direct'] = (df['num_connections'] == 0).astype(int)
    df['total_journey_hours'] = create_total_journey_time(df)
    df['journey_efficiency'] = df['duration_hours'] / (df['total_journey_hours'] + 0.1)
    
    print("  - Creating enhanced price features...")
    df = create_enhanced_price_features(df)
    
    # Corporate Policy Features
    print("  - Creating corporate policy features...")
    df = create_corporate_policy_features(df)
    
    print("  V2 features complete!")
    return df