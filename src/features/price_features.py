import pandas as pd
import numpy as np

def create_price_features(df):
    """Create price comparison features within each search - OPTIMIZED"""
    print("Creating price features...")
    print(f"Processing {len(df):,} rows...")
    
    # More efficient groupby operations
    print("  - Computing price ranks...")
    df['price_rank'] = df.groupby('ranker_id')['totalPrice'].rank(method='min')
    
    print("  - Computing price ratios...")
    # Faster than lambda - compute group mins first
    group_mins = df.groupby('ranker_id')['totalPrice'].transform('min')
    df['price_vs_cheapest'] = df['totalPrice'] / group_mins
    
    print("  - Creating binary features...")
    df['is_cheapest'] = (df['price_rank'] == 1).astype(int)
    
    print("  Price features complete!")
    return df