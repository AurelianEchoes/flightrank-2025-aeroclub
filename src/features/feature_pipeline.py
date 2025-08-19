import pandas as pd
from .base_features import create_base_features
from .price_features import create_price_features
from .v2_features import create_v2_features  # Import v2 features


def create_all_features(df):
    """Run all feature creation functions"""
    df = df.copy()

    # Start with original data
    print(f"Starting with {len(df)} flights and {len(df.columns)} columns")
    
    # Add base features
    df = create_base_features(df)
    df = create_price_features(df)
    df = create_v2_features(df)  # Add v2 features
    
    print(f"Finished with {len(df)} flights and {len(df.columns)} columns")
    
    return df