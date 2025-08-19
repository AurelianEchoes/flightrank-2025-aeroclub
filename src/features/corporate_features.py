def create_corporate_policy_features(df):
    """Features related to corporate travel policies"""
    # Economy/Business class detection
    df['is_economy'] = (df['legs0_segments0_cabinClass'] == 1.0).astype(int)
    df['is_business'] = (df['legs0_segments0_cabinClass'] == 2.0).astype(int)
    
    # compute price vs. median per search
    df['price_vs_median'] = (
        df.groupby('ranker_id')['totalPrice']
          .transform(lambda x: x / x.median())
    )
    # flag “reasonable” range
    df['is_reasonably_priced'] = (
        (df['price_vs_median'] >= 0.8) &
        (df['price_vs_median'] <= 1.2)
    ).astype(int)
    
    return df
