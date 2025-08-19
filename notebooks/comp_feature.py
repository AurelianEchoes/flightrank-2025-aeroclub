# notebooks/comp_feature.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif, chi2, f_classif
from sklearn.preprocessing import StandardScaler, LabelEncoder
import xgboost as xgb
from scipy.stats import ttest_ind, chi2_contingency
import warnings
warnings.filterwarnings('ignore')


def analyze_within_group_variation(df, feature_cols):
    """
    Analyze how much features vary within each ranker_id group
    High variation = feature differs between flight options = potentially important
    """
    variation_scores = {}
    
    for col in feature_cols:
        if df[col].dtype in ['float64', 'int64']:
            # For numeric features, calculate coefficient of variation within groups
            group_stats = df.groupby('ranker_id')[col].agg(['std', 'mean'])
            # Coefficient of variation (normalized by mean)
            cv = (group_stats['std'] / (group_stats['mean'].abs() + 1e-8)).mean()
            variation_scores[col] = cv
        else:
            # For categorical features, count unique values per group
            unique_counts = df.groupby('ranker_id')[col].nunique()
            avg_unique = unique_counts.mean()
            variation_scores[col] = avg_unique
    
    return pd.Series(variation_scores).sort_values(ascending=False)


def create_relative_features(df):
    """Create features relative to other options in the same search"""
    # Price relative to cheapest/most expensive in group
    df['price_vs_min'] = df.groupby('ranker_id')['totalPrice'].transform(
        lambda x: x / x.min()
    )
    df['price_vs_max'] = df.groupby('ranker_id')['totalPrice'].transform(
        lambda x: x / x.max()
    )
    df['price_vs_median'] = df.groupby('ranker_id')['totalPrice'].transform(
        lambda x: x / x.median()
    )
    
    # Duration relative features (if you have duration)
    if 'legs0_duration' in df.columns:
        # First convert duration to numeric (assuming it's in seconds or a string format)
        if df['legs0_duration'].dtype == 'object':
            # Convert string duration to numeric hours
            df['duration_numeric'] = pd.to_numeric(df['legs0_duration'], errors='coerce') / 3600
        else:
            df['duration_numeric'] = df['legs0_duration']
        
        # Now create the relative feature
        df['duration_vs_min'] = df.groupby('ranker_id')['duration_numeric'].transform(
            lambda x: x / (x.min() + 0.01) if x.min() > 0 else x  # Avoid division by zero
        )
    
    # Rank features
    df['price_rank'] = df.groupby('ranker_id')['totalPrice'].rank(method='min')
    df['price_rank_pct'] = df.groupby('ranker_id')['totalPrice'].rank(pct=True)
    
    return df


def calculate_mutual_information(df, feature_cols, target='selected'):
    """Calculate mutual information between features and target"""
    # Separate numeric and categorical features
    numeric_features = df[feature_cols].select_dtypes(include=[np.number]).columns
    categorical_features = df[feature_cols].select_dtypes(exclude=[np.number]).columns
    
    mi_scores = {}
    
    # For numeric features
    if len(numeric_features) > 0:
        X_numeric = df[numeric_features].fillna(0)
        mi_numeric = mutual_info_classif(X_numeric, df[target], random_state=42)
        for feat, score in zip(numeric_features, mi_numeric):
            mi_scores[feat] = score
    
    # For categorical features (need to encode first)
    if len(categorical_features) > 0:
        le = LabelEncoder()
        for feat in categorical_features:
            if feat in df.columns:
                X_cat = le.fit_transform(df[feat].fillna('missing').astype(str))
                mi_score = mutual_info_classif(X_cat.reshape(-1, 1), df[target])[0]
                mi_scores[feat] = mi_score
    
    return pd.Series(mi_scores).sort_values(ascending=False)


def get_tree_based_importance(df, feature_cols, target='selected'):
    """Get feature importance from tree-based models"""
    # Prepare data
    X = df[feature_cols].copy()
    
    # Handle categorical variables - convert to numeric codes
    for col in X.columns:
        if X[col].dtype == 'object':
            X[col] = pd.Categorical(X[col].fillna('missing')).codes
    
    # Fill any remaining NaN values
    X = X.fillna(-999)
    
    # Convert to numpy array to avoid XGBoost issues
    X_array = X.values
    y = df[target].values

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_array, y)
    rf_importance = pd.Series(rf.feature_importances_, index=feature_cols)
    
    # XGBoost 
    xgb_model = xgb.XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    xgb_model.fit(X_array, y)
    xgb_importance = pd.Series(xgb_model.feature_importances_, index=feature_cols)
    
    return rf_importance, xgb_importance


def statistical_feature_tests(df, feature_cols, target='selected'):
    """Apply appropriate statistical tests based on feature type"""
    results = {}
    
    for col in feature_cols:
        if df[col].dtype in ['float64', 'int64']:
            # For continuous features: compare selected vs non-selected
            selected_vals = df[df[target] == 1][col].dropna()
            not_selected_vals = df[df[target] == 0][col].dropna()
            
            # T-test
            if len(selected_vals) > 0 and len(not_selected_vals) > 0:
                t_stat, p_value = ttest_ind(selected_vals, not_selected_vals)
                results[col] = {
                    'test': 't-test',
                    'statistic': abs(t_stat),
                    'p_value': p_value,
                    'selected_mean': selected_vals.mean(),
                    'not_selected_mean': not_selected_vals.mean()
                }
        else:
            # For categorical features: chi-square test
            crosstab = pd.crosstab(df[col], df[target])
            chi2_stat, p_value, _, _ = chi2_contingency(crosstab)
            results[col] = {
                'test': 'chi-square',
                'statistic': chi2_stat,
                'p_value': p_value
            }
    
    return pd.DataFrame(results).T.sort_values('p_value')


def analyze_corporate_policy_impact(df):
    """Analyze impact of corporate policy features"""
    policy_features = ['pricingInfo_isAccessTP', 'corporateTariffCode', 'bySelf']
    
    results = {}
    
    # Selection rate by policy compliance
    if 'pricingInfo_isAccessTP' in df.columns:
        policy_selection = df.groupby('pricingInfo_isAccessTP')['selected'].agg(['mean', 'count'])
        results['policy_compliance_impact'] = policy_selection
    
    # Company-specific patterns
    if 'companyID' in df.columns:
        company_patterns = df.groupby('companyID')['selected'].agg(['mean', 'count'])
        top_companies = company_patterns.nlargest(20, 'count')
        results['top_company_patterns'] = top_companies
    
    return results


def analyze_feature_interactions(df, feature_pairs):
    """Analyze interactions between feature pairs"""
    interaction_scores = {}
    
    for feat1, feat2 in feature_pairs:
        if feat1 in df.columns and feat2 in df.columns:
            # Create interaction
            if df[feat1].dtype in ['float64', 'int64'] and df[feat2].dtype in ['float64', 'int64']:
                df[f'{feat1}_x_{feat2}'] = df[feat1] * df[feat2]
                # Calculate correlation with target
                corr = df[f'{feat1}_x_{feat2}'].corr(df['selected'])
                interaction_scores[f'{feat1}_x_{feat2}'] = abs(corr)
    
    return pd.Series(interaction_scores).sort_values(ascending=False)


def run_comprehensive_feature_analysis(df, feature_cols):
    """Run all feature importance analyses and combine results"""
    
    print("1. Analyzing within-group variation...")
    variation_scores = analyze_within_group_variation(df, feature_cols)
    
    print("2. Creating relative features...")
    df = create_relative_features(df)
    
    # Update feature_cols to include new relative features
    relative_features = ['price_vs_min', 'price_vs_median', 'price_rank_pct']
    feature_cols_extended = feature_cols + [f for f in relative_features if f in df.columns]
    
    print("3. Calculating mutual information...")
    mi_scores = calculate_mutual_information(df, feature_cols_extended)
    
    print("4. Getting tree-based importance...")
    rf_importance, xgb_importance = get_tree_based_importance(df, feature_cols_extended)
    
    print("5. Running statistical tests...")
    stat_tests = statistical_feature_tests(df, feature_cols_extended)
    
    # Combine all scores
    importance_df = pd.DataFrame({
        'variation_score': variation_scores,
        'mutual_info': mi_scores,
        'rf_importance': rf_importance,
        'xgb_importance': xgb_importance,
        'stat_test_pvalue': stat_tests['p_value'] if len(stat_tests) > 0 else None
    })
    
    # Normalize scores to 0-1 range for comparison
    for col in importance_df.columns:
        if col != 'stat_test_pvalue':
            importance_df[col] = (importance_df[col] - importance_df[col].min()) / \
                                (importance_df[col].max() - importance_df[col].min())
    
    # Create composite score
    importance_df['composite_score'] = importance_df[['mutual_info', 'rf_importance', 'xgb_importance']].mean(axis=1)
    
    return importance_df.sort_values('composite_score', ascending=False)


def plot_feature_importance_comparison(importance_df, top_n=20):
    """Plot comparison of different importance measures"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Top features by different methods
    methods = ['mutual_info', 'rf_importance', 'xgb_importance', 'composite_score']
    
    for idx, method in enumerate(methods):
        ax = axes[idx // 2, idx % 2]
        top_features = importance_df.nlargest(top_n, method)
        top_features[method].plot(kind='barh', ax=ax)
        ax.set_title(f'Top {top_n} Features by {method.replace("_", " ").title()}')
        ax.set_xlabel('Importance Score')
    
    plt.tight_layout()
    return fig
