"""
MovieLens 100k Recommender System - Corrected & Enhanced Version
================================================================

This script contains:
1. Fixed timestamp validation
2. Improved temporal split logic
3. Corrected evaluation functions
4. Fixed existing models (Content-Based, CF, Hybrid, AutoRec)
5. Additional recommender models:
   - Item-Based Collaborative Filtering
   - Neural Collaborative Filtering (NCF)
   - Bayesian Personalized Ranking (BPR)
   - LightFM (Hybrid)
   - EASE (Embarrassingly Shallow Autoencoders)
   - Item2Vec
   - Session-based recommendations (GRU4Rec simplified)

Author: Corrected version

Compatibility:
- Python 3.7+
- scikit-learn 0.22+ (handles both old and new API)
- pandas 1.0+
- numpy 1.18+
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_squared_error, mean_absolute_error
import sklearn
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
SEED = 42
np.random.seed(SEED)

# Check sklearn version for compatibility
SKLEARN_VERSION = tuple(map(int, sklearn.__version__.split('.')[:2]))
print(f"scikit-learn version: {sklearn.__version__}")

# =============================================================================
# SECTION 1: DATA LOADING
# =============================================================================

def load_movielens_data(base_path='./ml-latest-small/', dataset_size='small'):
    """
    Load MovieLens dataset files.
    
    Args:
        base_path: Path to dataset folder
        dataset_size: 'small' (100k), '32m', or 'custom'
    """
    movies = pd.read_csv(f'{base_path}movies.csv')
    ratings = pd.read_csv(f'{base_path}ratings.csv')
    
    # Tags and links may not exist in all versions
    try:
        tags = pd.read_csv(f'{base_path}tags.csv')
    except FileNotFoundError:
        tags = None
        
    try:
        links = pd.read_csv(f'{base_path}links.csv')
    except FileNotFoundError:
        links = None
    
    return movies, ratings, tags, links


# =============================================================================
# SECTION 1B: LARGE DATASET SUBSETTING
# =============================================================================

def subset_by_user_activity(ratings, min_interactions=35, verbose=True):
    """
    Filter to keep only users with minimum number of interactions.
    
    Args:
        ratings: DataFrame with userId column
        min_interactions: Minimum interactions per user
        verbose: Print statistics
    
    Returns:
        Filtered DataFrame
    """
    user_counts = ratings.groupby("userId").size()
    valid_users = user_counts[user_counts >= min_interactions].index
    
    filtered = ratings[ratings.userId.isin(valid_users)].copy()
    
    if verbose:
        print(f"User activity filter (>= {min_interactions} interactions):")
        print(f"  Users: {ratings['userId'].nunique():,} → {len(valid_users):,}")
        print(f"  Interactions: {len(ratings):,} → {len(filtered):,}")
    
    return filtered


def subset_by_item_popularity(ratings, min_ratings=20, verbose=True):
    """
    Filter to keep only items with minimum number of ratings.
    
    Args:
        ratings: DataFrame with movieId column
        min_ratings: Minimum ratings per item
        verbose: Print statistics
    
    Returns:
        Filtered DataFrame
    """
    item_counts = ratings.groupby("movieId").size()
    valid_items = item_counts[item_counts >= min_ratings].index
    
    filtered = ratings[ratings.movieId.isin(valid_items)].copy()
    
    if verbose:
        print(f"Item popularity filter (>= {min_ratings} ratings):")
        print(f"  Items: {ratings['movieId'].nunique():,} → {len(valid_items):,}")
        print(f"  Interactions: {len(ratings):,} → {len(filtered):,}")
    
    return filtered


def sample_users(ratings, n_users=1000, seed=42, verbose=True):
    """
    Randomly sample a subset of users.
    
    Args:
        ratings: DataFrame with userId column
        n_users: Number of users to sample
        seed: Random seed for reproducibility
        verbose: Print statistics
    
    Returns:
        Filtered DataFrame with only sampled users
    """
    np.random.seed(seed)
    
    all_users = ratings.userId.unique()
    n_users = min(n_users, len(all_users))
    
    sampled_users = np.random.choice(all_users, size=n_users, replace=False)
    filtered = ratings[ratings.userId.isin(sampled_users)].copy()
    
    if verbose:
        print(f"User sampling ({n_users:,} users):")
        print(f"  Users: {len(all_users):,} → {len(sampled_users):,}")
        print(f"  Interactions: {len(ratings):,} → {len(filtered):,}")
    
    return filtered


def subset_large_dataset(ratings, 
                         min_user_interactions=35,
                         min_item_ratings=20,
                         n_users=1000,
                         seed=42,
                         verbose=True):
    """
    Complete subsetting pipeline for large datasets (e.g., MovieLens 32M).
    
    This function applies three filters in sequence:
    1. Keep users with >= min_user_interactions
    2. Keep items with >= min_item_ratings  
    3. Sample n_users randomly
    
    Args:
        ratings: Full ratings DataFrame
        min_user_interactions: Minimum interactions per user
        min_item_ratings: Minimum ratings per item
        n_users: Number of users to sample (None = keep all)
        seed: Random seed
        verbose: Print statistics
    
    Returns:
        Subsetted DataFrame
    
    Example:
        # Reduce 32M dataset to ~200K interactions
        ratings_subset = subset_large_dataset(
            ratings,
            min_user_interactions=35,
            min_item_ratings=20, 
            n_users=1000
        )
    """
    if verbose:
        print("=" * 60)
        print("SUBSETTING LARGE DATASET")
        print("=" * 60)
        print(f"Original: {len(ratings):,} interactions, {ratings['userId'].nunique():,} users")
    
    # Step 1: Filter by user activity
    ratings_filtered = subset_by_user_activity(
        ratings, 
        min_interactions=min_user_interactions,
        verbose=verbose
    )
    
    # Step 2: Filter by item popularity
    ratings_filtered = subset_by_item_popularity(
        ratings_filtered,
        min_ratings=min_item_ratings,
        verbose=verbose
    )
    
    # Step 3: Sample users (if requested)
    if n_users is not None and n_users < ratings_filtered['userId'].nunique():
        ratings_filtered = sample_users(
            ratings_filtered,
            n_users=n_users,
            seed=seed,
            verbose=verbose
        )
    
    if verbose:
        print("-" * 60)
        print(f"Final: {len(ratings_filtered):,} interactions, {ratings_filtered['userId'].nunique():,} users")
        print(f"Reduction: {100*(1 - len(ratings_filtered)/len(ratings)):.1f}%")
        print("=" * 60)
    
    return ratings_filtered


def estimate_memory_usage(n_users, n_items, model_type='all'):
    """
    Estimate memory requirements for different models.
    
    Args:
        n_users: Number of users
        n_items: Number of items
        model_type: 'matrix', 'embedding', or 'all'
    
    Returns:
        Dictionary with memory estimates in MB
    """
    estimates = {}
    
    # User-item matrix (dense): n_users × n_items × 4 bytes (float32)
    matrix_mb = (n_users * n_items * 4) / (1024 ** 2)
    estimates['dense_matrix'] = matrix_mb
    
    # Similarity matrix: n_items × n_items × 4 bytes
    item_sim_mb = (n_items * n_items * 4) / (1024 ** 2)
    estimates['item_similarity'] = item_sim_mb
    
    user_sim_mb = (n_users * n_users * 4) / (1024 ** 2)
    estimates['user_similarity'] = user_sim_mb
    
    # Embeddings (e.g., 64-dim): (n_users + n_items) × 64 × 4 bytes
    embed_dim = 64
    embed_mb = ((n_users + n_items) * embed_dim * 4) / (1024 ** 2)
    estimates['embeddings_64d'] = embed_mb
    
    print(f"Memory estimates for {n_users:,} users × {n_items:,} items:")
    print(f"  Dense user-item matrix: {matrix_mb:,.1f} MB")
    print(f"  Item similarity matrix: {item_sim_mb:,.1f} MB")
    print(f"  User similarity matrix: {user_sim_mb:,.1f} MB")
    print(f"  Embeddings (64-dim): {embed_mb:,.1f} MB")
    
    if matrix_mb > 1000:
        print(f"\n  ⚠️  WARNING: Dense matrix exceeds 1GB!")
        print(f"      Consider reducing to {int(np.sqrt(1000 * 1024**2 / 4)):,} users/items")
    
    return estimates


def recommend_subset_params(ratings, target_memory_mb=500, verbose=True):
    """
    Recommend subsetting parameters based on target memory budget.
    
    Args:
        ratings: Full ratings DataFrame
        target_memory_mb: Target memory in MB
        verbose: Print recommendations
    
    Returns:
        Dictionary with recommended parameters
    """
    n_users_orig = ratings['userId'].nunique()
    n_items_orig = ratings['movieId'].nunique()
    
    # Estimate current memory
    current_matrix_mb = (n_users_orig * n_items_orig * 4) / (1024 ** 2)
    
    # Calculate required reduction
    if current_matrix_mb <= target_memory_mb:
        if verbose:
            print(f"Current size ({current_matrix_mb:.1f} MB) is within budget ({target_memory_mb} MB)")
        return {'n_users': n_users_orig, 'min_user_interactions': 1, 'min_item_ratings': 1}
    
    reduction_factor = target_memory_mb / current_matrix_mb
    
    # Assume equal reduction in users and items
    # reduction = (users_new / users_orig) * (items_new / items_orig)
    # If we reduce each by factor k: reduction = k^2
    k = np.sqrt(reduction_factor)
    
    recommended_users = int(n_users_orig * k)
    
    # Calculate interaction thresholds that would achieve this
    user_counts = ratings.groupby("userId").size().sort_values(ascending=False)
    
    # Find threshold that keeps ~recommended_users
    for threshold in range(1, 200):
        n_kept = (user_counts >= threshold).sum()
        if n_kept <= recommended_users:
            break
    
    recommendations = {
        'n_users': recommended_users,
        'min_user_interactions': threshold,
        'min_item_ratings': max(5, threshold // 2),
        'estimated_memory_mb': target_memory_mb
    }
    
    if verbose:
        print(f"Current: {n_users_orig:,} users × {n_items_orig:,} items = {current_matrix_mb:,.0f} MB")
        print(f"Target: {target_memory_mb} MB")
        print(f"\nRecommended parameters:")
        print(f"  min_user_interactions: {recommendations['min_user_interactions']}")
        print(f"  min_item_ratings: {recommendations['min_item_ratings']}")
        print(f"  n_users: {recommendations['n_users']:,}")
    
    return recommendations


# =============================================================================
# SECTION 2: TIMESTAMP VALIDATION (CORRECTED)
# =============================================================================

def convert_timestamps(ratings):
    """Convert Unix timestamps to datetime."""
    ratings = ratings.copy()
    ratings["timestamp"] = pd.to_datetime(ratings["timestamp"], unit="s")
    return ratings


def check_monotonicity(ratings):
    """
    CORRECTED: Check if timestamps are monotonically increasing per user
    WITHOUT sorting first (to detect actual ordering issues).
    """
    non_monotonic_users = 0
    problem_users = []
    
    for user_id, group in ratings.groupby("userId"):
        # Check original order, don't sort first
        if not group["timestamp"].is_monotonic_increasing:
            non_monotonic_users += 1
            problem_users.append(user_id)
    
    return non_monotonic_users, problem_users


def compute_inter_event_gaps(ratings):
    """Compute time gaps between consecutive ratings per user."""
    gaps = []
    
    for _, group in ratings.groupby("userId"):
        group = group.sort_values("timestamp")
        diffs = group["timestamp"].diff().dt.total_seconds().dropna()
        gaps.extend(diffs)
    
    return pd.Series(gaps)


def analyze_user_activity_patterns(ratings):
    """
    NEW: Analyze per-user activity patterns to detect anomalies.
    """
    user_stats = ratings.groupby("userId")["timestamp"].agg(["min", "max", "count"])
    user_stats["span_hours"] = (user_stats["max"] - user_stats["min"]).dt.total_seconds() / 3600
    user_stats["rate_per_hour"] = user_stats["count"] / user_stats["span_hours"].replace(0, np.nan)
    
    return user_stats


def detect_burst_users(ratings, max_events=100, window_sec=1):
    """Detect users with suspicious burst activity."""
    burst_users = []
    
    for user_id, group in ratings.groupby("userId"):
        group = group.sort_values("timestamp")
        diffs = group["timestamp"].diff().dt.total_seconds()
        
        if (diffs < window_sec).sum() > max_events:
            burst_users.append(user_id)
    
    return burst_users


def validate_timestamps(ratings, verbose=True):
    """
    Complete timestamp validation pipeline.
    Returns validation report and filtered ratings.
    """
    ratings = convert_timestamps(ratings)
    
    report = {}
    
    # Check timestamp range
    report['timestamp_min'] = ratings["timestamp"].min()
    report['timestamp_max'] = ratings["timestamp"].max()
    
    # Check monotonicity
    non_mono, problem_users = check_monotonicity(ratings)
    report['non_monotonic_users'] = non_mono
    report['problem_users'] = problem_users
    
    # Compute gaps
    gaps = compute_inter_event_gaps(ratings)
    report['zero_gap_ratio'] = (gaps == 0).mean()
    report['median_gap_seconds'] = gaps.median()
    
    # Detect burst users
    burst_users = detect_burst_users(ratings)
    report['burst_users_count'] = len(burst_users)
    report['burst_users'] = burst_users
    
    # User activity analysis
    user_stats = analyze_user_activity_patterns(ratings)
    report['suspicious_high_rate_users'] = user_stats[
        user_stats['rate_per_hour'] > 100
    ].index.tolist()
    
    if verbose:
        print("=" * 50)
        print("TIMESTAMP VALIDATION REPORT")
        print("=" * 50)
        print(f"Timestamp range: {report['timestamp_min']} → {report['timestamp_max']}")
        print(f"Non-monotonic users: {report['non_monotonic_users']}")
        print(f"Zero-gap ratio: {report['zero_gap_ratio']:.3f}")
        print(f"Median gap (seconds): {report['median_gap_seconds']:.1f}")
        print(f"Burst users (>100 events/sec): {report['burst_users_count']}")
        print(f"High activity rate users: {len(report['suspicious_high_rate_users'])}")
        print("=" * 50)
    
    return report, ratings


# =============================================================================
# SECTION 3: USER FILTERING (SEPARATED FROM SPLIT)
# =============================================================================

def filter_users(ratings, 
                 max_zero_gap_ratio=0.2, 
                 max_burst_events=100,
                 burst_window_sec=1,
                 min_interactions=9,
                 verbose=True):
    """
    IMPROVED: Filter out problematic users BEFORE splitting.
    Separating concerns makes the pipeline cleaner and more reproducible.
    """
    initial_users = ratings['userId'].nunique()
    initial_interactions = len(ratings)
    
    filtered_user_ids = []
    removal_reasons = {'zero_gap': 0, 'burst': 0, 'min_interactions': 0}
    
    for user_id, group in ratings.groupby("userId"):
        group = group.sort_values("timestamp")
        
        # Check minimum interactions
        if len(group) < min_interactions:
            removal_reasons['min_interactions'] += 1
            continue
        
        # Check zero-gap ratio
        diffs = group['timestamp'].diff().dt.total_seconds().dropna()
        if len(diffs) > 0:
            zero_gap_ratio = (diffs == 0).mean()
            if zero_gap_ratio > max_zero_gap_ratio:
                removal_reasons['zero_gap'] += 1
                continue
            
            # Check burst activity
            if (diffs < burst_window_sec).sum() > max_burst_events:
                removal_reasons['burst'] += 1
                continue
        
        filtered_user_ids.append(user_id)
    
    filtered_ratings = ratings[ratings['userId'].isin(filtered_user_ids)].copy()
    
    if verbose:
        print(f"User filtering: {initial_users} → {len(filtered_user_ids)} users")
        print(f"Interactions: {initial_interactions} → {len(filtered_ratings)}")
        print(f"Removed - Low interactions: {removal_reasons['min_interactions']}")
        print(f"Removed - High zero-gap ratio: {removal_reasons['zero_gap']}")
        print(f"Removed - Burst activity: {removal_reasons['burst']}")
    
    return filtered_ratings


# =============================================================================
# SECTION 4: TEMPORAL SPLIT (CORRECTED)
# =============================================================================

def temporal_split(ratings, 
                   train_ratio=0.7, 
                   val_ratio=0.2, 
                   test_ratio=0.1,
                   min_train=5, 
                   min_val=2, 
                   min_test=2,
                   verbose=True):
    """
    CORRECTED temporal split with proper ratio handling.
    
    Changes from original:
    1. Explicit ratio parameters
    2. Better handling of rounding issues
    3. Separated from filtering logic
    4. More informative output
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.01, "Ratios must sum to 1"
    
    # Ensure datetime
    if not pd.api.types.is_datetime64_any_dtype(ratings['timestamp']):
        ratings = ratings.copy()
        ratings['timestamp'] = pd.to_datetime(ratings['timestamp'], unit='s')
    
    train_list, val_list, test_list = [], [], []
    skipped_users = 0
    
    for user_id, group in ratings.groupby("userId"):
        group = group.sort_values("timestamp")
        total = len(group)
        
        # Calculate split sizes with proper rounding
        # Allocate test first (smallest), then val, rest to train
        n_test = max(min_test, round(test_ratio * total))
        n_val = max(min_val, round(val_ratio * total))
        n_train = total - n_val - n_test
        
        # Skip if we can't meet minimum requirements
        if n_train < min_train:
            skipped_users += 1
            continue
        
        # Assign splits temporally (earliest → train, middle → val, latest → test)
        train_part = group.iloc[:n_train]
        val_part = group.iloc[n_train:n_train + n_val]
        test_part = group.iloc[n_train + n_val:]
        
        train_list.append(train_part)
        val_list.append(val_part)
        test_list.append(test_part)
    
    train_df = pd.concat(train_list).reset_index(drop=True)
    val_df = pd.concat(val_list).reset_index(drop=True)
    test_df = pd.concat(test_list).reset_index(drop=True)
    
    if verbose:
        total_interactions = len(train_df) + len(val_df) + len(test_df)
        print(f"\nTemporal Split Results:")
        print(f"  Train: {len(train_df):,} ({100*len(train_df)/total_interactions:.1f}%)")
        print(f"  Val:   {len(val_df):,} ({100*len(val_df)/total_interactions:.1f}%)")
        print(f"  Test:  {len(test_df):,} ({100*len(test_df)/total_interactions:.1f}%)")
        print(f"  Users: {train_df['userId'].nunique()}")
        print(f"  Skipped users (insufficient data): {skipped_users}")
    
    return train_df, val_df, test_df


def random_split_same_users(ratings,
                            temporal_train_df,
                            train_ratio=0.7,
                            val_ratio=0.2,
                            test_ratio=0.1,
                            min_train=5,
                            min_val=2,
                            min_test=2,
                            seed=42,
                            verbose=True):
    """
    Random split using the SAME users as the temporal split.
    
    This allows direct comparison between temporal and random splitting
    strategies while controlling for user selection.
    
    Args:
        ratings: Full ratings DataFrame
        temporal_train_df: Training set from temporal split (used to identify users)
        train_ratio, val_ratio, test_ratio: Split proportions
        min_train, min_val, min_test: Minimum interactions per split
        seed: Random seed for reproducibility
        verbose: Print summary statistics
    
    Returns:
        train_df, val_df, test_df with randomly shuffled interactions
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.01, "Ratios must sum to 1"
    
    np.random.seed(seed)
    
    # Get the same users as temporal split
    temporal_users = set(temporal_train_df['userId'].unique())
    
    # Filter ratings to only include these users
    filtered_ratings = ratings[ratings['userId'].isin(temporal_users)].copy()
    
    train_list, val_list, test_list = [], [], []
    skipped_users = 0
    
    for user_id, group in filtered_ratings.groupby("userId"):
        # SHUFFLE interactions randomly (remove temporal ordering)
        group = group.sample(frac=1, random_state=seed + hash(user_id) % 10000).reset_index(drop=True)
        total = len(group)
        
        # Calculate split sizes
        n_test = max(min_test, round(test_ratio * total))
        n_val = max(min_val, round(val_ratio * total))
        n_train = total - n_val - n_test
        
        if n_train < min_train:
            skipped_users += 1
            continue
        
        # Assign splits randomly
        train_part = group.iloc[:n_train]
        val_part = group.iloc[n_train:n_train + n_val]
        test_part = group.iloc[n_train + n_val:]
        
        train_list.append(train_part)
        val_list.append(val_part)
        test_list.append(test_part)
    
    train_df = pd.concat(train_list).reset_index(drop=True)
    val_df = pd.concat(val_list).reset_index(drop=True)
    test_df = pd.concat(test_list).reset_index(drop=True)
    
    if verbose:
        total_interactions = len(train_df) + len(val_df) + len(test_df)
        print(f"\nRandom Split (Same Users as Temporal) Results:")
        print(f"  Train: {len(train_df):,} ({100*len(train_df)/total_interactions:.1f}%)")
        print(f"  Val:   {len(val_df):,} ({100*len(val_df)/total_interactions:.1f}%)")
        print(f"  Test:  {len(test_df):,} ({100*len(test_df)/total_interactions:.1f}%)")
        print(f"  Users: {train_df['userId'].nunique()}")
        print(f"  Skipped users: {skipped_users}")
    
    return train_df, val_df, test_df


def random_split_all_users(ratings,
                           train_ratio=0.7,
                           val_ratio=0.2,
                           test_ratio=0.1,
                           min_train=5,
                           min_val=2,
                           min_test=2,
                           min_total_interactions=9,
                           seed=42,
                           verbose=True):
    """
    Random split using ALL users (no temporal filtering).
    
    This maximizes the user base for experiments by only applying
    minimal filtering (minimum interaction count).
    
    Args:
        ratings: Full ratings DataFrame
        train_ratio, val_ratio, test_ratio: Split proportions
        min_train, min_val, min_test: Minimum interactions per split
        min_total_interactions: Minimum total interactions to include user
        seed: Random seed for reproducibility
        verbose: Print summary statistics
    
    Returns:
        train_df, val_df, test_df with randomly shuffled interactions
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.01, "Ratios must sum to 1"
    
    np.random.seed(seed)
    
    # Convert timestamps if needed (for consistency, though we won't use them)
    ratings_copy = ratings.copy()
    if not pd.api.types.is_datetime64_any_dtype(ratings_copy['timestamp']):
        ratings_copy['timestamp'] = pd.to_datetime(ratings_copy['timestamp'], unit='s')
    
    train_list, val_list, test_list = [], [], []
    skipped_users = 0
    included_users = 0
    
    for user_id, group in ratings_copy.groupby("userId"):
        total = len(group)
        
        # Only filter by minimum interactions (no burst/zero-gap filtering)
        if total < min_total_interactions:
            skipped_users += 1
            continue
        
        # SHUFFLE interactions randomly
        group = group.sample(frac=1, random_state=seed + hash(user_id) % 10000).reset_index(drop=True)
        
        # Calculate split sizes
        n_test = max(min_test, round(test_ratio * total))
        n_val = max(min_val, round(val_ratio * total))
        n_train = total - n_val - n_test
        
        if n_train < min_train:
            skipped_users += 1
            continue
        
        included_users += 1
        
        # Assign splits randomly
        train_part = group.iloc[:n_train]
        val_part = group.iloc[n_train:n_train + n_val]
        test_part = group.iloc[n_train + n_val:]
        
        train_list.append(train_part)
        val_list.append(val_part)
        test_list.append(test_part)
    
    train_df = pd.concat(train_list).reset_index(drop=True)
    val_df = pd.concat(val_list).reset_index(drop=True)
    test_df = pd.concat(test_list).reset_index(drop=True)
    
    if verbose:
        total_interactions = len(train_df) + len(val_df) + len(test_df)
        original_users = ratings['userId'].nunique()
        print(f"\nRandom Split (All Users) Results:")
        print(f"  Train: {len(train_df):,} ({100*len(train_df)/total_interactions:.1f}%)")
        print(f"  Val:   {len(val_df):,} ({100*len(val_df)/total_interactions:.1f}%)")
        print(f"  Test:  {len(test_df):,} ({100*len(test_df)/total_interactions:.1f}%)")
        print(f"  Users: {train_df['userId'].nunique()} (from {original_users} original)")
        print(f"  Skipped users (< {min_total_interactions} interactions): {skipped_users}")
    
    return train_df, val_df, test_df


def compare_splits(temporal_results, random_same_results, random_all_results):
    """
    Create a comparison table of model performance across different splits.
    
    Args:
        temporal_results: Dict of {model_name: metrics} for temporal split
        random_same_results: Dict of {model_name: metrics} for random split (same users)
        random_all_results: Dict of {model_name: metrics} for random split (all users)
    
    Returns:
        DataFrame with comparison
    """
    comparison_data = []
    
    all_models = set(temporal_results.keys()) | set(random_same_results.keys()) | set(random_all_results.keys())
    
    for model in all_models:
        row = {'Model': model}
        
        # Temporal split metrics
        if model in temporal_results:
            row['Temporal_NDCG'] = temporal_results[model].get('ndcg', None)
            row['Temporal_Precision'] = temporal_results[model].get('precision', None)
        
        # Random same users metrics
        if model in random_same_results:
            row['Random_Same_NDCG'] = random_same_results[model].get('ndcg', None)
            row['Random_Same_Precision'] = random_same_results[model].get('precision', None)
        
        # Random all users metrics
        if model in random_all_results:
            row['Random_All_NDCG'] = random_all_results[model].get('ndcg', None)
            row['Random_All_Precision'] = random_all_results[model].get('precision', None)
        
        comparison_data.append(row)
    
    df = pd.DataFrame(comparison_data)
    df = df.set_index('Model')
    
    return df


def print_split_comparison(comparison_df):
    """Pretty print the split comparison table."""
    print("\n" + "=" * 80)
    print("SPLIT STRATEGY COMPARISON")
    print("=" * 80)
    
    # Format floats
    formatted = comparison_df.copy()
    for col in formatted.columns:
        if formatted[col].dtype == float:
            formatted[col] = formatted[col].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "N/A")
    
    print(formatted.to_string())
    
    print("\n" + "-" * 80)
    print("INTERPRETATION GUIDE:")
    print("-" * 80)
    print("• If Random_Same > Temporal: Temporal ordering may cause 'harder' test cases")
    print("• If Random_All > Random_Same: More users/data improves performance")
    print("• If Temporal ≈ Random_Same: Temporal signal not critical for this dataset")
    print("• Large gaps suggest data leakage risk with random splits")
    print("=" * 80)


# =============================================================================
# SECTION 5: EVALUATION FUNCTIONS (CORRECTED & ENHANCED)
# =============================================================================

def precision_recall_at_k(recommended_items, relevant_items, k):
    """Calculate precision and recall at k."""
    recommended_items = list(recommended_items)[:k]
    recommended_set = set(recommended_items)
    
    if len(relevant_items) == 0:
        return None, None
    
    tp = len(recommended_set & relevant_items)
    precision = tp / k
    recall = tp / len(relevant_items)
    
    return precision, recall


# =============================================================================
# RMSE / MAE EVALUATION (Rating Prediction)
# =============================================================================

def evaluate_rating_prediction(test_df, predict_func, verbose=False):
    """
    Evaluate rating prediction accuracy using RMSE and MAE.
    
    Args:
        test_df: DataFrame with userId, movieId, rating columns
        predict_func: Function that takes (user_id, item_id) and returns predicted rating
        
    Returns:
        Dictionary with RMSE, MAE, and count of predictions
    """
    predictions = []
    actuals = []
    skipped = 0
    
    for idx, row in test_df.iterrows():
        if verbose and idx % 1000 == 0:
            print(f"Predicting {idx}/{len(test_df)}")
        
        try:
            pred = predict_func(row['userId'], row['movieId'])
            if pred is not None:
                predictions.append(pred)
                actuals.append(row['rating'])
            else:
                skipped += 1
        except Exception:
            skipped += 1
    
    if not predictions:
        return {'rmse': None, 'mae': None, 'count': 0, 'skipped': skipped}
    
    predictions = np.array(predictions)
    actuals = np.array(actuals)
    
    rmse = np.sqrt(np.mean((predictions - actuals) ** 2))
    mae = np.mean(np.abs(predictions - actuals))
    
    return {
        'rmse': rmse,
        'mae': mae,
        'count': len(predictions),
        'skipped': skipped
    }


def global_mean_baseline(train_df, test_df):
    """
    Simple baseline: predict global mean rating for all items.
    """
    global_mean = train_df['rating'].mean()
    
    predictions = np.full(len(test_df), global_mean)
    actuals = test_df['rating'].values
    
    rmse = np.sqrt(np.mean((predictions - actuals) ** 2))
    mae = np.mean(np.abs(predictions - actuals))
    
    return {'rmse': rmse, 'mae': mae, 'predicted_value': global_mean}


def user_mean_baseline(train_df, test_df):
    """
    Baseline: predict user's mean rating (falls back to global mean for new users).
    """
    global_mean = train_df['rating'].mean()
    user_means = train_df.groupby('userId')['rating'].mean().to_dict()
    
    predictions = []
    for _, row in test_df.iterrows():
        pred = user_means.get(row['userId'], global_mean)
        predictions.append(pred)
    
    predictions = np.array(predictions)
    actuals = test_df['rating'].values
    
    rmse = np.sqrt(np.mean((predictions - actuals) ** 2))
    mae = np.mean(np.abs(predictions - actuals))
    
    return {'rmse': rmse, 'mae': mae}


def item_mean_baseline(train_df, test_df):
    """
    Baseline: predict item's mean rating (falls back to global mean for new items).
    """
    global_mean = train_df['rating'].mean()
    item_means = train_df.groupby('movieId')['rating'].mean().to_dict()
    
    predictions = []
    for _, row in test_df.iterrows():
        pred = item_means.get(row['movieId'], global_mean)
        predictions.append(pred)
    
    predictions = np.array(predictions)
    actuals = test_df['rating'].values
    
    rmse = np.sqrt(np.mean((predictions - actuals) ** 2))
    mae = np.mean(np.abs(predictions - actuals))
    
    return {'rmse': rmse, 'mae': mae}


def print_rating_metrics(name, metrics):
    """Pretty print rating prediction metrics."""
    print(f"\n{name}:")
    if metrics.get('rmse') is not None:
        print(f"  RMSE: {metrics['rmse']:.4f}")
        print(f"  MAE:  {metrics['mae']:.4f}")
        if 'count' in metrics:
            print(f"  Predictions: {metrics['count']}, Skipped: {metrics.get('skipped', 0)}")
    else:
        print("  No predictions made")


# =============================================================================
# SECTION 5B: HYPERPARAMETER TUNING
# =============================================================================

def grid_search_cv(train_df, val_df, model_class, param_grid, metric='ndcg', k=10, verbose=True):
    """
    Perform grid search over hyperparameters using validation set.
    
    Args:
        train_df: Training data
        val_df: Validation data
        model_class: Model class to instantiate
        param_grid: Dictionary of parameter names to lists of values
        metric: Metric to optimize ('ndcg', 'precision', 'recall', 'hit_rate')
        k: Top-k for evaluation
        verbose: Print progress
    
    Returns:
        best_params: Dictionary of best parameters
        best_score: Best validation score
        all_results: List of all (params, score) tuples
    """
    from itertools import product
    
    # Generate all parameter combinations
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    all_combinations = list(product(*param_values))
    
    best_score = -1
    best_params = None
    all_results = []
    
    if verbose:
        print(f"  Grid search: {len(all_combinations)} combinations")
    
    for i, combo in enumerate(all_combinations):
        params = dict(zip(param_names, combo))
        
        try:
            # Train model with these parameters
            model = model_class(train_df, **params)
            
            # Evaluate on validation set
            metrics = evaluate_personalized(val_df, model.recommend, k=k)
            score = metrics.get(metric, 0)
            
            all_results.append((params.copy(), score))
            
            if score > best_score:
                best_score = score
                best_params = params.copy()
            
            if verbose and (i + 1) % 5 == 0:
                print(f"    Completed {i+1}/{len(all_combinations)}, best {metric}={best_score:.4f}")
                
        except Exception as e:
            if verbose:
                print(f"    Failed with params {params}: {e}")
            all_results.append((params.copy(), 0))
    
    if verbose and best_params:
        print(f"  Best params: {best_params}, {metric}={best_score:.4f}")
    
    return best_params, best_score, all_results


# =============================================================================
# SECTION 5C: MODELS WITH EARLY STOPPING
# =============================================================================

class SVDRecommenderTunable:
    """SVD with tunable hyperparameters."""
    
    def __init__(self, train_df, n_factors=100, n_epochs=20, lr=0.005, reg=0.02):
        from surprise import Dataset, Reader, SVD
        
        self.train_df = train_df
        self.params = {'n_factors': n_factors, 'n_epochs': n_epochs, 'lr': lr, 'reg': reg}
        
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(
            train_df[["userId", "movieId", "rating"]], reader
        )
        trainset = data.build_full_trainset()
        
        self.model = SVD(n_factors=n_factors, n_epochs=n_epochs, 
                         lr_all=lr, reg_all=reg, random_state=SEED)
        self.model.fit(trainset)
        self.trainset = trainset
    
    def predict_rating(self, user_id, item_id):
        try:
            prediction = self.model.predict(user_id, item_id)
            return prediction.est
        except Exception:
            return None
    
    def recommend(self, user_id, top_n=10):
        try:
            uid = self.trainset.to_inner_uid(user_id)
        except ValueError:
            return []
        
        seen = set(j for (j, _) in self.trainset.ur[uid])
        
        scores = []
        for iid in self.trainset.all_items():
            if iid not in seen:
                raw_iid = self.trainset.to_raw_iid(iid)
                score = self.model.predict(user_id, raw_iid).est
                scores.append((raw_iid, score))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        return [iid for iid, _ in scores[:top_n]]


class AutoRecEarlyStopping:
    """
    AutoRec with early stopping based on validation loss.
    """
    
    def __init__(self, train_df, val_df=None, hidden_dim=500, n_epochs=50, lr=0.001, 
                 reg=0.001, patience=5):
        import torch
        import torch.nn as nn
        import torch.optim as optim
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.params = {'hidden_dim': hidden_dim, 'n_epochs': n_epochs, 'lr': lr, 'reg': reg}
        
        # Build matrices and mappings
        self.R, self.user2idx, self.item2idx, self.idx2user, self.idx2item = \
            build_user_item_matrix(train_df)
        
        self.num_users, self.num_items = self.R.shape
        
        # Build validation matrix if provided
        if val_df is not None:
            self.R_val = np.zeros_like(self.R)
            for _, row in val_df.iterrows():
                if row['userId'] in self.user2idx and row['movieId'] in self.item2idx:
                    self.R_val[self.user2idx[row['userId']], self.item2idx[row['movieId']]] = row['rating']
        else:
            self.R_val = None
        
        # Define model
        class AutoRecModel(nn.Module):
            def __init__(self, num_items, hidden_dim):
                super().__init__()
                self.encoder = nn.Linear(num_items, hidden_dim)
                self.decoder = nn.Linear(hidden_dim, num_items)
            
            def forward(self, x):
                h = torch.relu(self.encoder(x))
                return self.decoder(h)
        
        self.model = AutoRecModel(self.num_items, hidden_dim).to(self.device)
        
        # Training with early stopping
        R_tensor = torch.tensor(self.R, dtype=torch.float32).to(self.device)
        mask = (R_tensor > 0).float()
        
        if self.R_val is not None:
            R_val_tensor = torch.tensor(self.R_val, dtype=torch.float32).to(self.device)
            mask_val = (R_val_tensor > 0).float()
        
        optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=reg)
        
        best_val_loss = float('inf')
        patience_counter = 0
        best_state = None
        self.training_history = []
        
        self.model.train()
        for epoch in range(n_epochs):
            optimizer.zero_grad()
            out = self.model(R_tensor)
            
            # Masked MSE loss
            train_loss = ((out - R_tensor) ** 2 * mask).sum() / mask.sum()
            
            train_loss.backward()
            optimizer.step()
            
            # Validation loss for early stopping
            if self.R_val is not None and mask_val.sum() > 0:
                self.model.eval()
                with torch.no_grad():
                    out_val = self.model(R_tensor)
                    val_loss = ((out_val - R_val_tensor) ** 2 * mask_val).sum() / mask_val.sum()
                self.model.train()
                
                self.training_history.append({
                    'epoch': epoch + 1,
                    'train_loss': train_loss.item(),
                    'val_loss': val_loss.item()
                })
                
                # Early stopping check
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                else:
                    patience_counter += 1
                
                if patience_counter >= patience:
                    print(f"    Early stopping at epoch {epoch+1}, best val_loss={best_val_loss:.4f}")
                    break
            else:
                self.training_history.append({
                    'epoch': epoch + 1,
                    'train_loss': train_loss.item()
                })
        
        # Restore best model
        if best_state is not None:
            self.model.load_state_dict(best_state)
        
        # Get predictions
        self.model.eval()
        with torch.no_grad():
            self.predictions = self.model(R_tensor).cpu().numpy()
        
        self.stopped_epoch = epoch + 1
    
    def predict_rating(self, user_id, item_id):
        if user_id not in self.user2idx or item_id not in self.item2idx:
            return None
        u_idx = self.user2idx[user_id]
        i_idx = self.item2idx[item_id]
        return float(self.predictions[u_idx, i_idx])
    
    def recommend(self, user_id, top_n=10):
        if user_id not in self.user2idx:
            return []
        
        u_idx = self.user2idx[user_id]
        scores = self.predictions[u_idx].copy()
        
        seen_items = set(np.where(self.R[u_idx] > 0)[0])
        for idx in seen_items:
            scores[idx] = -np.inf
        
        top_idx = np.argsort(scores)[::-1][:top_n]
        return [self.idx2item[idx] for idx in top_idx]


class BPREarlyStopping:
    """
    BPR with early stopping based on validation AUC.
    """
    
    def __init__(self, train_df, val_df=None, n_factors=64, n_epochs=100, lr=0.01, 
                 reg=0.01, patience=10):
        self.train_df = train_df
        self.params = {'n_factors': n_factors, 'n_epochs': n_epochs, 'lr': lr, 'reg': reg}
        
        # Build mappings
        self.user_ids = train_df['userId'].unique()
        self.item_ids = train_df['movieId'].unique()
        self.user2idx = {uid: idx for idx, uid in enumerate(self.user_ids)}
        self.item2idx = {iid: idx for idx, iid in enumerate(self.item_ids)}
        self.idx2item = {idx: iid for iid, idx in self.item2idx.items()}
        
        num_users = len(self.user_ids)
        num_items = len(self.item_ids)
        
        # Build positive interactions per user
        self.user_items = {}
        for _, row in train_df.iterrows():
            u = self.user2idx[row['userId']]
            i = self.item2idx[row['movieId']]
            if u not in self.user_items:
                self.user_items[u] = set()
            self.user_items[u].add(i)
        
        # Build validation set
        if val_df is not None:
            self.val_pairs = []
            for _, row in val_df.iterrows():
                if row['userId'] in self.user2idx and row['movieId'] in self.item2idx:
                    self.val_pairs.append((
                        self.user2idx[row['userId']], 
                        self.item2idx[row['movieId']]
                    ))
        else:
            self.val_pairs = None
        
        # Initialize embeddings
        np.random.seed(SEED)
        self.U = np.random.normal(0, 0.01, (num_users, n_factors))
        self.V = np.random.normal(0, 0.01, (num_items, n_factors))
        
        # Training with early stopping
        all_interactions = [
            (self.user2idx[row['userId']], self.item2idx[row['movieId']])
            for _, row in train_df.iterrows()
        ]
        
        best_val_auc = 0
        patience_counter = 0
        best_U, best_V = None, None
        self.training_history = []
        
        for epoch in range(n_epochs):
            np.random.shuffle(all_interactions)
            total_loss = 0
            
            for u, i in all_interactions:
                # Sample negative item
                j = np.random.randint(num_items)
                while j in self.user_items.get(u, set()):
                    j = np.random.randint(num_items)
                
                # Compute scores
                x_ui = np.dot(self.U[u], self.V[i])
                x_uj = np.dot(self.U[u], self.V[j])
                x_uij = x_ui - x_uj
                
                # Sigmoid
                sigmoid = 1 / (1 + np.exp(-np.clip(x_uij, -500, 500)))
                
                # Gradients
                grad_u = (1 - sigmoid) * (self.V[i] - self.V[j]) - reg * self.U[u]
                grad_i = (1 - sigmoid) * self.U[u] - reg * self.V[i]
                grad_j = -(1 - sigmoid) * self.U[u] - reg * self.V[j]
                
                # Update
                self.U[u] += lr * grad_u
                self.V[i] += lr * grad_i
                self.V[j] += lr * grad_j
                
                total_loss += -np.log(sigmoid + 1e-10)
            
            avg_loss = total_loss / len(all_interactions)
            
            # Validation AUC for early stopping
            if self.val_pairs is not None and len(self.val_pairs) > 0:
                val_auc = self._compute_auc(self.val_pairs, num_items)
                
                self.training_history.append({
                    'epoch': epoch + 1,
                    'train_loss': avg_loss,
                    'val_auc': val_auc
                })
                
                if val_auc > best_val_auc:
                    best_val_auc = val_auc
                    patience_counter = 0
                    best_U = self.U.copy()
                    best_V = self.V.copy()
                else:
                    patience_counter += 1
                
                if patience_counter >= patience:
                    print(f"    Early stopping at epoch {epoch+1}, best val_auc={best_val_auc:.4f}")
                    break
            else:
                self.training_history.append({
                    'epoch': epoch + 1,
                    'train_loss': avg_loss
                })
        
        # Restore best model
        if best_U is not None:
            self.U = best_U
            self.V = best_V
        
        self.stopped_epoch = epoch + 1
    
    def _compute_auc(self, val_pairs, num_items):
        """Compute AUC on validation pairs."""
        auc_scores = []
        for u, i in val_pairs:
            pos_score = np.dot(self.U[u], self.V[i])
            # Sample some negative items
            neg_scores = []
            for _ in range(10):
                j = np.random.randint(num_items)
                while j in self.user_items.get(u, set()):
                    j = np.random.randint(num_items)
                neg_scores.append(np.dot(self.U[u], self.V[j]))
            
            # AUC approximation: fraction of negatives scored lower than positive
            auc_scores.append(np.mean([1 if pos_score > ns else 0 for ns in neg_scores]))
        
        return np.mean(auc_scores)
    
    def recommend(self, user_id, top_n=10):
        if user_id not in self.user2idx:
            return []
        
        u_idx = self.user2idx[user_id]
        scores = np.dot(self.V, self.U[u_idx])
        
        seen_items = self.user_items.get(u_idx, set())
        for idx in seen_items:
            scores[idx] = -np.inf
        
        top_idx = np.argsort(scores)[::-1][:top_n]
        return [self.idx2item[idx] for idx in top_idx]


class NCFEarlyStopping:
    """
    Neural Collaborative Filtering with early stopping.
    """
    
    def __init__(self, train_df, val_df=None, embed_dim=32, mlp_layers=[64, 32, 16], 
                 n_epochs=20, batch_size=256, lr=0.001, neg_samples=4, patience=5):
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader, TensorDataset
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.train_df = train_df
        self.params = {'embed_dim': embed_dim, 'n_epochs': n_epochs, 'lr': lr}
        
        # Create mappings
        self.user_ids = train_df['userId'].unique()
        self.item_ids = train_df['movieId'].unique()
        self.user2idx = {uid: idx for idx, uid in enumerate(self.user_ids)}
        self.item2idx = {iid: idx for idx, iid in enumerate(self.item_ids)}
        self.idx2item = {idx: iid for iid, idx in self.item2idx.items()}
        
        num_users = len(self.user_ids)
        num_items = len(self.item_ids)
        
        # Build positive interactions set
        self.positive_pairs = set(
            (self.user2idx[row['userId']], self.item2idx[row['movieId']])
            for _, row in train_df.iterrows()
        )
        
        # Build validation pairs
        if val_df is not None:
            self.val_pairs = [
                (self.user2idx[row['userId']], self.item2idx[row['movieId']])
                for _, row in val_df.iterrows()
                if row['userId'] in self.user2idx and row['movieId'] in self.item2idx
            ]
        else:
            self.val_pairs = None
        
        # Define NCF Model
        class NCFModel(nn.Module):
            def __init__(self, num_users, num_items, embed_dim, mlp_layers):
                super().__init__()
                
                self.gmf_user_embed = nn.Embedding(num_users, embed_dim)
                self.gmf_item_embed = nn.Embedding(num_items, embed_dim)
                self.mlp_user_embed = nn.Embedding(num_users, mlp_layers[0] // 2)
                self.mlp_item_embed = nn.Embedding(num_items, mlp_layers[0] // 2)
                
                mlp_modules = []
                for i in range(len(mlp_layers) - 1):
                    mlp_modules.append(nn.Linear(mlp_layers[i], mlp_layers[i+1]))
                    mlp_modules.append(nn.ReLU())
                self.mlp = nn.Sequential(*mlp_modules)
                
                self.final = nn.Linear(embed_dim + mlp_layers[-1], 1)
                self.sigmoid = nn.Sigmoid()
            
            def forward(self, user_ids, item_ids):
                gmf_user = self.gmf_user_embed(user_ids)
                gmf_item = self.gmf_item_embed(item_ids)
                gmf_out = gmf_user * gmf_item
                
                mlp_user = self.mlp_user_embed(user_ids)
                mlp_item = self.mlp_item_embed(item_ids)
                mlp_input = torch.cat([mlp_user, mlp_item], dim=1)
                mlp_out = self.mlp(mlp_input)
                
                concat = torch.cat([gmf_out, mlp_out], dim=1)
                out = self.sigmoid(self.final(concat))
                return out.squeeze()
        
        self.model = NCFModel(num_users, num_items, embed_dim, mlp_layers).to(self.device)
        
        # Prepare training data
        def generate_training_data():
            users, items, labels = [], [], []
            for u_idx, i_idx in self.positive_pairs:
                users.append(u_idx)
                items.append(i_idx)
                labels.append(1.0)
                
                for _ in range(neg_samples):
                    neg_item = np.random.randint(num_items)
                    while (u_idx, neg_item) in self.positive_pairs:
                        neg_item = np.random.randint(num_items)
                    users.append(u_idx)
                    items.append(neg_item)
                    labels.append(0.0)
            
            return (torch.LongTensor(users), torch.LongTensor(items), 
                    torch.FloatTensor(labels))
        
        users, items, labels = generate_training_data()
        dataset = TensorDataset(users, items, labels)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Training with early stopping
        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        best_val_auc = 0
        patience_counter = 0
        best_state = None
        self.training_history = []
        
        for epoch in range(n_epochs):
            self.model.train()
            total_loss = 0
            
            for batch_users, batch_items, batch_labels in dataloader:
                batch_users = batch_users.to(self.device)
                batch_items = batch_items.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                optimizer.zero_grad()
                predictions = self.model(batch_users, batch_items)
                loss = criterion(predictions, batch_labels)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            avg_loss = total_loss / len(dataloader)
            
            # Validation for early stopping
            if self.val_pairs is not None and len(self.val_pairs) > 0:
                val_auc = self._compute_val_auc(num_items)
                
                self.training_history.append({
                    'epoch': epoch + 1,
                    'train_loss': avg_loss,
                    'val_auc': val_auc
                })
                
                if val_auc > best_val_auc:
                    best_val_auc = val_auc
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                else:
                    patience_counter += 1
                
                if patience_counter >= patience:
                    print(f"    Early stopping at epoch {epoch+1}, best val_auc={best_val_auc:.4f}")
                    break
            else:
                self.training_history.append({
                    'epoch': epoch + 1,
                    'train_loss': avg_loss
                })
        
        # Restore best model
        if best_state is not None:
            self.model.load_state_dict(best_state)
        
        self.model.eval()
        self.stopped_epoch = epoch + 1
        self.num_items = num_items
    
    def _compute_val_auc(self, num_items):
        """Compute AUC on validation set."""
        import torch
        
        self.model.eval()
        auc_scores = []
        
        with torch.no_grad():
            for u_idx, i_idx in self.val_pairs[:500]:  # Sample for speed
                user_tensor = torch.LongTensor([u_idx]).to(self.device)
                pos_item = torch.LongTensor([i_idx]).to(self.device)
                pos_score = self.model(user_tensor, pos_item).item()
                
                # Sample negatives
                neg_scores = []
                for _ in range(5):
                    neg_item = np.random.randint(num_items)
                    while (u_idx, neg_item) in self.positive_pairs:
                        neg_item = np.random.randint(num_items)
                    neg_item_tensor = torch.LongTensor([neg_item]).to(self.device)
                    neg_scores.append(self.model(user_tensor, neg_item_tensor).item())
                
                auc_scores.append(np.mean([1 if pos_score > ns else 0 for ns in neg_scores]))
        
        return np.mean(auc_scores)
    
    def recommend(self, user_id, top_n=10):
        import torch
        
        if user_id not in self.user2idx:
            return []
        
        u_idx = self.user2idx[user_id]
        
        seen_items = set(
            self.item2idx[row['movieId']]
            for _, row in self.train_df[self.train_df['userId'] == user_id].iterrows()
        )
        
        with torch.no_grad():
            all_items = torch.arange(self.num_items).to(self.device)
            user_tensor = torch.full((self.num_items,), u_idx, dtype=torch.long).to(self.device)
            scores = self.model(user_tensor, all_items).cpu().numpy()
        
        for idx in seen_items:
            scores[idx] = -np.inf
        
        top_idx = np.argsort(scores)[::-1][:top_n]
        return [self.idx2item[idx] for idx in top_idx]


# =============================================================================
# SECTION 5D: HYPERPARAMETER GRIDS
# =============================================================================

def get_default_param_grids():
    """
    Return default hyperparameter grids for each model.
    
    Includes similarity measures for CF models based on Fkih (2021):
    - User-Based CF: ITR and IPWR perform best
    - Item-Based CF: AMI and adjusted_cosine perform best
    
    Includes graph-based methods:
    - LightGCN: Simplified GCN (He et al., 2020)
    - NGCF: Neural Graph CF (Wang et al., 2019)
    - SimpleGraphCF: Random walk based
    """
    return {
        'SVD': {
            'n_factors': [50, 100],
            'n_epochs': [15, 20],
            'lr': [0.005, 0.01],
            'reg': [0.02, 0.05]
        },
        'EASE': {
            'reg': [100, 250, 500, 1000]
        },
        'UserBasedCF': {
            'k_neighbors': [20, 50, 100],
            'similarity': ['pearson', 'cosine', 'msd', 'jmsd', 'itr', 'ipwr']
        },
        'ItemBasedCF': {
            'k_neighbors': [20, 50, 100],
            'similarity': ['adjusted_cosine', 'cosine', 'pearson', 'jaccard', 'ami']
        },
        'BPR': {
            'n_factors': [32, 64],
            'lr': [0.01, 0.05],
            'reg': [0.01, 0.001]
        },
        'AutoRec': {
            'hidden_dim': [128, 256, 512],
            'lr': [0.001, 0.0005]
        },
        'NCF': {
            'embed_dim': [16, 32, 64],
            'lr': [0.001, 0.0005]
        },
        'LightGCN': {
            'embed_dim': [32, 64],
            'n_layers': [2, 3, 4],
            'lr': [0.001, 0.0005]
        },
        'NGCF': {
            'embed_dim': [32, 64],
            'n_layers': [2, 3],
            'lr': [0.0001, 0.0005]
        },
        'SimpleGraphCF': {
            'alpha': [0.8, 0.85, 0.9],
            'n_iterations': [5, 10, 15]
        },
        'ContentBased': {
            'threshold': [3.5, 4.0, 4.5]
        },
        'Hybrid': {
            'alpha': [0.3, 0.5, 0.7, 0.9]
        }
    }


def get_similarity_only_grids():
    """
    Return grids for tuning ONLY similarity measures (faster for targeted testing).
    Uses fixed k_neighbors to focus on similarity comparison.
    """
    return {
        'UserBasedCF': {
            'k_neighbors': [50],  # Fixed
            'similarity': ['pearson', 'cosine', 'msd', 'jaccard', 'jmsd', 'itr', 'ipwr', 'euclidean']
        },
        'ItemBasedCF': {
            'k_neighbors': [50],  # Fixed
            'similarity': ['adjusted_cosine', 'cosine', 'pearson', 'jaccard', 'msd', 'jmsd', 'ami']
        }
    }


def tune_all_models(train_df, val_df, item_features_norm, param_grids=None, 
                    use_early_stopping=True, patience=5, verbose=True):
    """
    Tune all models using grid search on validation set.
    
    Args:
        train_df: Training data
        val_df: Validation data
        item_features_norm: Item features for content-based models
        param_grids: Custom parameter grids (uses defaults if None)
        use_early_stopping: Whether to use early stopping for neural models
        patience: Early stopping patience
        verbose: Print progress
    
    Returns:
        Dictionary of {model_name: (best_model, best_params, best_score)}
    """
    if param_grids is None:
        param_grids = get_default_param_grids()
    
    tuned_models = {}
    
    if verbose:
        print("\n" + "=" * 70)
        print("HYPERPARAMETER TUNING")
        print("=" * 70)
    
    # 1. SVD
    if verbose:
        print("\n[1/12] Tuning SVD...")
    try:
        best_params, best_score, _ = grid_search_cv(
            train_df, val_df, SVDRecommenderTunable, 
            param_grids.get('SVD', {'n_factors': [100]}),
            metric='ndcg', verbose=verbose
        )
        best_model = SVDRecommenderTunable(train_df, **best_params)
        tuned_models['SVD'] = (best_model, best_params, best_score)
    except Exception as e:
        if verbose:
            print(f"  Failed: {e}")
    
    # 2. EASE
    if verbose:
        print("\n[2/12] Tuning EASE...")
    try:
        best_params, best_score, _ = grid_search_cv(
            train_df, val_df, EASE,
            param_grids.get('EASE', {'reg': [500]}),
            metric='ndcg', verbose=verbose
        )
        best_model = EASE(train_df, **best_params)
        tuned_models['EASE'] = (best_model, best_params, best_score)
    except Exception as e:
        if verbose:
            print(f"  Failed: {e}")
    
    # 3. User-Based CF
    if verbose:
        print("\n[3/12] Tuning User-Based CF...")
    try:
        best_params, best_score, _ = grid_search_cv(
            train_df, val_df, UserBasedCF,
            param_grids.get('UserBasedCF', {'k_neighbors': [50]}),
            metric='ndcg', verbose=verbose
        )
        best_model = UserBasedCF(train_df, **best_params)
        tuned_models['User-Based CF'] = (best_model, best_params, best_score)
    except Exception as e:
        if verbose:
            print(f"  Failed: {e}")
    
    # 4. Item-Based CF
    if verbose:
        print("\n[4/12] Tuning Item-Based CF...")
    try:
        best_params, best_score, _ = grid_search_cv(
            train_df, val_df, ItemBasedCF,
            param_grids.get('ItemBasedCF', {'k_neighbors': [50]}),
            metric='ndcg', verbose=verbose
        )
        best_model = ItemBasedCF(train_df, **best_params)
        tuned_models['Item-Based CF'] = (best_model, best_params, best_score)
    except Exception as e:
        if verbose:
            print(f"  Failed: {e}")
    
    # 5. BPR with early stopping
    if verbose:
        print("\n[5/12] Tuning BPR (with early stopping)...")
    try:
        if use_early_stopping:
            # Grid search over key params, early stopping handles epochs
            best_score = -1
            best_params = None
            best_model = None
            
            for n_factors in param_grids.get('BPR', {}).get('n_factors', [64]):
                for lr in param_grids.get('BPR', {}).get('lr', [0.01]):
                    for reg in param_grids.get('BPR', {}).get('reg', [0.01]):
                        try:
                            model = BPREarlyStopping(
                                train_df, val_df, 
                                n_factors=n_factors, lr=lr, reg=reg,
                                n_epochs=100, patience=patience
                            )
                            metrics = evaluate_personalized(val_df, model.recommend, k=10)
                            score = metrics.get('ndcg', 0)
                            
                            if score > best_score:
                                best_score = score
                                best_params = {'n_factors': n_factors, 'lr': lr, 'reg': reg,
                                             'stopped_epoch': model.stopped_epoch}
                                best_model = model
                        except Exception as e:
                            pass
            
            if best_model is not None:
                tuned_models['BPR'] = (best_model, best_params, best_score)
                if verbose:
                    print(f"  Best params: {best_params}, ndcg={best_score:.4f}")
        else:
            best_params, best_score, _ = grid_search_cv(
                train_df, val_df, BPR,
                param_grids.get('BPR', {'n_factors': [64]}),
                metric='ndcg', verbose=verbose
            )
            best_model = BPR(train_df, **best_params)
            tuned_models['BPR'] = (best_model, best_params, best_score)
    except Exception as e:
        if verbose:
            print(f"  Failed: {e}")
    
    # 6. AutoRec with early stopping
    if verbose:
        print("\n[6/12] Tuning AutoRec (with early stopping)...")
    try:
        if use_early_stopping:
            best_score = -1
            best_params = None
            best_model = None
            
            for hidden_dim in param_grids.get('AutoRec', {}).get('hidden_dim', [256]):
                for lr in param_grids.get('AutoRec', {}).get('lr', [0.001]):
                    try:
                        model = AutoRecEarlyStopping(
                            train_df, val_df,
                            hidden_dim=hidden_dim, lr=lr,
                            n_epochs=50, patience=patience
                        )
                        metrics = evaluate_personalized(val_df, model.recommend, k=10)
                        score = metrics.get('ndcg', 0)
                        
                        if score > best_score:
                            best_score = score
                            best_params = {'hidden_dim': hidden_dim, 'lr': lr,
                                         'stopped_epoch': model.stopped_epoch}
                            best_model = model
                    except Exception as e:
                        pass
            
            if best_model is not None:
                tuned_models['AutoRec'] = (best_model, best_params, best_score)
                if verbose:
                    print(f"  Best params: {best_params}, ndcg={best_score:.4f}")
    except Exception as e:
        if verbose:
            print(f"  Failed: {e}")
    
    # 7. NCF with early stopping
    if verbose:
        print("\n[7/12] Tuning NCF (with early stopping)...")
    try:
        if use_early_stopping:
            best_score = -1
            best_params = None
            best_model = None
            
            for embed_dim in param_grids.get('NCF', {}).get('embed_dim', [32]):
                for lr in param_grids.get('NCF', {}).get('lr', [0.001]):
                    try:
                        model = NCFEarlyStopping(
                            train_df, val_df,
                            embed_dim=embed_dim, lr=lr,
                            n_epochs=30, patience=patience
                        )
                        metrics = evaluate_personalized(val_df, model.recommend, k=10)
                        score = metrics.get('ndcg', 0)
                        
                        if score > best_score:
                            best_score = score
                            best_params = {'embed_dim': embed_dim, 'lr': lr,
                                         'stopped_epoch': model.stopped_epoch}
                            best_model = model
                    except Exception as e:
                        pass
            
            if best_model is not None:
                tuned_models['NCF'] = (best_model, best_params, best_score)
                if verbose:
                    print(f"  Best params: {best_params}, ndcg={best_score:.4f}")
    except Exception as e:
        if verbose:
            print(f"  Failed: {e}")
    
    # 8. Content-Based
    if verbose:
        print("\n[8/12] Tuning Content-Based...")
    try:
        best_score = -1
        best_params = None
        best_model = None
        
        for threshold in param_grids.get('ContentBased', {}).get('threshold', [4.0]):
            model = ContentBasedRecommender(train_df, item_features_norm, threshold=threshold)
            metrics = evaluate_personalized(val_df, model.recommend, k=10)
            score = metrics.get('ndcg', 0)
            
            if score > best_score:
                best_score = score
                best_params = {'threshold': threshold}
                best_model = model
        
        if best_model is not None:
            tuned_models['Content-Based'] = (best_model, best_params, best_score)
            if verbose:
                print(f"  Best params: {best_params}, ndcg={best_score:.4f}")
    except Exception as e:
        if verbose:
            print(f"  Failed: {e}")
    
    # 9. Item2Vec (no tuning, fixed params work well)
    if verbose:
        print("\n[9/12] Training Item2Vec...")
    try:
        model = Item2Vec(train_df, embed_dim=64)
        metrics = evaluate_personalized(val_df, model.recommend, k=10)
        tuned_models['Item2Vec'] = (model, {'embed_dim': 64}, metrics.get('ndcg', 0))
        if verbose:
            print(f"  ndcg={metrics.get('ndcg', 0):.4f}")
    except Exception as e:
        if verbose:
            print(f"  Failed: {e}")
    
    # 10. LightGCN (Graph Neural Network)
    if verbose:
        print("\n[10/12] Tuning LightGCN...")
    try:
        best_score = -1
        best_params = None
        best_model = None
        
        for embed_dim in param_grids.get('LightGCN', {}).get('embed_dim', [64]):
            for n_layers in param_grids.get('LightGCN', {}).get('n_layers', [3]):
                for lr in param_grids.get('LightGCN', {}).get('lr', [0.001]):
                    try:
                        model = LightGCN(
                            train_df, embed_dim=embed_dim, n_layers=n_layers,
                            n_epochs=50, lr=lr
                        )
                        metrics = evaluate_personalized(val_df, model.recommend, k=10)
                        score = metrics.get('ndcg', 0)
                        
                        if score > best_score:
                            best_score = score
                            best_params = {'embed_dim': embed_dim, 'n_layers': n_layers, 'lr': lr}
                            best_model = model
                    except Exception as e:
                        pass
        
        if best_model is not None:
            tuned_models['LightGCN'] = (best_model, best_params, best_score)
            if verbose:
                print(f"  Best params: {best_params}, ndcg={best_score:.4f}")
    except Exception as e:
        if verbose:
            print(f"  Failed: {e}")
    
    # 11. NGCF (Neural Graph CF)
    if verbose:
        print("\n[11/12] Tuning NGCF...")
    try:
        best_score = -1
        best_params = None
        best_model = None
        
        for embed_dim in param_grids.get('NGCF', {}).get('embed_dim', [64]):
            for n_layers in param_grids.get('NGCF', {}).get('n_layers', [3]):
                for lr in param_grids.get('NGCF', {}).get('lr', [0.0001]):
                    try:
                        model = NGCF(
                            train_df, embed_dim=embed_dim, n_layers=n_layers,
                            n_epochs=50, lr=lr
                        )
                        metrics = evaluate_personalized(val_df, model.recommend, k=10)
                        score = metrics.get('ndcg', 0)
                        
                        if score > best_score:
                            best_score = score
                            best_params = {'embed_dim': embed_dim, 'n_layers': n_layers, 'lr': lr}
                            best_model = model
                    except Exception as e:
                        pass
        
        if best_model is not None:
            tuned_models['NGCF'] = (best_model, best_params, best_score)
            if verbose:
                print(f"  Best params: {best_params}, ndcg={best_score:.4f}")
    except Exception as e:
        if verbose:
            print(f"  Failed: {e}")
    
    # 12. SimpleGraphCF (Random Walk)
    if verbose:
        print("\n[12/12] Tuning SimpleGraphCF...")
    try:
        best_score = -1
        best_params = None
        best_model = None
        
        for alpha in param_grids.get('SimpleGraphCF', {}).get('alpha', [0.85]):
            for n_iterations in param_grids.get('SimpleGraphCF', {}).get('n_iterations', [10]):
                try:
                    model = SimpleGraphCF(train_df, alpha=alpha, n_iterations=n_iterations)
                    metrics = evaluate_personalized(val_df, model.recommend, k=10)
                    score = metrics.get('ndcg', 0)
                    
                    if score > best_score:
                        best_score = score
                        best_params = {'alpha': alpha, 'n_iterations': n_iterations}
                        best_model = model
                except Exception as e:
                    pass
        
        if best_model is not None:
            tuned_models['GraphCF'] = (best_model, best_params, best_score)
            if verbose:
                print(f"  Best params: {best_params}, ndcg={best_score:.4f}")
    except Exception as e:
        if verbose:
            print(f"  Failed: {e}")
    
    if verbose:
        print("\n" + "=" * 70)
        print("TUNING COMPLETE")
        print("=" * 70)
        print(f"\nTuned {len(tuned_models)} models successfully")
        print("\nBest hyperparameters found:")
        for name, (model, params, score) in tuned_models.items():
            print(f"  {name}: {params} (val_ndcg={score:.4f})")
    
    return tuned_models


def ndcg_at_k(recommended_items, relevant_items, k):
    """Calculate Normalized Discounted Cumulative Gain at k."""
    recommended_items = list(recommended_items)[:k]
    
    dcg = 0.0
    for i, item in enumerate(recommended_items):
        if item in relevant_items:
            dcg += 1.0 / np.log2(i + 2)  # +2 because index starts at 0
    
    # Ideal DCG
    ideal_dcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant_items), k)))
    
    if ideal_dcg == 0:
        return 0.0
    
    return dcg / ideal_dcg


def hit_rate_at_k(recommended_items, relevant_items, k):
    """Calculate hit rate (1 if any relevant item in top-k, else 0)."""
    recommended_set = set(list(recommended_items)[:k])
    return 1.0 if len(recommended_set & relevant_items) > 0 else 0.0


def mrr_at_k(recommended_items, relevant_items, k):
    """Calculate Mean Reciprocal Rank at k."""
    recommended_items = list(recommended_items)[:k]
    
    for i, item in enumerate(recommended_items):
        if item in relevant_items:
            return 1.0 / (i + 1)
    
    return 0.0


def evaluate_nonpersonalized(test_df, recommendations, k=10, threshold=4):
    """
    Evaluate non-personalized recommendations (same list for all users).
    
    Args:
        test_df: Test DataFrame with userId, movieId, rating columns
        recommendations: List of recommended item IDs (same for all users)
        k: Number of recommendations to evaluate
        threshold: Minimum rating to consider an item "relevant"
                   Default=4 means only items rated >= 4 are relevant (RECOMMENDED)
                   None means all test items are relevant (inflates metrics!)
    
    Returns:
        Dictionary with precision, recall, ndcg, hit_rate, mrr
    """
    precisions, recalls, ndcgs, hits, mrrs = [], [], [], [], []
    
    recs = list(recommendations)[:k]
    
    for user_id, u_df in test_df.groupby("userId"):
        # Apply threshold if specified
        if threshold is not None:
            relevant_items = set(u_df[u_df["rating"] >= threshold]["movieId"])
        else:
            # All test items are "relevant" (not recommended!)
            relevant_items = set(u_df["movieId"])
        
        if not relevant_items:
            continue
        
        p, r = precision_recall_at_k(recs, relevant_items, k)
        if p is not None:
            precisions.append(p)
            recalls.append(r)
            ndcgs.append(ndcg_at_k(recs, relevant_items, k))
            hits.append(hit_rate_at_k(recs, relevant_items, k))
            mrrs.append(mrr_at_k(recs, relevant_items, k))
    
    return {
        'precision': np.mean(precisions) if precisions else 0,
        'recall': np.mean(recalls) if recalls else 0,
        'ndcg': np.mean(ndcgs) if ndcgs else 0,
        'hit_rate': np.mean(hits) if hits else 0,
        'mrr': np.mean(mrrs) if mrrs else 0,
        'num_users_evaluated': len(precisions),
        'relevance_threshold': threshold
    }


def evaluate_personalized(test_df, recommend_func, k=10, threshold=4, verbose=False):
    """
    Evaluate personalized recommendations using ranking metrics.
    
    Args:
        test_df: Test DataFrame with userId, movieId, rating columns
        recommend_func: Function that takes userId and returns list of recommended items
        k: Number of recommendations to evaluate
        threshold: Minimum rating to consider an item "relevant"
                   Default=4 means only items rated >= 4 are relevant (RECOMMENDED)
                   None means all test items are relevant (inflates metrics!)
        verbose: Print progress
    
    Returns:
        Dictionary with precision, recall, ndcg, hit_rate, mrr
    
    Note on threshold:
        - threshold=4 (default): Only items the user LIKED (rated >= 4) count as hits.
          This is the correct approach for evaluating recommendation quality.
        
        - threshold=None: ALL items in test set count as relevant, even items
          rated 1★. This inflates metrics and is methodologically questionable.
          Use only for comparison purposes.
    """
    precisions, recalls, ndcgs, hits, mrrs = [], [], [], [], []
    
    users = test_df['userId'].unique()
    
    for i, user_id in enumerate(users):
        if verbose and i % 100 == 0:
            print(f"Evaluating user {i+1}/{len(users)}")
        
        u_df = test_df[test_df['userId'] == user_id]
        
        # Apply threshold if specified
        if threshold is not None:
            relevant_items = set(u_df[u_df["rating"] >= threshold]["movieId"])
        else:
            # All test items are "relevant" (not recommended!)
            relevant_items = set(u_df["movieId"])
        
        if not relevant_items:
            continue
        
        try:
            recs = recommend_func(user_id, k)
        except Exception as e:
            continue
        
        if not recs:
            continue
        
        p, r = precision_recall_at_k(recs, relevant_items, k)
        if p is not None:
            precisions.append(p)
            recalls.append(r)
            ndcgs.append(ndcg_at_k(recs, relevant_items, k))
            hits.append(hit_rate_at_k(recs, relevant_items, k))
            mrrs.append(mrr_at_k(recs, relevant_items, k))
    
    return {
        'precision': np.mean(precisions) if precisions else 0,
        'recall': np.mean(recalls) if recalls else 0,
        'ndcg': np.mean(ndcgs) if ndcgs else 0,
        'hit_rate': np.mean(hits) if hits else 0,
        'mrr': np.mean(mrrs) if mrrs else 0,
        'num_users_evaluated': len(precisions),
        'relevance_threshold': threshold
    }


def print_metrics(name, metrics):
    """Pretty print evaluation metrics."""
    print(f"\n{name}:")
    print(f"  Precision@10: {metrics['precision']:.4f}")
    print(f"  Recall@10:    {metrics['recall']:.4f}")
    print(f"  NDCG@10:      {metrics['ndcg']:.4f}")
    print(f"  Hit Rate@10:  {metrics['hit_rate']:.4f}")
    print(f"  MRR@10:       {metrics['mrr']:.4f}")


def compare_relevance_thresholds(test_df, models_dict, benchmark_recs_dict=None, k=10):
    """
    Compare evaluation results with and without relevance threshold.
    
    This demonstrates the importance of using a relevance threshold when
    evaluating recommender systems. Without a threshold, even items the user
    disliked (rated 1-3★) count as "hits", inflating metrics.
    
    Args:
        test_df: Test DataFrame with userId, movieId, rating columns
        models_dict: Dict of {'model_name': model_object_or_recommend_func}
        benchmark_recs_dict: Dict of {'benchmark_name': list_of_recommendations}
        k: Top-k for evaluation
    
    Returns:
        comparison_df: DataFrame comparing threshold=4 vs threshold=None
    """
    results = []
    
    print("\n" + "=" * 80)
    print("RELEVANCE THRESHOLD COMPARISON")
    print("=" * 80)
    print("\nComparing evaluation with:")
    print("  - threshold=4: Only items rated >= 4 are 'relevant' (CORRECT)")
    print("  - threshold=None: ALL test items are 'relevant' (INFLATED)")
    print("-" * 80)
    
    # Evaluate benchmark models
    if benchmark_recs_dict:
        print("\nBenchmark Models:")
        for name, recs in benchmark_recs_dict.items():
            print(f"  {name}...")
            
            # With threshold
            metrics_with = evaluate_nonpersonalized(test_df, recs, k=k, threshold=4)
            
            # Without threshold
            metrics_without = evaluate_nonpersonalized(test_df, recs, k=k, threshold=None)
            
            results.append({
                'Model': name,
                'Type': 'Benchmark',
                'NDCG (threshold=4)': metrics_with['ndcg'],
                'NDCG (threshold=None)': metrics_without['ndcg'],
                'NDCG Inflation': metrics_without['ndcg'] - metrics_with['ndcg'],
                'HR (threshold=4)': metrics_with['hit_rate'],
                'HR (threshold=None)': metrics_without['hit_rate'],
                'HR Inflation': metrics_without['hit_rate'] - metrics_with['hit_rate']
            })
    
    # Evaluate personalized models
    print("\nPersonalized Models:")
    for name, model in models_dict.items():
        print(f"  {name}...")
        
        # Get recommend function
        if callable(model):
            recommend_func = model
        elif hasattr(model, 'recommend'):
            recommend_func = model.recommend
        else:
            print(f"    Skipping: no recommend method")
            continue
        
        try:
            # With threshold
            metrics_with = evaluate_personalized(test_df, recommend_func, k=k, threshold=4)
            
            # Without threshold
            metrics_without = evaluate_personalized(test_df, recommend_func, k=k, threshold=None)
            
            results.append({
                'Model': name,
                'Type': 'Personalized',
                'NDCG (threshold=4)': metrics_with['ndcg'],
                'NDCG (threshold=None)': metrics_without['ndcg'],
                'NDCG Inflation': metrics_without['ndcg'] - metrics_with['ndcg'],
                'HR (threshold=4)': metrics_with['hit_rate'],
                'HR (threshold=None)': metrics_without['hit_rate'],
                'HR Inflation': metrics_without['hit_rate'] - metrics_with['hit_rate']
            })
        except Exception as e:
            print(f"    Failed: {e}")
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(results)
    
    # Print results
    print("\n" + "-" * 80)
    print("RESULTS COMPARISON")
    print("-" * 80)
    
    print("\nNDCG@10 Comparison:")
    print(f"{'Model':<25} {'threshold=4':>15} {'threshold=None':>15} {'Inflation':>12}")
    print("-" * 70)
    for _, row in comparison_df.iterrows():
        print(f"{row['Model']:<25} {row['NDCG (threshold=4)']:>15.4f} {row['NDCG (threshold=None)']:>15.4f} {row['NDCG Inflation']:>+12.4f}")
    
    print("\nHit Rate@10 Comparison:")
    print(f"{'Model':<25} {'threshold=4':>15} {'threshold=None':>15} {'Inflation':>12}")
    print("-" * 70)
    for _, row in comparison_df.iterrows():
        print(f"{row['Model']:<25} {row['HR (threshold=4)']:>15.4f} {row['HR (threshold=None)']:>15.4f} {row['HR Inflation']:>+12.4f}")
    
    # Summary statistics
    avg_ndcg_inflation = comparison_df['NDCG Inflation'].mean()
    avg_hr_inflation = comparison_df['HR Inflation'].mean()
    
    print("\n" + "-" * 80)
    print("SUMMARY")
    print("-" * 80)
    print(f"Average NDCG inflation without threshold: {avg_ndcg_inflation:+.4f} ({avg_ndcg_inflation/comparison_df['NDCG (threshold=4)'].mean()*100:+.1f}%)")
    print(f"Average HR inflation without threshold:   {avg_hr_inflation:+.4f} ({avg_hr_inflation/comparison_df['HR (threshold=4)'].mean()*100:+.1f}%)")
    print("\nConclusion: Using threshold=4 (only 'liked' items as relevant) provides")
    print("more accurate evaluation of recommendation quality.")
    print("=" * 80)
    
    return comparison_df


def analyze_rating_distribution_in_test(test_df):
    """
    Analyze the rating distribution in test set to understand threshold impact.
    """
    print("\n" + "=" * 60)
    print("RATING DISTRIBUTION IN TEST SET")
    print("=" * 60)
    
    total = len(test_df)
    
    print(f"\nTotal test ratings: {total:,}")
    print(f"\nDistribution:")
    
    for rating in sorted(test_df['rating'].unique()):
        count = (test_df['rating'] == rating).sum()
        pct = count / total * 100
        bar = '█' * int(pct / 2)
        print(f"  {rating}★: {count:>6,} ({pct:>5.1f}%) {bar}")
    
    liked = (test_df['rating'] >= 4).sum()
    disliked = (test_df['rating'] < 4).sum()
    
    print(f"\nLiked (>= 4★):    {liked:>6,} ({liked/total*100:.1f}%)")
    print(f"Disliked (< 4★):  {disliked:>6,} ({disliked/total*100:.1f}%)")
    
    print(f"\nWithout threshold, {disliked/total*100:.1f}% of 'hits' are items")
    print("the user actually DISLIKED!")
    print("=" * 60)
    
    return {
        'total': total,
        'liked': liked,
        'disliked': disliked,
        'liked_pct': liked/total*100,
        'disliked_pct': disliked/total*100
    }


def compare_similarity_measures(train_df, val_df, test_df=None, cf_type='both', 
                                 k_neighbors=50, k=10, threshold=4, verbose=True):
    """
    Compare all similarity measures for CF models.
    
    This is useful for your thesis to show which similarity measure works best.
    Based on Fkih (2021), ITR/IPWR work best for user-based and AMI for item-based.
    
    Args:
        train_df: Training data
        val_df: Validation data (used for comparison)
        test_df: Test data (optional, for final evaluation)
        cf_type: 'user', 'item', or 'both'
        k_neighbors: Fixed k for fair comparison
        k: Top-k for evaluation
        threshold: Relevance threshold
        verbose: Print progress
    
    Returns:
        results_df: DataFrame with comparison results
    """
    results = []
    
    print("\n" + "=" * 80)
    print("SIMILARITY MEASURE COMPARISON")
    print("=" * 80)
    print(f"k_neighbors={k_neighbors}, k={k}, threshold={threshold}")
    print("-" * 80)
    
    # User-Based CF similarity measures
    if cf_type in ['user', 'both']:
        print("\n[USER-BASED CF]")
        user_similarities = ['pearson', 'cosine', 'msd', 'jaccard', 'jmsd', 
                             'itr', 'ipwr', 'euclidean']
        
        for sim in user_similarities:
            if verbose:
                print(f"  Testing {sim}...", end=' ', flush=True)
            
            try:
                model = UserBasedCF(train_df, k_neighbors=k_neighbors, similarity=sim)
                metrics = evaluate_personalized(val_df, model.recommend, k=k, threshold=threshold)
                
                results.append({
                    'CF Type': 'User-Based',
                    'Similarity': sim,
                    'Precision': metrics['precision'],
                    'Recall': metrics['recall'],
                    'NDCG': metrics['ndcg'],
                    'Hit Rate': metrics['hit_rate'],
                    'MRR': metrics['mrr'],
                    'Users': metrics['num_users_evaluated']
                })
                
                if verbose:
                    print(f"NDCG={metrics['ndcg']:.4f}, HR={metrics['hit_rate']:.4f}")
                    
            except Exception as e:
                if verbose:
                    print(f"Failed: {e}")
    
    # Item-Based CF similarity measures
    if cf_type in ['item', 'both']:
        print("\n[ITEM-BASED CF]")
        item_similarities = ['adjusted_cosine', 'cosine', 'pearson', 'jaccard', 
                             'msd', 'jmsd', 'ami']
        
        for sim in item_similarities:
            if verbose:
                print(f"  Testing {sim}...", end=' ', flush=True)
            
            try:
                model = ItemBasedCF(train_df, k_neighbors=k_neighbors, similarity=sim)
                metrics = evaluate_personalized(val_df, model.recommend, k=k, threshold=threshold)
                
                results.append({
                    'CF Type': 'Item-Based',
                    'Similarity': sim,
                    'Precision': metrics['precision'],
                    'Recall': metrics['recall'],
                    'NDCG': metrics['ndcg'],
                    'Hit Rate': metrics['hit_rate'],
                    'MRR': metrics['mrr'],
                    'Users': metrics['num_users_evaluated']
                })
                
                if verbose:
                    print(f"NDCG={metrics['ndcg']:.4f}, HR={metrics['hit_rate']:.4f}")
                    
            except Exception as e:
                if verbose:
                    print(f"Failed: {e}")
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    # Print summary
    print("\n" + "-" * 80)
    print("RESULTS SUMMARY (sorted by NDCG within each CF type)")
    print("-" * 80)
    
    for cf_type_name in ['User-Based', 'Item-Based']:
        subset = results_df[results_df['CF Type'] == cf_type_name].sort_values('NDCG', ascending=False)
        if len(subset) > 0:
            print(f"\n{cf_type_name} CF:")
            print(subset[['Similarity', 'NDCG', 'Hit Rate', 'Precision', 'Recall']].to_string(index=False))
            
            best = subset.iloc[0]
            print(f"\n  Best: {best['Similarity']} (NDCG={best['NDCG']:.4f})")
    
    print("\n" + "=" * 80)
    
    # If test_df provided, evaluate best on test set
    if test_df is not None:
        print("\nEvaluating best similarity measures on TEST set...")
        
        for cf_type_name in ['User-Based', 'Item-Based']:
            subset = results_df[results_df['CF Type'] == cf_type_name].sort_values('NDCG', ascending=False)
            if len(subset) > 0:
                best_sim = subset.iloc[0]['Similarity']
                
                if cf_type_name == 'User-Based':
                    model = UserBasedCF(train_df, k_neighbors=k_neighbors, similarity=best_sim)
                else:
                    model = ItemBasedCF(train_df, k_neighbors=k_neighbors, similarity=best_sim)
                
                test_metrics = evaluate_personalized(test_df, model.recommend, k=k, threshold=threshold)
                print(f"  {cf_type_name} ({best_sim}): NDCG={test_metrics['ndcg']:.4f}, HR={test_metrics['hit_rate']:.4f}")
    
    return results_df


# =============================================================================
# SECTION 6: BENCHMARK MODELS
# =============================================================================

def most_watched_benchmark(train_df, top_n=10):
    """Recommend most popular items by interaction count."""
    popular_items = (
        train_df.groupby("movieId")
        .size()
        .sort_values(ascending=False)
        .index.tolist()
    )
    return popular_items[:top_n]


def top_rated_benchmark(train_df, min_ratings=5, top_n=10):
    """Recommend highest rated items (with minimum rating threshold)."""
    stats = (
        train_df.groupby("movieId")["rating"]
        .agg(["mean", "count"])
        .reset_index()
    )
    stats = stats[stats["count"] >= min_ratings]
    stats = stats.sort_values("mean", ascending=False)
    return stats["movieId"].tolist()[:top_n]


def weighted_top_rated_benchmark(train_df, m=50, top_n=10):
    """IMDb-style weighted rating."""
    stats = (
        train_df.groupby("movieId")["rating"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "R", "count": "v"})
    )
    
    C = train_df["rating"].mean()
    stats["score"] = (stats["v"] / (stats["v"] + m)) * stats["R"] + (m / (stats["v"] + m)) * C
    stats = stats.sort_values("score", ascending=False)
    
    return stats["movieId"].tolist()[:top_n]


def random_benchmark(train_df, top_n=10, seed=42):
    """Random recommendations."""
    np.random.seed(seed)
    items = train_df["movieId"].unique()
    return np.random.choice(items, size=min(top_n, len(items)), replace=False).tolist()


# =============================================================================
# SECTION 7: CONTENT-BASED FILTERING (CORRECTED)
# =============================================================================

def prepare_genre_features(movies):
    """Prepare genre features with proper normalization."""
    # Create genre dummies
    genre_dummies = movies['genres'].str.get_dummies(sep='|')
    movies_with_genres = pd.concat([movies, genre_dummies], axis=1)
    
    # Add prefix for clarity
    genre_cols = genre_dummies.columns.tolist()
    
    # Raw features
    item_features = movies_with_genres.set_index("movieId")[genre_cols].astype(float)
    
    # L2 normalized features
    item_features_norm = pd.DataFrame(
        normalize(item_features.values, norm='l2'),
        index=item_features.index,
        columns=item_features.columns
    )
    
    return item_features, item_features_norm, genre_cols


def prepare_tfidf_features(movies, genre_cols):
    """
    CORRECTED: Prepare TF-IDF features properly.
    Compatible with both old and new scikit-learn versions.
    """
    # Create genre text
    genre_dummies = movies['genres'].str.get_dummies(sep='|')
    movies_with_genres = pd.concat([movies, genre_dummies], axis=1)
    
    movies_with_genres["genre_text"] = movies_with_genres[genre_cols].apply(
        lambda x: " ".join([col for col, v in x.items() if v == 1]),
        axis=1
    )
    
    # TF-IDF vectorization
    tfidf = TfidfVectorizer()
    genre_tfidf = tfidf.fit_transform(movies_with_genres["genre_text"])
    
    # CORRECTED: Handle both old and new scikit-learn versions
    # get_feature_names_out() is for sklearn >= 1.0
    # get_feature_names() is for sklearn < 1.0
    try:
        feature_names = tfidf.get_feature_names_out()
    except AttributeError:
        feature_names = tfidf.get_feature_names()
    
    # Return feature matrix, not similarity matrix
    genre_tfidf_df = pd.DataFrame(
        genre_tfidf.toarray(),
        index=movies_with_genres["movieId"],
        columns=feature_names
    )
    
    return genre_tfidf_df


def build_user_profile(user_id, train_df, item_features, threshold=4):
    """Build user preference profile from liked items."""
    liked_items = train_df[
        (train_df.userId == user_id) & (train_df.rating >= threshold)
    ]["movieId"]
    
    if liked_items.empty:
        return None
    
    # Only use items that exist in item_features
    valid_items = liked_items[liked_items.isin(item_features.index)]
    if valid_items.empty:
        return None
    
    return item_features.loc[valid_items].mean(axis=0)


def content_based_recommend(user_id, train_df, item_features, top_n=10, threshold=4):
    """Content-based recommendation using user profile similarity."""
    profile = build_user_profile(user_id, train_df, item_features, threshold)
    
    if profile is None:
        return []
    
    # Compute similarity scores
    scores = item_features.dot(profile)
    
    # Remove seen items
    seen_items = set(train_df[train_df.userId == user_id].movieId)
    scores = scores.drop(labels=seen_items.intersection(scores.index), errors="ignore")
    
    return scores.sort_values(ascending=False).head(top_n).index.tolist()


class ContentBasedRecommender:
    """Wrapper class for content-based recommendations."""
    
    def __init__(self, train_df, item_features, threshold=4):
        self.train_df = train_df
        self.item_features = item_features
        self.threshold = threshold
    
    def recommend(self, user_id, top_n=10):
        return content_based_recommend(
            user_id, self.train_df, self.item_features, top_n, self.threshold
        )


# =============================================================================
# SECTION 8: COLLABORATIVE FILTERING (CORRECTED)
# =============================================================================

def build_user_item_matrix(train_df):
    """Build user-item rating matrix."""
    user_ids = train_df['userId'].unique()
    item_ids = train_df['movieId'].unique()
    
    user2idx = {uid: idx for idx, uid in enumerate(user_ids)}
    item2idx = {iid: idx for idx, iid in enumerate(item_ids)}
    idx2user = {idx: uid for uid, idx in user2idx.items()}
    idx2item = {idx: iid for iid, idx in item2idx.items()}
    
    # Build matrix
    n_users = len(user_ids)
    n_items = len(item_ids)
    R = np.zeros((n_users, n_items))
    
    for _, row in train_df.iterrows():
        R[user2idx[row['userId']], item2idx[row['movieId']]] = row['rating']
    
    return R, user2idx, item2idx, idx2user, idx2item


class UserBasedCF:
    """
    User-based Collaborative Filtering with configurable similarity measure.
    
    Hyperparameters:
        - k_neighbors: Number of similar users to consider
        - similarity: Similarity measure ('pearson', 'cosine', 'msd', 'jaccard', 'jmsd', 'itr', 'ipwr')
    """
    
    # Available similarity measures
    SIMILARITY_MEASURES = ['pearson', 'cosine', 'msd', 'jaccard', 'jmsd', 'itr', 'ipwr', 'euclidean']
    
    def __init__(self, train_df, k_neighbors=50, similarity='pearson', min_common=2):
        self.train_df = train_df
        self.k_neighbors = k_neighbors
        self.similarity = similarity
        self.min_common = min_common
        
        self.R, self.user2idx, self.item2idx, self.idx2user, self.idx2item = \
            build_user_item_matrix(train_df)
        
        self.num_users, self.num_items = self.R.shape
        
        # Compute user means for mean-centered predictions
        self.user_means = np.zeros(self.num_users)
        for u in range(self.num_users):
            rated = self.R[u, :] > 0
            if rated.sum() > 0:
                self.user_means[u] = self.R[u, rated].mean()
        
        # Compute similarity matrix based on selected measure
        self.user_sim = self._compute_similarity_matrix()
    
    def _compute_similarity_matrix(self):
        """Compute pairwise user similarities using selected measure."""
        sim_matrix = np.zeros((self.num_users, self.num_users))
        
        for u in range(self.num_users):
            for v in range(u + 1, self.num_users):
                sim = self._compute_similarity(u, v)
                sim_matrix[u, v] = sim
                sim_matrix[v, u] = sim
        
        return sim_matrix
    
    def _compute_similarity(self, u_idx, v_idx):
        """Compute similarity between two users."""
        u_ratings = self.R[u_idx, :]
        v_ratings = self.R[v_idx, :]
        
        # Find common items
        common = (u_ratings > 0) & (v_ratings > 0)
        n_common = common.sum()
        
        if n_common < self.min_common:
            return 0.0
        
        u_common = u_ratings[common]
        v_common = v_ratings[common]
        
        if self.similarity == 'pearson':
            return self._pearson(u_common, v_common)
        elif self.similarity == 'cosine':
            return self._cosine(u_common, v_common)
        elif self.similarity == 'msd':
            return self._msd(u_common, v_common)
        elif self.similarity == 'jaccard':
            return self._jaccard(u_ratings, v_ratings)
        elif self.similarity == 'jmsd':
            return self._jaccard(u_ratings, v_ratings) * self._msd(u_common, v_common)
        elif self.similarity == 'itr':
            return self._itr(u_common, v_common)
        elif self.similarity == 'ipwr':
            return self._ipwr(u_common, v_common)
        elif self.similarity == 'euclidean':
            return self._euclidean(u_common, v_common)
        else:
            return self._pearson(u_common, v_common)
    
    def _pearson(self, u_vec, v_vec):
        """Pearson Correlation Coefficient."""
        u_mean, v_mean = u_vec.mean(), v_vec.mean()
        u_centered = u_vec - u_mean
        v_centered = v_vec - v_mean
        
        numerator = np.sum(u_centered * v_centered)
        denominator = np.sqrt(np.sum(u_centered**2) * np.sum(v_centered**2))
        
        return numerator / denominator if denominator > 0 else 0.0
    
    def _cosine(self, u_vec, v_vec):
        """Cosine Similarity."""
        dot_product = np.dot(u_vec, v_vec)
        norm_u, norm_v = np.linalg.norm(u_vec), np.linalg.norm(v_vec)
        
        return dot_product / (norm_u * norm_v) if norm_u > 0 and norm_v > 0 else 0.0
    
    def _msd(self, u_vec, v_vec):
        """Mean Squared Difference Similarity."""
        msd = np.mean((u_vec - v_vec) ** 2)
        return 1.0 - (msd / 16.0)  # Normalize by max possible diff (5-1)^2
    
    def _jaccard(self, u_ratings, v_ratings):
        """Jaccard Similarity."""
        u_rated = set(np.where(u_ratings > 0)[0])
        v_rated = set(np.where(v_ratings > 0)[0])
        
        intersection = len(u_rated & v_rated)
        union = len(u_rated | v_rated)
        
        return intersection / union if union > 0 else 0.0
    
    def _euclidean(self, u_vec, v_vec):
        """Euclidean Distance Similarity."""
        distance = np.sqrt(np.sum((u_vec - v_vec) ** 2))
        return 1.0 / (1.0 + distance)
    
    def _itr(self, u_vec, v_vec):
        """ITR: Improved Triangle with Rating Preferences (Fkih 2021)."""
        # Triangle similarity
        sum_sq_u = np.sum(u_vec ** 2)
        sum_sq_v = np.sum(v_vec ** 2)
        sum_diff_sq = np.sum((u_vec - v_vec) ** 2)
        
        if sum_sq_u + sum_sq_v == 0:
            return 0.0
        
        triangle = 1 - np.sqrt(sum_diff_sq / (sum_sq_u + sum_sq_v + 1e-10))
        
        # User Rating Preference
        var_u = np.var(u_vec) if len(u_vec) > 1 else 0
        var_v = np.var(v_vec) if len(v_vec) > 1 else 0
        urp = 1 - np.abs(var_u - var_v) / (var_u + var_v + 1e-10)
        
        return max(0.0, min(1.0, triangle * urp))
    
    def _ipwr(self, u_vec, v_vec):
        """IPWR: Improved PCC with Rating Preference Behavior (Fkih 2021)."""
        pcc = self._pearson(u_vec, v_vec)
        
        # Rating Preference Behavior
        mean_diff = np.abs(np.mean(u_vec) - np.mean(v_vec)) / 4.0
        var_diff = np.abs(np.var(u_vec) - np.var(v_vec)) / 4.0
        rpb = 1 - (mean_diff + var_diff) / 2
        
        return pcc * rpb
    
    def predict_rating(self, user_id, item_id):
        """Predict rating for a specific user-item pair."""
        if user_id not in self.user2idx or item_id not in self.item2idx:
            return None
        
        u_idx = self.user2idx[user_id]
        i_idx = self.item2idx[item_id]
        
        sim_scores = self.user_sim[u_idx]
        
        numerator = 0
        denominator = 0
        
        for other_u in range(self.R.shape[0]):
            if other_u != u_idx and self.R[other_u, i_idx] > 0:
                sim = sim_scores[other_u]
                if sim > 0:
                    # Mean-centered prediction
                    numerator += sim * (self.R[other_u, i_idx] - self.user_means[other_u])
                    denominator += abs(sim)
        
        if denominator > 0:
            pred = self.user_means[u_idx] + numerator / denominator
            return max(1.0, min(5.0, pred))
        return None
    
    def recommend(self, user_id, top_n=10):
        if user_id not in self.user2idx:
            return []
        
        u_idx = self.user2idx[user_id]
        
        # Get k most similar users
        sim_scores = self.user_sim[u_idx]
        similar_users = np.argsort(sim_scores)[::-1][1:self.k_neighbors+1]
        
        # Predict ratings for unseen items
        seen_items = set(np.where(self.R[u_idx] > 0)[0])
        scores = {}
        
        for i_idx in range(self.R.shape[1]):
            if i_idx in seen_items:
                continue
            
            numerator = 0
            denominator = 0
            for sim_u in similar_users:
                if self.R[sim_u, i_idx] > 0:
                    sim = sim_scores[sim_u]
                    numerator += sim * (self.R[sim_u, i_idx] - self.user_means[sim_u])
                    denominator += abs(sim)
            
            if denominator > 0:
                scores[i_idx] = self.user_means[u_idx] + numerator / denominator
        
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
        return [self.idx2item[idx] for idx, _ in sorted_items]


class ItemBasedCF:
    """
    Item-based Collaborative Filtering with configurable similarity measure.
    
    Hyperparameters:
        - k_neighbors: Number of similar items to consider
        - similarity: Similarity measure ('adjusted_cosine', 'cosine', 'pearson', 'jaccard', 'msd', 'ami')
    
    Note: For item-based CF, 'adjusted_cosine' and 'ami' typically work best (Fkih 2021).
    """
    
    SIMILARITY_MEASURES = ['adjusted_cosine', 'cosine', 'pearson', 'jaccard', 'msd', 'jmsd', 'ami']
    
    def __init__(self, train_df, k_neighbors=50, similarity='adjusted_cosine', min_common=2):
        self.train_df = train_df
        self.k_neighbors = k_neighbors
        self.similarity = similarity
        self.min_common = min_common
        
        self.R, self.user2idx, self.item2idx, self.idx2user, self.idx2item = \
            build_user_item_matrix(train_df)
        
        self.num_users, self.num_items = self.R.shape
        
        # Compute user means for adjusted cosine
        self.user_means = np.zeros(self.num_users)
        for u in range(self.num_users):
            rated = self.R[u, :] > 0
            if rated.sum() > 0:
                self.user_means[u] = self.R[u, rated].mean()
        
        # Compute item similarity matrix
        self.item_sim = self._compute_similarity_matrix()
    
    def _compute_similarity_matrix(self):
        """Compute pairwise item similarities using selected measure."""
        sim_matrix = np.zeros((self.num_items, self.num_items))
        
        # Transpose for item-based: rows are items, columns are users
        R_T = self.R.T
        
        for i in range(self.num_items):
            for j in range(i + 1, self.num_items):
                sim = self._compute_similarity(i, j, R_T)
                sim_matrix[i, j] = sim
                sim_matrix[j, i] = sim
        
        return sim_matrix
    
    def _compute_similarity(self, i_idx, j_idx, R_T):
        """Compute similarity between two items."""
        i_ratings = R_T[i_idx, :]  # Users who rated item i
        j_ratings = R_T[j_idx, :]  # Users who rated item j
        
        # Find common users
        common = (i_ratings > 0) & (j_ratings > 0)
        n_common = common.sum()
        
        if n_common < self.min_common:
            return 0.0
        
        i_common = i_ratings[common]
        j_common = j_ratings[common]
        
        if self.similarity == 'adjusted_cosine':
            return self._adjusted_cosine(i_common, j_common, common)
        elif self.similarity == 'cosine':
            return self._cosine(i_common, j_common)
        elif self.similarity == 'pearson':
            return self._pearson(i_common, j_common)
        elif self.similarity == 'jaccard':
            return self._jaccard(i_ratings, j_ratings)
        elif self.similarity == 'msd':
            return self._msd(i_common, j_common)
        elif self.similarity == 'jmsd':
            return self._jaccard(i_ratings, j_ratings) * self._msd(i_common, j_common)
        elif self.similarity == 'ami':
            return self._ami(i_common, j_common)
        else:
            return self._adjusted_cosine(i_common, j_common, common)
    
    def _adjusted_cosine(self, i_vec, j_vec, common_mask):
        """Adjusted Cosine Similarity - accounts for user rating biases."""
        # Get user means for common users
        common_users = np.where(common_mask)[0]
        user_means_common = self.user_means[common_users]
        
        # Center by user means
        i_centered = i_vec - user_means_common
        j_centered = j_vec - user_means_common
        
        numerator = np.sum(i_centered * j_centered)
        denominator = np.sqrt(np.sum(i_centered**2) * np.sum(j_centered**2))
        
        return numerator / denominator if denominator > 0 else 0.0
    
    def _cosine(self, i_vec, j_vec):
        """Cosine Similarity."""
        dot_product = np.dot(i_vec, j_vec)
        norm_i, norm_j = np.linalg.norm(i_vec), np.linalg.norm(j_vec)
        return dot_product / (norm_i * norm_j) if norm_i > 0 and norm_j > 0 else 0.0
    
    def _pearson(self, i_vec, j_vec):
        """Pearson Correlation."""
        i_mean, j_mean = i_vec.mean(), j_vec.mean()
        i_centered = i_vec - i_mean
        j_centered = j_vec - j_mean
        
        numerator = np.sum(i_centered * j_centered)
        denominator = np.sqrt(np.sum(i_centered**2) * np.sum(j_centered**2))
        
        return numerator / denominator if denominator > 0 else 0.0
    
    def _jaccard(self, i_ratings, j_ratings):
        """Jaccard Similarity."""
        i_users = set(np.where(i_ratings > 0)[0])
        j_users = set(np.where(j_ratings > 0)[0])
        
        intersection = len(i_users & j_users)
        union = len(i_users | j_users)
        
        return intersection / union if union > 0 else 0.0
    
    def _msd(self, i_vec, j_vec):
        """Mean Squared Difference Similarity."""
        msd = np.mean((i_vec - j_vec) ** 2)
        return 1.0 - (msd / 16.0)
    
    def _ami(self, i_vec, j_vec, n_bins=5):
        """Adjusted Mutual Information (best for item-based per Fkih 2021)."""
        try:
            from sklearn.metrics import adjusted_mutual_info_score
            
            # Discretize ratings
            bins = np.linspace(0.5, 5.5, n_bins + 1)
            i_labels = np.digitize(i_vec, bins)
            j_labels = np.digitize(j_vec, bins)
            
            return max(0.0, adjusted_mutual_info_score(i_labels, j_labels))
        except Exception:
            return self._cosine(i_vec, j_vec)
    
    def predict_rating(self, user_id, item_id):
        """Predict rating for a specific user-item pair."""
        if user_id not in self.user2idx or item_id not in self.item2idx:
            return None
        
        u_idx = self.user2idx[user_id]
        i_idx = self.item2idx[item_id]
        
        user_ratings = self.R[u_idx]
        item_sims = self.item_sim[i_idx]
        
        numerator = 0
        denominator = 0
        
        for other_i in range(self.R.shape[1]):
            if user_ratings[other_i] > 0:
                sim = item_sims[other_i]
                if sim > 0:
                    numerator += sim * user_ratings[other_i]
                    denominator += sim
        
        if denominator > 0:
            return numerator / denominator
        return None
    
    def recommend(self, user_id, top_n=10):
        if user_id not in self.user2idx:
            return []
        
        u_idx = self.user2idx[user_id]
        user_ratings = self.R[u_idx]
        seen_items = set(np.where(user_ratings > 0)[0])
        
        scores = {}
        
        for i_idx in range(self.R.shape[1]):
            if i_idx in seen_items:
                continue
            
            item_sims = self.item_sim[i_idx]
            
            numerator = 0
            denominator = 0
            
            for seen_i in seen_items:
                sim = item_sims[seen_i]
                if sim > 0:
                    numerator += sim * user_ratings[seen_i]
                    denominator += sim
            
            if denominator > 0:
                scores[i_idx] = numerator / denominator
        
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
        return [self.idx2item[idx] for idx, _ in sorted_items]


# =============================================================================
# SECTION 9: MATRIX FACTORIZATION (SVD)
# =============================================================================

class SVDRecommender:
    """SVD-based Matrix Factorization using surprise library."""
    
    def __init__(self, train_df, n_factors=100, n_epochs=20, lr=0.005, reg=0.02):
        from surprise import Dataset, Reader, SVD
        
        self.train_df = train_df
        
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(
            train_df[["userId", "movieId", "rating"]], reader
        )
        trainset = data.build_full_trainset()
        
        self.model = SVD(n_factors=n_factors, n_epochs=n_epochs, 
                         lr_all=lr, reg_all=reg, random_state=SEED)
        self.model.fit(trainset)
        self.trainset = trainset
    
    def predict_rating(self, user_id, item_id):
        """Predict rating for a specific user-item pair."""
        try:
            prediction = self.model.predict(user_id, item_id)
            return prediction.est
        except Exception:
            return None
    
    def recommend(self, user_id, top_n=10):
        try:
            uid = self.trainset.to_inner_uid(user_id)
        except ValueError:
            return []
        
        seen = set(j for (j, _) in self.trainset.ur[uid])
        
        scores = []
        for iid in self.trainset.all_items():
            if iid not in seen:
                raw_iid = self.trainset.to_raw_iid(iid)
                score = self.model.predict(user_id, raw_iid).est
                scores.append((raw_iid, score))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        return [iid for iid, _ in scores[:top_n]]


# =============================================================================
# SECTION 10: AUTOREC (CORRECTED)
# =============================================================================

class AutoRec:
    """
    CORRECTED AutoRec with proper masking for unrated items.
    """
    
    def __init__(self, train_df, hidden_dim=500, n_epochs=50, lr=0.001, reg=0.001):
        import torch
        import torch.nn as nn
        import torch.optim as optim
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Build matrices and mappings
        self.R, self.user2idx, self.item2idx, self.idx2user, self.idx2item = \
            build_user_item_matrix(train_df)
        
        self.num_users, self.num_items = self.R.shape
        
        # Define model
        class AutoRecModel(nn.Module):
            def __init__(self, num_items, hidden_dim):
                super().__init__()
                self.encoder = nn.Linear(num_items, hidden_dim)
                self.decoder = nn.Linear(hidden_dim, num_items)
            
            def forward(self, x):
                h = torch.relu(self.encoder(x))
                return self.decoder(h)
        
        self.model = AutoRecModel(self.num_items, hidden_dim).to(self.device)
        
        # Training
        R_tensor = torch.tensor(self.R, dtype=torch.float32).to(self.device)
        mask = (R_tensor > 0).float()  # CORRECTED: Only compute loss on rated items
        
        optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=reg)
        
        self.model.train()
        for epoch in range(n_epochs):
            optimizer.zero_grad()
            out = self.model(R_tensor)
            
            # CORRECTED: Masked MSE loss
            loss = ((out - R_tensor) ** 2 * mask).sum() / mask.sum()
            
            loss.backward()
            optimizer.step()
            
            if (epoch + 1) % 10 == 0:
                print(f"AutoRec Epoch {epoch+1}/{n_epochs} - Loss: {loss.item():.4f}")
        
        # Get predictions
        self.model.eval()
        with torch.no_grad():
            self.predictions = self.model(R_tensor).cpu().numpy()
    
    def predict_rating(self, user_id, item_id):
        """Predict rating for a specific user-item pair."""
        if user_id not in self.user2idx or item_id not in self.item2idx:
            return None
        
        u_idx = self.user2idx[user_id]
        i_idx = self.item2idx[item_id]
        
        return float(self.predictions[u_idx, i_idx])
    
    def recommend(self, user_id, top_n=10):
        if user_id not in self.user2idx:
            return []
        
        u_idx = self.user2idx[user_id]
        scores = self.predictions[u_idx].copy()
        
        # Mask seen items
        seen_items = set(np.where(self.R[u_idx] > 0)[0])
        for idx in seen_items:
            scores[idx] = -np.inf
        
        top_idx = np.argsort(scores)[::-1][:top_n]
        return [self.idx2item[idx] for idx in top_idx]


# =============================================================================
# SECTION 11: NEURAL COLLABORATIVE FILTERING (NCF)
# =============================================================================

class NCF:
    """
    Neural Collaborative Filtering combining GMF and MLP.
    """
    
    def __init__(self, train_df, embed_dim=32, mlp_layers=[64, 32, 16], 
                 n_epochs=20, batch_size=256, lr=0.001, neg_samples=4):
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader, TensorDataset
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.train_df = train_df
        
        # Create mappings
        self.user_ids = train_df['userId'].unique()
        self.item_ids = train_df['movieId'].unique()
        self.user2idx = {uid: idx for idx, uid in enumerate(self.user_ids)}
        self.item2idx = {iid: idx for idx, iid in enumerate(self.item_ids)}
        self.idx2item = {idx: iid for iid, idx in self.item2idx.items()}
        
        num_users = len(self.user_ids)
        num_items = len(self.item_ids)
        
        # Build positive interactions set
        self.positive_pairs = set(
            (self.user2idx[row['userId']], self.item2idx[row['movieId']])
            for _, row in train_df.iterrows()
        )
        
        # Define NCF Model
        class NCFModel(nn.Module):
            def __init__(self, num_users, num_items, embed_dim, mlp_layers):
                super().__init__()
                
                # GMF embeddings
                self.gmf_user_embed = nn.Embedding(num_users, embed_dim)
                self.gmf_item_embed = nn.Embedding(num_items, embed_dim)
                
                # MLP embeddings
                self.mlp_user_embed = nn.Embedding(num_users, mlp_layers[0] // 2)
                self.mlp_item_embed = nn.Embedding(num_items, mlp_layers[0] // 2)
                
                # MLP layers
                mlp_modules = []
                for i in range(len(mlp_layers) - 1):
                    mlp_modules.append(nn.Linear(mlp_layers[i], mlp_layers[i+1]))
                    mlp_modules.append(nn.ReLU())
                self.mlp = nn.Sequential(*mlp_modules)
                
                # Final prediction layer
                self.final = nn.Linear(embed_dim + mlp_layers[-1], 1)
                self.sigmoid = nn.Sigmoid()
            
            def forward(self, user_ids, item_ids):
                # GMF path
                gmf_user = self.gmf_user_embed(user_ids)
                gmf_item = self.gmf_item_embed(item_ids)
                gmf_out = gmf_user * gmf_item
                
                # MLP path
                mlp_user = self.mlp_user_embed(user_ids)
                mlp_item = self.mlp_item_embed(item_ids)
                mlp_input = torch.cat([mlp_user, mlp_item], dim=1)
                mlp_out = self.mlp(mlp_input)
                
                # Combine
                concat = torch.cat([gmf_out, mlp_out], dim=1)
                out = self.sigmoid(self.final(concat))
                return out.squeeze()
        
        self.model = NCFModel(num_users, num_items, embed_dim, mlp_layers).to(self.device)
        
        # Prepare training data with negative sampling
        def generate_training_data():
            users, items, labels = [], [], []
            
            for u_idx, i_idx in self.positive_pairs:
                users.append(u_idx)
                items.append(i_idx)
                labels.append(1.0)
                
                # Negative samples
                for _ in range(neg_samples):
                    neg_item = np.random.randint(num_items)
                    while (u_idx, neg_item) in self.positive_pairs:
                        neg_item = np.random.randint(num_items)
                    users.append(u_idx)
                    items.append(neg_item)
                    labels.append(0.0)
            
            return (torch.LongTensor(users), torch.LongTensor(items), 
                    torch.FloatTensor(labels))
        
        users, items, labels = generate_training_data()
        dataset = TensorDataset(users, items, labels)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Training
        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        self.model.train()
        for epoch in range(n_epochs):
            total_loss = 0
            for batch_users, batch_items, batch_labels in dataloader:
                batch_users = batch_users.to(self.device)
                batch_items = batch_items.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                optimizer.zero_grad()
                predictions = self.model(batch_users, batch_items)
                loss = criterion(predictions, batch_labels)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            if (epoch + 1) % 5 == 0:
                print(f"NCF Epoch {epoch+1}/{n_epochs} - Loss: {total_loss/len(dataloader):.4f}")
        
        self.model.eval()
    
    def recommend(self, user_id, top_n=10):
        import torch
        
        if user_id not in self.user2idx:
            return []
        
        u_idx = self.user2idx[user_id]
        
        # Get seen items
        seen_items = set(
            self.item2idx[row['movieId']]
            for _, row in self.train_df[self.train_df['userId'] == user_id].iterrows()
        )
        
        # Score all unseen items
        with torch.no_grad():
            all_items = torch.arange(len(self.item_ids)).to(self.device)
            user_tensor = torch.full((len(self.item_ids),), u_idx, dtype=torch.long).to(self.device)
            
            scores = self.model(user_tensor, all_items).cpu().numpy()
        
        # Mask seen items
        for idx in seen_items:
            scores[idx] = -np.inf
        
        top_idx = np.argsort(scores)[::-1][:top_n]
        return [self.idx2item[idx] for idx in top_idx]


# =============================================================================
# SECTION 12: EASE (Embarrassingly Shallow Autoencoders)
# =============================================================================

class EASE:
    """
    EASE: Embarrassingly Shallow Autoencoders for Sparse Data
    Simple but effective linear model for collaborative filtering.
    """
    
    def __init__(self, train_df, reg=500):
        self.train_df = train_df
        
        # Build user-item matrix
        self.R, self.user2idx, self.item2idx, self.idx2user, self.idx2item = \
            build_user_item_matrix(train_df)
        
        # Convert to binary for implicit feedback
        X = (self.R > 0).astype(np.float32)
        
        # Compute item-item weight matrix
        # B = (X^T X + λI)^{-1} X^T X, with diagonal set to 0
        G = X.T @ X
        diag_idx = np.arange(G.shape[0])
        G[diag_idx, diag_idx] += reg
        
        P = np.linalg.inv(G)
        B = P / (-np.diag(P)[:, None])
        B[diag_idx, diag_idx] = 0
        
        self.B = B
        self.X = X
    
    def recommend(self, user_id, top_n=10):
        if user_id not in self.user2idx:
            return []
        
        u_idx = self.user2idx[user_id]
        user_vector = self.X[u_idx]
        
        # Predict scores
        scores = user_vector @ self.B
        
        # Mask seen items
        seen_items = set(np.where(self.X[u_idx] > 0)[0])
        for idx in seen_items:
            scores[idx] = -np.inf
        
        top_idx = np.argsort(scores)[::-1][:top_n]
        return [self.idx2item[idx] for idx in top_idx]


# =============================================================================
# SECTION 13: BAYESIAN PERSONALIZED RANKING (BPR)
# =============================================================================

class BPR:
    """
    Bayesian Personalized Ranking for implicit feedback.
    """
    
    def __init__(self, train_df, n_factors=64, n_epochs=100, lr=0.01, reg=0.01):
        self.train_df = train_df
        
        # Build mappings
        self.user_ids = train_df['userId'].unique()
        self.item_ids = train_df['movieId'].unique()
        self.user2idx = {uid: idx for idx, uid in enumerate(self.user_ids)}
        self.item2idx = {iid: idx for idx, iid in enumerate(self.item_ids)}
        self.idx2item = {idx: iid for iid, idx in self.item2idx.items()}
        
        num_users = len(self.user_ids)
        num_items = len(self.item_ids)
        
        # Build positive interactions per user
        self.user_items = {}
        for _, row in train_df.iterrows():
            u = self.user2idx[row['userId']]
            i = self.item2idx[row['movieId']]
            if u not in self.user_items:
                self.user_items[u] = set()
            self.user_items[u].add(i)
        
        # Initialize embeddings
        np.random.seed(SEED)
        self.U = np.random.normal(0, 0.01, (num_users, n_factors))
        self.V = np.random.normal(0, 0.01, (num_items, n_factors))
        
        # Training with SGD
        all_interactions = [
            (self.user2idx[row['userId']], self.item2idx[row['movieId']])
            for _, row in train_df.iterrows()
        ]
        
        for epoch in range(n_epochs):
            np.random.shuffle(all_interactions)
            total_loss = 0
            
            for u, i in all_interactions:
                # Sample negative item
                j = np.random.randint(num_items)
                while j in self.user_items.get(u, set()):
                    j = np.random.randint(num_items)
                
                # Compute scores
                x_ui = np.dot(self.U[u], self.V[i])
                x_uj = np.dot(self.U[u], self.V[j])
                x_uij = x_ui - x_uj
                
                # Sigmoid
                sigmoid = 1 / (1 + np.exp(-x_uij))
                
                # Gradients
                grad_u = (1 - sigmoid) * (self.V[i] - self.V[j]) - reg * self.U[u]
                grad_i = (1 - sigmoid) * self.U[u] - reg * self.V[i]
                grad_j = -(1 - sigmoid) * self.U[u] - reg * self.V[j]
                
                # Update
                self.U[u] += lr * grad_u
                self.V[i] += lr * grad_i
                self.V[j] += lr * grad_j
                
                total_loss += -np.log(sigmoid + 1e-10)
            
            if (epoch + 1) % 20 == 0:
                print(f"BPR Epoch {epoch+1}/{n_epochs} - Loss: {total_loss/len(all_interactions):.4f}")
    
    def recommend(self, user_id, top_n=10):
        if user_id not in self.user2idx:
            return []
        
        u_idx = self.user2idx[user_id]
        
        # Score all items
        scores = np.dot(self.V, self.U[u_idx])
        
        # Mask seen items
        seen_items = self.user_items.get(u_idx, set())
        for idx in seen_items:
            scores[idx] = -np.inf
        
        top_idx = np.argsort(scores)[::-1][:top_n]
        return [self.idx2item[idx] for idx in top_idx]


# =============================================================================
# SECTION 14: HYBRID RECOMMENDER (CORRECTED)
# =============================================================================

class HybridRecommender:
    """
    Hybrid recommender combining collaborative filtering and content-based.
    """
    
    def __init__(self, train_df, item_features, cf_model, alpha=0.5):
        """
        alpha: weight for CF (1-alpha for content-based)
        """
        self.train_df = train_df
        self.item_features = item_features
        self.cf_model = cf_model
        self.alpha = alpha
        
        # Precompute content-based scores
        self.cb_recommender = ContentBasedRecommender(train_df, item_features)
    
    def recommend(self, user_id, top_n=10):
        # Get CF scores (as ranking positions)
        cf_recs = self.cf_model.recommend(user_id, top_n=100)  # Get more for blending
        cf_scores = {item: 1.0 / (i + 1) for i, item in enumerate(cf_recs)}
        
        # Get CB scores
        cb_recs = self.cb_recommender.recommend(user_id, top_n=100)
        cb_scores = {item: 1.0 / (i + 1) for i, item in enumerate(cb_recs)}
        
        # Combine scores
        all_items = set(cf_scores.keys()) | set(cb_scores.keys())
        combined_scores = {}
        
        for item in all_items:
            cf_score = cf_scores.get(item, 0)
            cb_score = cb_scores.get(item, 0)
            combined_scores[item] = self.alpha * cf_score + (1 - self.alpha) * cb_score
        
        # Sort and return top-n
        sorted_items = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        return [item for item, _ in sorted_items[:top_n]]


# =============================================================================
# SECTION 15: ITEM2VEC (Word2Vec for Items)
# =============================================================================

class Item2Vec:
    """
    Item2Vec: Learn item embeddings using Word2Vec on user sessions.
    Requires: pip install gensim
    """
    
    def __init__(self, train_df, embed_dim=64, window=5, min_count=1, epochs=10):
        try:
            from gensim.models import Word2Vec
        except ImportError:
            raise ImportError(
                "Item2Vec requires gensim. Install with: pip install gensim\n"
                "Or use: pip install gensim --break-system-packages"
            )
        
        self.train_df = train_df
        
        # Create "sentences" = user sessions (items ordered by timestamp)
        sessions = []
        for user_id, group in train_df.groupby('userId'):
            group = group.sort_values('timestamp')
            session = [str(iid) for iid in group['movieId'].tolist()]
            sessions.append(session)
        
        # Train Word2Vec
        self.model = Word2Vec(
            sentences=sessions,
            vector_size=embed_dim,
            window=window,
            min_count=min_count,
            epochs=epochs,
            seed=SEED,
            workers=1
        )
        
        # Get all items with embeddings
        self.valid_items = set(self.model.wv.key_to_index.keys())
    
    def recommend(self, user_id, top_n=10):
        # Get user's items
        user_items = self.train_df[self.train_df['userId'] == user_id]['movieId'].tolist()
        
        if not user_items:
            return []
        
        # Filter to items with embeddings
        user_items_str = [str(i) for i in user_items if str(i) in self.valid_items]
        
        if not user_items_str:
            return []
        
        # Get most similar items to user's items
        try:
            similar = self.model.wv.most_similar(positive=user_items_str, topn=top_n + len(user_items))
            
            # Filter out items user has already seen
            seen = set(str(i) for i in user_items)
            recommendations = [int(item) for item, _ in similar if item not in seen][:top_n]
            
            return recommendations
        except Exception:
            return []


# =============================================================================
# SECTION 16: LIGHTFM HYBRID (Optional - requires lightfm package)
# =============================================================================

class LightFMRecommender:
    """
    LightFM: Hybrid matrix factorization model.
    Combines collaborative filtering with content features.
    """
    
    def __init__(self, train_df, movies_df, n_components=64, n_epochs=30, loss='warp'):
        try:
            from lightfm import LightFM
            from lightfm.data import Dataset
        except ImportError:
            raise ImportError("Please install lightfm: pip install lightfm")
        
        self.train_df = train_df
        
        # Create dataset
        dataset = Dataset()
        dataset.fit(
            users=train_df['userId'].unique(),
            items=train_df['movieId'].unique(),
            item_features=movies_df['genres'].str.split('|').explode().unique()
        )
        
        # Build interactions
        interactions, _ = dataset.build_interactions(
            [(row['userId'], row['movieId']) for _, row in train_df.iterrows()]
        )
        
        # Build item features
        item_features_list = []
        for _, row in movies_df.iterrows():
            genres = row['genres'].split('|')
            item_features_list.append((row['movieId'], genres))
        
        item_features = dataset.build_item_features(item_features_list)
        
        # Train model
        self.model = LightFM(
            no_components=n_components,
            loss=loss,
            random_state=SEED
        )
        self.model.fit(
            interactions,
            item_features=item_features,
            epochs=n_epochs,
            num_threads=1
        )
        
        self.dataset = dataset
        self.item_features = item_features
        self.user_id_map, _, self.item_id_map, _ = dataset.mapping()
        self.reverse_item_map = {v: k for k, v in self.item_id_map.items()}
    
    def recommend(self, user_id, top_n=10):
        if user_id not in self.user_id_map:
            return []
        
        u_idx = self.user_id_map[user_id]
        n_items = len(self.item_id_map)
        
        # Get scores for all items
        scores = self.model.predict(
            u_idx, 
            np.arange(n_items),
            item_features=self.item_features
        )
        
        # Get seen items
        seen_items = set(
            self.item_id_map[row['movieId']]
            for _, row in self.train_df[self.train_df['userId'] == user_id].iterrows()
            if row['movieId'] in self.item_id_map
        )
        
        # Mask seen items
        for idx in seen_items:
            scores[idx] = -np.inf
        
        top_idx = np.argsort(scores)[::-1][:top_n]
        return [self.reverse_item_map[idx] for idx in top_idx if idx in self.reverse_item_map]


# =============================================================================
# SECTION 16B: GRAPH-BASED RECOMMENDATION METHODS
# =============================================================================

class LightGCN:
    """
    LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation.
    
    Reference: He et al. (2020) - "LightGCN: Simplifying and Powering Graph 
               Convolution Network for Recommendation"
    
    Key idea: Simplified GCN that only uses neighborhood aggregation without
    feature transformation or non-linear activation.
    
    Propagation rule:
        e_u^(k+1) = sum_{i in N_u} (1/sqrt(|N_u|*|N_i|)) * e_i^(k)
        e_i^(k+1) = sum_{u in N_i} (1/sqrt(|N_i|*|N_u|)) * e_u^(k)
    
    Final embedding:
        e_u = sum_{k=0}^{K} alpha_k * e_u^(k)  (layer combination)
    
    Hyperparameters:
        - embed_dim: Embedding dimension
        - n_layers: Number of GCN layers
        - n_epochs: Training epochs
        - lr: Learning rate
        - reg: L2 regularization
    """
    
    def __init__(self, train_df, embed_dim=64, n_layers=3, n_epochs=100, 
                 batch_size=1024, lr=0.001, reg=1e-4):
        import torch
        import torch.nn as nn
        import torch.optim as optim
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.train_df = train_df
        self.embed_dim = embed_dim
        self.n_layers = n_layers
        
        # Create mappings
        self.user_ids = train_df['userId'].unique()
        self.item_ids = train_df['movieId'].unique()
        self.user2idx = {uid: idx for idx, uid in enumerate(self.user_ids)}
        self.item2idx = {iid: idx for idx, iid in enumerate(self.item_ids)}
        self.idx2user = {idx: uid for uid, idx in self.user2idx.items()}
        self.idx2item = {idx: iid for iid, idx in self.item2idx.items()}
        
        self.num_users = len(self.user_ids)
        self.num_items = len(self.item_ids)
        
        # Build interaction data
        self.interactions = [
            (self.user2idx[row['userId']], self.item2idx[row['movieId']])
            for _, row in train_df.iterrows()
        ]
        self.positive_set = set(self.interactions)
        
        # Build normalized adjacency matrix
        self.norm_adj = self._build_norm_adj_matrix()
        
        # Initialize embeddings
        self.user_embedding = nn.Embedding(self.num_users, embed_dim).to(self.device)
        self.item_embedding = nn.Embedding(self.num_items, embed_dim).to(self.device)
        
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        
        # Train
        self._train(n_epochs, batch_size, lr, reg)
    
    def _build_norm_adj_matrix(self):
        """Build normalized adjacency matrix for bipartite graph."""
        import torch
        from scipy.sparse import coo_matrix, eye, diags
        
        # Create user-item adjacency (sparse)
        rows = [u for u, i in self.interactions]
        cols = [i + self.num_users for u, i in self.interactions]
        data = [1.0] * len(self.interactions)
        
        # Add reverse edges (item -> user)
        rows += [i + self.num_users for u, i in self.interactions]
        cols += [u for u, i in self.interactions]
        data += [1.0] * len(self.interactions)
        
        n = self.num_users + self.num_items
        adj = coo_matrix((data, (rows, cols)), shape=(n, n))
        
        # Compute D^(-1/2) * A * D^(-1/2)
        rowsum = np.array(adj.sum(axis=1)).flatten()
        d_inv_sqrt = np.power(rowsum, -0.5)
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
        d_mat_inv_sqrt = diags(d_inv_sqrt)
        
        norm_adj = d_mat_inv_sqrt.dot(adj).dot(d_mat_inv_sqrt)
        
        # Convert to torch sparse tensor
        norm_adj_coo = norm_adj.tocoo()
        indices = torch.LongTensor([norm_adj_coo.row, norm_adj_coo.col])
        values = torch.FloatTensor(norm_adj_coo.data)
        
        return torch.sparse_coo_tensor(indices, values, (n, n)).to(self.device)
    
    def _propagate(self):
        """Perform LightGCN propagation."""
        import torch
        
        # Concatenate user and item embeddings
        all_embeddings = torch.cat([
            self.user_embedding.weight,
            self.item_embedding.weight
        ], dim=0)
        
        embeddings_list = [all_embeddings]
        
        # Layer propagation
        for layer in range(self.n_layers):
            all_embeddings = torch.sparse.mm(self.norm_adj, all_embeddings)
            embeddings_list.append(all_embeddings)
        
        # Layer combination (mean)
        final_embeddings = torch.stack(embeddings_list, dim=0).mean(dim=0)
        
        user_emb = final_embeddings[:self.num_users]
        item_emb = final_embeddings[self.num_users:]
        
        return user_emb, item_emb
    
    def _train(self, n_epochs, batch_size, lr, reg):
        """Train using BPR loss."""
        import torch
        import torch.optim as optim
        
        optimizer = optim.Adam(
            [self.user_embedding.weight, self.item_embedding.weight],
            lr=lr, weight_decay=reg
        )
        
        n_interactions = len(self.interactions)
        
        for epoch in range(n_epochs):
            self.user_embedding.train()
            self.item_embedding.train()
            
            # Shuffle interactions
            np.random.shuffle(self.interactions)
            
            total_loss = 0.0
            n_batches = (n_interactions + batch_size - 1) // batch_size
            
            for batch_idx in range(n_batches):
                start = batch_idx * batch_size
                end = min(start + batch_size, n_interactions)
                
                batch_users = []
                batch_pos_items = []
                batch_neg_items = []
                
                for u, i in self.interactions[start:end]:
                    batch_users.append(u)
                    batch_pos_items.append(i)
                    
                    # Sample negative item
                    neg_i = np.random.randint(self.num_items)
                    while (u, neg_i) in self.positive_set:
                        neg_i = np.random.randint(self.num_items)
                    batch_neg_items.append(neg_i)
                
                users = torch.LongTensor(batch_users).to(self.device)
                pos_items = torch.LongTensor(batch_pos_items).to(self.device)
                neg_items = torch.LongTensor(batch_neg_items).to(self.device)
                
                optimizer.zero_grad()
                
                # Get propagated embeddings
                user_emb, item_emb = self._propagate()
                
                u_emb = user_emb[users]
                pos_emb = item_emb[pos_items]
                neg_emb = item_emb[neg_items]
                
                # BPR loss
                pos_scores = (u_emb * pos_emb).sum(dim=1)
                neg_scores = (u_emb * neg_emb).sum(dim=1)
                
                loss = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-10).mean()
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            if (epoch + 1) % 20 == 0:
                print(f"    LightGCN Epoch {epoch+1}/{n_epochs}, Loss: {total_loss/n_batches:.4f}")
        
        # Compute final embeddings
        self.user_embedding.eval()
        self.item_embedding.eval()
        with torch.no_grad():
            self.final_user_emb, self.final_item_emb = self._propagate()
    
    def predict_rating(self, user_id, item_id):
        """Predict score for user-item pair."""
        import torch
        
        if user_id not in self.user2idx or item_id not in self.item2idx:
            return None
        
        u_idx = self.user2idx[user_id]
        i_idx = self.item2idx[item_id]
        
        with torch.no_grad():
            score = (self.final_user_emb[u_idx] * self.final_item_emb[i_idx]).sum().item()
        
        return score
    
    def recommend(self, user_id, top_n=10):
        """Generate top-N recommendations."""
        import torch
        
        if user_id not in self.user2idx:
            return []
        
        u_idx = self.user2idx[user_id]
        
        with torch.no_grad():
            scores = torch.matmul(
                self.final_user_emb[u_idx].unsqueeze(0),
                self.final_item_emb.T
            ).squeeze().cpu().numpy()
        
        # Mask seen items
        seen_items = set(
            self.item2idx[row['movieId']]
            for _, row in self.train_df[self.train_df['userId'] == user_id].iterrows()
        )
        
        for idx in seen_items:
            scores[idx] = -np.inf
        
        top_idx = np.argsort(scores)[::-1][:top_n]
        return [self.idx2item[idx] for idx in top_idx]


class SimpleGraphCF:
    """
    Simple Graph-based Collaborative Filtering using Random Walk.
    
    This method uses personalized PageRank / random walk with restart
    on the user-item bipartite graph to find recommendations.
    
    Simpler than LightGCN but still captures graph structure.
    
    Hyperparameters:
        - alpha: Restart probability (teleport back to source)
        - n_iterations: Number of random walk iterations
    """
    
    def __init__(self, train_df, alpha=0.85, n_iterations=10):
        from scipy.sparse import csr_matrix, diags
        
        self.train_df = train_df
        self.alpha = alpha
        self.n_iterations = n_iterations
        
        # Create mappings
        self.user_ids = train_df['userId'].unique()
        self.item_ids = train_df['movieId'].unique()
        self.user2idx = {uid: idx for idx, uid in enumerate(self.user_ids)}
        self.item2idx = {iid: idx for idx, iid in enumerate(self.item_ids)}
        self.idx2user = {idx: uid for uid, idx in self.user2idx.items()}
        self.idx2item = {idx: iid for iid, idx in self.item2idx.items()}
        
        self.num_users = len(self.user_ids)
        self.num_items = len(self.item_ids)
        
        # Build user-item matrix
        rows = [self.user2idx[row['userId']] for _, row in train_df.iterrows()]
        cols = [self.item2idx[row['movieId']] for _, row in train_df.iterrows()]
        data = [1.0] * len(rows)
        
        self.R = csr_matrix((data, (rows, cols)), shape=(self.num_users, self.num_items))
        
        # Build transition matrix
        self._build_transition_matrix()
    
    def _build_transition_matrix(self):
        """Build row-normalized transition matrix."""
        from scipy.sparse import vstack, hstack, csr_matrix, diags
        
        # Normalize user->item transitions
        user_degrees = np.array(self.R.sum(axis=1)).flatten()
        user_degrees[user_degrees == 0] = 1
        D_u_inv = diags(1.0 / user_degrees)
        R_norm = D_u_inv.dot(self.R)
        
        # Normalize item->user transitions
        item_degrees = np.array(self.R.sum(axis=0)).flatten()
        item_degrees[item_degrees == 0] = 1
        D_i_inv = diags(1.0 / item_degrees)
        R_T_norm = D_i_inv.dot(self.R.T)
        
        # Build block transition matrix
        # [  0      R_norm  ]
        # [ R_T_norm   0    ]
        zero_uu = csr_matrix((self.num_users, self.num_users))
        zero_ii = csr_matrix((self.num_items, self.num_items))
        
        top = hstack([zero_uu, R_norm])
        bottom = hstack([R_T_norm, zero_ii])
        
        self.P = vstack([top, bottom]).tocsr()
    
    def _personalized_pagerank(self, start_idx, is_user=True):
        """Compute personalized PageRank from a starting node."""
        n = self.num_users + self.num_items
        
        # Initial distribution (start from the query node)
        p = np.zeros(n)
        if is_user:
            p[start_idx] = 1.0
        else:
            p[self.num_users + start_idx] = 1.0
        
        restart = p.copy()
        
        # Power iteration
        for _ in range(self.n_iterations):
            p = self.alpha * self.P.T.dot(p) + (1 - self.alpha) * restart
        
        return p
    
    def recommend(self, user_id, top_n=10):
        """Generate recommendations using personalized PageRank."""
        if user_id not in self.user2idx:
            return []
        
        u_idx = self.user2idx[user_id]
        
        # Run personalized PageRank from this user
        scores = self._personalized_pagerank(u_idx, is_user=True)
        
        # Extract item scores (second half of the vector)
        item_scores = scores[self.num_users:]
        
        # Mask seen items
        seen = set(
            self.item2idx[row['movieId']]
            for _, row in self.train_df[self.train_df['userId'] == user_id].iterrows()
        )
        
        for idx in seen:
            item_scores[idx] = -np.inf
        
        top_idx = np.argsort(item_scores)[::-1][:top_n]
        return [self.idx2item[idx] for idx in top_idx]
    
    def predict_rating(self, user_id, item_id):
        """Predict score for user-item pair."""
        if user_id not in self.user2idx or item_id not in self.item2idx:
            return None
        
        u_idx = self.user2idx[user_id]
        i_idx = self.item2idx[item_id]
        
        scores = self._personalized_pagerank(u_idx, is_user=True)
        return float(scores[self.num_users + i_idx])


class NGCF:
    """
    Neural Graph Collaborative Filtering.
    
    Reference: Wang et al. (2019) - "Neural Graph Collaborative Filtering"
    
    Unlike LightGCN, NGCF includes feature transformation and non-linear activation
    at each propagation layer.
    
    Propagation rule:
        e_u^(l+1) = LeakyReLU(W1 * e_u^(l) + sum_{i in N_u} (1/sqrt(|N_u||N_i|)) * 
                   (W1 * e_i^(l) + W2 * (e_i^(l) ⊙ e_u^(l))))
    
    Hyperparameters:
        - embed_dim: Embedding dimension
        - n_layers: Number of propagation layers
        - mess_dropout: Message dropout rate
    """
    
    def __init__(self, train_df, embed_dim=64, n_layers=3, n_epochs=100,
                 batch_size=1024, lr=0.0001, reg=1e-5, mess_dropout=0.1):
        import torch
        import torch.nn as nn
        import torch.optim as optim
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.train_df = train_df
        self.embed_dim = embed_dim
        self.n_layers = n_layers
        
        # Create mappings
        self.user_ids = train_df['userId'].unique()
        self.item_ids = train_df['movieId'].unique()
        self.user2idx = {uid: idx for idx, uid in enumerate(self.user_ids)}
        self.item2idx = {iid: idx for idx, iid in enumerate(self.item_ids)}
        self.idx2user = {idx: uid for uid, idx in self.user2idx.items()}
        self.idx2item = {idx: iid for iid, idx in self.item2idx.items()}
        
        self.num_users = len(self.user_ids)
        self.num_items = len(self.item_ids)
        
        # Build interaction data
        self.interactions = [
            (self.user2idx[row['userId']], self.item2idx[row['movieId']])
            for _, row in train_df.iterrows()
        ]
        self.positive_set = set(self.interactions)
        
        # Build normalized adjacency matrix
        self.norm_adj = self._build_norm_adj_matrix()
        
        # Initialize model components
        self.user_embedding = nn.Embedding(self.num_users, embed_dim).to(self.device)
        self.item_embedding = nn.Embedding(self.num_items, embed_dim).to(self.device)
        
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        
        # GC layers (W1 and W2 for each layer)
        self.gc_layers = nn.ModuleList()
        self.bi_layers = nn.ModuleList()
        
        for _ in range(n_layers):
            self.gc_layers.append(nn.Linear(embed_dim, embed_dim, bias=False).to(self.device))
            self.bi_layers.append(nn.Linear(embed_dim, embed_dim, bias=False).to(self.device))
        
        self.dropout = nn.Dropout(mess_dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)
        
        # Train
        self._train(n_epochs, batch_size, lr, reg)
    
    def _build_norm_adj_matrix(self):
        """Build normalized adjacency matrix."""
        import torch
        from scipy.sparse import coo_matrix, diags
        
        rows = [u for u, i in self.interactions]
        cols = [i + self.num_users for u, i in self.interactions]
        data = [1.0] * len(self.interactions)
        
        rows += [i + self.num_users for u, i in self.interactions]
        cols += [u for u, i in self.interactions]
        data += [1.0] * len(self.interactions)
        
        n = self.num_users + self.num_items
        adj = coo_matrix((data, (rows, cols)), shape=(n, n))
        
        rowsum = np.array(adj.sum(axis=1)).flatten()
        d_inv_sqrt = np.power(rowsum, -0.5)
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
        d_mat_inv_sqrt = diags(d_inv_sqrt)
        
        norm_adj = d_mat_inv_sqrt.dot(adj).dot(d_mat_inv_sqrt)
        norm_adj_coo = norm_adj.tocoo()
        
        indices = torch.LongTensor([norm_adj_coo.row, norm_adj_coo.col])
        values = torch.FloatTensor(norm_adj_coo.data)
        
        return torch.sparse_coo_tensor(indices, values, (n, n)).to(self.device)
    
    def _propagate(self, training=True):
        """Perform NGCF propagation with feature transformation."""
        import torch
        
        all_embeddings = torch.cat([
            self.user_embedding.weight,
            self.item_embedding.weight
        ], dim=0)
        
        embeddings_list = [all_embeddings]
        
        for layer_idx in range(self.n_layers):
            # Message passing
            side_embeddings = torch.sparse.mm(self.norm_adj, all_embeddings)
            
            # Self-connection
            sum_embeddings = self.gc_layers[layer_idx](all_embeddings + side_embeddings)
            
            # Bi-interaction (element-wise product)
            bi_embeddings = self.bi_layers[layer_idx](all_embeddings * side_embeddings)
            
            all_embeddings = self.leaky_relu(sum_embeddings + bi_embeddings)
            
            if training:
                all_embeddings = self.dropout(all_embeddings)
            
            # Normalize
            all_embeddings = torch.nn.functional.normalize(all_embeddings, p=2, dim=1)
            embeddings_list.append(all_embeddings)
        
        # Concatenate all layers
        final_embeddings = torch.cat(embeddings_list, dim=1)
        
        user_emb = final_embeddings[:self.num_users]
        item_emb = final_embeddings[self.num_users:]
        
        return user_emb, item_emb
    
    def _train(self, n_epochs, batch_size, lr, reg):
        """Train using BPR loss."""
        import torch
        import torch.optim as optim
        
        all_params = list(self.user_embedding.parameters()) + \
                     list(self.item_embedding.parameters()) + \
                     list(self.gc_layers.parameters()) + \
                     list(self.bi_layers.parameters())
        
        optimizer = optim.Adam(all_params, lr=lr, weight_decay=reg)
        
        n_interactions = len(self.interactions)
        
        for epoch in range(n_epochs):
            np.random.shuffle(self.interactions)
            
            total_loss = 0.0
            n_batches = (n_interactions + batch_size - 1) // batch_size
            
            for batch_idx in range(n_batches):
                start = batch_idx * batch_size
                end = min(start + batch_size, n_interactions)
                
                batch_users = []
                batch_pos_items = []
                batch_neg_items = []
                
                for u, i in self.interactions[start:end]:
                    batch_users.append(u)
                    batch_pos_items.append(i)
                    
                    neg_i = np.random.randint(self.num_items)
                    while (u, neg_i) in self.positive_set:
                        neg_i = np.random.randint(self.num_items)
                    batch_neg_items.append(neg_i)
                
                users = torch.LongTensor(batch_users).to(self.device)
                pos_items = torch.LongTensor(batch_pos_items).to(self.device)
                neg_items = torch.LongTensor(batch_neg_items).to(self.device)
                
                optimizer.zero_grad()
                
                user_emb, item_emb = self._propagate(training=True)
                
                u_emb = user_emb[users]
                pos_emb = item_emb[pos_items]
                neg_emb = item_emb[neg_items]
                
                pos_scores = (u_emb * pos_emb).sum(dim=1)
                neg_scores = (u_emb * neg_emb).sum(dim=1)
                
                loss = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-10).mean()
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            if (epoch + 1) % 20 == 0:
                print(f"    NGCF Epoch {epoch+1}/{n_epochs}, Loss: {total_loss/n_batches:.4f}")
        
        # Compute final embeddings
        with torch.no_grad():
            self.final_user_emb, self.final_item_emb = self._propagate(training=False)
    
    def predict_rating(self, user_id, item_id):
        """Predict score for user-item pair."""
        import torch
        
        if user_id not in self.user2idx or item_id not in self.item2idx:
            return None
        
        u_idx = self.user2idx[user_id]
        i_idx = self.item2idx[item_id]
        
        with torch.no_grad():
            score = (self.final_user_emb[u_idx] * self.final_item_emb[i_idx]).sum().item()
        
        return score
    
    def recommend(self, user_id, top_n=10):
        """Generate top-N recommendations."""
        import torch
        
        if user_id not in self.user2idx:
            return []
        
        u_idx = self.user2idx[user_id]
        
        with torch.no_grad():
            scores = torch.matmul(
                self.final_user_emb[u_idx].unsqueeze(0),
                self.final_item_emb.T
            ).squeeze().cpu().numpy()
        
        seen_items = set(
            self.item2idx[row['movieId']]
            for _, row in self.train_df[self.train_df['userId'] == user_id].iterrows()
        )
        
        for idx in seen_items:
            scores[idx] = -np.inf
        
        top_idx = np.argsort(scores)[::-1][:top_n]
        return [self.idx2item[idx] for idx in top_idx]


# =============================================================================
# SECTION 17: MAIN EXECUTION
# =============================================================================

def save_pipeline_results(results, rmse_results, best_params, filename='pipeline_results.json'):
    """Save pipeline results to JSON and CSV files."""
    import json
    from datetime import datetime
    
    output = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'ranking_results': results,
        'rmse_results': rmse_results,
        'best_params': best_params
    }
    
    try:
        with open(filename, 'w') as f:
            json.dump(output, f, indent=2, default=str)
        print(f"\nResults saved to: {filename}")
    except Exception as e:
        print(f"\nWarning: Could not save results: {e}")
    
    # Also save as CSV
    csv_filename = filename.replace('.json', '.csv')
    try:
        rows = []
        for split_name, split_results in results.items():
            for model_name, metrics in split_results.items():
                row = {
                    'split': split_name,
                    'model': model_name,
                    'precision': metrics.get('precision', ''),
                    'recall': metrics.get('recall', ''),
                    'ndcg': metrics.get('ndcg', ''),
                    'hit_rate': metrics.get('hit_rate', ''),
                    'mrr': metrics.get('mrr', ''),
                    'rmse': metrics.get('rmse', '')
                }
                rows.append(row)
        
        if rows:
            results_df = pd.DataFrame(rows)
            results_df.to_csv(csv_filename, index=False)
            print(f"Results also saved to: {csv_filename}")
    except Exception as e:
        print(f"Warning: Could not save CSV: {e}")


def load_pipeline_results(filename='pipeline_results.json'):
    """Load previously saved pipeline results."""
    import json
    
    try:
        with open(filename, 'r') as f:
            data = json.load(f)
        
        print(f"Loaded results from: {filename}")
        print(f"Timestamp: {data.get('timestamp', 'Unknown')}")
        
        return data
    except FileNotFoundError:
        print(f"Error: File '{filename}' not found.")
        return None
    except Exception as e:
        print(f"Error loading results: {e}")
        return None


def display_saved_results(filename='pipeline_results.json'):
    """Load and display previously saved pipeline results."""
    data = load_pipeline_results(filename)
    
    if data is None:
        return None
    
    results = data.get('ranking_results', {})
    
    print("\n" + "=" * 70)
    print("SAVED PIPELINE RESULTS")
    print("=" * 70)
    
    for split_name, split_results in results.items():
        print(f"\n--- {split_name.upper()} SPLIT ---")
        print(f"{'Model':<20} {'Precision':>10} {'Recall':>10} {'NDCG':>10} {'Hit Rate':>10} {'MRR':>10}")
        print("-" * 70)
        
        # Sort by NDCG
        sorted_models = sorted(split_results.items(), 
                               key=lambda x: x[1].get('ndcg', 0), reverse=True)
        
        for model_name, metrics in sorted_models:
            print(f"{model_name:<20} {metrics.get('precision', 0):>10.4f} "
                  f"{metrics.get('recall', 0):>10.4f} {metrics.get('ndcg', 0):>10.4f} "
                  f"{metrics.get('hit_rate', 0):>10.4f} {metrics.get('mrr', 0):>10.4f}")
        
        print("-" * 70)
    
    return data


# =============================================================================
# SECTION 17B: STATISTICAL TESTING
# =============================================================================

def compute_per_user_metrics(test_df, recommend_func, k=10, threshold=4):
    """
    Compute metrics for EACH USER individually.
    REQUIRED for proper statistical testing (paired tests).
    
    Args:
        test_df: Test DataFrame with userId, movieId, rating columns
        recommend_func: Function(user_id, k) -> list of recommended items
        k: Number of recommendations
        threshold: Minimum rating to count as "relevant" (default=4)
    
    Returns:
        DataFrame with one row per user containing their metrics
    """
    user_metrics = []
    
    # Get relevant items per user
    if threshold is not None:
        relevant_df = test_df[test_df['rating'] >= threshold]
    else:
        relevant_df = test_df
    
    user_relevant = relevant_df.groupby('userId')['movieId'].apply(set).to_dict()
    
    for user_id in test_df['userId'].unique():
        relevant_items = user_relevant.get(user_id, set())
        
        if len(relevant_items) == 0:
            continue
        
        try:
            recs = recommend_func(user_id, k)
        except:
            recs = []
        
        if not recs:
            user_metrics.append({
                'userId': user_id, 'precision': 0.0, 'recall': 0.0,
                'ndcg': 0.0, 'hit_rate': 0.0, 'mrr': 0.0
            })
            continue
        
        recs_set = set(recs[:k])
        hits = recs_set & relevant_items
        
        precision = len(hits) / k
        recall = len(hits) / len(relevant_items)
        hit_rate = 1.0 if hits else 0.0
        
        # MRR
        mrr = 0.0
        for i, item in enumerate(recs[:k]):
            if item in relevant_items:
                mrr = 1.0 / (i + 1)
                break
        
        # NDCG
        dcg = sum(1.0 / np.log2(i + 2) for i, item in enumerate(recs[:k]) if item in relevant_items)
        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant_items), k)))
        ndcg = dcg / idcg if idcg > 0 else 0.0
        
        user_metrics.append({
            'userId': user_id, 'precision': precision, 'recall': recall,
            'ndcg': ndcg, 'hit_rate': hit_rate, 'mrr': mrr
        })
    
    return pd.DataFrame(user_metrics)


def paired_wilcoxon_test(metrics1, metrics2, metric='ndcg'):
    """Paired Wilcoxon signed-rank test between two models."""
    from scipy import stats
    
    merged = metrics1[['userId', metric]].merge(
        metrics2[['userId', metric]], on='userId', suffixes=('_1', '_2')
    )
    
    if len(merged) < 10:
        return None, None, None
    
    x = merged[f'{metric}_1'].values
    y = merged[f'{metric}_2'].values
    
    try:
        stat, p_value = stats.wilcoxon(x, y, alternative='two-sided')
    except ValueError:
        return None, None, None
    
    # Effect size (rank-biserial correlation)
    n = len(x)
    effect_size = 1 - (2 * stat) / (n * (n + 1))
    
    return stat, p_value, effect_size


def holm_bonferroni_correction(p_values):
    """Apply Holm-Bonferroni correction for multiple comparisons."""
    n = len(p_values)
    sorted_indices = np.argsort(p_values)
    corrected = np.zeros(n)
    
    for i, idx in enumerate(sorted_indices):
        corrected[idx] = min(1.0, p_values[idx] * (n - i))
    
    for i in range(1, n):
        idx = sorted_indices[i]
        prev_idx = sorted_indices[i - 1]
        corrected[idx] = max(corrected[idx], corrected[prev_idx])
    
    return corrected


def run_statistical_significance_tests(per_user_metrics_dict, baseline_model=None):
    """
    Run statistical significance tests between all model pairs.
    
    Args:
        per_user_metrics_dict: Dict of {model_name: per_user_metrics_df}
        baseline_model: If specified, only compare other models to this baseline
    
    Returns:
        List of comparison dictionaries with test results
    """
    from itertools import combinations
    
    model_names = list(per_user_metrics_dict.keys())
    
    if baseline_model and baseline_model in model_names:
        pairs = [(baseline_model, name) for name in model_names if name != baseline_model]
    else:
        pairs = list(combinations(model_names, 2))
    
    comparisons = []
    
    for model1, model2 in pairs:
        if model1 not in per_user_metrics_dict or model2 not in per_user_metrics_dict:
            continue
        
        metrics1 = per_user_metrics_dict[model1]
        metrics2 = per_user_metrics_dict[model2]
        
        stat, p_val, effect = paired_wilcoxon_test(metrics1, metrics2, metric='ndcg')
        
        if p_val is not None:
            comparisons.append({
                'model1': model1,
                'model2': model2,
                'mean_diff': metrics1['ndcg'].mean() - metrics2['ndcg'].mean(),
                'model1_ndcg': metrics1['ndcg'].mean(),
                'model2_ndcg': metrics2['ndcg'].mean(),
                'statistic': stat,
                'p_value': p_val,
                'effect_size': effect,
                'n_users': len(metrics1.merge(metrics2[['userId']], on='userId'))
            })
    
    # Apply Holm-Bonferroni correction
    if comparisons:
        p_values = [c['p_value'] for c in comparisons]
        corrected = holm_bonferroni_correction(p_values)
        for i, c in enumerate(comparisons):
            c['p_corrected'] = corrected[i]
    
    return comparisons


def display_statistical_results(comparisons):
    """Display statistical test results in a formatted table."""
    if not comparisons:
        print("No statistical comparisons available.")
        return
    
    print("\n" + "=" * 90)
    print("STATISTICAL SIGNIFICANCE TESTS (Wilcoxon signed-rank, Holm-Bonferroni corrected)")
    print("=" * 90)
    print(f"{'Comparison':<35} {'Δ NDCG':>10} {'p-value':>10} {'p-corr':>10} {'Effect':>10} {'Sig':>6}")
    print("-" * 90)
    
    for c in comparisons:
        comparison = f"{c['model1']} vs {c['model2']}"
        sig = "***" if c['p_corrected'] < 0.001 else "**" if c['p_corrected'] < 0.01 else "*" if c['p_corrected'] < 0.05 else ""
        print(f"{comparison:<35} {c['mean_diff']:>10.4f} {c['p_value']:>10.4f} "
              f"{c['p_corrected']:>10.4f} {c['effect_size']:>10.3f} {sig:>6}")
    
    print("-" * 90)
    print("Significance: *** p<0.001, ** p<0.01, * p<0.05")


def get_default_hyperparameters():
    """
    Get default hyperparameters for all models.
    Use these as starting points or customize as needed.
    
    Returns:
        Dict of {model_name: {param: value}}
    """
    return {
        'SVD': {'n_factors': 100, 'n_epochs': 20, 'lr': 0.005, 'reg': 0.02},
        'EASE': {'reg': 500},
        'UserBasedCF': {'k': 50},
        'ItemBasedCF': {'k': 50},
        'BPR': {'n_factors': 64, 'n_epochs': 100, 'lr': 0.01, 'reg': 0.01},
        'AutoRec': {'hidden_dim': 256, 'n_epochs': 100, 'lr': 0.001, 'reg': 0.001},
        'NCF': {'embed_dim': 32, 'n_epochs': 50, 'lr': 0.001},
        'Item2Vec': {'embed_dim': 64, 'window': 5, 'min_count': 1},
        'LightGCN': {'embed_dim': 64, 'n_layers': 3, 'n_epochs': 100, 'lr': 0.001, 'reg': 1e-4},
        'NGCF': {'embed_dim': 64, 'n_layers': 3, 'n_epochs': 100, 'lr': 0.0001, 'reg': 1e-5},
        'SimpleGraphCF': {'alpha': 0.85, 'n_iterations': 10},
        'LightFM': {'n_components': 64, 'epochs': 30, 'learning_rate': 0.05},
        'Hybrid': {'alpha': 0.5},
        'ContentBased': {'top_n_similar': 100}
    }


def generate_latex_results_table(results, split_name='temporal', caption="Model Comparison", label="tab:results"):
    """Generate LaTeX table from results."""
    if split_name not in results:
        return ""
    
    split_results = results[split_name]
    
    latex = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Model & Prec@10 & Rec@10 & NDCG@10 & HR@10 & MRR@10 \\\\",
        "\\midrule"
    ]
    
    sorted_models = sorted(split_results.items(), key=lambda x: x[1].get('ndcg', 0), reverse=True)
    
    for name, metrics in sorted_models:
        row = f"{name} & {metrics.get('precision', 0):.4f} & {metrics.get('recall', 0):.4f} & "
        row += f"{metrics.get('ndcg', 0):.4f} & {metrics.get('hit_rate', 0):.4f} & {metrics.get('mrr', 0):.4f} \\\\"
        latex.append(row)
    
    latex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return '\n'.join(latex)


def generate_latex_significance_table(comparisons, caption="Statistical Significance", label="tab:significance"):
    """Generate LaTeX table for significance tests."""
    if not comparisons:
        return ""
    
    latex = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\small",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Comparison & $\\Delta$NDCG & p-value & p-corr & Effect & Sig \\\\",
        "\\midrule"
    ]
    
    for c in comparisons:
        sig = "***" if c['p_corrected'] < 0.001 else "**" if c['p_corrected'] < 0.01 else "*" if c['p_corrected'] < 0.05 else ""
        row = f"{c['model1']} vs {c['model2']} & {c['mean_diff']:.4f} & {c['p_value']:.4f} & "
        row += f"{c['p_corrected']:.4f} & {c['effect_size']:.3f} & {sig} \\\\"
        latex.append(row)
    
    latex.extend([
        "\\bottomrule",
        "\\multicolumn{6}{l}{\\footnotesize *** p<0.001, ** p<0.01, * p<0.05} \\\\",
        "\\end{tabular}",
        "\\end{table}"
    ])
    return '\n'.join(latex)


def run_full_pipeline(base_path='./ml-latest-small/', split_strategy='all', 
                      tune_hyperparameters=True, use_early_stopping=True, patience=5,
                      pre_tuned_params=None, run_statistical_tests=True, k=10, threshold=4):
    """
    Run the complete recommender system pipeline.
    
    Args:
        base_path: Path to MovieLens data
        split_strategy: 'temporal', 'random_same', 'random_all', or 'all'
        tune_hyperparameters: Whether to tune hyperparameters using validation set
        use_early_stopping: Whether to use early stopping for neural models
        patience: Early stopping patience (epochs without improvement)
        pre_tuned_params: Dict of {model_name: {param: value}} to skip tuning
                         If provided and tune_hyperparameters=False, uses these params
        run_statistical_tests: Whether to run statistical significance tests
        k: Top-k for evaluation (default=10)
        threshold: Relevance threshold for metrics (default=4)
    
    Example with pre-tuned params:
        params = {
            'SVD': {'n_factors': 100, 'n_epochs': 20, 'lr': 0.005, 'reg': 0.02},
            'EASE': {'reg': 500},
            'UserBasedCF': {'k': 50},
            'ItemBasedCF': {'k': 50},
            'BPR': {'n_factors': 64, 'n_epochs': 100, 'lr': 0.01, 'reg': 0.01},
            'AutoRec': {'hidden_dim': 256, 'n_epochs': 100, 'lr': 0.001},
            'NCF': {'embed_dim': 32, 'n_epochs': 50},
            'Item2Vec': {'embed_dim': 64},
            'LightGCN': {'embed_dim': 64, 'n_layers': 3, 'n_epochs': 100, 'lr': 0.001},
            'NGCF': {'embed_dim': 64, 'n_layers': 3, 'n_epochs': 100, 'lr': 0.0001},
            'SimpleGraphCF': {'alpha': 0.85, 'n_iterations': 10},
            'Hybrid': {'alpha': 0.5}
        }
        results = run_full_pipeline(
            tune_hyperparameters=False,
            pre_tuned_params=params
        )
    """
    print("=" * 70)
    print("MOVIELENS RECOMMENDER SYSTEM - CORRECTED VERSION")
    print("=" * 70)
    
    # 1. Load data
    print("\n[1] Loading data...")
    movies, ratings, tags, links = load_movielens_data(base_path)
    print(f"Loaded {len(ratings)} ratings, {len(movies)} movies, {ratings['userId'].nunique()} users")
    
    # 2. Validate timestamps
    print("\n[2] Validating timestamps...")
    report, ratings = validate_timestamps(ratings)
    
    # 3. Filter users (for temporal split)
    print("\n[3] Filtering users for temporal split...")
    filtered_ratings = filter_users(
        ratings,
        max_zero_gap_ratio=0.2,
        max_burst_events=100,
        min_interactions=9
    )
    
    # 4. Create all three splits
    print("\n[4] Creating data splits...")
    
    # 4a. Temporal split (filtered users, temporal order)
    print("\n--- Strategy 1: Temporal Split (Filtered Users) ---")
    train_temporal, val_temporal, test_temporal = temporal_split(
        filtered_ratings,
        train_ratio=0.7,
        val_ratio=0.2,
        test_ratio=0.1
    )
    
    # 4b. Random split with same users as temporal
    print("\n--- Strategy 2: Random Split (Same Filtered Users) ---")
    train_random_same, val_random_same, test_random_same = random_split_same_users(
        ratings,
        train_temporal,  # Use temporal train to identify users
        train_ratio=0.7,
        val_ratio=0.2,
        test_ratio=0.1
    )
    
    # 4c. Random split with all users
    print("\n--- Strategy 3: Random Split (All Users) ---")
    train_random_all, val_random_all, test_random_all = random_split_all_users(
        ratings,
        train_ratio=0.7,
        val_ratio=0.2,
        test_ratio=0.1,
        min_total_interactions=9
    )
    
    # Summary of splits
    print("\n" + "=" * 70)
    print("SPLIT SUMMARY")
    print("=" * 70)
    print(f"{'Split':<25} {'Users':<10} {'Train':<12} {'Val':<12} {'Test':<12}")
    print("-" * 70)
    print(f"{'Temporal (filtered)':<25} {train_temporal['userId'].nunique():<10} {len(train_temporal):<12} {len(val_temporal):<12} {len(test_temporal):<12}")
    print(f"{'Random (same users)':<25} {train_random_same['userId'].nunique():<10} {len(train_random_same):<12} {len(val_random_same):<12} {len(test_random_same):<12}")
    print(f"{'Random (all users)':<25} {train_random_all['userId'].nunique():<10} {len(train_random_all):<12} {len(val_random_all):<12} {len(test_random_all):<12}")
    print("=" * 70)
    
    # 5. Prepare features
    print("\n[5] Preparing features...")
    item_features, item_features_norm, genre_cols = prepare_genre_features(movies)
    tfidf_features = prepare_tfidf_features(movies, genre_cols)
    
    # Store results for each split strategy
    all_results = {
        'temporal': {},
        'random_same': {},
        'random_all': {}
    }
    
    # Store RMSE results separately
    all_rmse_results = {
        'temporal': {},
        'random_same': {},
        'random_all': {}
    }
    
    # Store best hyperparameters
    all_best_params = {
        'temporal': {},
        'random_same': {},
        'random_all': {}
    }
    
    # Define which splits to run
    if split_strategy == 'all':
        splits_to_run = [
            ('temporal', train_temporal, val_temporal, test_temporal),
            ('random_same', train_random_same, val_random_same, test_random_same),
            ('random_all', train_random_all, val_random_all, test_random_all)
        ]
    elif split_strategy == 'temporal':
        splits_to_run = [('temporal', train_temporal, val_temporal, test_temporal)]
    elif split_strategy == 'random_same':
        splits_to_run = [('random_same', train_random_same, val_random_same, test_random_same)]
    elif split_strategy == 'random_all':
        splits_to_run = [('random_all', train_random_all, val_random_all, test_random_all)]
    else:
        raise ValueError(f"Unknown split_strategy: {split_strategy}")
    
    # Run evaluation for each split
    for split_name, train_df, val_df, test_df in splits_to_run:
        print("\n" + "=" * 70)
        print(f"EVALUATING ON {split_name.upper()} SPLIT")
        print(f"Users: {train_df['userId'].nunique()}, Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        print("=" * 70)
        
        results = {}
        rmse_results = {}
        best_params = {}
        
        # =====================================================================
        # BENCHMARK MODELS (Non-Personalized) - No tuning needed
        # =====================================================================
        print("\n[6] Running benchmark models (no tuning needed)...")
        
        # Most-Watched
        print("  (1/4) Most-Watched...")
        most_watched_recs = most_watched_benchmark(train_df)
        results['Most-Watched'] = evaluate_nonpersonalized(test_df, most_watched_recs, k=10)
        
        # Top-Rated
        print("  (2/4) Top-Rated...")
        top_rated_recs = top_rated_benchmark(train_df)
        results['Top-Rated'] = evaluate_nonpersonalized(test_df, top_rated_recs, k=10)
        
        # Weighted Top-Rated
        print("  (3/4) Weighted Top-Rated...")
        weighted_recs = weighted_top_rated_benchmark(train_df)
        results['Weighted Top-Rated'] = evaluate_nonpersonalized(test_df, weighted_recs, k=10)
        
        # Random
        print("  (4/4) Random...")
        random_recs = random_benchmark(train_df)
        results['Random'] = evaluate_nonpersonalized(test_df, random_recs, k=10)
        
        # =====================================================================
        # RATING PREDICTION BASELINES
        # =====================================================================
        print("\n[7] Rating prediction baselines...")
        
        global_baseline = global_mean_baseline(train_df, test_df)
        rmse_results['Global Mean'] = global_baseline
        print(f"  Global Mean - RMSE: {global_baseline['rmse']:.4f}, MAE: {global_baseline['mae']:.4f}")
        
        user_baseline = user_mean_baseline(train_df, test_df)
        rmse_results['User Mean'] = user_baseline
        print(f"  User Mean   - RMSE: {user_baseline['rmse']:.4f}, MAE: {user_baseline['mae']:.4f}")
        
        item_baseline = item_mean_baseline(train_df, test_df)
        rmse_results['Item Mean'] = item_baseline
        print(f"  Item Mean   - RMSE: {item_baseline['rmse']:.4f}, MAE: {item_baseline['mae']:.4f}")
        
        # =====================================================================
        # PERSONALIZED MODELS - With or without tuning
        # =====================================================================
        if tune_hyperparameters:
            print("\n[8] Tuning and evaluating personalized models...")
            
            # Tune all models using validation set
            tuned_models = tune_all_models(
                train_df, val_df, item_features_norm,
                use_early_stopping=use_early_stopping,
                patience=patience,
                verbose=True
            )
            
            # Evaluate tuned models on TEST set
            print("\n[9] Evaluating tuned models on TEST set...")
            
            for model_name, (model, params, val_score) in tuned_models.items():
                print(f"  Evaluating {model_name}...")
                try:
                    test_metrics = evaluate_personalized(test_df, model.recommend, k=10)
                    results[model_name] = test_metrics
                    best_params[model_name] = params
                    
                    # RMSE for applicable models
                    if hasattr(model, 'predict_rating'):
                        rmse_result = evaluate_rating_prediction(test_df, model.predict_rating)
                        rmse_results[model_name] = rmse_result
                        results[model_name]['rmse'] = rmse_result['rmse']
                        
                except Exception as e:
                    print(f"    Failed: {e}")
            
            # Add Hybrid model (needs SVD to be tuned first)
            if 'SVD' in tuned_models:
                print("  Tuning and evaluating Hybrid...")
                try:
                    svd_model = tuned_models['SVD'][0]
                    best_alpha = 0.5
                    best_hybrid_score = -1
                    
                    for alpha in [0.3, 0.5, 0.7, 0.9]:
                        hybrid = HybridRecommender(train_df, item_features_norm, svd_model, alpha=alpha)
                        val_metrics = evaluate_personalized(val_df, hybrid.recommend, k=10)
                        if val_metrics['ndcg'] > best_hybrid_score:
                            best_hybrid_score = val_metrics['ndcg']
                            best_alpha = alpha
                    
                    # Final evaluation with best alpha
                    best_hybrid = HybridRecommender(train_df, item_features_norm, svd_model, alpha=best_alpha)
                    results['Hybrid'] = evaluate_personalized(test_df, best_hybrid.recommend, k=10)
                    best_params['Hybrid'] = {'alpha': best_alpha}
                    print(f"    Best alpha: {best_alpha}, val_ndcg={best_hybrid_score:.4f}")
                except Exception as e:
                    print(f"    Failed: {e}")
        
        else:
            # No tuning - use pre_tuned_params if provided, otherwise default hyperparameters
            if pre_tuned_params:
                print("\n[8] Running personalized models with PRE-TUNED hyperparameters...")
                params = pre_tuned_params
            else:
                print("\n[8] Running personalized models with DEFAULT hyperparameters...")
                params = get_default_hyperparameters()
            
            # Store trained models for statistical testing
            trained_models = {}
            
            # Helper to get params for a model
            def get_params(model_name, default_params):
                if model_name in params:
                    return {**default_params, **params[model_name]}
                return default_params
            
            # (1) Content-Based
            print("  (1/17) Content-Based...")
            try:
                p = get_params('ContentBased', {})
                cb_model = ContentBasedRecommender(train_df, item_features_norm)
                results['Content-Based'] = evaluate_personalized(test_df, cb_model.recommend, k=k)
                trained_models['Content-Based'] = cb_model
                best_params['Content-Based'] = p
            except Exception as e:
                print(f"         Failed: {e}")
            
            # (2) User-Based CF
            print("  (2/17) User-Based CF...")
            try:
                p = get_params('UserBasedCF', {'k': 50})
                ubcf_model = UserBasedCF(train_df, k_neighbors=p.get('k', 50))
                results['User-Based CF'] = evaluate_personalized(test_df, ubcf_model.recommend, k=k)
                ubcf_rmse = evaluate_rating_prediction(test_df, ubcf_model.predict_rating)
                rmse_results['User-Based CF'] = ubcf_rmse
                trained_models['User-Based CF'] = ubcf_model
                best_params['User-Based CF'] = p
            except Exception as e:
                print(f"         Failed: {e}")
            
            # (3) Item-Based CF
            print("  (3/17) Item-Based CF...")
            try:
                p = get_params('ItemBasedCF', {'k': 50})
                ibcf_model = ItemBasedCF(train_df, k_neighbors=p.get('k', 50))
                results['Item-Based CF'] = evaluate_personalized(test_df, ibcf_model.recommend, k=k)
                ibcf_rmse = evaluate_rating_prediction(test_df, ibcf_model.predict_rating)
                rmse_results['Item-Based CF'] = ibcf_rmse
                trained_models['Item-Based CF'] = ibcf_model
                best_params['Item-Based CF'] = p
            except Exception as e:
                print(f"         Failed: {e}")
            
            # (4) SVD
            print("  (4/17) SVD...")
            try:
                p = get_params('SVD', {'n_factors': 100, 'n_epochs': 20, 'lr': 0.005, 'reg': 0.02})
                svd_model = SVDRecommender(train_df, n_factors=p.get('n_factors', 100), 
                                           n_epochs=p.get('n_epochs', 20), lr=p.get('lr', 0.005),
                                           reg=p.get('reg', 0.02))
                results['SVD'] = evaluate_personalized(test_df, svd_model.recommend, k=k)
                svd_rmse = evaluate_rating_prediction(test_df, svd_model.predict_rating)
                rmse_results['SVD'] = svd_rmse
                results['SVD']['rmse'] = svd_rmse['rmse']
                trained_models['SVD'] = svd_model
                best_params['SVD'] = p
            except Exception as e:
                print(f"         Failed: {e}")
            
            # (5) EASE
            print("  (5/17) EASE...")
            try:
                p = get_params('EASE', {'reg': 500})
                ease_model = EASE(train_df, reg=p.get('reg', 500))
                results['EASE'] = evaluate_personalized(test_df, ease_model.recommend, k=k)
                trained_models['EASE'] = ease_model
                best_params['EASE'] = p
            except Exception as e:
                print(f"         Failed: {e}")
            
            # (6) BPR
            print("  (6/17) BPR...")
            try:
                p = get_params('BPR', {'n_factors': 64, 'n_epochs': 100, 'lr': 0.01, 'reg': 0.01})
                bpr_model = BPR(train_df, n_factors=p.get('n_factors', 64), 
                               n_epochs=p.get('n_epochs', 100), lr=p.get('lr', 0.01),
                               reg=p.get('reg', 0.01))
                results['BPR'] = evaluate_personalized(test_df, bpr_model.recommend, k=k)
                trained_models['BPR'] = bpr_model
                best_params['BPR'] = p
            except Exception as e:
                print(f"         Failed: {e}")
            
            # (7) AutoRec
            print("  (7/17) AutoRec...")
            try:
                p = get_params('AutoRec', {'hidden_dim': 256, 'n_epochs': 100, 'lr': 0.001})
                autorec_model = AutoRec(train_df, hidden_dim=p.get('hidden_dim', 256), 
                                        n_epochs=p.get('n_epochs', 100), lr=p.get('lr', 0.001))
                results['AutoRec'] = evaluate_personalized(test_df, autorec_model.recommend, k=k)
                autorec_rmse = evaluate_rating_prediction(test_df, autorec_model.predict_rating)
                rmse_results['AutoRec'] = autorec_rmse
                results['AutoRec']['rmse'] = autorec_rmse['rmse']
                trained_models['AutoRec'] = autorec_model
                best_params['AutoRec'] = p
            except Exception as e:
                print(f"         Failed: {e}")
            
            # (8) NCF
            print("  (8/17) NCF...")
            try:
                p = get_params('NCF', {'embed_dim': 32, 'n_epochs': 50})
                ncf_model = NCF(train_df, embed_dim=p.get('embed_dim', 32), 
                               n_epochs=p.get('n_epochs', 50))
                results['NCF'] = evaluate_personalized(test_df, ncf_model.recommend, k=k)
                trained_models['NCF'] = ncf_model
                best_params['NCF'] = p
            except Exception as e:
                print(f"         Failed: {e}")
            
            # (9) Item2Vec
            print("  (9/17) Item2Vec...")
            try:
                p = get_params('Item2Vec', {'embed_dim': 64})
                item2vec_model = Item2Vec(train_df, embed_dim=p.get('embed_dim', 64))
                results['Item2Vec'] = evaluate_personalized(test_df, item2vec_model.recommend, k=k)
                trained_models['Item2Vec'] = item2vec_model
                best_params['Item2Vec'] = p
            except Exception as e:
                print(f"         Failed: {e}")
            
            # (10) LightGCN (Graph Neural Network)
            print("  (10/17) LightGCN...")
            try:
                p = get_params('LightGCN', {'embed_dim': 64, 'n_layers': 3, 'n_epochs': 100, 'lr': 0.001})
                lightgcn_model = LightGCN(train_df, embed_dim=p.get('embed_dim', 64), 
                                          n_layers=p.get('n_layers', 3), n_epochs=p.get('n_epochs', 100),
                                          lr=p.get('lr', 0.001))
                results['LightGCN'] = evaluate_personalized(test_df, lightgcn_model.recommend, k=k)
                trained_models['LightGCN'] = lightgcn_model
                best_params['LightGCN'] = p
            except Exception as e:
                print(f"         Failed: {e}")
            
            # (11) NGCF (Neural Graph CF)
            print("  (11/17) NGCF...")
            try:
                p = get_params('NGCF', {'embed_dim': 64, 'n_layers': 3, 'n_epochs': 100, 'lr': 0.0001})
                ngcf_model = NGCF(train_df, embed_dim=p.get('embed_dim', 64), 
                                  n_layers=p.get('n_layers', 3), n_epochs=p.get('n_epochs', 100),
                                  lr=p.get('lr', 0.0001))
                results['NGCF'] = evaluate_personalized(test_df, ngcf_model.recommend, k=k)
                trained_models['NGCF'] = ngcf_model
                best_params['NGCF'] = p
            except Exception as e:
                print(f"         Failed: {e}")
            
            # (12) SimpleGraphCF (Random Walk)
            print("  (12/17) SimpleGraphCF...")
            try:
                p = get_params('SimpleGraphCF', {'alpha': 0.85, 'n_iterations': 10})
                graph_cf_model = SimpleGraphCF(train_df, alpha=p.get('alpha', 0.85), 
                                               n_iterations=p.get('n_iterations', 10))
                results['SimpleGraphCF'] = evaluate_personalized(test_df, graph_cf_model.recommend, k=k)
                trained_models['SimpleGraphCF'] = graph_cf_model
                best_params['SimpleGraphCF'] = p
            except Exception as e:
                print(f"         Failed: {e}")
            
            # (13) LightFM (if available)
            print("  (13/17) LightFM...")
            try:
                p = get_params('LightFM', {'n_components': 64, 'epochs': 30})
                lightfm_model = LightFMRecommender(train_df, n_components=p.get('n_components', 64), 
                                                   epochs=p.get('epochs', 30))
                results['LightFM'] = evaluate_personalized(test_df, lightfm_model.recommend, k=k)
                trained_models['LightFM'] = lightfm_model
                best_params['LightFM'] = p
            except Exception as e:
                print(f"         Failed: {e}")
            
            # (14) Hybrid (SVD + Content-Based)
            print("  (14/17) Hybrid...")
            try:
                p = get_params('Hybrid', {'alpha': 0.5})
                if 'SVD' in trained_models:
                    hybrid_model = HybridRecommender(train_df, item_features_norm, 
                                                     trained_models['SVD'], alpha=p.get('alpha', 0.5))
                    results['Hybrid'] = evaluate_personalized(test_df, hybrid_model.recommend, k=k)
                    trained_models['Hybrid'] = hybrid_model
                    best_params['Hybrid'] = p
            except Exception as e:
                print(f"         Failed: {e}")
        
        # =====================================================================
        # STATISTICAL TESTING (if enabled)
        # =====================================================================
        per_user_metrics = {}
        statistical_comparisons = []
        
        if run_statistical_tests and not tune_hyperparameters and 'trained_models' in dir():
            print("\n[9] Computing per-user metrics for statistical testing...")
            
            for model_name, model in trained_models.items():
                try:
                    per_user = compute_per_user_metrics(test_df, model.recommend, k=k, threshold=threshold)
                    per_user_metrics[model_name] = per_user
                    print(f"    {model_name}: {len(per_user)} users")
                except Exception as e:
                    print(f"    {model_name}: Failed - {e}")
            
            if len(per_user_metrics) >= 2:
                print("\n[10] Running statistical significance tests...")
                statistical_comparisons = run_statistical_significance_tests(per_user_metrics)
                display_statistical_results(statistical_comparisons)
        
        # Store results
        all_results[split_name] = results
        all_rmse_results[split_name] = rmse_results
        all_best_params[split_name] = best_params
        
        # =====================================================================
        # PRINT RESULTS FOR THIS SPLIT
        # =====================================================================
        print("\n" + "-" * 70)
        print(f"RANKING RESULTS - {split_name.upper()} SPLIT (TEST SET)")
        print("-" * 70)
        
        # Create summary DataFrame
        if results:
            summary_df = pd.DataFrame(results).T
            # Reorder columns
            col_order = ['precision', 'recall', 'ndcg', 'hit_rate', 'mrr']
            cols = [c for c in col_order if c in summary_df.columns]
            if 'rmse' in summary_df.columns:
                cols.append('rmse')
            summary_df = summary_df[cols].sort_values('ndcg', ascending=False)
            print(summary_df.round(4).to_string())
        
        print("\n" + "-" * 70)
        print(f"RATING PREDICTION RESULTS (RMSE/MAE) - {split_name.upper()} SPLIT")
        print("-" * 70)
        
        if rmse_results:
            rmse_df = pd.DataFrame(rmse_results).T
            rmse_cols = [c for c in ['rmse', 'mae'] if c in rmse_df.columns]
            if rmse_cols:
                print(rmse_df[rmse_cols].round(4).to_string())
        
        # Print best hyperparameters if tuning was done
        if tune_hyperparameters and best_params:
            print("\n" + "-" * 70)
            print(f"BEST HYPERPARAMETERS - {split_name.upper()} SPLIT")
            print("-" * 70)
            for model_name, params in best_params.items():
                print(f"  {model_name}: {params}")
    
    # =========================================================================
    # FINAL COMPARISON ACROSS SPLITS
    # =========================================================================
    if len(splits_to_run) > 1:
        print_split_comparison(compare_splits(
            all_results.get('temporal', {}),
            all_results.get('random_same', {}),
            all_results.get('random_all', {})
        ))
    
    # Final summary
    print("\n" + "=" * 70)
    print("FINAL SUMMARY - ALL MODELS (TEST SET)")
    print("=" * 70)
    
    for split_name in [s[0] for s in splits_to_run]:
        results = all_results.get(split_name, {})
        if results:
            print(f"\n{split_name.upper()} SPLIT:")
            summary_df = pd.DataFrame(results).T
            col_order = ['precision', 'recall', 'ndcg', 'hit_rate', 'mrr']
            cols = [c for c in col_order if c in summary_df.columns]
            summary_df = summary_df[cols].sort_values('ndcg', ascending=False)
            print(summary_df.round(4).to_string())
    
    # Save results to file
    save_pipeline_results(all_results, all_rmse_results, all_best_params,
                          filename='full_pipeline_results.json')
    
    return all_results, {
        'temporal': (train_temporal, val_temporal, test_temporal),
        'random_same': (train_random_same, val_random_same, test_random_same),
        'random_all': (train_random_all, val_random_all, test_random_all)
    }, all_rmse_results, all_best_params


# =============================================================================
# ENTRY POINT
# =============================================================================

def run_large_dataset_pipeline(base_path='./potential dataset/ml-32m/ml-32m/',
                                min_user_interactions=35,
                                min_item_ratings=20,
                                n_users=1000,
                                split_strategy='temporal',
                                seed=42,
                                tune_hyperparameters=True,
                                use_early_stopping=True,
                                patience=5,
                                pre_tuned_params=None,
                                run_statistical_tests=True,
                                k=10,
                                threshold=4):
    """
    Run pipeline optimized for large datasets (e.g., MovieLens 32M).
    
    This function:
    1. Loads the large dataset
    2. Subsets it to manageable size
    3. Runs the recommender pipeline with optional hyperparameter tuning
    
    Args:
        base_path: Path to dataset folder
        min_user_interactions: Keep users with >= this many ratings
        min_item_ratings: Keep items with >= this many ratings
        n_users: Sample this many users (None = keep all after filtering)
        split_strategy: 'temporal', 'random_same', 'random_all', or 'all'
        seed: Random seed
        tune_hyperparameters: Whether to tune hyperparameters using validation set
        use_early_stopping: Whether to use early stopping for neural models
        patience: Early stopping patience (epochs without improvement)
        pre_tuned_params: Dict of {model_name: {param: value}} to skip tuning
        run_statistical_tests: Whether to run statistical significance tests
        k: Top-k for evaluation (default=10)
        threshold: Relevance threshold for metrics (default=4)
    
    Returns:
        results, splits, rmse_results, best_params dictionaries
        
    Example with pre-tuned params:
        params = {
            'SVD': {'n_factors': 100, 'n_epochs': 20},
            'EASE': {'reg': 500},
            'LightGCN': {'embed_dim': 64, 'n_layers': 3, 'n_epochs': 50, 'lr': 0.001},
            'NGCF': {'embed_dim': 64, 'n_layers': 3, 'n_epochs': 50, 'lr': 0.0001},
            'SimpleGraphCF': {'alpha': 0.85, 'n_iterations': 10}
        }
        results, splits, rmse, params = run_large_dataset_pipeline(
            base_path='./potential dataset/ml-32m/ml-32m/',
            n_users=1000,
            tune_hyperparameters=False,
            pre_tuned_params=params
        )
    """
    print("=" * 70)
    print("MOVIELENS LARGE DATASET PIPELINE")
    print("=" * 70)
    
    # 1. Load data
    print("\n[1] Loading data...")
    movies, ratings, tags, links = load_movielens_data(base_path, dataset_size='32m')
    print(f"Loaded {len(ratings):,} ratings, {len(movies):,} movies, {ratings['userId'].nunique():,} users")
    
    # 2. Estimate memory requirements
    print("\n[2] Estimating memory requirements...")
    estimate_memory_usage(ratings['userId'].nunique(), ratings['movieId'].nunique())
    
    # 3. Subset the dataset
    print("\n[3] Subsetting dataset...")
    ratings_subset = subset_large_dataset(
        ratings,
        min_user_interactions=min_user_interactions,
        min_item_ratings=min_item_ratings,
        n_users=n_users,
        seed=seed
    )
    
    # Memory cleanup
    del ratings
    import gc
    gc.collect()
    
    # 4. Estimate memory after subsetting
    print("\n[4] Memory after subsetting:")
    estimate_memory_usage(
        ratings_subset['userId'].nunique(), 
        ratings_subset['movieId'].nunique()
    )
    
    # 5. Validate timestamps
    print("\n[5] Validating timestamps...")
    report, ratings_subset = validate_timestamps(ratings_subset)
    
    # 6. Filter users (temporal quality filters)
    print("\n[6] Applying temporal quality filters...")
    filtered_ratings = filter_users(
        ratings_subset,
        max_zero_gap_ratio=0.2,
        max_burst_events=100,
        min_interactions=9
    )
    
    # 7. Create splits
    print("\n[7] Creating data splits...")
    
    # Temporal split
    print("\n--- Strategy 1: Temporal Split ---")
    train_temporal, val_temporal, test_temporal = temporal_split(
        filtered_ratings,
        train_ratio=0.7,
        val_ratio=0.2,
        test_ratio=0.1
    )
    
    # Random split with same users
    print("\n--- Strategy 2: Random Split (Same Users) ---")
    train_random_same, val_random_same, test_random_same = random_split_same_users(
        ratings_subset,
        train_temporal,
        train_ratio=0.7,
        val_ratio=0.2,
        test_ratio=0.1
    )
    
    # Random split with all users (from subsetted data)
    print("\n--- Strategy 3: Random Split (All Subsetted Users) ---")
    train_random_all, val_random_all, test_random_all = random_split_all_users(
        ratings_subset,
        train_ratio=0.7,
        val_ratio=0.2,
        test_ratio=0.1,
        min_total_interactions=9
    )
    
    # Summary
    print("\n" + "=" * 70)
    print("SPLIT SUMMARY")
    print("=" * 70)
    print(f"{'Split':<25} {'Users':<10} {'Train':<12} {'Val':<12} {'Test':<12}")
    print("-" * 70)
    print(f"{'Temporal (filtered)':<25} {train_temporal['userId'].nunique():<10} {len(train_temporal):<12} {len(val_temporal):<12} {len(test_temporal):<12}")
    print(f"{'Random (same users)':<25} {train_random_same['userId'].nunique():<10} {len(train_random_same):<12} {len(val_random_same):<12} {len(test_random_same):<12}")
    print(f"{'Random (all users)':<25} {train_random_all['userId'].nunique():<10} {len(train_random_all):<12} {len(val_random_all):<12} {len(test_random_all):<12}")
    print("=" * 70)
    
    # 8. Prepare features
    print("\n[8] Preparing features...")
    item_features, item_features_norm, genre_cols = prepare_genre_features(movies)
    
    # Store all splits
    all_splits = {
        'temporal': (train_temporal, val_temporal, test_temporal),
        'random_same': (train_random_same, val_random_same, test_random_same),
        'random_all': (train_random_all, val_random_all, test_random_all)
    }
    
    # Define which splits to evaluate
    if split_strategy == 'all':
        splits_to_run = list(all_splits.keys())
    else:
        splits_to_run = [split_strategy]
    
    all_results = {}
    all_rmse_results = {}
    all_best_params = {}
    
    # 9. Run models on selected splits
    for split_name in splits_to_run:
        train_df, val_df, test_df = all_splits[split_name]
        
        print("\n" + "=" * 70)
        print(f"EVALUATING ON {split_name.upper()} SPLIT")
        print(f"Users: {train_df['userId'].nunique()}, Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        print("=" * 70)
        
        results = {}
        rmse_results = {}
        best_params = {}
        
        # =====================================================================
        # BENCHMARK MODELS
        # =====================================================================
        print("\n  [Benchmarks]")
        
        print("    Most-Watched...")
        results['Most-Watched'] = evaluate_nonpersonalized(
            test_df, most_watched_benchmark(train_df), k=10
        )
        
        print("    Top-Rated...")
        results['Top-Rated'] = evaluate_nonpersonalized(
            test_df, top_rated_benchmark(train_df), k=10
        )
        
        print("    Weighted Top-Rated...")
        results['Weighted Top-Rated'] = evaluate_nonpersonalized(
            test_df, weighted_top_rated_benchmark(train_df), k=10
        )
        
        print("    Random...")
        results['Random'] = evaluate_nonpersonalized(
            test_df, random_benchmark(train_df), k=10
        )
        
        # =====================================================================
        # RMSE BASELINES
        # =====================================================================
        print("\n  [RMSE Baselines]")
        global_baseline = global_mean_baseline(train_df, test_df)
        rmse_results['Global Mean'] = global_baseline
        print(f"    Global Mean RMSE: {global_baseline['rmse']:.4f}")
        
        user_baseline = user_mean_baseline(train_df, test_df)
        rmse_results['User Mean'] = user_baseline
        print(f"    User Mean RMSE: {user_baseline['rmse']:.4f}")
        
        item_baseline = item_mean_baseline(train_df, test_df)
        rmse_results['Item Mean'] = item_baseline
        print(f"    Item Mean RMSE: {item_baseline['rmse']:.4f}")
        
        # =====================================================================
        # PERSONALIZED MODELS - With or without tuning
        # =====================================================================
        if tune_hyperparameters:
            print("\n  [Hyperparameter Tuning on Validation Set]")
            
            # Tune all models using validation set
            tuned_models = tune_all_models(
                train_df, val_df, item_features_norm,
                use_early_stopping=use_early_stopping,
                patience=patience,
                verbose=True
            )
            
            # Evaluate tuned models on TEST set
            print("\n  [Evaluating Tuned Models on TEST Set]")
            
            for model_name, (model, params, val_score) in tuned_models.items():
                print(f"    {model_name}...")
                try:
                    test_metrics = evaluate_personalized(test_df, model.recommend, k=10)
                    results[model_name] = test_metrics
                    best_params[model_name] = params
                    
                    # RMSE for applicable models
                    if hasattr(model, 'predict_rating'):
                        rmse_result = evaluate_rating_prediction(test_df, model.predict_rating)
                        rmse_results[model_name] = rmse_result
                        results[model_name]['rmse'] = rmse_result['rmse']
                        
                except Exception as e:
                    print(f"      Failed: {e}")
            
            # Add Hybrid model
            if 'SVD' in tuned_models:
                print("    Hybrid...")
                try:
                    svd_model = tuned_models['SVD'][0]
                    best_alpha = 0.5
                    best_hybrid_score = -1
                    
                    for alpha in [0.3, 0.5, 0.7, 0.9]:
                        hybrid = HybridRecommender(train_df, item_features_norm, svd_model, alpha=alpha)
                        val_metrics = evaluate_personalized(val_df, hybrid.recommend, k=10)
                        if val_metrics['ndcg'] > best_hybrid_score:
                            best_hybrid_score = val_metrics['ndcg']
                            best_alpha = alpha
                    
                    best_hybrid = HybridRecommender(train_df, item_features_norm, svd_model, alpha=best_alpha)
                    results['Hybrid'] = evaluate_personalized(test_df, best_hybrid.recommend, k=10)
                    best_params['Hybrid'] = {'alpha': best_alpha}
                except Exception as e:
                    print(f"      Failed: {e}")
        
        else:
            # No tuning - use pre_tuned_params if provided, otherwise defaults
            if pre_tuned_params:
                print("\n  [Personalized Models - PRE-TUNED Hyperparameters]")
                params = pre_tuned_params
            else:
                print("\n  [Personalized Models - DEFAULT Hyperparameters]")
                params = get_default_hyperparameters()
            
            # Store trained models for statistical testing
            trained_models = {}
            
            # Helper to get params for a model
            def get_params(model_name, default_params):
                if model_name in params:
                    return {**default_params, **params[model_name]}
                return default_params
            
            # Content-Based
            print("    Content-Based...")
            try:
                cb_model = ContentBasedRecommender(train_df, item_features_norm)
                results['Content-Based'] = evaluate_personalized(test_df, cb_model.recommend, k=k)
                trained_models['Content-Based'] = cb_model
            except Exception as e:
                print(f"      Failed: {e}")
            
            # SVD
            print("    SVD...")
            try:
                p = get_params('SVD', {'n_factors': 50, 'n_epochs': 15})
                svd_model = SVDRecommender(train_df, n_factors=p.get('n_factors', 50), 
                                           n_epochs=p.get('n_epochs', 15))
                results['SVD'] = evaluate_personalized(test_df, svd_model.recommend, k=k)
                svd_rmse = evaluate_rating_prediction(test_df, svd_model.predict_rating)
                rmse_results['SVD'] = svd_rmse
                results['SVD']['rmse'] = svd_rmse['rmse']
                trained_models['SVD'] = svd_model
                best_params['SVD'] = p
            except Exception as e:
                print(f"      Failed: {e}")
            
            # Item-Based CF
            print("    Item-Based CF...")
            try:
                p = get_params('ItemBasedCF', {'k': 50})
                ibcf_model = ItemBasedCF(train_df, k_neighbors=p.get('k', 50))
                results['Item-Based CF'] = evaluate_personalized(test_df, ibcf_model.recommend, k=k)
                ibcf_rmse = evaluate_rating_prediction(test_df, ibcf_model.predict_rating)
                rmse_results['Item-Based CF'] = ibcf_rmse
                trained_models['Item-Based CF'] = ibcf_model
                best_params['Item-Based CF'] = p
            except Exception as e:
                print(f"      Failed: {e}")
            
            # User-Based CF
            print("    User-Based CF...")
            try:
                p = get_params('UserBasedCF', {'k': 50})
                ubcf_model = UserBasedCF(train_df, k_neighbors=p.get('k', 50))
                results['User-Based CF'] = evaluate_personalized(test_df, ubcf_model.recommend, k=k)
                ubcf_rmse = evaluate_rating_prediction(test_df, ubcf_model.predict_rating)
                rmse_results['User-Based CF'] = ubcf_rmse
                trained_models['User-Based CF'] = ubcf_model
                best_params['User-Based CF'] = p
            except Exception as e:
                print(f"      Failed: {e}")
            
            # EASE
            print("    EASE...")
            try:
                p = get_params('EASE', {'reg': 500})
                ease_model = EASE(train_df, reg=p.get('reg', 500))
                results['EASE'] = evaluate_personalized(test_df, ease_model.recommend, k=k)
                trained_models['EASE'] = ease_model
                best_params['EASE'] = p
            except Exception as e:
                print(f"      Failed: {e}")
            
            # BPR
            print("    BPR...")
            try:
                p = get_params('BPR', {'n_factors': 32, 'n_epochs': 30})
                bpr_model = BPR(train_df, n_factors=p.get('n_factors', 32), 
                               n_epochs=p.get('n_epochs', 30))
                results['BPR'] = evaluate_personalized(test_df, bpr_model.recommend, k=k)
                trained_models['BPR'] = bpr_model
                best_params['BPR'] = p
            except Exception as e:
                print(f"      Failed: {e}")
            
            # AutoRec
            print("    AutoRec...")
            try:
                p = get_params('AutoRec', {'hidden_dim': 128, 'n_epochs': 20})
                autorec_model = AutoRec(train_df, hidden_dim=p.get('hidden_dim', 128), 
                                        n_epochs=p.get('n_epochs', 20))
                results['AutoRec'] = evaluate_personalized(test_df, autorec_model.recommend, k=k)
                autorec_rmse = evaluate_rating_prediction(test_df, autorec_model.predict_rating)
                rmse_results['AutoRec'] = autorec_rmse
                results['AutoRec']['rmse'] = autorec_rmse['rmse']
                trained_models['AutoRec'] = autorec_model
                best_params['AutoRec'] = p
            except Exception as e:
                print(f"      Failed: {e}")
            
            # NCF
            print("    NCF...")
            try:
                p = get_params('NCF', {'embed_dim': 32, 'n_epochs': 10})
                ncf_model = NCF(train_df, embed_dim=p.get('embed_dim', 32), 
                               n_epochs=p.get('n_epochs', 10))
                results['NCF'] = evaluate_personalized(test_df, ncf_model.recommend, k=k)
                trained_models['NCF'] = ncf_model
                best_params['NCF'] = p
            except Exception as e:
                print(f"      Failed: {e}")
            
            # Item2Vec
            print("    Item2Vec...")
            try:
                p = get_params('Item2Vec', {'embed_dim': 64})
                item2vec_model = Item2Vec(train_df, embed_dim=p.get('embed_dim', 64))
                results['Item2Vec'] = evaluate_personalized(test_df, item2vec_model.recommend, k=k)
                trained_models['Item2Vec'] = item2vec_model
                best_params['Item2Vec'] = p
            except Exception as e:
                print(f"      Failed: {e}")
            
            # LightGCN (Graph Neural Network)
            print("    LightGCN...")
            try:
                p = get_params('LightGCN', {'embed_dim': 64, 'n_layers': 3, 'n_epochs': 50, 'lr': 0.001})
                lightgcn_model = LightGCN(train_df, embed_dim=p.get('embed_dim', 64), 
                                          n_layers=p.get('n_layers', 3), 
                                          n_epochs=p.get('n_epochs', 50),
                                          lr=p.get('lr', 0.001))
                results['LightGCN'] = evaluate_personalized(test_df, lightgcn_model.recommend, k=k)
                trained_models['LightGCN'] = lightgcn_model
                best_params['LightGCN'] = p
            except Exception as e:
                print(f"      Failed: {e}")
            
            # NGCF (Neural Graph CF)
            print("    NGCF...")
            try:
                p = get_params('NGCF', {'embed_dim': 64, 'n_layers': 3, 'n_epochs': 50, 'lr': 0.0001})
                ngcf_model = NGCF(train_df, embed_dim=p.get('embed_dim', 64), 
                                  n_layers=p.get('n_layers', 3), 
                                  n_epochs=p.get('n_epochs', 50),
                                  lr=p.get('lr', 0.0001))
                results['NGCF'] = evaluate_personalized(test_df, ngcf_model.recommend, k=k)
                trained_models['NGCF'] = ngcf_model
                best_params['NGCF'] = p
            except Exception as e:
                print(f"      Failed: {e}")
            
            # SimpleGraphCF (Random Walk)
            print("    SimpleGraphCF...")
            try:
                p = get_params('SimpleGraphCF', {'alpha': 0.85, 'n_iterations': 10})
                graph_cf_model = SimpleGraphCF(train_df, alpha=p.get('alpha', 0.85), 
                                               n_iterations=p.get('n_iterations', 10))
                results['SimpleGraphCF'] = evaluate_personalized(test_df, graph_cf_model.recommend, k=k)
                trained_models['SimpleGraphCF'] = graph_cf_model
                best_params['SimpleGraphCF'] = p
            except Exception as e:
                print(f"      Failed: {e}")
            
            # Hybrid
            print("    Hybrid...")
            try:
                p = get_params('Hybrid', {'alpha': 0.7})
                if 'SVD' in trained_models:
                    hybrid_model = HybridRecommender(train_df, item_features_norm, 
                                                     trained_models['SVD'], alpha=p.get('alpha', 0.7))
                    results['Hybrid'] = evaluate_personalized(test_df, hybrid_model.recommend, k=k)
                    trained_models['Hybrid'] = hybrid_model
                    best_params['Hybrid'] = p
            except Exception as e:
                print(f"      Failed: {e}")
            
            # Statistical Testing
            if run_statistical_tests and len(trained_models) >= 2:
                print("\n    Computing per-user metrics for statistical testing...")
                per_user_metrics = {}
                for model_name, model in trained_models.items():
                    try:
                        per_user = compute_per_user_metrics(test_df, model.recommend, k=k, threshold=threshold)
                        per_user_metrics[model_name] = per_user
                    except:
                        pass
                
                if len(per_user_metrics) >= 2:
                    print("    Running statistical significance tests...")
                    comparisons = run_statistical_significance_tests(per_user_metrics)
                    display_statistical_results(comparisons)
        
        # Store results
        all_results[split_name] = results
        all_rmse_results[split_name] = rmse_results
        all_best_params[split_name] = best_params
        
        # Print summary for this split
        print(f"\n--- RANKING RESULTS for {split_name.upper()} split (TEST SET) ---")
        if results:
            summary_df = pd.DataFrame(results).T
            col_order = ['precision', 'recall', 'ndcg', 'hit_rate', 'mrr']
            cols = [c for c in col_order if c in summary_df.columns]
            if 'rmse' in summary_df.columns:
                cols.append('rmse')
            summary_df = summary_df[cols].sort_values('ndcg', ascending=False)
            print(summary_df.round(4).to_string())
        
        print(f"\n--- RMSE RESULTS for {split_name.upper()} split ---")
        if rmse_results:
            rmse_df = pd.DataFrame(rmse_results).T
            rmse_cols = [c for c in ['rmse', 'mae'] if c in rmse_df.columns]
            if rmse_cols:
                print(rmse_df[rmse_cols].round(4).to_string())
        
        # Print best hyperparameters if tuning was done
        if tune_hyperparameters and best_params:
            print(f"\n--- BEST HYPERPARAMETERS for {split_name.upper()} split ---")
            for model_name, params in best_params.items():
                print(f"  {model_name}: {params}")
    
    # Final comparison
    if len(splits_to_run) > 1:
        print_split_comparison(compare_splits(
            all_results.get('temporal', {}),
            all_results.get('random_same', {}),
            all_results.get('random_all', {})
        ))
    
    # Save results to file
    save_pipeline_results(all_results, all_rmse_results, all_best_params, 
                          filename='large_dataset_results.json')
    
    return all_results, all_splits, all_rmse_results, all_best_params


if __name__ == "__main__":
    # Uncomment to run the full pipeline:
    # results, splits, rmse_results, best_params = run_full_pipeline(
    #     split_strategy='all',
    #     tune_hyperparameters=True,
    #     use_early_stopping=True,
    #     patience=5
    # )
    
    print("MovieLens Recommender System - Corrected & Enhanced")
    print("=" * 60)
    print("\nUsage:")
    print("  from movielens_recommenders_corrected import *")
    print("\n  # For small datasets (100k) WITH hyperparameter tuning:")
    print("  results, splits, rmse, params = run_full_pipeline(")
    print("      split_strategy='all',")
    print("      tune_hyperparameters=True,   # Use validation set")
    print("      use_early_stopping=True,     # Stop when val metric stops improving")
    print("      patience=5                   # Epochs without improvement")
    print("  )")
    print("\n  # For small datasets WITHOUT tuning (faster):")
    print("  results, splits, rmse, _ = run_full_pipeline(")
    print("      split_strategy='temporal',")
    print("      tune_hyperparameters=False")
    print("  )")
    print("\n  # For large datasets (32M) WITH tuning:")
    print("  results, splits, rmse, params = run_large_dataset_pipeline(")
    print("      base_path='./potential dataset/ml-32m/ml-32m/',")
    print("      min_user_interactions=35,")
    print("      min_item_ratings=20,")
    print("      n_users=1000,")
    print("      tune_hyperparameters=True,")
    print("      use_early_stopping=True")
    print("  )")
    print("\n  # For large datasets WITHOUT tuning (faster):")
    print("  results, splits, rmse, _ = run_large_dataset_pipeline(")
    print("      base_path='./potential dataset/ml-32m/ml-32m/',")
    print("      n_users=1000,")
    print("      tune_hyperparameters=False")
    print("  )")
    print("\nSplit Strategies:")
    print("  'temporal'    - Filtered users, temporal ordering (realistic)")
    print("  'random_same' - Same filtered users, shuffled (ablation)")
    print("  'random_all'  - All users, shuffled (maximum data)")
    print("  'all'         - Run all three strategies")
    print("\nHyperparameter Tuning (both pipelines):")
    print("  - Grid search on validation set for each model")
    print("  - Early stopping for neural models (AutoRec, NCF, BPR)")
    print("  - Best params reported for each model")
    print("\nSubsetting Functions (for large datasets):")
    print("  subset_large_dataset()    - Complete subsetting pipeline")
    print("  subset_by_user_activity() - Filter by min interactions per user")
    print("  subset_by_item_popularity() - Filter by min ratings per item")
    print("  sample_users()            - Random user sampling")
    print("  recommend_subset_params() - Get recommended parameters")
    print("  estimate_memory_usage()   - Estimate memory requirements")
    print("\nAvailable Models (14 total):")
    print("  BENCHMARKS (4):")
    print("    - Most-Watched, Top-Rated, Weighted Top-Rated, Random")
    print("  PERSONALIZED (10):")
    print("    - Content-Based (genre similarity)")
    print("    - User-Based CF (user neighborhood)")
    print("    - Item-Based CF (item neighborhood)")
    print("    - SVD (matrix factorization)")
    print("    - EASE (linear autoencoder)")
    print("    - BPR (Bayesian personalized ranking)")
    print("    - AutoRec (neural autoencoder)")
    print("    - NCF (neural collaborative filtering)")
    print("    - Item2Vec (embedding-based)")
    print("    - Hybrid (SVD + Content-Based)")
    print("\nRMSE Baselines (3):")
    print("  - Global Mean, User Mean, Item Mean")
    print("\nMetrics:")
    print("  Ranking: Precision@K, Recall@K, NDCG@K, Hit Rate@K, MRR@K")
    print("  Rating Prediction: RMSE, MAE")
    print("=" * 60)
