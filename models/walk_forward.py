"""
walk_forward_evaluation_sota_row_v13.py
========================================
V13 KING-CHALLENGER SYSTEM: Robust Fitness via Head-to-Head Competition

KEY IMPROVEMENTS OVER V12:
1. KING-CHALLENGER - Single King + 3 Princes instead of 20-slot HoF
2. HEAD-TO-HEAD - Challengers tested on SAME dates as King (cached predictions)
3. NO MARGIN - Challenger wins if profit > King (no 5% threshold)
4. ENSEMBLE TESTING - Auto-test King+Prince simple mean ensembles
5. EXTENSIVE REPORTING - Per-date breakdown, challenge history, why winner won
6. ALL V12 FEATURES - Feature creation, raw selection, bankroll simulation
"""

import os
import sys

import pandas as pd
import numpy as np
import lightgbm as lgb
import json
import warnings
import pickle
import random
from pathlib import Path
from collections import defaultdict, deque
from multiprocessing import Pool
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, mean_absolute_error
from tabulate import tabulate
from tqdm import tqdm
from deap import base, creator, tools

warnings.filterwarnings('ignore')

from config_generic import (
    OUTPUT_DIR, DATE_COL, TARGET_COL_CLASSIFICATION, TARGET_COL_REGRESSION,
    HOLDOUT_START
)

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
CHECKPOINT_FILENAME = "sota_row_walk_forward_v13_results.csv"
CLF_PARAMS_FILE = "sota_row_v13_clf_params.json"
REG_PARAMS_FILE = "sota_row_v13_reg_params.json"

# PCA Configuration
USE_PCA = True  # Set to True to apply PCA before LightGBM
PCA_N_COMPONENTS = 128  # Number of PCA components (only used if USE_PCA=True)

# NO PCA - Use all raw features!
MIN_TRAINING_HISTORY_DAYS = 365
N_TUNING_DATES = 25

# Financial
STARTING_BANKROLL = 1000.0
MAX_STAKE_CAP = 15000
ODDS_MULT = 100 / 110

# ══════════════════════════════════════════════════════════════════════════════
# MULTIPROCESSING CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
N_CORES = 32
LGBM_N_JOBS = 1

# ══════════════════════════════════════════════════════════════════════════════
# GA CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
GA_POP_SIZE = 50
GA_N_GENERATIONS = 100
GA_ELITE_SIZE = 5
MAX_PRINCES = 3  # Keep top 3 dethroned Kings for ensemble
CHALLENGE_SAMPLE_SIZE = 25  # Dates to sample for head-to-head
GA_MUTATION_RATE = 0.3
GA_CROSSOVER_RATE = 0.7
GA_STAGNATION_WINDOW = 10
GA_STAGNATION_INJECT = 0.3
FITNESS_THRESHOLD = 0.55

# Feature selection constraints
MIN_FEATURES = 3   # Minimum features that must be selected
MAX_FEATURES_BASE = 50  # Base maximum features
# If PCA is enabled, max features is min(PCA_N_COMPONENTS, MAX_FEATURES_BASE)
MAX_FEATURES = min(PCA_N_COMPONENTS, MAX_FEATURES_BASE) if USE_PCA else MAX_FEATURES_BASE
FEATURE_SELECTION_THRESHOLD = 0.5  # Gene > 0.5 means feature is selected

# Checkpointing
GA_CHECKPOINT_FILE = "sota_row_v14_ga_checkpoint.pkl"
GA_CHECKPOINT_INTERVAL = 5

# ══════════════════════════════════════════════════════════════════════════════
# FEATURE CREATION CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
N_FEATURE_RECIPES = 10  # Number of feature creation recipes per individual
GENES_PER_RECIPE = 4    # operation, feat_a, feat_b, active
FEATURE_CREATION_GENES = N_FEATURE_RECIPES * GENES_PER_RECIPE  # 40 genes

# Profit calculation (no weights needed - direct optimization!)
ODDS_PAYOUT = 100 / 110  # Win $0.909 per $1 bet at -110 odds

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETER SEARCH SPACE
# ══════════════════════════════════════════════════════════════════════════════
HYPERPARAM_SPACE_CLF = {
    'learning_rate': (0.005, 0.15, 'log'),
    'num_leaves': (16, 256, 'int'),
    'max_depth': (3, 12, 'int'),
    'min_child_samples': (10, 100, 'int'),
    'min_child_weight': (1e-3, 10, 'log'),
    'lambda_l1': (1e-4, 10.0, 'log'),
    'lambda_l2': (1e-4, 10.0, 'log'),
    'feature_fraction': (0.4, 1.0, 'float'),
    'bagging_fraction': (0.4, 1.0, 'float'),
    'bagging_freq': (1, 7, 'int'),
    'early_stopping_rounds': (20, 200, 'int'),
}

HYPERPARAM_SPACE_REG = {
    'learning_rate': (0.005, 0.1, 'log'),
    'num_leaves': (24, 256, 'int'),
    'max_depth': (4, 15, 'int'),
    'min_child_samples': (10, 100, 'int'),
    'min_child_weight': (1e-3, 10, 'log'),
    'lambda_l1': (1e-4, 5.0, 'log'),
    'lambda_l2': (1e-4, 5.0, 'log'),
    'feature_fraction': (0.5, 1.0, 'float'),
    'bagging_fraction': (0.5, 1.0, 'float'),
    'bagging_freq': (1, 7, 'int'),
    'early_stopping_rounds': (20, 200, 'int'),
}

# Individual structure (will be set dynamically based on actual feature count)
HYPERPARAM_GENES = 11
# FEATURE_GENES will be set after we know how many features we have
# TOTAL_GENES will be HYPERPARAM_GENES + FEATURE_GENES

# Global tracking
failed_challengers = set()  # Track signatures of challengers who already lost
eval_history = defaultdict(lambda: {'scores': [], 'n_evals': 0})
best_fitness_tracker = {'fitness': -float('inf'), 'params': None, 'features': None, 'gen': 0}

# King-Challenger State
king_state = {
    'individual': None,           # Gene array (list of floats)
    'survived_dates': [],         # List of dates King was tested on
    'cached_preds': {},           # {date_str: {'probs': np.array, 'y_true': np.array, 'profit': float}}
    'cumulative_profit': 0.0,     # Total profit across all survived dates
    'n_dates': 0,                 # Number of dates survived
    'signature': None,            # Tuple signature for deduplication
}

# Prince list (dethroned Kings, for ensemble)
princes = []  # List of king_state dicts, max length MAX_PRINCES

# Challenge history tracking
challenge_history = []  # List of challenge events
current_gen = 0  # Track current generation for logging


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING (SAME AS V8)
# ══════════════════════════════════════════════════════════════════════════════

def create_all_features_first(df, X_lineup, pca_dims=64):
    """Step 1: Create ALL features at lineup level BEFORE aggregation"""
    print(f"\n[Feature Engineering] Creating rich feature set...")

    for i in range(X_lineup.shape[1]):
        df[f'emb_raw_{i}'] = X_lineup[:, i]

    df['VegasLine_norm'] = df['VegasLine'] / 230.0
    df['VegasLine_sq'] = (df['VegasLine'] / 230.0) ** 2
    df['VegasLine_log'] = np.log1p(np.abs(df['VegasLine']))

    df['PredMargin_norm'] = df['PredMargin'] / 10.0
    df['PredMargin_abs'] = np.abs(df['PredMargin'])
    df['PredMargin_sq'] = (df['PredMargin'] / 10.0) ** 2

    df['Vegas_x_PredMargin'] = df['VegasLine_norm'] * df['PredMargin_norm']
    df['Vegas_PredMargin_diff'] = np.abs(df['VegasLine_norm'] - df['PredMargin_norm'])

    if 'TeamID' in df.columns:
        df['TeamID_norm'] = df['TeamID'] / df['TeamID'].max()
        df['OppID_norm'] = df['OppID'] / df['OppID'].max()

    print(f"  ✓ Created {len([c for c in df.columns if c.startswith('emb_raw_')])} raw embedding features")
    print(f"  ✓ Created {len([c for c in df.columns if any(x in c for x in ['Vegas', 'PredMargin', '_x_', '_diff'])])} engineered features")

    return df


def aggregate_to_games_comprehensive(df):
    """Step 2: Aggregate ALL features to game level"""
    print(f"\n[Aggregation] Aggregating to game level...")

    team_min = np.minimum(df['TeamID'].values, df['OppID'].values)
    team_max = np.maximum(df['TeamID'].values, df['OppID'].values)
    df['game_id'] = df[DATE_COL].dt.date.astype(str) + '_' + team_min.astype(str) + '_' + team_max.astype(str)

    agg_funcs = {
        DATE_COL: 'first',
        'TeamID': 'first',
        'OppID': 'first',
        'VegasLine': 'first',
        TARGET_COL_CLASSIFICATION: 'first',
        TARGET_COL_REGRESSION: 'first'
    }

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    feature_cols = [c for c in numeric_cols if c not in [
        'TeamID', 'OppID', 'VegasLine', TARGET_COL_CLASSIFICATION,
        TARGET_COL_REGRESSION, 'orig_idx'
    ]]

    for col in feature_cols:
        agg_funcs[col] = ['mean', 'std', 'min', 'max', 'count']

    game_df = df.groupby('game_id').agg(agg_funcs)
    game_df.columns = [
        col[0] if col[1] == 'first' else f"{col[0]}_{col[1]}"
        for col in game_df.columns.values
    ]
    game_df = game_df.reset_index()

    print(f"  ✓ Aggregated to {len(game_df):,} games")
    print(f"  ✓ Total features before PCA: {len([c for c in game_df.columns if any(s in c for s in ['_mean', '_std', '_min', '_max'])])}") 

    return game_df


def extract_all_features(game_df):
    """Step 3: Extract ALL aggregated features (NO PCA!)"""
    print(f"\n[Feature Extraction] Extracting all raw features...")

    exclude_cols = {
        'game_id', DATE_COL, 'TeamID', 'OppID', 'VegasLine',
        TARGET_COL_CLASSIFICATION, TARGET_COL_REGRESSION
    }
    feature_cols = [c for c in game_df.columns if c not in exclude_cols]
    
    print(f"  ✓ Total features available: {len(feature_cols)}")
    print(f"  ✓ Feature types: embeddings, engineered, aggregations (mean/std/min/max)")

    X_final = game_df[feature_cols].fillna(0).values.astype(np.float32)
    
    return X_final, game_df, feature_cols


def load_and_prepare_data():
    """Main data loading and preparation pipeline"""
    print("\n[1/6] Loading metadata...")
    meta_path = os.path.join(OUTPUT_DIR, "sota_metadata_v4.parquet")
    df = pd.read_parquet(meta_path, engine='pyarrow')
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    print(f"  ✓ Loaded {len(df):,} lineup-level rows")

    print(f"\n[2/6] Filtering history...")
    holdout_dt = pd.to_datetime(HOLDOUT_START)
    min_date = holdout_dt - pd.Timedelta(days=MIN_TRAINING_HISTORY_DAYS + N_TUNING_DATES + 30)
    df['orig_idx'] = range(len(df))
    df = df[df[DATE_COL] >= min_date].copy()
    print(f"  ✓ Filtered to {len(df):,} rows from {min_date.date()}")

    print(f"\n[3/6] Loading V4 embeddings...")
    emb_path = os.path.join(OUTPUT_DIR, "sota_embeddings_v4.npy")
    X_mmap = np.load(emb_path, mmap_mode='r')
    X_lineup = np.array(X_mmap[df['orig_idx'].values], dtype=np.float32)
    print(f"  ✓ Loaded embeddings: {X_lineup.shape}")

    print(f"\n[4/6] Creating all features first...")
    df = create_all_features_first(df, X_lineup)

    print(f"\n[5/6] Aggregating to game level...")
    game_df = aggregate_to_games_comprehensive(df)

    print(f"\n[6/6] Extracting all raw features (NO PCA)...")
    X_final, game_df, feature_names = extract_all_features(game_df)

    y_class = (game_df[TARGET_COL_CLASSIFICATION].values == 1).astype(np.uint8)
    y_reg = (game_df[TARGET_COL_REGRESSION].values - game_df['VegasLine'].values).astype(np.float32)

    max_date = game_df[DATE_COL].max()
    weights = (0.5 ** ((max_date - game_df[DATE_COL]).dt.days.values / 730.0)).astype(np.float32)

    print(f"\n✓ FINAL DATASET READY:")
    print(f"  Features: {X_final.shape[1]} (ALL raw features available for GA selection)")
    print(f"  Games: {len(game_df):,}")
    print(f"  Date range: {game_df[DATE_COL].min().date()} to {game_df[DATE_COL].max().date()}")
    
    # Set global gene counts based on actual feature count
    global FEATURE_GENES, TOTAL_GENES
    FEATURE_GENES = len(feature_names)
    TOTAL_GENES = HYPERPARAM_GENES + FEATURE_GENES + FEATURE_CREATION_GENES
    print(f"  GA Individual Size: {TOTAL_GENES} genes ({HYPERPARAM_GENES} hyperparams + {FEATURE_GENES} features + {FEATURE_CREATION_GENES} creation)")

    return X_final, y_class, y_reg, game_df, weights, feature_names


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE CREATION OPERATIONS
# ══════════════════════════════════════════════════════════════════════════════

def decode_operation(op_gene):
    """Map operation gene (0-1) to operation name"""
    val = np.clip(op_gene, 0.0, 0.999)
    operations = ['multiply', 'divide', 'add', 'subtract', 'power', 
                  'sqrt', 'log', 'square', 'abs', 'sign']
    idx = int(val * 10)
    return operations[idx]


def apply_operation(feat_a, feat_b, operation):
    """
    Apply mathematical operation to create new feature.
    Returns None if operation fails or produces invalid values.
    """
    try:
        if operation == 'multiply':
            result = feat_a * feat_b
        elif operation == 'divide':
            result = feat_a / (feat_b + 1e-8)  # Epsilon to prevent division by zero
        elif operation == 'add':
            result = feat_a + feat_b
        elif operation == 'subtract':
            result = feat_a - feat_b
        elif operation == 'power':
            # Clip exponent for safety
            exponent = np.clip(feat_b, -2, 2)
            result = np.sign(feat_a) * (np.abs(feat_a) ** exponent)
        elif operation == 'sqrt':
            result = np.sqrt(np.abs(feat_a))
        elif operation == 'log':
            result = np.log(np.abs(feat_a) + 1e-8)
        elif operation == 'square':
            result = feat_a ** 2
        elif operation == 'abs':
            result = np.abs(feat_a)
        elif operation == 'sign':
            result = np.sign(feat_a)
        else:
            return None
        
        # Validate result
        if not np.isfinite(result).all():
            return None
        if len(np.unique(result)) <= 1:  # Constant feature
            return None
            
        return result
    except:
        return None


def create_features_from_recipes(X_full, individual, feature_names):
    """
    Create new features based on GA recipes.
    
    Returns: (X_with_created, created_feature_names)
    """
    n_features = X_full.shape[1]
    created_features = []
    created_names = []
    
    # Extract feature creation genes (after hyperparams + feature selection)
    creation_start = HYPERPARAM_GENES + len(feature_names)
    
    for i in range(N_FEATURE_RECIPES):
        base_idx = creation_start + (i * GENES_PER_RECIPE)
        
        op_gene = individual[base_idx + 0]
        feat_a_gene = individual[base_idx + 1]
        feat_b_gene = individual[base_idx + 2]
        active_gene = individual[base_idx + 3]
        
        # Skip if recipe is not active
        if active_gene <= 0.5:
            continue
        
        # Decode operation and feature indices
        operation = decode_operation(op_gene)
        feat_a_idx = int(feat_a_gene * n_features) % n_features
        feat_b_idx = int(feat_b_gene * n_features) % n_features
        
        # Create feature
        new_feat = apply_operation(
            X_full[:, feat_a_idx], 
            X_full[:, feat_b_idx], 
            operation
        )
        
        if new_feat is not None:
            created_features.append(new_feat)
            created_names.append(f"{operation}_{feat_a_idx}_{feat_b_idx}")
    
    # Combine with original features
    if created_features:
        X_created = np.column_stack(created_features)
        X_combined = np.column_stack([X_full, X_created])
        combined_names = list(feature_names) + created_names
        return X_combined, combined_names
    else:
        return X_full, list(feature_names)


# ══════════════════════════════════════════════════════════════════════════════
# V9 JOINT ENCODING/DECODING
# ══════════════════════════════════════════════════════════════════════════════

def encode_hyperparam(name, value, bounds):
    """Normalize hyperparameter to [0, 1]"""
    min_val, max_val, param_type = bounds
    
    if param_type == 'log':
        log_min = np.log(min_val)
        log_max = np.log(max_val)
        log_val = np.log(value)
        return (log_val - log_min) / (log_max - log_min)
    elif param_type == 'int':
        return (value - min_val) / (max_val - min_val)
    else:
        return (value - min_val) / (max_val - min_val)


def decode_hyperparam(name, normalized, bounds):
    """Denormalize from [0, 1] to actual value"""
    min_val, max_val, param_type = bounds
    normalized = np.clip(normalized, 0.0, 1.0)
    
    if param_type == 'log':
        log_min = np.log(min_val)
        log_max = np.log(max_val)
        log_val = log_min + normalized * (log_max - log_min)
        return np.exp(log_val)
    elif param_type == 'int':
        return int(round(min_val + normalized * (max_val - min_val)))
    else:
        return min_val + normalized * (max_val - min_val)


def individual_to_params_and_features(individual, hyperparam_space, feature_names, is_clf=True):
    """
    Decode individual into hyperparameters AND selected features.
    
    Individual structure:
    - Genes 0-10: Hyperparameters (continuous 0-1)
    - Genes 11-107: Feature selection (binary via threshold)
    """
    # Decode hyperparameters
    params = {}
    param_names = list(hyperparam_space.keys())
    
    for i, name in enumerate(param_names):
        bounds = hyperparam_space[name]
        params[name] = decode_hyperparam(name, individual[i], bounds)
    
    # Add fixed params
    if is_clf:
        params.update({
            'objective': 'binary',
            'metric': 'binary_logloss',
            'verbosity': -1,
            'random_state': 42,
            'n_jobs': LGBM_N_JOBS,
            'n_estimators': 10000
        })
    else:
        params.update({
            'objective': 'regression',
            'metric': 'mae',
            'verbosity': -1,
            'random_state': 42,
            'n_jobs': LGBM_N_JOBS,
            'n_estimators': 10000
        })
    
    # Decode feature selection (genes 11-107)
    feature_genes = individual[HYPERPARAM_GENES:]
    feature_mask = [gene > FEATURE_SELECTION_THRESHOLD for gene in feature_genes]
    selected_features = [f for f, use in zip(feature_names, feature_mask) if use]
    
    # Ensure minimum features
    if len(selected_features) < MIN_FEATURES:
        # Add features with highest gene values until we have MIN_FEATURES
        feature_scores = [(f, gene) for f, gene in zip(feature_names, feature_genes)]
        feature_scores.sort(key=lambda x: x[1], reverse=True)
        
        for feat, _ in feature_scores:
            if feat not in selected_features:
                selected_features.append(feat)
            if len(selected_features) >= MIN_FEATURES:
                break
    
    # Enforce maximum features (keep top features by gene value)
    if len(selected_features) > MAX_FEATURES:
        # Get gene values for selected features
        selected_with_scores = [(f, feature_genes[feature_names.index(f)]) for f in selected_features]
        selected_with_scores.sort(key=lambda x: x[1], reverse=True)
        selected_features = [f for f, _ in selected_with_scores[:MAX_FEATURES]]
    
    return params, selected_features


# ══════════════════════════════════════════════════════════════════════════════
# FITNESS EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def calculate_profit_fitness(probs, y_true, num_dates, threshold=FITNESS_THRESHOLD, kelly_fraction=0.15):
    """
    Bankroll simulation with VECTORIZED operations for speed.
    
    Args:
        probs: Predicted probabilities (numpy array)
        y_true: True labels (numpy array)
        num_dates: Number of dates evaluated (for min bet requirement)
        threshold: Probability threshold for betting
        kelly_fraction: Fraction of bankroll to bet (0.1 = 10% Kelly)
    
    Returns: (total_profit, num_bets, final_bankroll)
    """
    STARTING_BANKROLL = 1000.0
    MAX_STAKE = 150.0
    
    # Vectorized bet decisions
    over_bets = probs >= threshold
    under_bets = probs <= (1 - threshold)
    any_bet = over_bets | under_bets
    
    # Vectorized win/loss determination
    over_wins = over_bets & (y_true == 1)
    under_wins = under_bets & (y_true == 0)
    wins = over_wins | under_wins
    
    # Count bets
    num_bets = np.sum(any_bet)
    
    if num_bets == 0:
        # No bets placed - apply penalty
        penalty = num_dates * 20.0
        return -penalty, 0, STARTING_BANKROLL
    
    # For Kelly betting, we need sequential updates (bankroll changes each bet)
    # Use numba-style vectorization with cumulative operations
    
    # Extract only the bets we're making
    bet_indices = np.where(any_bet)[0]
    bet_wins = wins[bet_indices]
    
    # Simulate bankroll evolution
    bankroll = STARTING_BANKROLL
    bankrolls = np.zeros(len(bet_indices) + 1)
    bankrolls[0] = STARTING_BANKROLL
    
    for i, (idx, is_win) in enumerate(zip(bet_indices, bet_wins)):
        stake = min(bankroll * kelly_fraction, MAX_STAKE)
        if is_win:
            bankroll += stake * ODDS_PAYOUT
        else:
            bankroll -= stake
        bankrolls[i + 1] = bankroll
    
    final_bankroll = bankrolls[-1]
    total_profit = final_bankroll - STARTING_BANKROLL
    
    # SMOOTH PENALTY: Require at least 1 bet per day on average
    min_bets_required = num_dates
    if num_bets < min_bets_required:
        penalty = (min_bets_required - num_bets) * 20.0
        total_profit -= penalty
    
    return total_profit, num_bets, final_bankroll


def evaluate_individual(args):
    """Evaluate individual and return fitness + prediction cache"""
    global eval_history
    
    individual, X_full, y, game_df, weights, available_dates, is_clf, hyperparam_space, feature_names = args
    
    sig = tuple(np.round(individual, 4))
    
    # Sample 25 random dates
    np.random.seed(None)
    tuning_dates = np.random.choice(available_dates, size=min(25, len(available_dates)), replace=False)
    tuning_dates = sorted(tuning_dates)
    
    # Create features
    X_with_created, all_feature_names = create_features_from_recipes(X_full, individual, feature_names)
    params, selected_features = individual_to_params_and_features(
        individual, hyperparam_space, all_feature_names, is_clf
    )
    early_stopping_rounds = params.pop('early_stopping_rounds', 50)
    feature_indices = [all_feature_names.index(f) for f in selected_features]
    X = X_with_created[:, feature_indices]
    
    # Apply PCA if enabled
    if USE_PCA:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        pca = PCA(n_components=min(PCA_N_COMPONENTS, X.shape[1]))
        X = pca.fit_transform(X_scaled)
    
    # Collect predictions per date
    date_preds = {}  # {date: {'probs': [...], 'y_true': [...], 'profit': float}}
    total_profit = 0.0
    total_bets = 0
    
    for dt in tuning_dates:
        tr = game_df[DATE_COL] < (dt - pd.Timedelta(days=14))
        vl = (game_df[DATE_COL] >= (dt - pd.Timedelta(days=14))) & (game_df[DATE_COL] < dt)
        te = game_df[DATE_COL] == dt
        
        if tr.sum() < 50 or te.sum() < 2:
            continue
        
        if is_clf:
            model = lgb.LGBMClassifier(**params)
        else:
            model = lgb.LGBMRegressor(**params)
        
        try:
            if vl.sum() > 5:
                model.fit(
                    X[tr], y[tr],
                    sample_weight=weights[tr],
                    eval_set=[(X[vl], y[vl])],
                    callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)]
                )
            else:
                model.fit(X[tr], y[tr], sample_weight=weights[tr])
        except:
            continue
        
        if is_clf:
            if len(np.unique(y[te])) > 1:
                probs = model.predict_proba(X[te])[:, 1]
                y_true = y[te]
                
                # Calculate profit for this date
                profit, bets, _ = calculate_profit_fitness(
                    probs, y_true, 1, kelly_fraction=0.15
                )
                
                date_str = str(dt.date())
                date_preds[date_str] = {
                    'probs': probs.tolist(),
                    'y_true': y_true.tolist(),
                    'profit': profit
                }
                total_profit += profit
                total_bets += bets
    
    # Always return actual profit (no -999 cliff penalty)
    # GA can learn from negative profits better than from a cliff
    if len(date_preds) == 0:
        # No valid dates - return large negative but not -inf
        return (-10000.0, {}, sig)
    
    # Track in eval_history for compatibility
    eval_history[sig]['scores'].append(total_profit)
    eval_history[sig]['n_evals'] += 1
    
    return (total_profit, date_preds, sig)


# ══════════════════════════════════════════════════════════════════════════════
# KING-CHALLENGER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def calculate_cached_profit(date_preds, date_list):
    """Calculate total profit from cached predictions on specific dates"""
    total = 0.0
    for dt in date_list:
        if dt in date_preds:
            total += date_preds[dt]['profit']
    return total


def evaluate_on_specific_dates(individual, target_dates, X_full, y, game_df, weights, 
                                is_clf, hyperparam_space, feature_names):
    """Evaluate an individual on SPECIFIC dates (for challenger testing)"""
    X_with_created, all_feature_names = create_features_from_recipes(X_full, individual, feature_names)
    params, selected_features = individual_to_params_and_features(
        individual, hyperparam_space, all_feature_names, is_clf
    )
    early_stopping_rounds = params.pop('early_stopping_rounds', 50)
    feature_indices = [all_feature_names.index(f) for f in selected_features]
    X = X_with_created[:, feature_indices]
    
    # Apply PCA if enabled
    if USE_PCA:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        pca = PCA(n_components=min(PCA_N_COMPONENTS, X.shape[1]))
        X = pca.fit_transform(X_scaled)
    
    date_preds = {}
    total_profit = 0.0
    
    for dt in target_dates:
        if isinstance(dt, str):
            dt = pd.to_datetime(dt)
        
        tr = game_df[DATE_COL] < (dt - pd.Timedelta(days=14))
        vl = (game_df[DATE_COL] >= (dt - pd.Timedelta(days=14))) & (game_df[DATE_COL] < dt)
        te = game_df[DATE_COL] == dt
        
        if tr.sum() < 50 or te.sum() < 2:
            continue
        
        if is_clf:
            model = lgb.LGBMClassifier(**params)
        else:
            continue  # Skip regression for now
        
        try:
            if vl.sum() > 5:
                model.fit(
                    X[tr], y[tr],
                    sample_weight=weights[tr],
                    eval_set=[(X[vl], y[vl])],
                    callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)]
                )
            else:
                model.fit(X[tr], y[tr], sample_weight=weights[tr])
        except:
            continue
        
        probs = model.predict_proba(X[te])[:, 1]
        y_true = y[te]
        profit, _, _ = calculate_profit_fitness(probs, y_true, 1, kelly_fraction=0.15)
        
        date_str = str(dt.date()) if hasattr(dt, 'date') else dt
        date_preds[date_str] = {
            'probs': probs.tolist(),
            'y_true': y_true.tolist(),
            'profit': profit
        }
        total_profit += profit
    
    return total_profit, date_preds


def challenge_king(challenger_individual, challenger_preds, challenger_sig,
                   X_full, y, game_df, weights, is_clf, hyperparam_space, feature_names):
    """Challenge the King. Return True if challenger wins."""
    global king_state, princes, challenge_history, current_gen, failed_challengers

    # BLOCK REPEAT CHALLENGERS - Skip if this challenger already lost this generation
    if challenger_sig in failed_challengers:
        return False, "ALREADY_FAILED"

    # No King yet - challenger becomes King
    if king_state['individual'] is None:
        crown_new_king(challenger_individual, challenger_preds, challenger_sig)
        failed_challengers.clear()  # Reset failed challengers when new King crowned
        return True, "FIRST_KING"

    # Get all dates: King's survived dates + Challenger's new dates
    king_dates = set(king_state['cached_preds'].keys())
    challenger_dates = set(challenger_preds.keys())
    all_dates = king_dates | challenger_dates  # Union

    if len(king_dates) < 5:
        # King hasn't survived enough dates, challenger auto-wins
        crown_new_king(challenger_individual, challenger_preds, challenger_sig)
        failed_challengers.clear()  # Reset failed challengers when new King crowned
        return True, "KING_WEAK"

    # Evaluate King on challenger's NEW dates (dates King hasn't seen)
    new_dates_for_king = challenger_dates - king_dates
    if new_dates_for_king:
        king_new_profit, king_new_preds = evaluate_on_specific_dates(
            king_state['individual'], list(new_dates_for_king),
            X_full, y, game_df, weights, is_clf, hyperparam_space, feature_names
        )
        # Add King's new predictions to cache
        for dt, pred in king_new_preds.items():
            king_state['cached_preds'][dt] = pred
            king_state['survived_dates'].append(dt)
            king_state['cumulative_profit'] += pred['profit']
            king_state['n_dates'] += 1

    # Evaluate Challenger on King's dates (dates Challenger hasn't seen)
    new_dates_for_challenger = king_dates - challenger_dates
    if new_dates_for_challenger:
        challenger_old_profit, challenger_old_preds = evaluate_on_specific_dates(
            challenger_individual, list(new_dates_for_challenger),
            X_full, y, game_df, weights, is_clf, hyperparam_space, feature_names
        )
        # Merge into challenger's predictions
        for dt, pred in challenger_old_preds.items():
            challenger_preds[dt] = pred

    # Now both have predictions on ALL dates - calculate total profits
    king_total_profit = calculate_cached_profit(king_state['cached_preds'], list(all_dates))
    challenger_total_profit = calculate_cached_profit(challenger_preds, list(all_dates))

    # Log challenge
    challenge_record = {
        'gen': current_gen,
        'challenger_profit_random': sum(p['profit'] for p in challenger_preds.values()),
        'challenger_profit_test': challenger_total_profit,
        'king_profit_test': king_total_profit,
        'test_dates': len(all_dates),
        'result': 'WIN' if challenger_total_profit > king_total_profit else 'LOSS'
    }
    challenge_history.append(challenge_record)

    # Print challenge details
    print(f"\n  ⚔️{'═' * 50}⚔️")
    print(f"  │ CHALLENGE AT GENERATION {current_gen}")
    print(
        f"  │ Total test dates: {len(all_dates)} (King: {len(king_dates)}, Challenger: {len(challenger_dates)}, Overlap: {len(king_dates & challenger_dates)})")
    print(f"  │ King profit on ALL dates:       ${king_total_profit:.0f}")
    print(f"  │ Challenger profit on ALL dates: ${challenger_total_profit:.0f}")
    print(f"  │ Difference: ${challenger_total_profit - king_total_profit:+.0f}")

    # Head-to-head: Challenger wins if profit > King (no margin needed)
    if challenger_total_profit > king_total_profit:
        print(f"  │ 👑 CHALLENGER WINS! New King crowned!")
        print(f"  ⚔️{'═' * 50}⚔️")

        # Dethrone King!
        dethrone_king()
        crown_new_king(challenger_individual, challenger_preds, challenger_sig)

        # CLEAR failed challengers list when King is dethroned
        failed_challengers.clear()

        return True, f"DETHRONED (${challenger_total_profit:.0f} > ${king_total_profit:.0f})"
    else:
        print(f"  │ 🛡️ King defends throne!")
        print(f"  ⚔️{'═' * 50}⚔️")

        # ADD FAILED CHALLENGER to blocklist
        failed_challengers.add(challenger_sig)

        return False, f"KING_SURVIVES (${king_total_profit:.0f} > ${challenger_total_profit:.0f})"


def crown_new_king(individual, date_preds, sig):
    """Crown a new King"""
    global king_state
    
    king_state['individual'] = list(individual)
    king_state['survived_dates'] = list(date_preds.keys())
    king_state['cached_preds'] = date_preds.copy()
    king_state['cumulative_profit'] = sum(p['profit'] for p in date_preds.values())
    king_state['n_dates'] = len(date_preds)
    king_state['signature'] = sig
    
    print(f"\n👑 NEW KING CROWNED!")
    print(f"   Dates survived: {king_state['n_dates']}")
    print(f"   Cumulative profit: ${king_state['cumulative_profit']:.0f}")


def dethrone_king():
    """Demote current King to Prince"""
    global king_state, princes
    
    if king_state['individual'] is not None:
        # Add to princes list
        princes.append(king_state.copy())
        
        # Keep only top MAX_PRINCES by cumulative profit
        princes.sort(key=lambda x: x['cumulative_profit'], reverse=True)
        princes = princes[:MAX_PRINCES]
        
        print(f"\n🤴 King demoted to Prince (now {len(princes)} princes)")


def test_ensemble():
    """Test ensemble of King + all Princes on overlapping dates"""
    global king_state, princes
    
    if not princes or king_state['individual'] is None:
        return
    
    print(f"\n{'='*60}")
    print("ENSEMBLE ANALYSIS")
    print(f"{'='*60}")
    
    # Find overlapping dates
    king_dates = set(king_state['cached_preds'].keys())
    
    for i, prince in enumerate(princes):
        prince_dates = set(prince['cached_preds'].keys())
        overlap = king_dates & prince_dates
        
        if len(overlap) < 5:
            print(f"  Prince {i+1}: Insufficient overlap ({len(overlap)} dates)")
            continue
        
        # Calculate ensemble profit on overlapping dates
        king_profit = 0.0
        prince_profit = 0.0
        ensemble_profit = 0.0
        
        for dt in overlap:
            king_probs = np.array(king_state['cached_preds'][dt]['probs'])
            prince_probs = np.array(prince['cached_preds'][dt]['probs'])
            y_true = np.array(king_state['cached_preds'][dt]['y_true'])
            
            # Simple mean ensemble
            ensemble_probs = (king_probs + prince_probs) / 2
            
            k_profit, _, _ = calculate_profit_fitness(king_probs, y_true, 1, kelly_fraction=0.15)
            p_profit, _, _ = calculate_profit_fitness(prince_probs, y_true, 1, kelly_fraction=0.15)
            e_profit, _, _ = calculate_profit_fitness(ensemble_probs, y_true, 1, kelly_fraction=0.15)
            
            king_profit += k_profit
            prince_profit += p_profit
            ensemble_profit += e_profit
        
        print(f"\n  Prince {i+1} vs King ({len(overlap)} overlapping dates):")
        print(f"    King alone:     ${king_profit:.0f}")
        print(f"    Prince alone:   ${prince_profit:.0f}")
        print(f"    Ensemble:       ${ensemble_profit:.0f}")
        
        improvement = (ensemble_profit - max(king_profit, prince_profit)) / abs(max(king_profit, prince_profit) + 1) * 100
        print(f"    Ensemble lift:  {improvement:+.1f}%")


# ══════════════════════════════════════════════════════════════════════════════
# GA COMPONENTS (SAME AS V8)
# ══════════════════════════════════════════════════════════════════════════════



class EvolutionMonitor:
    def __init__(self, window_size=GA_STAGNATION_WINDOW):
        self.fitness_history = deque(maxlen=window_size)
        self.diversity_history = deque(maxlen=window_size)
        self.best_fitness_ever = -float('inf')
        self.generations_since_improvement = 0
    
    def update(self, population, best_fitness):
        self.fitness_history.append(best_fitness)
        
        sigs = set(tuple(np.round(ind, 4)) for ind in population)
        diversity = len(sigs) / len(population)
        self.diversity_history.append(diversity)
        
        if best_fitness > self.best_fitness_ever * 1.001:
            self.best_fitness_ever = best_fitness
            self.generations_since_improvement = 0
        else:
            self.generations_since_improvement += 1
    
    def is_stagnant(self):
        return self.generations_since_improvement >= GA_STAGNATION_WINDOW


def mutate_gaussian(individual, sigma=0.1, indpb=0.3):
    """Gaussian mutation with boundary reflection"""
    for i in range(len(individual)):
        if random.random() < indpb:
            individual[i] += random.gauss(0, sigma)
            if individual[i] < 0:
                individual[i] = abs(individual[i])
            elif individual[i] > 1:
                individual[i] = 2 - individual[i]
            individual[i] = np.clip(individual[i], 0.0, 1.0)
    return individual,


def crossover_blend(ind1, ind2, alpha=0.3):
    """BLX-alpha crossover"""
    for i in range(len(ind1)):
        if random.random() < 0.5:
            x1, x2 = ind1[i], ind2[i]
            gamma = (1 + 2 * alpha) * random.random() - alpha
            ind1[i] = (1 - gamma) * x1 + gamma * x2
            ind2[i] = gamma * x1 + (1 - gamma) * x2
            ind1[i] = np.clip(ind1[i], 0.0, 1.0)
            ind2[i] = np.clip(ind2[i], 0.0, 1.0)
    return ind1, ind2


def save_ga_checkpoint(pop, monitor, gen, checkpoint_path):
    checkpoint_data = {
        'population': pop,
        'king_state': king_state,
        'princes': princes,
        'monitor': monitor,
        'generation': gen,
        'eval_history': dict(eval_history),
        'challenge_history': challenge_history
    }
    with open(checkpoint_path, 'wb') as f:
        pickle.dump(checkpoint_data, f)
    print(f"  ✓ GA checkpoint saved at generation {gen}")


def load_ga_checkpoint(checkpoint_path):
    global king_state, princes, eval_history, challenge_history
    
    if not Path(checkpoint_path).exists():
        return None, None, 0
    
    try:
        with open(checkpoint_path, 'rb') as f:
            data = pickle.load(f)
        
        if 'king_state' in data:
            king_state.update(data['king_state'])
        if 'princes' in data:
            princes.extend(data['princes'])
        if 'eval_history' in data:
            eval_history.update(data['eval_history'])
        if 'challenge_history' in data:
            challenge_history.extend(data['challenge_history'])
        
        return data['population'], data['monitor'], data['generation']
    except Exception as e:
        print(f"  ⚠ Checkpoint load failed: {e}")
        return None, None, 0


# ══════════════════════════════════════════════════════════════════════════════
# MAIN GA OPTIMIZATION
# ══════════════════════════════════════════════════════════════════════════════

def run_ga_optimization(X, y, game_df, weights, available_dates, feature_names, is_clf=True):
    """Main GA with joint hyperparameter + feature selection"""
    global current_gen, failed_challengers
    hyperparam_space = HYPERPARAM_SPACE_CLF if is_clf else HYPERPARAM_SPACE_REG
    model_type = "Classifier" if is_clf else "Regressor"

    print(f"\n{'=' * 80}")
    print(f"GA OPTIMIZATION: {model_type} (HYPERPARAMS + FEATURES)")
    print(f"{'=' * 80}")
    print(f"Population: {GA_POP_SIZE}, Generations: {GA_N_GENERATIONS}")
    print(f"Individual Size: {TOTAL_GENES} genes ({HYPERPARAM_GENES} hyperparams + {FEATURE_GENES} features)")
    print(f"Available Features: {len(feature_names)}")
    print(f"Min Features Required: {MIN_FEATURES}")
    print(f"Available Dates for Sampling: {len(available_dates)} (25 random per evaluation)")

    # Setup DEAP
    if not hasattr(creator, "FitnessMax"):
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "Individual"):
        creator.create("Individual", list, fitness=creator.FitnessMax)

    toolbox = base.Toolbox()
    toolbox.register("attr_float", random.random)
    toolbox.register("individual", tools.initRepeat, creator.Individual,
                     toolbox.attr_float, n=TOTAL_GENES)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("mate", crossover_blend, alpha=0.3)
    toolbox.register("mutate", mutate_gaussian, sigma=0.1, indpb=GA_MUTATION_RATE)
    toolbox.register("select", tools.selTournament, tournsize=3)

    # Initialize or load checkpoint
    checkpoint_path = os.path.join(OUTPUT_DIR, f"{model_type.lower()}_{GA_CHECKPOINT_FILE}")
    pop, monitor, start_gen = load_ga_checkpoint(checkpoint_path)

    if pop is None:
        print(f"\n  Initializing fresh population...")
        pop = toolbox.population(n=GA_POP_SIZE)
        monitor = EvolutionMonitor()
        start_gen = 0
    else:
        print(f"\n  ✓ Loaded checkpoint from generation {start_gen}")

    print(f"\n  Starting evolution with {N_CORES} cores...")

    with Pool(N_CORES) as pool:
        # Initial evaluation
        invalid = [ind for ind in pop if not ind.fitness.valid]
        if invalid:
            print(f"  Evaluating {len(invalid)} individuals (Gen {start_gen})...")
            eval_args = [(ind, X, y, game_df, weights, available_dates, is_clf, hyperparam_space, feature_names)
                         for ind in invalid]
            results = list(tqdm(pool.imap(evaluate_individual, eval_args),
                                total=len(invalid), desc="Initial Eval"))

            for ind, result in zip(invalid, results):
                profit, date_preds, sig = result
                ind.fitness.values = (profit,)
                ind.date_preds = date_preds
                ind.signature = sig

                # Challenge the King! (Accept any finite profit)
                if profit > -float('inf'):
                    won, reason = challenge_king(
                        ind, date_preds, sig,
                        X, y, game_df, weights, is_clf, hyperparam_space, feature_names
                    )

        # Get best fitness from King or population
        if king_state['individual'] is not None:
            best_fitness = king_state['cumulative_profit']
        else:
            valid_pop = [ind for ind in pop if ind.fitness.valid and ind.fitness.values[0] > 0]
            best_fitness = max((ind.fitness.values[0] for ind in valid_pop), default=-float('inf'))
        monitor.update(pop, best_fitness)

        # Evolution loop
        for gen in range(start_gen + 1, GA_N_GENERATIONS + 1):
            current_gen = gen

            # CLEAR failed challengers at the start of each generation
            failed_challengers.clear()
            print(f"\n{'=' * 60}")
            print(f"GENERATION {gen} - Failed challengers list cleared")
            print(f"{'=' * 60}")

            # Stagnation handling
            if monitor.is_stagnant():
                print(f"\n  ⚠ Stagnation detected! Injecting diversity...")
                n_inject = int(GA_POP_SIZE * GA_STAGNATION_INJECT)
                for i in range(len(pop) - n_inject, len(pop)):
                    pop[i] = toolbox.individual()
                    del pop[i].fitness.values

            # Selection
            offspring = toolbox.select(pop, len(pop) - GA_ELITE_SIZE)
            offspring = list(map(toolbox.clone, offspring))

            # Crossover
            for child1, child2 in zip(offspring[::2], offspring[1::2]):
                if random.random() < GA_CROSSOVER_RATE:
                    toolbox.mate(child1, child2)
                    del child1.fitness.values
                    del child2.fitness.values

            # Mutation
            for mutant in offspring:
                if random.random() < GA_MUTATION_RATE:
                    toolbox.mutate(mutant)
                    del mutant.fitness.values

            # Elitism
            elite = tools.selBest(pop, GA_ELITE_SIZE)
            offspring.extend(elite)

            # Elitism: inject King into population
            if king_state['individual'] is not None:
                king_clone = creator.Individual(king_state['individual'])
                king_clone.fitness.values = (king_state['cumulative_profit'],)
                offspring[0] = king_clone  # Replace first slot
            invalid = [ind for ind in offspring if not ind.fitness.valid]
            if invalid:
                eval_args = [(ind, X, y, game_df, weights, available_dates, is_clf, hyperparam_space, feature_names)
                             for ind in invalid]
                results = list(tqdm(pool.imap(evaluate_individual, eval_args),
                                    total=len(invalid), desc=f"Gen {gen}", leave=False))

                for ind, result in zip(invalid, results):
                    profit, date_preds, sig = result
                    ind.fitness.values = (profit,)
                    # Store predictions for potential challenge
                    ind.date_preds = date_preds
                    ind.signature = sig

            # CHALLENGE PHASE: Only the best non-King individual challenges
            # (This is OUTSIDE the evaluation loop)
            valid_challengers = [
                ind for ind in offspring
                if ind.fitness.valid
                   and ind.fitness.values[0] > -float('inf')
                   and hasattr(ind, 'signature')
                   and ind.signature != king_state.get('signature')
            ]

            if valid_challengers:
                valid_challengers.sort(key=lambda x: x.fitness.values[0], reverse=True)
                prince_challenger = valid_challengers[0]

                print(
                    f"\n  👤 Prince Challenger (Gen {gen}) - Profit on random dates: ${prince_challenger.fitness.values[0]:.0f}")

                won, reason = challenge_king(
                    prince_challenger,
                    prince_challenger.date_preds,
                    prince_challenger.signature,
                    X, y, game_df, weights, is_clf, hyperparam_space, feature_names
                )

                if won:
                    print(f"  ✓ Challenge result: {reason}")
                else:
                    print(f"  ✗ Challenge result: {reason}")

            # Update
            pop[:] = offspring
            
            # Get best fitness from King or population
            if king_state['individual'] is not None:
                best_fitness = king_state['cumulative_profit']
            else:
                valid_pop = [ind for ind in pop if ind.fitness.valid and ind.fitness.values[0] > 0]
                best_fitness = max((ind.fitness.values[0] for ind in valid_pop), default=-float('inf'))
            monitor.update(pop, best_fitness)

            # Progress
            diversity = monitor.diversity_history[-1] if monitor.diversity_history else 0
            print(f"  Gen {gen:3d}/{GA_N_GENERATIONS} | King Profit: ${best_fitness:.0f} | "
                  f"King Dates: {king_state['n_dates']} | Princes: {len(princes)} | "
                  f"Diversity: {diversity:.2f}")

            # Checkpoint
            if gen % GA_CHECKPOINT_INTERVAL == 0:
                save_ga_checkpoint(pop, monitor, gen, checkpoint_path)

    # Extract best from King
    if king_state['individual'] is None:
        print("\n⚠ ERROR: No King found!")
        return None

    best_individual = king_state['individual']
    best_params, best_features = individual_to_params_and_features(
        best_individual, hyperparam_space, feature_names, is_clf
    )

    print(f"\n{'=' * 80}")
    print(f"GA OPTIMIZATION COMPLETE")
    print(f"{'=' * 80}")
    print(f"King's Cumulative Profit: ${king_state['cumulative_profit']:.0f}")
    print(f"King's Dates Survived: {king_state['n_dates']}")
    print(f"Features Selected: {len(best_features)}/{len(feature_names)}")

    # Run ensemble analysis
    test_ensemble()

    result = best_params.copy()
    result['selected_features'] = best_features
    return result


# ══════════════════════════════════════════════════════════════════════════════
# MAIN RUNNER
# ══════════════════════════════════════════════════════════════════════════════

def run_v12():
    """Main execution pipeline"""
    X, y_clf, y_reg, game_df, weights, feature_names = load_and_prepare_data()
    
    holdout_dt = pd.to_datetime(HOLDOUT_START)
    available_dates = sorted(game_df[game_df[DATE_COL] < holdout_dt][DATE_COL].unique())
    
    print(f"\n{'=' * 80}")
    print(f"TUNING PHASE: {len(available_dates)} dates available for random sampling")
    print(f"Each evaluation samples 25 random dates from this pool")
    print(f"{'=' * 80}")
    
    # 1. TUNE CLASSIFIER
    clf_path = os.path.join(OUTPUT_DIR, CLF_PARAMS_FILE)
    if not os.path.exists(clf_path):
        best_clf = run_ga_optimization(X, y_clf, game_df, weights, available_dates, feature_names, is_clf=True)
        with open(clf_path, 'w') as f:
            json.dump(best_clf, f, indent=4)
    else:
        print(f"\n[GA] Loading CLF params from {clf_path}")
        with open(clf_path, 'r') as f:
            best_clf = json.load(f)
    
    # 2. TUNE REGRESSOR
    reg_path = os.path.join(OUTPUT_DIR, REG_PARAMS_FILE)
    if not os.path.exists(reg_path):
        best_reg = run_ga_optimization(X, y_reg, game_df, weights, available_dates, feature_names, is_clf=False)
        with open(reg_path, 'w') as f:
            json.dump(best_reg, f, indent=4)
    else:
        print(f"\n[GA] Loading REG params from {reg_path}")
        with open(reg_path, 'r') as f:
            best_reg = json.load(f)
    
    # 3. HOLDOUT EVALUATION
    es_clf = best_clf.get('early_stopping_rounds', 50)
    es_reg = best_reg.get('early_stopping_rounds', 50)
    
    clf_features = best_clf.pop('selected_features')
    reg_features = best_reg.pop('selected_features')
    
    best_clf_model = {k: v for k, v in best_clf.items() if k != 'early_stopping_rounds'}
    best_reg_model = {k: v for k, v in best_reg.items() if k != 'early_stopping_rounds'}
    
    # Get feature indices
    clf_feature_indices = [feature_names.index(f) for f in clf_features]
    reg_feature_indices = [feature_names.index(f) for f in reg_features]
    
    X_clf = X[:, clf_feature_indices]
    X_reg = X[:, reg_feature_indices]
    
    print(f"\n{'=' * 80}")
    print(f"HOLDOUT EVALUATION PHASE")
    print(f"{'=' * 80}")
    print(f"CLF using {len(clf_features)} features")
    print(f"REG using {len(reg_features)} features")
    
    checkpoint_path = os.path.join(OUTPUT_DIR, CHECKPOINT_FILENAME)
    results = []
    holdout_dates = sorted(game_df[game_df[DATE_COL] >= holdout_dt][DATE_COL].unique())
    
    for dt in tqdm(holdout_dates, desc="Walk-Forward Progress"):
        tr = game_df[DATE_COL] < (dt - pd.Timedelta(days=14))
        vl = (game_df[DATE_COL] >= (dt - pd.Timedelta(days=14))) & (game_df[DATE_COL] < dt)
        te = game_df[DATE_COL] == dt
        
        if tr.sum() < 50 or te.sum() < 2:
            continue
        
        clf = lgb.LGBMClassifier(**best_clf_model)
        reg = lgb.LGBMRegressor(**best_reg_model)
        
        try:
            if vl.sum() > 5:
                clf.fit(
                    X_clf[tr], y_clf[tr],
                    sample_weight=weights[tr],
                    eval_set=[(X_clf[vl], y_clf[vl])],
                    callbacks=[lgb.early_stopping(es_clf, verbose=False)]
                )
                reg.fit(
                    X_reg[tr], y_reg[tr],
                    sample_weight=weights[tr],
                    eval_set=[(X_reg[vl], y_reg[vl])],
                    callbacks=[lgb.early_stopping(es_reg, verbose=False)]
                )
            else:
                clf.fit(X_clf[tr], y_clf[tr], sample_weight=weights[tr])
                reg.fit(X_reg[tr], y_reg[tr], sample_weight=weights[tr])
        except Exception as e:
            print(f"Warning: Failed to fit models for {dt.date()}: {e}")
            continue
        
        probs = clf.predict_proba(X_clf[te])[:, 1]
        preds_m = reg.predict(X_reg[te])
        
        for i, idx in enumerate(np.where(te)[0]):
            results.append({
                'date': dt.date(),
                'game_id': game_df.iloc[idx]['game_id'],
                'target_over': int(y_clf[idx]),
                'prob_over': float(probs[i]),
                'target_margin': float(y_reg[idx]),
                'pred_margin': float(preds_m[i]),
                'vegas_line': float(game_df.iloc[idx]['VegasLine'])
            })
    
    preds_df = pd.DataFrame(results)
    preds_df.to_csv(checkpoint_path, index=False)
    
    # Print results (same as V8)
    print(f"\n{'=' * 80}")
    print(f"FINAL RESULTS")
    print(f"{'=' * 80}")
    
    overall_auc = roc_auc_score(preds_df['target_over'], preds_df['prob_over'])
    overall_mae = mean_absolute_error(preds_df['target_margin'], preds_df['pred_margin'])
    
    print(f"\n✓ Overall Holdout AUC: {overall_auc:.4f}")
    print(f"✓ Overall Holdout Margin MAE: {overall_mae:.2f}")
    print(f"✓ Total Predictions: {len(preds_df):,}")
    print(f"✓ Date Range: {preds_df['date'].min()} to {preds_df['date'].max()}")
    
    # Precision by threshold
    print(f"\n{'='*80}")
    print("PRECISION BY PROBABILITY THRESHOLD")
    print(f"{'='*80}\n")
    
    precision_results = []
    for thresh in np.arange(0.45, 0.75, 0.05):
        over_mask = preds_df['prob_over'] >= thresh
        if over_mask.sum() > 0:
            wins = (preds_df[over_mask]['target_over'] == 1).sum()
            cnt = over_mask.sum()
            wr = wins / cnt
            roi = (wins * ODDS_MULT - (cnt - wins)) / cnt
            precision_results.append(['OVER', f">={thresh:.2f}", cnt, f"{wr:.1%}", f"{roi:+.1%}"])
        
        under_mask = preds_df['prob_over'] <= (1 - thresh)
        if under_mask.sum() > 0:
            wins = (preds_df[under_mask]['target_over'] == 0).sum()
            cnt = under_mask.sum()
            wr = wins / cnt
            roi = (wins * ODDS_MULT - (cnt - wins)) / cnt
            precision_results.append(['UNDER', f"<={1-thresh:.2f}", cnt, f"{wr:.1%}", f"{roi:+.1%}"])
    
    print(tabulate(precision_results, headers=["Side", "Threshold", "Bets", "WinRate", "ROI"], tablefmt="grid"))
    
    # Bankroll simulation
    print(f"\n{'='*80}")
    print("BANKROLL SIMULATION")
    print(f"{'='*80}\n")
    
    sim_results = []
    for kelly in [0.1, 0.15, 0.2, 0.25]:
        for thresh in [0.50, 0.52, 0.55, 0.58, 0.60]:
            bank = STARTING_BANKROLL
            bets = 0
            wins = 0
            
            for _, row in preds_df.iterrows():
                if row['prob_over'] >= thresh:
                    bets += 1
                    stake = min(bank * kelly, MAX_STAKE_CAP)
                    if row['target_over'] == 1:
                        wins += 1
                        bank += stake * ODDS_MULT
                    else:
                        bank -= stake
                
                elif row['prob_over'] <= (1 - thresh):
                    bets += 1
                    stake = min(bank * kelly, MAX_STAKE_CAP)
                    if row['target_over'] == 0:
                        wins += 1
                        bank += stake * ODDS_MULT
                    else:
                        bank -= stake
            
            if bets > 0:
                wr = wins / bets
                roi = (bank - STARTING_BANKROLL) / STARTING_BANKROLL
                sim_results.append([
                    f"P>={thresh:.2f}", f"{kelly:.0%}", bets, 
                    f"{wr:.1%}", f"${bank:,.0f}", f"{roi:+.1%}"
                ])
    
    print(tabulate(sim_results, 
                   headers=["Thresh", "Kelly", "Bets", "WinRate", "Final$", "ROI"],
                   tablefmt="grid"))
    
    print(f"\n{'='*80}")
    print("COMPLETE!")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    print("=" * 80)
    print("WALK-FORWARD V14 - KING-CHALLENGER SYSTEM")
    print("=" * 80)
    run_v12()
