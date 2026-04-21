"""
Optuna Hyperparameter Optimization for LightGBM
1000 trials with comprehensive parameter search including rare parameters
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import optuna
from sklearn.metrics import mean_absolute_error
import time
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("OPTUNA HYPERPARAMETER OPTIMIZATION - LIGHTGBM")
print("=" * 80)

# Load data
print("\n[1/3] Loading data...")
df = pd.read_parquet('nba_features_complete.parquet')

# Define target and features
target = 'dk_points'
exclude_cols = [
    'dk_points', 'player_id', 'player_name', 'game_id', 'game_date', 
    'season', 'team_abbreviation', 'team_name', 'wl', 'matchup',
    'opponent', 'pts', 'reb', 'ast', 'stl', 'blk', 'tov', 'fg3m',
    'fgm', 'fga', 'fg_pct', 'fg3a', 'fg3_pct', 'ftm', 'fta', 'ft_pct',
    'oreb', 'dreb', 'pf', 'plus_minus', 'min'
]
feature_cols = [col for col in df.columns if col not in exclude_cols]

# Split by season
df = df.sort_values('game_date')
train_df = df[df['season'] <= 2023].copy()
test_df = df[df['season'] >= 2024].copy()

X_train = train_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
y_train = train_df[target]
X_test = test_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
y_test = test_df[target]

print(f"  ✓ Train: {len(X_train):,} rows")
print(f"  ✓ Test: {len(X_test):,} rows")
print(f"  ✓ Features: {len(feature_cols)}")

# Baseline performance
BASELINE_MAE = 7.629

print(f"\n[2/3] Starting Optuna optimization...")
print(f"  Baseline MAE: {BASELINE_MAE:.3f}")
print(f"  Trials: 1000")
print(f"  Objective: Minimize MAE on validation set")

def objective(trial):
    """Optuna objective with comprehensive LightGBM parameters"""
    
    # Core parameters
    params = {
        'objective': 'regression',
        'metric': 'l1',
        'verbosity': -1,
        'seed': 42,
        'n_jobs': 32,
        'boosting_type': trial.suggest_categorical('boosting_type', ['gbdt', 'dart', 'goss']),
        
        # Learning parameters
        'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.3, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 20, 500),
        'max_depth': trial.suggest_int('max_depth', 3, 15),
        
        # Data sampling
        'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 20, 500),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 200),
        'min_sum_hessian_in_leaf': trial.suggest_float('min_sum_hessian_in_leaf', 1e-3, 20.0, log=True),
        
        # Feature sampling
        'feature_fraction': trial.suggest_float('feature_fraction', 0.3, 1.0),
        'feature_fraction_bynode': trial.suggest_float('feature_fraction_bynode', 0.3, 1.0),
        
        # Regularization
        'lambda_l1': trial.suggest_float('lambda_l1', 1e-8, 10.0, log=True),
        'lambda_l2': trial.suggest_float('lambda_l2', 1e-8, 10.0, log=True),
        'min_gain_to_split': trial.suggest_float('min_gain_to_split', 0.0, 5.0),
        'max_delta_step': trial.suggest_float('max_delta_step', 0.0, 5.0),
        
        # Binning
        'max_bin': trial.suggest_int('max_bin', 63, 512),
        'min_data_in_bin': trial.suggest_int('min_data_in_bin', 1, 20),
        
        # Tree constraints
        'max_cat_threshold': trial.suggest_int('max_cat_threshold', 16, 128),
        'cat_l2': trial.suggest_float('cat_l2', 1.0, 20.0),
        'cat_smooth': trial.suggest_float('cat_smooth', 1.0, 100.0),
        
        # Path smoothing (less common)
        'path_smooth': trial.suggest_float('path_smooth', 0.0, 10.0),
        
        # Extra trees (less common)
        'extra_trees': trial.suggest_categorical('extra_trees', [True, False]),
        
        # Monotone constraints support
        'monotone_constraints_method': trial.suggest_categorical('monotone_constraints_method', ['basic', 'intermediate', 'advanced']),
    }
    
    # DART-specific parameters
    if params['boosting_type'] == 'dart':
        params['drop_rate'] = trial.suggest_float('drop_rate', 0.0, 0.5)
        params['max_drop'] = trial.suggest_int('max_drop', 1, 50)
        params['skip_drop'] = trial.suggest_float('skip_drop', 0.0, 0.8)
        params['uniform_drop'] = trial.suggest_categorical('uniform_drop', [True, False])
        params['xgboost_dart_mode'] = trial.suggest_categorical('xgboost_dart_mode', [True, False])
    
    # GOSS-specific parameters
    if params['boosting_type'] == 'goss':
        params['top_rate'] = trial.suggest_float('top_rate', 0.1, 0.5)
        params['other_rate'] = trial.suggest_float('other_rate', 0.05, 0.3)
    
    # Bagging parameters (only for GBDT and DART, not GOSS)
    if params['boosting_type'] in ['gbdt', 'dart']:
        params['bagging_fraction'] = trial.suggest_float('bagging_fraction', 0.3, 1.0)
        params['bagging_freq'] = trial.suggest_int('bagging_freq', 1, 10)
    
    # Additional advanced parameters
    params['max_cat_to_onehot'] = trial.suggest_int('max_cat_to_onehot', 2, 8)
    
    # Linear tree (experimental)
    params['linear_tree'] = trial.suggest_categorical('linear_tree', [True, False])
    
    # Create validation split from training data
    val_size = int(len(X_train) * 0.2)
    X_tr = X_train.iloc[:-val_size]
    y_tr = y_train.iloc[:-val_size]
    X_val = X_train.iloc[-val_size:]
    y_val = y_train.iloc[-val_size:]
    
    # Train
    train_data = lgb.Dataset(X_tr, label=y_tr)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    model = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[val_data],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=False),
            lgb.log_evaluation(period=0)
        ]
    )
    
    # Predict on validation
    y_pred = model.predict(X_val, num_iteration=model.best_iteration)
    mae = mean_absolute_error(y_val, y_pred)
    
    return mae

# Create study
study = optuna.create_study(
    direction='minimize',
    sampler=optuna.samplers.TPESampler(seed=42, multivariate=True),
    pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=5)
)

# Optimize
start_time = time.time()
study.optimize(objective, n_trials=1000, show_progress_bar=True, n_jobs=1)
elapsed = time.time() - start_time

print(f"\n[3/3] Optimization complete!")
print(f"  Time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
print(f"  Best trial: {study.best_trial.number}")
print(f"  Best validation MAE: {study.best_value:.3f}")

# Train final model with best parameters
print("\nTraining final model with best parameters...")
best_params = study.best_params
best_params.update({
    'objective': 'regression',
    'metric': 'l1',
    'verbosity': -1,
    'seed': 42,
    'n_jobs': 32
})

train_data = lgb.Dataset(X_train, label=y_train)
test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

final_model = lgb.train(
    best_params,
    train_data,
    num_boost_round=1000,
    valid_sets=[train_data, test_data],
    valid_names=['train', 'test'],
    callbacks=[
        lgb.early_stopping(stopping_rounds=50, verbose=False),
        lgb.log_evaluation(period=0)
    ]
)

# Final evaluation
y_train_pred = final_model.predict(X_train, num_iteration=final_model.best_iteration)
y_test_pred = final_model.predict(X_test, num_iteration=final_model.best_iteration)

train_mae = mean_absolute_error(y_train, y_train_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)

print("\n" + "=" * 80)
print("FINAL RESULTS")
print("=" * 80)
print(f"\nBaseline:")
print(f"  Test MAE: {BASELINE_MAE:.3f}")
print(f"\nOptimized:")
print(f"  Train MAE: {train_mae:.3f}")
print(f"  Test MAE:  {test_mae:.3f}")
print(f"  Improvement: {BASELINE_MAE - test_mae:+.3f} ({(BASELINE_MAE - test_mae) / BASELINE_MAE * 100:+.2f}%)")

print("\n" + "=" * 80)
print("BEST PARAMETERS")
print("=" * 80)
for key, value in sorted(best_params.items()):
    print(f"{key:40s} {value}")

# Save
final_model.save_model('lgbm_optimized_model.txt')
print("\n✓ Optimized model saved to: lgbm_optimized_model.txt")

# Save study
import joblib
joblib.dump(study, 'optuna_study.pkl')
print("✓ Optuna study saved to: optuna_study.pkl")

print("=" * 80)
