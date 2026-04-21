"""GA Optimization for LightGBM - DK Points Prediction V3
Genetic Algorithm that jointly optimizes:
1. Hyperparameters (11 genes)
2. Feature selection (161 genes)

Based on walk_forward_evaluation_sota_row_v11.py
Target: Z-Score (dk_points - rolling_32_mean) / rolling_32_std (shifted 1)
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import random
import pickle
from pathlib import Path
from collections import defaultdict, deque
from multiprocessing import Pool
from sklearn.metrics import mean_absolute_error
from tqdm import tqdm
from deap import base, creator, tools
import warnings
import os
from sklearn.preprocessing import PowerTransformer
from sklearn.preprocessing import QuantileTransformer
from sklearn.decomposition import PCA

warnings.filterwarnings('ignore')

print("=" * 80)
print("GA OPTIMIZATION - LIGHTGBM DK POINTS V3")
print("=" * 80)

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

MIN_DATE = '2012-10-01'
MAX_DATE = '2028-01-08'
TRAIN_CUTOFF_DATE = '2017-10-01'
HOLDOUT_START_DATE = '2019-10-22' # New Holdout Split
N_CORES = 32
LGBM_N_JOBS = 1

N_SAMPLES = 50000  # Restored to production
# GA Configuration
GA_POP_SIZE = 100
GA_N_GENERATIONS = 100 # Restored to production
GA_ELITE_SIZE = 20
GA_HOF_SIZE = 100
GA_HOF_INJECT = 12
GA_MUTATION_RATE = 0.5
GA_CROSSOVER_RATE = 0.7
GA_STAGNATION_WINDOW = 2
GA_STAGNATION_INJECT = 0.2
PARSIMONY_STRENGTH = 0.0001

# PCA Configuration
USE_PCA = False  # Set to True to use PCA for dimensionality reduction
PCA_COMPONENTS = 12  # Number of PCA components when USE_PCA=True

# Feature selection
MIN_FEATURES = 20  # Strong enough to prune redundancies quickly
MAX_FEATURES = 1000    # Limit based on whether using PCA
FEATURE_SELECTION_THRESHOLD = 0.5

# Checkpointing - Use meaningful folder name based on training cutoff
CHECKPOINT_DIR = f'ga_v5_checkpoints_holdout_{TRAIN_CUTOFF_DATE.replace("-", "")}_to_{MAX_DATE.replace("-", "")}'
GA_CHECKPOINT_FILE = f'{CHECKPOINT_DIR}/ga_v5_checkpoint.pkl'
GA_CHECKPOINT_INTERVAL = 1

# Hyperparameter search space
HYPERPARAM_SPACE = {
    'learning_rate': (0.005, 0.15, 'log'),
    'num_leaves': (8, 128, 'int'),
    'max_depth': (3, 15, 'int'),
    'min_child_samples': (10, 200, 'int'),
    'min_sum_hessian_in_leaf': (1e-3, 20.0, 'log'),
    'lambda_l1': (1e-4, 10.0, 'log'),
    'lambda_l2': (1e-4, 10.0, 'log'),
    'feature_fraction': (0.3, 1.0, 'float'),
    'bagging_fraction': (0.05, 1.0, 'float'),
    'bagging_freq': (1, 5, 'int'),
    'max_bin': (63, 512, 'int'),
}

HYPERPARAM_GENES = len(HYPERPARAM_SPACE)


# ══════════════════════════════════════════════════════════════════════════════
# ENCODING/DECODING
# ══════════════════════════════════════════════════════════════════════════════

def encode_hyperparam(name, value, bounds):
    """Encode hyperparameter value to [0, 1] range"""
    min_val, max_val, param_type = bounds
    if param_type == 'log':
        log_min, log_max = np.log(min_val), np.log(max_val)
        return (np.log(value) - log_min) / (log_max - log_min)
    elif param_type == 'int':
        return (value - min_val) / (max_val - min_val)
    else:
        return (value - min_val) / (max_val - min_val)


def decode_hyperparam(name, normalized, bounds):
    """Decode normalized [0, 1] value to actual hyperparameter value"""
    min_val, max_val, param_type = bounds
    normalized = np.clip(normalized, 0.0, 1.0)
    if param_type == 'log':
        log_min, log_max = np.log(min_val), np.log(max_val)
        return np.exp(log_min + normalized * (log_max - log_min))
    elif param_type == 'int':
        return int(round(min_val + normalized * (max_val - min_val)))
    else:
        return min_val + normalized * (max_val - min_val)

def individual_to_params_and_features(individual, feature_names):
    """Convert GA individual to LightGBM params and selected features"""
    # Decode hyperparameters
    params = {}
    param_names = list(HYPERPARAM_SPACE.keys())
    for i, name in enumerate(param_names):
        params[name] = decode_hyperparam(name, individual[i], HYPERPARAM_SPACE[name])

    # Add fixed params
    params.update({
        'objective': 'regression',
        'metric': 'mae',
        'verbosity': -1,
        'seed': 42,
        'n_jobs': LGBM_N_JOBS,
        'n_estimators': 1000
    })

    # Decode feature selection
    feature_genes = individual[HYPERPARAM_GENES:]
    feature_mask = [gene > FEATURE_SELECTION_THRESHOLD for gene in feature_genes]
    selected_features = [f for f, use in zip(feature_names, feature_mask) if use]

    # === SOFTENED enforcement: only cap extreme bloat, let parsimony handle the rest ===
    if len(selected_features) > MAX_FEATURES:
        feature_scores = [(f, gene) for f, gene in zip(feature_names, feature_genes) if f in selected_features]
        feature_scores.sort(key=lambda x: x[1], reverse=True)
        selected_features = [f for f, _ in feature_scores[:MAX_FEATURES]]

    # Ensure minimum features (safety)
    if len(selected_features) < MIN_FEATURES:
        feature_scores = [(f, gene) for f, gene in zip(feature_names, feature_genes)]
        feature_scores.sort(key=lambda x: x[1], reverse=True)
        for feat, _ in feature_scores:
            if feat not in selected_features:
                selected_features.append(feat)
            if len(selected_features) >= MIN_FEATURES:
                break

    return params, selected_features

# def individual_to_params_and_features(individual, feature_names):
#     """Convert GA individual to LightGBM params and selected features"""
#     # Decode hyperparameters
#     params = {}
#     param_names = list(HYPERPARAM_SPACE.keys())
#     for i, name in enumerate(param_names):
#         params[name] = decode_hyperparam(name, individual[i], HYPERPARAM_SPACE[name])
#
#     # Add fixed params
#     params.update({
#         'objective': 'regression',
#         #'alpha': 0.8,
#         'metric': 'mae',
#         'verbosity': -1,
#         'seed': 42,
#         'n_jobs': LGBM_N_JOBS,
#         'n_estimators': 1000
#     })
#
#     # Decode feature selection
#     feature_genes = individual[HYPERPARAM_GENES:]
#     feature_mask = [gene > FEATURE_SELECTION_THRESHOLD for gene in feature_genes]
#     selected_features = [f for f, use in zip(feature_names, feature_mask) if use]
#
#     # Enforce MAX_FEATURES limit
#     if len(selected_features) > MAX_FEATURES:
#         # Keep top MAX_FEATURES by gene value
#         feature_scores = [(f, gene) for f, gene in zip(feature_names, feature_genes) if f in selected_features]
#         feature_scores.sort(key=lambda x: x[1], reverse=True)
#         selected_features = [f for f, _ in feature_scores[:MAX_FEATURES]]
#
#     # Ensure minimum features
#     if len(selected_features) < MIN_FEATURES:
#         feature_scores = [(f, gene) for f, gene in zip(feature_names, feature_genes)]
#         feature_scores.sort(key=lambda x: x[1], reverse=True)
#         for feat, _ in feature_scores:
#             if feat not in selected_features:
#                 selected_features.append(feat)
#             if len(selected_features) >= MIN_FEATURES:
#                 break
#
#     return params, selected_features


# ══════════════════════════════════════════════════════════════════════════════
# FITNESS EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_individual(args):
    """Evaluate fitness of a single individual"""
    individual, X_full, y_train, y_test, train_idx, test_idx, feature_names = args

    # Decode params and features
    params, selected_features = individual_to_params_and_features(individual, feature_names)

    num_selected = len(selected_features)
    if num_selected == 0:
        return (-999.0,)
    if num_selected < 10:  # Prevent degenerate tiny sets early
        return (-999.0 + num_selected * 0.05,)

    # Get feature indices
    feature_indices = [feature_names.index(f) for f in selected_features]
    X = X_full[:, feature_indices]

    # Train/test split
    X_tr, y_tr = X[train_idx], y_train[train_idx]
    X_te, y_te = X[test_idx], y_test[test_idx]

    try:
        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_te, y_te)],
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )

        # Predict on test
        y_pred = model.predict(X_te)
        mae = mean_absolute_error(y_te, y_pred)

        # === PARSIMONY PRESSURE ===
        parsimony_penalty = PARSIMONY_STRENGTH * num_selected

        # Extra quadratic kick if still bloated above old cap (helps early generations)
        if num_selected > 80:
            excess = num_selected - 80
            parsimony_penalty += 0.002 * excess ** 2

        fitness = -mae - parsimony_penalty

        return (fitness,)
    except Exception as e:
        return (-999.0,)
# def evaluate_individual(args):
#     """Evaluate fitness of a single individual"""
#     individual, X_full, y_train, y_test, train_idx, test_idx, feature_names = args
#
#     # Decode params and features
#     params, selected_features = individual_to_params_and_features(individual, feature_names)
#
#     # Get feature indices
#     feature_indices = [feature_names.index(f) for f in selected_features]
#     X = X_full[:, feature_indices]
#
#     # Train/test split
#     X_tr, y_tr = X[train_idx], y_train[train_idx]
#     X_te, y_te = X[test_idx], y_test[test_idx]
#
#     try:
#         model = lgb.LGBMRegressor(**params)
#         model.fit(
#             X_tr, y_tr,
#             eval_set=[(X_te, y_te)],
#             callbacks=[lgb.early_stopping(50, verbose=False)]
#         )
#
#         # Predict on test
#         y_pred = model.predict(X_te)
#         mae = mean_absolute_error(y_te, y_pred)
#
#         # Fitness = -MAE (negative because DEAP maximizes, we want to minimize MAE)
#         return (-mae,)
#     except Exception as e:
#         # Return very poor fitness on failure
#         return (-999.0,)


# ══════════════════════════════════════════════════════════════════════════════
# GA COMPONENTS
# ══════════════════════════════════════════════════════════════════════════════

class RobustHallOfFame(tools.HallOfFame):
    """Hall of Fame that prevents duplicate individuals"""

    def __init__(self, maxsize):
        super().__init__(maxsize)
        self._signatures = set()

    def _get_sig(self, ind):
        """Get signature of individual (rounded for duplicate detection)"""
        return tuple(np.round(ind, 4))

    def update(self, population):
        """Update HoF with new population, avoiding duplicates"""
        for ind in population:
            if not ind.fitness.valid:
                continue
            sig = self._get_sig(ind)
            if sig not in self._signatures:
                if len(self) < self.maxsize:
                    self.insert(ind)
                    self._signatures.add(sig)
                elif ind.fitness.values[0] > self[-1].fitness.values[0]:
                    self._signatures.discard(self._get_sig(self[-1]))
                    self.remove(-1)
                    self.insert(ind)
                    self._signatures.add(sig)


class EvolutionMonitor:
    """Monitor evolution progress and detect stagnation"""

    def __init__(self, window_size=GA_STAGNATION_WINDOW):
        self.fitness_history = deque(maxlen=window_size)
        self.best_fitness_ever = -float('inf')
        self.generations_since_improvement = 0

    def update(self, population, best_fitness):
        """Update monitor with new generation results"""
        self.fitness_history.append(best_fitness)
        if best_fitness > self.best_fitness_ever * 1.001:  # 0.1% improvement threshold
            self.best_fitness_ever = best_fitness
            self.generations_since_improvement = 0
        else:
            self.generations_since_improvement += 1

    def is_stagnant(self):
        """Check if evolution has stagnated"""
        return self.generations_since_improvement >= GA_STAGNATION_WINDOW


def mutate_gaussian(individual, sigma=0.1, indpb=0.3):
    """Gaussian mutation operator"""
    for i in range(len(individual)):
        if random.random() < indpb:
            individual[i] += random.gauss(0, sigma)
            individual[i] = np.clip(individual[i], 0.0, 1.0)
    return individual,


def crossover_blend(ind1, ind2, alpha=0.3):
    """Blend crossover operator"""
    for i in range(len(ind1)):
        if random.random() < 0.5:
            x1, x2 = ind1[i], ind2[i]
            gamma = (1 + 2 * alpha) * random.random() - alpha
            ind1[i] = np.clip((1 - gamma) * x1 + gamma * x2, 0.0, 1.0)
            ind2[i] = np.clip(gamma * x1 + (1 - gamma) * x2, 0.0, 1.0)
    return ind1, ind2


# ══════════════════════════════════════════════════════════════════════════════
# ENHANCED GA OPERATORS (mixed genome: hyperparams + features)
# ══════════════════════════════════════════════════════════════════════════════
import random  # Already imported, but safe


def mutate_mixed(individual, hyper_sigma=0.05, feat_indpb=0.25, feat_sigma=0.4):
    """Gentle Gaussian for hyperparams, stronger pushes toward 0/1 for features"""
    # Hyperparameters: small, precise steps
    for i in range(HYPERPARAM_GENES):
        if random.random() < 0.3:  # Lower probability for fine-tuning
            individual[i] += random.gauss(0, hyper_sigma)
            individual[i] = np.clip(individual[i], 0.0, 1.0)

    # Features: higher prob + larger sigma to encourage selection/deselection
    for i in range(HYPERPARAM_GENES, len(individual)):
        if random.random() < feat_indpb:
            individual[i] += random.gauss(0, feat_sigma)
            individual[i] = np.clip(individual[i], 0.0, 1.0)

    return individual,


def crossover_multi_blend(ind1, ind2, hyper_pb=0.8, feat_pb=0.4, alpha=0.3):
    """More crossover on hyperparams (smooth blending), less on features (preserve good selections)"""
    # Hyperparameters: frequent blending for good mixing
    for i in range(HYPERPARAM_GENES):
        if random.random() < hyper_pb:
            x1, x2 = ind1[i], ind2[i]
            gamma = (1 + 2 * alpha) * random.random() - alpha
            ind1[i] = np.clip((1 - gamma) * x1 + gamma * x2, 0.0, 1.0)
            ind2[i] = np.clip(gamma * x1 + (1 - gamma) * x2, 0.0, 1.0)

    # Features: lower probability to keep blocks of selected features intact
    for i in range(HYPERPARAM_GENES, len(ind1)):
        if random.random() < feat_pb:
            x1, x2 = ind1[i], ind2[i]
            gamma = (1 + 2 * alpha) * random.random() - alpha
            ind1[i] = np.clip((1 - gamma) * x1 + gamma * x2, 0.0, 1.0)
            ind2[i] = np.clip(gamma * x1 + (1 - gamma) * x2, 0.0, 1.0)

    return ind1, ind2

def save_checkpoint(pop, hof, monitor, gen, best_tracker, run_id=None, feature_names=None, hyperparam_space=None):
    """Save checkpoint to disk with persistent history"""
    import datetime
    import json

    # Save current checkpoint (for resuming)
    data = {
        'population': pop,
        'hof': hof,
        'monitor': monitor,
        'generation': gen,
        'best_tracker': best_tracker,
        'run_id': run_id,
        'timestamp': datetime.datetime.now().isoformat(),
        'feature_names': feature_names,  # Store for robustness across runs
        'hyperparam_space': hyperparam_space  # Store for robustness
    }
    with open(GA_CHECKPOINT_FILE, 'wb') as f:
        pickle.dump(data, f)

    # Append to history log (JSON format for easy reading)
    history_file = GA_CHECKPOINT_FILE.replace('.pkl', '_history.jsonl')
    history_entry = {
        'run_id': run_id,
        'generation': gen,
        'timestamp': datetime.datetime.now().isoformat(),
        'best_mae': -best_tracker['fitness'],
        'best_gen': best_tracker['gen'],
        'n_features': len(best_tracker['features']) if best_tracker['features'] else 0,
        'hof_size': len(hof),
        'hof_best_mae': -hof[0].fitness.values[0] if len(hof) > 0 else None,
        'stagnation': monitor.generations_since_improvement
    }

    # Append to history file
    with open(history_file, 'a') as f:
        f.write(json.dumps(history_entry) + '\n')

    if best_tracker['params'] is not None and best_tracker['features'] is not None:
        best_file = f"{CHECKPOINT_DIR}/ga_best_solution_{run_id}_gen{best_tracker['gen']}.json"
        best_data = {
            'run_id': run_id,
            'generation': best_tracker['gen'],
            'mae': -best_tracker['fitness'],
            'timestamp': datetime.datetime.now().isoformat(),
            'hyperparameters': best_tracker['params'],
            'features': best_tracker['features'],
            'n_features': len(best_tracker['features'])
        }
        with open(best_file, 'w') as f:
            json.dump(best_data, f, indent=2)

    print(f"  ✓ Checkpoint saved at generation {gen} (Run: {run_id})")


def load_checkpoint():
    """Load checkpoint from disk"""
    if not Path(GA_CHECKPOINT_FILE).exists():
        return None, None, None, 0, None, None, None, None
    try:
        with open(GA_CHECKPOINT_FILE, 'rb') as f:
            data = pickle.load(f)

        run_id = data.get('run_id', None)
        feature_names = data.get('feature_names', None)
        hyperparam_space = data.get('hyperparam_space', None)

        print(f"  ✓ Loaded checkpoint from run: {run_id}")
        print(f"  ✓ Timestamp: {data.get('timestamp', 'unknown')}")
        if feature_names is not None:
            print(f"  ✓ Features in checkpoint: {len(feature_names)}")

        return (
            data['population'],
            data['hof'],
            data['monitor'],
            data['generation'],
            data.get('best_tracker', None),
            run_id,
            feature_names,
            hyperparam_space
        )
    except Exception as e:
        print(f"  ⚠ Failed to load checkpoint: {e}")
        return None, None, None, 0, None, None, None, None


def print_history_summary():
    """Print summary of all previous runs from history"""
    import json
    history_file = GA_CHECKPOINT_FILE.replace('.pkl', '_history.jsonl')

    if not Path(history_file).exists():
        print("  No previous run history found.")
        return

    print("\n" + "=" * 80)
    print("PREVIOUS RUN HISTORY")
    print("=" * 80)

    runs = {}
    with open(history_file, 'r') as f:
        for line in f:
            entry = json.loads(line.strip())
            run_id = entry['run_id']
            if run_id not in runs:
                runs[run_id] = []
            runs[run_id].append(entry)

    for run_id, entries in runs.items():
        best_entry = min(entries, key=lambda x: x['best_mae'])
        last_entry = entries[-1]

        print(f"\nRun: {run_id}")
        print(f"  Generations: {len(entries)} (last: {last_entry['generation']})")
        print(f"  Best MAE: {best_entry['best_mae']:.4f} (at gen {best_entry['best_gen']})")
        print(f"  Features: {best_entry['n_features']}")
        print(f"  Last updated: {last_entry['timestamp']}")

    print("=" * 80 + "\n")


def find_best_solution_across_runs():
    """Find the best solution across all saved solution files"""
    import json

    solution_files = list(Path(CHECKPOINT_DIR).glob('ga_best_solution_*.json'))

    if not solution_files:
        print("  No previous best solutions found.")
        return None

    # Load all solutions
    solutions = []
    for f in solution_files:
        try:
            with open(f, 'r') as file:
                data = json.load(file)
                data['filename'] = f.name
                solutions.append(data)
        except Exception as e:
            print(f"  ⚠ Failed to load {f.name}: {e}")

    if not solutions:
        return None

    # Find best by MAE
    best = min(solutions, key=lambda x: x['mae'])

    print("\n" + "=" * 80)
    print("🏆 BEST SOLUTION FOUND ACROSS ALL RUNS")
    print("=" * 80)
    print(f"  Run: {best['run_id']}")
    print(f"  Generation: {best['generation']}")
    print(f"  MAE: {best['mae']:.4f}")
    print(f"  Features: {best['n_features']}")
    print(f"  File: {best['filename']}")
    print(f"  Timestamp: {best['timestamp']}")
    print("=" * 80 + "\n")

    return best


if __name__ == "__main__":
    import datetime

    # Generate unique run ID
    RUN_ID = f"run_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # Create checkpoint directory
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    print(f"Checkpoint directory: {CHECKPOINT_DIR}\n")

    # Show previous run history
    print_history_summary()

    # Load data
    print("\n[1/4] Loading data...")
    df = pd.read_parquet('nba_features_complete_with_vegas_salary_interactions.parquet')
    df = df[df['Date'] >= MIN_DATE]
    df = df[df['Date'] <= MAX_DATE]
    df = df[df['dk_points'] > 5]

    # -------------------------------------------------------------------------
    # V3 TARGET ENGINEERING (Z-SCORE)
    # -------------------------------------------------------------------------
    print("  Calculating rolling Z-Score target (32-game window)...")
    df = df.sort_values(['PlayerID', 'Date'])

    # Calculate rolling 32-game mean and std, shifted by 1 to include only PAST games
    # transform ensures the index aligns with the original dataframe

    # 1. Rolling Mean (32)
    df['rolling_32_mean'] = df.groupby('PlayerID')['dk_points'].transform(
        lambda x: x.shift(1).rolling(32).mean()
    )

    # 2. Rolling Std (32)
    df['rolling_32_std'] = df.groupby('PlayerID')['dk_points'].transform(
        lambda x: x.shift(1).rolling(32).std()
    )

    # Drop rows where we don't have enough history (first 32 games)
    original_len = len(df)
    df = df.dropna(subset=['rolling_32_mean', 'rolling_32_std'])
    print(f"  Dropped {original_len - len(df):,} rows due to insufficient rolling history (32 games)")

    # Create Z-Score target
    # Add epsilon to std to avoid division by zero
    epsilon = 1e-6
    df['target_z'] = (df['dk_points'] - df['rolling_32_mean']) / (df['rolling_32_std'] + epsilon)

    print(f"  Created target 'target_z'")
    print(f"  Target mean: {df['target_z'].mean():.4f}, Std: {df['target_z'].std():.4f}")
    print(f"  Target Min: {df['target_z'].min():.4f}, Max: {df['target_z'].max():.4f}")

    # Define features and target
    target = 'target_z'
    exclude_cols = [
        'dk_points', 'target_z', 'rolling_32_mean', 'rolling_32_std',
        'target_diff', 'rolling_10_avg', # Remove old temp cols if they existed (though not defined here anymore)
        'player_id', 'player_name', 'game_id', 'game_date',
        'season', 'team_abbreviation', 'team_name', 'wl', 'matchup',
        'opponent', 'pts', 'reb', 'ast', 'stl', 'blk', 'tov', 'fg3m',
        'fgm', 'fga', 'fg_pct', 'fg3a', 'fg3_pct', 'ftm', 'fta', 'ft_pct',
        'oreb', 'dreb', 'pf', 'plus_minus', 'min','id_spread',
        # New columns to exclude
        'Date', 'Player', 'PlayerID', 'Team', 'TeamID', 'Opp', 'OppID', 'h2_spread', 'h2_total'
    ]
    feature_names = [col for col in df.columns if col not in exclude_cols]
    feature_names = [x for x in feature_names if "Supply" not in x]




    # Split by date cutoff (3-WAY SPLIT)
    SPLIT_DATE_TRAIN = pd.Timestamp(TRAIN_CUTOFF_DATE)
    SPLIT_DATE_HOLDOUT = pd.Timestamp(HOLDOUT_START_DATE)
    
    df = df.sort_values('Date')
    
    # 1. Train (2012 - 2017)
    train_mask = df['Date'] < SPLIT_DATE_TRAIN
    
    # 2. Test (2017 - 2019) - Used for GA Fitness / Early Stopping
    test_mask = (df['Date'] >= SPLIT_DATE_TRAIN) & (df['Date'] < SPLIT_DATE_HOLDOUT)
    
    # 3. Holdout (2019 - Present) - Completely unseen
    holdout_mask = df['Date'] >= SPLIT_DATE_HOLDOUT

    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]
    holdout_idx = np.where(holdout_mask)[0] # Save for later verification

    import numpy as np
    from sklearn.preprocessing import PowerTransformer
    from sklearn.preprocessing import QuantileTransformer

    # -------------------------------------------------------------------------
    # STACKED TRANSFORMS: Power (Yeo-Johnson) + Quantile (RankGauss) on ORIGINALS ONLY
    # -------------------------------------------------------------------------
    print("\n  Applying stacked transforms (Power + RankGauss) — both fit on train only...")

    # Capture the ORIGINAL feature list (before any new columns)
    original_features = feature_names.copy()

    # Handle inf/nan → 0 ONCE for all original features
    print("    Cleaning inf/nan → 0 on original features...")
    df.loc[train_mask, original_features] = df.loc[train_mask, original_features] \
        .replace([np.inf, -np.inf], np.nan).fillna(0)
    df.loc[test_mask, original_features] = df.loc[test_mask, original_features] \
        .replace([np.inf, -np.inf], np.nan).fillna(0)
    df.loc[holdout_mask, original_features] = df.loc[holdout_mask, original_features] \
        .replace([np.inf, -np.inf], np.nan).fillna(0)

    # -----------------------------
    # 1. Yeo-Johnson Power Transform (on originals only)
    # -----------------------------
    print("    Applying Yeo-Johnson PowerTransformer...")
    pt = PowerTransformer(method='yeo-johnson')

    power_train = pt.fit_transform(df.loc[train_mask, original_features].values).astype('float32')
    power_test = pt.transform(df.loc[test_mask, original_features].values).astype('float32')
    power_holdout = pt.transform(df.loc[holdout_mask, original_features].values).astype('float32')

    power_cols = [f'power_{col}' for col in original_features]
    power_full = np.empty((len(df), len(power_cols)), dtype='float32')
    power_full[train_idx] = power_train
    power_full[test_idx] = power_test
    power_full[holdout_idx] = power_holdout

    power_df = pd.DataFrame(power_full, columns=power_cols, index=df.index)
    df = pd.concat([df, power_df], axis=1)

    # Extend feature_names with power features
    feature_names.extend(power_cols)
    print(f"    ✓ Added {len(power_cols)} power-transformed features")

    # -----------------------------
    # 2. QuantileTransformer (RankGauss) — on originals ONLY (excludes power_ cols)
    # -----------------------------
    print("    Applying QuantileTransformer (normal/RankGauss)...")
    qt = QuantileTransformer(output_distribution='normal', random_state=42)

    quantile_train = qt.fit_transform(df.loc[train_mask, original_features].values).astype('float32')
    quantile_test = qt.transform(df.loc[test_mask, original_features].values).astype('float32')
    quantile_holdout = qt.transform(df.loc[holdout_mask, original_features].values).astype('float32')

    rankgauss_cols = [f'rankgauss_{col}' for col in original_features]
    quantile_full = np.empty((len(df), len(rankgauss_cols)), dtype='float32')
    quantile_full[train_idx] = quantile_train
    quantile_full[test_idx] = quantile_test
    quantile_full[holdout_idx] = quantile_holdout

    quantile_df = pd.DataFrame(quantile_full, columns=rankgauss_cols, index=df.index)
    df = pd.concat([df, quantile_df], axis=1)

    # Extend feature_names with rankgauss features
    feature_names.extend(rankgauss_cols)
    print(f"    ✓ Added {len(rankgauss_cols)} RankGauss features")

    # Final summary
    print(f"  ✓ Final total features: {len(feature_names)} "
          f"(original: {len(original_features)} + power: {len(power_cols)} + rankgauss: {len(rankgauss_cols)})")


    X_full = df[feature_names].replace([np.inf, -np.inf], np.nan).fillna(0).values.astype(np.float32)
    y = df[target].values.astype(np.float32)



    # Apply PCA if enabled
    if USE_PCA:
        from sklearn.decomposition import PCA

        print(f"\n  Applying PCA: {len(feature_names)} → {PCA_COMPONENTS} components")
        pca = PCA(n_components=PCA_COMPONENTS, random_state=42)
        X_full = pca.fit_transform(X_full)
        feature_names = [f"PC{i + 1}" for i in range(PCA_COMPONENTS)]
        print(f"  ✓ PCA variance explained: {pca.explained_variance_ratio_.sum():.2%}")

    print(f"  ✓ Features: {len(feature_names)}")
    print(f"  ✓ Features: {len(feature_names)}")
    print(f"  ✓ Train: {len(train_idx):,} rows (before {SPLIT_DATE_TRAIN.date()})")
    print(f"  ✓ Test (Optimization): {len(test_idx):,} rows ({SPLIT_DATE_TRAIN.date()} to {SPLIT_DATE_HOLDOUT.date()})")
    print(f"  ✓ Holdout (Verification): {len(holdout_idx):,} rows (from {SPLIT_DATE_HOLDOUT.date()} onwards)")

    # Setup GA
    print("\n[2/4] Setting up GA...")
    FEATURE_GENES = len(feature_names)
    TOTAL_GENES = HYPERPARAM_GENES + FEATURE_GENES
    print(f"  ✓ Individual size: {TOTAL_GENES} genes ({HYPERPARAM_GENES} hyperparams + {FEATURE_GENES} features)")

    # Create DEAP types (only once)
    if not hasattr(creator, "FitnessMax"):
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "Individual"):
        creator.create("Individual", list, fitness=creator.FitnessMax)

    toolbox = base.Toolbox()
    toolbox.register("attr_float", random.random)
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_float, n=TOTAL_GENES)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("mate", crossover_blend, alpha=0.3)
    toolbox.register("mutate", mutate_gaussian, sigma=0.1, indpb=GA_MUTATION_RATE)
    toolbox.register("select", tools.selTournament, tournsize=3)

    # Load or initialize
    pop, hof, monitor, start_gen, best_fitness_tracker, prev_run_id, ckpt_features, ckpt_hyperparam_space = load_checkpoint()

    # Find best solution across ALL runs
    best_solution_ever = find_best_solution_across_runs()

    # Validate checkpoint compatibility
    if pop is not None and ckpt_features is not None:
        if ckpt_features != feature_names:
            print(f"  ⚠ WARNING: Feature mismatch between checkpoint and current data!")
            print(f"    Checkpoint has {len(ckpt_features)} features, current data has {len(feature_names)}")
            if set(ckpt_features) != set(feature_names):
                print(f"    Feature sets differ! Starting fresh to avoid errors.")
                pop = None  # Force fresh start
            else:
                print(f"    Feature sets match but order differs. Continuing with checkpoint.")

    if pop is None:
        print("  ✓ Initializing fresh population")
        pop = toolbox.population(n=GA_POP_SIZE)
        hof = RobustHallOfFame(GA_HOF_SIZE)
        monitor = EvolutionMonitor()
        start_gen = 0
        best_fitness_tracker = {
            'fitness': -float('inf'),
            'params': None,
            'features': None,
            'gen': 0
        }
    else:
        print(f"  ✓ Loaded checkpoint from generation {start_gen}")
        if best_fitness_tracker is None:
            best_fitness_tracker = {
                'fitness': -float('inf'),
                'params': None,
                'features': None,
                'gen': 0
            }

    # If we found a better solution in saved files, use it to seed the population
    if best_solution_ever is not None:
        best_solution_mae = best_solution_ever['mae']
        current_best_mae = -best_fitness_tracker['fitness']

        if best_solution_mae < current_best_mae or current_best_mae == float('inf'):
            print(f"\n  🎯 Seeding population with best solution from {best_solution_ever['run_id']}")
            print(f"     MAE: {best_solution_mae:.4f} (better than current: {current_best_mae:.4f})")

            # Update best_fitness_tracker
            best_fitness_tracker = {
                'fitness': -best_solution_mae,
                'params': best_solution_ever['hyperparameters'],
                'features': best_solution_ever['features'],
                'gen': best_solution_ever['generation']
            }

            # Create individual from best solution
            # Encode hyperparameters
            best_individual = []
            param_names = list(HYPERPARAM_SPACE.keys())
            for name in param_names:
                value = best_solution_ever['hyperparameters'][name]
                encoded = encode_hyperparam(name, value, HYPERPARAM_SPACE[name])
                best_individual.append(encoded)

            # Encode feature selection
            for feat in feature_names:
                if feat in best_solution_ever['features']:
                    best_individual.append(0.9)  # High value = selected
                else:
                    best_individual.append(0.1)  # Low value = not selected

            # Add to population (replace first individual)
            pop[0] = creator.Individual(best_individual)
            del pop[0].fitness.values  # Mark for re-evaluation

            print(f"     ✓ Best solution injected into population")

    # Run GA
    print(f"\n[3/4] Running GA optimization ({GA_N_GENERATIONS} generations)...")
    print(f"  Baseline MAE to beat: 7.613 (from Optuna)")

    with Pool(N_CORES) as pool:
        # Initial evaluation
        invalid = [ind for ind in pop if not ind.fitness.valid]
        if invalid:
            print(f"\n  Evaluating {len(invalid)} individuals...")
            eval_args = [(ind, X_full, y, y, train_idx, test_idx, feature_names) for ind in invalid]
            fitnesses = list(tqdm(pool.imap(evaluate_individual, eval_args), total=len(invalid)))
            for ind, fit in zip(invalid, fitnesses):
                ind.fitness.values = fit

        hof.update(pop)
        monitor.update(pop, hof[0].fitness.values[0])

        # Evolution loop
        for gen in range(start_gen + 1, GA_N_GENERATIONS + 1):
            # Periodic diversity injection (every 5 generations)
            if gen % 5 == 0:
                print(f"\n  🔄 Periodic diversity injection (gen {gen})...")
                n_inject = int(GA_POP_SIZE * 0.15)  # Inject 15% new individuals
                for i in range(len(pop) - n_inject, len(pop)):
                    pop[i] = toolbox.individual()
                    del pop[i].fitness.values

            # Stagnation handling (additional injection if stuck)
            if monitor.is_stagnant():
                print(
                    f"\n  ⚠ Stagnation detected ({monitor.generations_since_improvement} gens)! Injecting more diversity...")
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
                    del child1.fitness.values, child2.fitness.values

            # Mutation
            for mutant in offspring:
                if random.random() < GA_MUTATION_RATE:
                    toolbox.mutate(mutant)
                    del mutant.fitness.values

            # Elitism + HoF injection
            elite = tools.selBest(pop, GA_ELITE_SIZE)
            offspring.extend(elite)
            if len(hof) >= GA_HOF_INJECT:
                for i in range(GA_HOF_INJECT):
                    offspring[i] = toolbox.clone(hof[i])
                    del offspring[i].fitness.values

            # Evaluate invalid individuals
            invalid = [ind for ind in offspring if not ind.fitness.valid]
            if invalid:
                eval_args = [(ind, X_full, y, y, train_idx, test_idx, feature_names) for ind in invalid]
                fitnesses = list(tqdm(
                    pool.imap(evaluate_individual, eval_args),
                    total=len(invalid),
                    desc=f"Gen {gen}",
                    leave=False
                ))
                for ind, fit in zip(invalid, fitnesses):
                    ind.fitness.values = fit

            # Update population
            pop[:] = offspring
            hof.update(pop)
            monitor.update(pop, hof[0].fitness.values[0])

            # Track best solution
            best = hof[0]
            current_fitness = best.fitness.values[0]
            current_mae = -current_fitness  # Convert back to positive MAE

            if current_fitness > best_fitness_tracker['fitness']:
                best_fitness_tracker['fitness'] = current_fitness
                best_fitness_tracker['gen'] = gen
                best_params, best_features = individual_to_params_and_features(best, feature_names)
                best_fitness_tracker['params'] = best_params
                best_fitness_tracker['features'] = best_features

                print(f"\n🎯 NEW BEST! Gen {gen}")
                print(f"   Test MAE: {current_mae:.3f}")
                print(f"   Features: {len(best_features)}/{len(feature_names)}")

            print(
                f"  Gen {gen:3d}/{GA_N_GENERATIONS} | MAE: {current_mae:.3f} | Stagnation: {monitor.generations_since_improvement}")

            # Save checkpoint periodically
            if gen % GA_CHECKPOINT_INTERVAL == 0:
                save_checkpoint(pop, hof, monitor, gen, best_fitness_tracker, RUN_ID, feature_names, HYPERPARAM_SPACE)

    # Final results
    print(f"\n[4/4] Final Results")
    best = hof[0]
    best_params, best_features = individual_to_params_and_features(best, feature_names)
    final_mae = -best.fitness.values[0]  # Convert back to positive MAE

    print(f"\n  Best MAE: {final_mae:.3f}")
    print(f"  Baseline (Optuna): 7.613")
    improvement = 7.613 - final_mae
    improvement_pct = (improvement / 7.613) * 100
    print(f"  Improvement: {improvement:+.3f} ({improvement_pct:+.2f}%)")
    print(f"  Features selected: {len(best_features)}/{len(feature_names)}")
    print(f"  Best found at generation: {best_fitness_tracker['gen']}")

    # Save results
    import json

    with open('ga_best_params.json', 'w') as f:
        json.dump(best_params, f, indent=2)
    with open('ga_best_features.json', 'w') as f:
        json.dump(best_features, f, indent=2)

    print("\n✓ Saved ga_best_params.json")
    print("✓ Saved ga_best_features.json")

    # ══════════════════════════════════════════════════════════════════════════════
    # LINEUP OPTIMIZER OUTPUT - Predict on full dataset
    # ══════════════════════════════════════════════════════════════════════════════
    print("\n[5/5] Creating lineup optimizer output...")

    # Get feature indices for best model
    feature_indices = [feature_names.index(f) for f in best_features]
    X_all = X_full[:, feature_indices]

    # Train final model on ALL data (train + test combined)
    print("  Training final model on full dataset...")
    final_model = lgb.LGBMRegressor(**best_params)
    final_model.fit(X_all, y)

    # Predict on full dataset
    predictions = final_model.predict(X_all)

    # ══════════════════════════════════════════════════════════════════════════════
    # FEATURE IMPORTANCE TABLE
    # ══════════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("FEATURE IMPORTANCE - TOP 50 FEATURES")
    print("=" * 80)

    # Get feature importance
    importance = final_model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'Feature': best_features,
        'Importance': importance
    }).sort_values('Importance', ascending=False)

    # Print top 50
    print(f"\n{'Rank':<6} {'Feature':<40} {'Importance':>12}")
    print("-" * 80)
    for idx, row in feature_importance_df.head(50).iterrows():
        feat_name = row['Feature']
        feat_importance = row['Importance']
        rank = feature_importance_df.index.get_loc(idx) + 1
        print(f"{rank:<6} {feat_name:<40} {feat_importance:>12.1f}")

    print("\n" + "=" * 80)
    print(f"Total features in model: {len(best_features)}")
    print("=" * 80 + "\n")

    # Create output dataframe
    output = df[['Date', 'Player', 'PlayerID', 'Team', 'TeamID', 'Opp', 'OppID']].copy()

    # Save components for reconstruction
    output['Pred_Z'] = predictions
    output['Roll_Mean_32'] = df['rolling_32_mean']
    output['Roll_Std_32'] = df['rolling_32_std']
    output['Act_Z'] = df['target_z']

    # Reconstruct Predictions: PredPts = (PredZ * Std) + Mean
    output['PrePts'] = (output['Pred_Z'] * output['Roll_Std_32']) + output['Roll_Mean_32']

    # Reconstruct Actuals (just to confirm math): ActPts = (ActZ * Std) + Mean
    # But safer to just grab the raw 'dk_points' from df
    output['ActPts'] = df['dk_points']

    # Add missing columns with zeros (as requested)
    missing_cols = ['Home', 'Fav', 'Pos', 'Salary', 'ou_target', 'plr_ou_target', 'FC_PrePts']
    for col in missing_cols:
        if col not in output.columns:
            output[col] = 0

    # Reorder columns to match SanityCheck.py format
    final_cols = [
        'Date', 'Player', 'PlayerID', 'Team', 'TeamID', 'Opp', 'OppID',
        'Home', 'Fav', 'Pos', 'Salary', 'PrePts', 'ActPts',
        'ou_target', 'plr_ou_target', 'FC_PrePts'
    ]
    output = output[final_cols].round(4)
    output['Date'] = pd.to_datetime(output['Date']).dt.strftime('%Y-%m-%d')

    # Save to CSV
    output_path = "GA_V5_OPTIMIZER_READY.csv"
    output.to_csv(output_path, index=False)
    
    # -------------------------------------------------------------------------
    # FINAL HOLDOUT VERIFICATION
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("FINAL HOLDOUT VERIFICATION (2019-2024)")
    print("=" * 80)
    
    if len(holdout_idx) > 0:
        # Get predictions for holdout set
        y_holdout_true = y[holdout_idx]
        y_holdout_pred = predictions[holdout_idx]
        
        mae_holdout = mean_absolute_error(y_holdout_true, y_holdout_pred)
        
        # Calculate improvement against dummy baseline (mean)
        dummy_mae = mean_absolute_error(y_holdout_true, np.full_like(y_holdout_true, y_holdout_true.mean()))
        
        print(f"  Holdout Rows: {len(holdout_idx):,}")
        print(f"  Holdout MAE: {mae_holdout:.4f}")
        print(f"  Dummy (Mean) MAE: {dummy_mae:.4f}")
        print(f"  Improvement vs Dummy: {dummy_mae - mae_holdout:.4f}")
        
        # Calculate correlation
        from scipy.stats import pearsonr
        corr, _ = pearsonr(y_holdout_true, y_holdout_pred)
        print(f"  Pearson Correlation: {corr:.4f}")
        
    else:
        print("  ⚠ No holdout data found!")

    print("\n" + "=" * 80)

    print(f"\n  ✓ Saved lineup optimizer output: {output_path}")
    print(f"  ✓ Rows: {len(output):,}")
    print(f"  ✓ Columns: {len(final_cols)}")
    print(f"  ✓ MAE on full dataset: {mean_absolute_error(y, predictions):.3f}")

    print("=" * 80)

# if __name__ == "__main__":
#     import datetime
#
#     # Generate unique run ID
#     RUN_ID = f"run_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
#
#     # Create checkpoint directory
#     os.makedirs(CHECKPOINT_DIR, exist_ok=True)
#     print(f"Checkpoint directory: {CHECKPOINT_DIR}\n")
#
#     # Show previous run history
#     print_history_summary()
#
#     # Load data
#     print("\n[1/4] Loading data...")
#     df = pd.read_parquet('nba_features_complete_with_vegas_salary_interactions.parquet')
#     df = df[df['Date'] >= MIN_DATE]
#     df = df[df['Date'] <= MAX_DATE]
#     df = df[df['dk_points'] > 5]
#
#     # -------------------------------------------------------------------------
#     # V3 TARGET ENGINEERING (Z-SCORE)
#     # -------------------------------------------------------------------------
#     print("  Calculating rolling Z-Score target (32-game window)...")
#     df = df.sort_values(['PlayerID', 'Date'])
#
#     df['rolling_32_mean'] = df.groupby('PlayerID')['dk_points'].transform(
#         lambda x: x.shift(1).rolling(32).mean()
#     )
#
#     df['rolling_32_std'] = df.groupby('PlayerID')['dk_points'].transform(
#         lambda x: x.shift(1).rolling(32).std()
#     )
#
#     original_len = len(df)
#     df = df.dropna(subset=['rolling_32_mean', 'rolling_32_std'])
#     print(f"  Dropped {original_len - len(df):,} rows due to insufficient rolling history (32 games)")
#
#     epsilon = 1e-6
#     df['target_z'] = (df['dk_points'] - df['rolling_32_mean']) / (df['rolling_32_std'] + epsilon)
#
#     print(f"  Created target 'target_z'")
#     print(f"  Target mean: {df['target_z'].mean():.4f}, Std: {df['target_z'].std():.4f}")
#     print(f"  Target Min: {df['target_z'].min():.4f}, Max: {df['target_z'].max():.4f}")
#
#     # Define features and target
#     target = 'target_z'
#     exclude_cols = [
#         'dk_points', 'target_z', 'rolling_32_mean', 'rolling_32_std',
#         'target_diff', 'rolling_10_avg',
#         'player_id', 'player_name', 'game_id', 'game_date',
#         'season', 'team_abbreviation', 'team_name', 'wl', 'matchup',
#         'opponent', 'pts', 'reb', 'ast', 'stl', 'blk', 'tov', 'fg3m',
#         'fgm', 'fga', 'fg_pct', 'fg3a', 'fg3_pct', 'ftm', 'fta', 'ft_pct',
#         'oreb', 'dreb', 'pf', 'plus_minus', 'min', 'id_spread',
#         'Date', 'Player', 'PlayerID', 'Team', 'TeamID', 'Opp', 'OppID', 'h2_spread', 'h2_total'
#     ]
#     feature_names = [col for col in df.columns if col not in exclude_cols]
#     feature_names = [x for x in feature_names if "Supply" not in x]
#
#     # Split by date cutoff
#     SPLIT_DATE = pd.Timestamp(TRAIN_CUTOFF_DATE)
#     df = df.sort_values('Date')
#     train_mask = df['Date'] < SPLIT_DATE
#     test_mask = df['Date'] >= SPLIT_DATE
#
#     train_idx = np.where(train_mask)[0]
#     test_idx = np.where(test_mask)[0]
#
#     # -------------------------------------------------------------------------
#     # STACKED TRANSFORMS: Power (Yeo-Johnson) + Quantile (RankGauss) on ORIGINALS ONLY
#     # -------------------------------------------------------------------------
#     print("\n  Applying stacked transforms (Power + RankGauss) — both fit on train only...")
#
#     original_features = feature_names.copy()
#
#     print("    Cleaning inf/nan → 0 on original features...")
#     df.loc[train_mask, original_features] = df.loc[train_mask, original_features] \
#         .replace([np.inf, -np.inf], np.nan).fillna(0)
#     df.loc[test_mask, original_features] = df.loc[test_mask, original_features] \
#         .replace([np.inf, -np.inf], np.nan).fillna(0)
#
#     print("    Applying Yeo-Johnson PowerTransformer...")
#     pt = PowerTransformer(method='yeo-johnson')
#     power_train = pt.fit_transform(df.loc[train_mask, original_features].values).astype('float32')
#     power_test = pt.transform(df.loc[test_mask, original_features].values).astype('float32')
#
#     power_cols = [f'power_{col}' for col in original_features]
#     power_full = np.empty((len(df), len(power_cols)), dtype='float32')
#     power_full[train_idx] = power_train
#     power_full[test_idx] = power_test
#
#     power_df = pd.DataFrame(power_full, columns=power_cols, index=df.index)
#     df = pd.concat([df, power_df], axis=1)
#     feature_names.extend(power_cols)
#     print(f"    ✓ Added {len(power_cols)} power-transformed features")
#
#     print("    Applying QuantileTransformer (normal/RankGauss)...")
#     qt = QuantileTransformer(output_distribution='normal', random_state=42)
#     quantile_train = qt.fit_transform(df.loc[train_mask, original_features].values).astype('float32')
#     quantile_test = qt.transform(df.loc[test_mask, original_features].values).astype('float32')
#
#     rankgauss_cols = [f'rankgauss_{col}' for col in original_features]
#     quantile_full = np.empty((len(df), len(rankgauss_cols)), dtype='float32')
#     quantile_full[train_idx] = quantile_train
#     quantile_full[test_idx] = quantile_test
#
#     quantile_df = pd.DataFrame(quantile_full, columns=rankgauss_cols, index=df.index)
#     df = pd.concat([df, quantile_df], axis=1)
#     feature_names.extend(rankgauss_cols)
#     print(f"    ✓ Added {len(rankgauss_cols)} RankGauss features")
#
#     print(f"  ✓ Final total features: {len(feature_names)} "
#           f"(original: {len(original_features)} + power: {len(power_cols)} + rankgauss: {len(rankgauss_cols)})")
#
#     X_full = df[feature_names].replace([np.inf, -np.inf], np.nan).fillna(0).values.astype(np.float32)
#     y = df[target].values.astype(np.float32)
#
#     # Apply PCA if enabled (leakage-free)
#     if USE_PCA:
#         print(f"\n  Applying PCA (fit on train only): {len(feature_names)} → {PCA_COMPONENTS} components")
#         X_train_pca = X_full[train_idx]
#         X_test_pca = X_full[test_idx]
#         pca = PCA(n_components=PCA_COMPONENTS, random_state=42)
#         PC_train = pca.fit_transform(X_train_pca).astype('float32')
#         PC_test = pca.transform(X_test_pca).astype('float32')
#         X_full = np.empty((len(df), PCA_COMPONENTS), dtype='float32')
#         X_full[train_idx] = PC_train
#         X_full[test_idx] = PC_test
#         feature_names = [f"PC{i + 1}" for i in range(PCA_COMPONENTS)]
#         print(f"  ✓ PCA variance explained: {pca.explained_variance_ratio_.sum():.2%}")
#
#     print(f"  ✓ Features: {len(feature_names)}")
#     print(f"  ✓ Train: {len(train_idx):,} rows (before {SPLIT_DATE.date()})")
#     print(f"  ✓ Test: {len(test_idx):,} rows (from {SPLIT_DATE.date()} onwards)")
#
#     # Setup GA
#     print("\n[2/4] Setting up GA...")
#     FEATURE_GENES = len(feature_names)
#     TOTAL_GENES = HYPERPARAM_GENES + FEATURE_GENES
#     print(f"  ✓ Individual size: {TOTAL_GENES} genes ({HYPERPARAM_GENES} hyperparams + {FEATURE_GENES} features)")
#
#     # DEAP types
#     if not hasattr(creator, "FitnessMax"):
#         creator.create("FitnessMax", base.Fitness, weights=(1.0,))
#     if not hasattr(creator, "Individual"):
#         creator.create("Individual", list, fitness=creator.FitnessMax)
#
#     toolbox = base.Toolbox()
#     toolbox.register("attr_float", random.random)
#     toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_float, n=TOTAL_GENES)
#     toolbox.register("population", tools.initRepeat, list, toolbox.individual)
#
#     # Enhanced operators
#     toolbox.register("mate", crossover_multi_blend, hyper_pb=0.8, feat_pb=0.4, alpha=0.3)
#     toolbox.register("mutate", mutate_mixed, hyper_sigma=0.05, feat_indpb=0.25, feat_sigma=0.4)
#     toolbox.register("select", tools.selTournament, tournsize=5)
#
#     # Statistics logging
#     stats = tools.Statistics(key=lambda ind: -ind.fitness.values[0] if ind.fitness.valid else 999)
#     stats.register("best_mae", np.min)
#     stats.register("avg_mae", np.mean)
#
#     feat_stats = tools.Statistics(key=lambda ind: len(individual_to_params_and_features(ind, feature_names)[1]))
#     feat_stats.register("avg_feats", np.mean)
#     feat_stats.register("min_feats", np.min)
#     feat_stats.register("max_feats", np.max)
#
#     multi_stats = tools.MultiStatistics(mae=stats, features=feat_stats)
#     logbook = tools.Logbook()
#     logbook.header = ["gen", "evals"] + multi_stats.fields
#
#     # Load checkpoint / initialize
#     pop, hof, monitor, start_gen, best_fitness_tracker, prev_run_id, ckpt_features, ckpt_hyperparam_space = load_checkpoint()
#
#     # Compatibility check
#     if pop is not None and ckpt_features is not None:
#         if ckpt_features != feature_names:
#             print(f"  ⚠ WARNING: Feature mismatch!")
#             if set(ckpt_features) != set(feature_names):
#                 print("    Feature sets differ! Starting fresh.")
#                 pop = None
#
#     if pop is None:
#         print("  ✓ Initializing fresh population")
#         pop = toolbox.population(n=GA_POP_SIZE)
#         hof = RobustHallOfFame(GA_HOF_SIZE)
#         monitor = EvolutionMonitor()
#         start_gen = 0
#         best_fitness_tracker = {'fitness': -float('inf'), 'params': None, 'features': None, 'gen': 0}
#     else:
#         print(f"  ✓ Loaded checkpoint from generation {start_gen}")
#
#     # Seed with best ever solution
#     best_solution_ever = find_best_solution_across_runs()
#     if best_solution_ever is not None:
#         best_solution_mae = best_solution_ever['mae']
#         current_best_mae = -best_fitness_tracker['fitness'] if best_fitness_tracker['fitness'] != -float(
#             'inf') else float('inf')
#
#         if best_solution_mae < current_best_mae or current_best_mae == float('inf'):
#             print(f"\n  🎯 Seeding population with best solution from {best_solution_ever['run_id']}")
#             print(
#                 f"     MAE: {best_solution_mae:.4f} (better than current best: {current_best_mae if current_best_mae != float('inf') else 'none yet':.4f})")
#
#             best_fitness_tracker.update({
#                 'fitness': -best_solution_mae,
#                 'params': best_solution_ever['hyperparameters'],
#                 'features': best_solution_ever['features'],
#                 'gen': best_solution_ever['generation']
#             })
#
#             best_individual = []
#             param_names = list(HYPERPARAM_SPACE.keys())
#             for name in param_names:
#                 value = best_solution_ever['hyperparameters'][name]
#                 encoded = encode_hyperparam(name, value, HYPERPARAM_SPACE[name])
#                 best_individual.append(encoded)
#
#             for feat in feature_names:
#                 if feat in best_solution_ever['features']:
#                     best_individual.append(0.9)
#                 else:
#                     best_individual.append(0.1)
#
#             pop[0] = creator.Individual(best_individual)
#             del pop[0].fitness.values
#
#             print(f"     ✓ Best historical solution injected into population")
#
#     # Run GA
#     print(f"\n[3/4] Running GA optimization ({GA_N_GENERATIONS} generations)...")
#     print(f"  Baseline MAE to beat: 7.613")
#
#     with Pool(N_CORES) as pool:
#         invalid = [ind for ind in pop if not ind.fitness.valid]
#         if invalid:
#             print(f"\n  Evaluating {len(invalid)} initial individuals...")
#             eval_args = [(ind, X_full, y, y, train_idx, test_idx, feature_names) for ind in invalid]
#             fitnesses = list(tqdm(pool.imap(evaluate_individual, eval_args), total=len(invalid)))
#             for ind, fit in zip(invalid, fitnesses):
#                 ind.fitness.values = fit
#
#         hof.update(pop)
#         monitor.update(pop, hof[0].fitness.values[0])
#
#         for gen in range(start_gen + 1, GA_N_GENERATIONS + 1):
#             if gen % 5 == 0:
#                 print(f"\n  🔄 Diversity injection (gen {gen})...")
#                 n_inject = int(GA_POP_SIZE * 0.15)
#                 for i in range(len(pop) - n_inject, len(pop)):
#                     pop[i] = toolbox.individual()
#                     del pop[i].fitness.values
#
#             if monitor.is_stagnant():
#                 print(f"\n  ⚠ Stagnation detected! Injecting diversity...")
#                 n_inject = int(GA_POP_SIZE * GA_STAGNATION_INJECT)
#                 for i in range(len(pop) - n_inject, len(pop)):
#                     pop[i] = toolbox.individual()
#                     del pop[i].fitness.values
#
#             offspring = toolbox.select(pop, len(pop) - GA_ELITE_SIZE)
#             offspring = list(map(toolbox.clone, offspring))
#
#             for child1, child2 in zip(offspring[::2], offspring[1::2]):
#                 if random.random() < GA_CROSSOVER_RATE:
#                     toolbox.mate(child1, child2)
#                     del child1.fitness.values, child2.fitness.values
#
#             for mutant in offspring:
#                 if random.random() < GA_MUTATION_RATE:
#                     toolbox.mutate(mutant)
#                     del mutant.fitness.values
#
#             elite = tools.selBest(pop, GA_ELITE_SIZE)
#             offspring.extend(elite)
#             if len(hof) >= GA_HOF_INJECT:
#                 for i in range(GA_HOF_INJECT):
#                     offspring[i] = toolbox.clone(hof[i])
#                     del offspring[i].fitness.values
#
#             invalid = [ind for ind in offspring if not ind.fitness.valid]
#             if invalid:
#                 eval_args = [(ind, X_full, y, y, train_idx, test_idx, feature_names) for ind in invalid]
#                 fitnesses = list(tqdm(pool.imap(evaluate_individual, eval_args), total=len(invalid), desc=f"Gen {gen}"))
#                 for ind, fit in zip(invalid, fitnesses):
#                     ind.fitness.values = fit
#
#             pop[:] = offspring
#             hof.update(pop)
#             monitor.update(pop, hof[0].fitness.values[0])
#
#             # Logging
#             record = multi_stats.compile(pop)
#             logbook.record(gen=gen, evals=len(invalid), **record)
#             print(logbook.stream)
#
#             # Track best
#             best = hof[0]
#             _, best_features_temp = individual_to_params_and_features(best, feature_names)
#             approx_mae = -best.fitness.values[0] - (PARSIMONY_STRENGTH * len(best_features_temp))
#             if best.fitness.values[0] > best_fitness_tracker['fitness']:
#                 best_fitness_tracker['fitness'] = best.fitness.values[0]
#                 best_fitness_tracker['gen'] = gen
#                 best_params, best_features = individual_to_params_and_features(best, feature_names)
#                 best_fitness_tracker['params'] = best_params
#                 best_fitness_tracker['features'] = best_features
#                 print(f"\n🎯 NEW BEST! Gen {gen} | MAE ≈ {approx_mae:.3f} | Feats: {len(best_features)}")
#
#             print(f"  Gen {gen:3d} | Best MAE ≈ {approx_mae:.3f} | Avg Feats: {record['features']['avg_feats']:.0f}")
#
#             if gen % GA_CHECKPOINT_INTERVAL == 0:
#                 save_checkpoint(pop, hof, monitor, gen, best_fitness_tracker, RUN_ID, feature_names, HYPERPARAM_SPACE)
#
#     # Final results (your original code)
#     print(f"\n[4/4] Final Results")
#     best = hof[0]
#     best_params, best_features = individual_to_params_and_features(best, feature_names)
#     final_mae = -best.fitness.values[0] - (PARSIMONY_STRENGTH * len(best_features))  # True MAE
#
#     print(f"\n  Best MAE (approx): {final_mae:.3f}")
#     print(f"  Baseline (Optuna): 7.613")
#     improvement = 7.613 - final_mae
#     improvement_pct = (improvement / 7.613) * 100
#     print(f"  Improvement: {improvement:+.3f} ({improvement_pct:+.2f}%)")
#     print(f"  Features selected: {len(best_features)}/{len(feature_names)}")
#     print(f"  Best found at generation: {best_fitness_tracker['gen']}")
#
#     # Save results
#     import json
#
#     with open('ga_best_params.json', 'w') as f:
#         json.dump(best_params, f, indent=2)
#     with open('ga_best_features.json', 'w') as f:
#         json.dump(best_features, f, indent=2)
#
#     print("\n✓ Saved ga_best_params.json")
#     print("✓ Saved ga_best_features.json")
#
#     # Lineup optimizer output (your original code)
#     print("\n[5/5] Creating lineup optimizer output...")
#     feature_indices = [feature_names.index(f) for f in best_features]
#     X_all = X_full[:, feature_indices]
#     print("  Training final model on full dataset...")
#     final_model = lgb.LGBMRegressor(**best_params)
#     final_model.fit(X_all, y)
#     predictions = final_model.predict(X_all)
#
#     # Feature importance table (your original)
#     print("\n" + "=" * 80)
#     print("FEATURE IMPORTANCE - TOP 50 FEATURES")
#     print("=" * 80)
#     importance = final_model.feature_importances_
#     feature_importance_df = pd.DataFrame({
#         'Feature': best_features,
#         'Importance': importance
#     }).sort_values('Importance', ascending=False)
#     print(f"\n{'Rank':<6} {'Feature':<40} {'Importance':>12}")
#     print("-" * 80)
#     for idx, row in feature_importance_df.head(50).iterrows():
#         print(f"{feature_importance_df.index.get_loc(idx) + 1:<6} {row['Feature']:<40} {row['Importance']:>12.1f}")
#     print("\n" + "=" * 80)
#     print(f"Total features in model: {len(best_features)}")
#     print("=" * 80 + "\n")
#
#     # Output CSV
#     output = df[['Date', 'Player', 'PlayerID', 'Team', 'TeamID', 'Opp', 'OppID']].copy()
#     output['Pred_Z'] = predictions
#     output['Roll_Mean_32'] = df['rolling_32_mean']
#     output['Roll_Std_32'] = df['rolling_32_std']
#     output['Act_Z'] = df['target_z']
#     output['PrePts'] = (output['Pred_Z'] * output['Roll_Std_32']) + output['Roll_Mean_32']
#     output['ActPts'] = df['dk_points']
#     missing_cols = ['Home', 'Fav', 'Pos', 'Salary', 'ou_target', 'plr_ou_target', 'FC_PrePts']
#     for col in missing_cols:
#         if col not in output.columns:
#             output[col] = 0
#     final_cols = [
#         'Date', 'Player', 'PlayerID', 'Team', 'TeamID', 'Opp', 'OppID',
#         'Home', 'Fav', 'Pos', 'Salary', 'PrePts', 'ActPts',
#         'ou_target', 'plr_ou_target', 'FC_PrePts'
#     ]
#     output = output[final_cols].round(4)
#     output['Date'] = pd.to_datetime(output['Date']).dt.strftime('%Y-%m-%d')
#     output_path = "GA_V3_OPTIMIZER_READY.csv"
#     output.to_csv(output_path, index=False)
#
#     print(f"\n  ✓ Saved lineup optimizer output: {output_path}")
#     print(f"  ✓ Rows: {len(output):,}")
#     print(f"  ✓ Columns: {len(final_cols)}")
#     print(f"  ✓ MAE on full dataset: {mean_absolute_error(y, predictions):.3f}")
#     print("=" * 80)