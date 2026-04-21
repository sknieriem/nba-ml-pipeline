import os
import tempfile
import warnings
import math
import logging
import time
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.amp import autocast, GradScaler
from torch.utils.data import DataLoader, Dataset
from dataclasses import dataclass
import torch.distributed as dist
import gc
import torch._dynamo
import pyarrow.parquet as pq
import pyarrow as pa
from torch.optim.optimizer import Optimizer
from typing import Optional, Callable
from tqdm import tqdm

# Import Global Config
import config_generic as global_config

# =============================================================================
# OPTIMIZATIONS & ENVIRONMENT SETUP
# =============================================================================
os.environ["TORCHINDUCTOR_CACHE_DIR"] = r"C:\torch_inductor_cache"
os.environ["TORCHINDUCTOR_MM_PADDING"] = "0"
os.environ["TORCHINDUCTOR_DISABLE_PADDING_BENCHMARK"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
warnings.filterwarnings("ignore", message="Unable to hit fast path of CUDAGraphs")

# Suppress dynamo errors
torch._dynamo.config.suppress_errors = True

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# =============================================================================
# TORCH.COMPILE SETUP
# =============================================================================
def setup_torch_compile():
    os.environ['TORCH_LOGS'] = '+dynamo'
    os.environ['TORCHDYNAMO_VERBOSE'] = '1'
    if os.name == 'nt':
        print("Detected Windows - applying torch.compile compatibility fixes...")
        torch._dynamo.config.suppress_errors = True
        torch._dynamo.config.cache_size_limit = 128
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
    print("✓ torch.compile configuration complete")


# =============================================================================
# LOSS FUNCTIONS (INCLUDING NEW SUPCON LOSS)
# =============================================================================
class WarmupWeightedMAELoss(nn.Module):
    def __init__(self, warmup_iters: int = 5000, tail_weight: float = 0.5, tail_clip: float = 2.0):
        super().__init__()
        self.warmup_iters = warmup_iters
        self.tail_weight = tail_weight
        self.tail_clip = tail_clip
        self.register_buffer("step", torch.zeros(1))

    def forward(self, preds, targets):
        preds = preds.view(-1)
        targets = targets.view(-1)
        base_err = torch.abs(preds - targets)
        true_mag = torch.abs(targets)
        warm_scale = torch.clamp(self.step / self.warmup_iters, 0.0, 1.0)
        weights = 1.0 + warm_scale * self.tail_weight * torch.clamp(true_mag, 0.0, self.tail_clip)
        self.step += 1
        return (weights * base_err).mean()


class SupConLoss(nn.Module):
    def __init__(self, temperature=0.1):
        super(SupConLoss, self).__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        features = F.normalize(features, dim=1)
        similarity_matrix = torch.div(torch.matmul(features, features.T), self.temperature)
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(labels.device)
        logits_mask = torch.scatter(torch.ones_like(mask), 1, torch.arange(mask.shape[0]).view(-1, 1).to(labels.device),
                                    0)
        mask = mask * logits_mask
        exp_logits = torch.exp(similarity_matrix) * logits_mask
        log_prob = similarity_matrix - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)
        mask_sum = mask.sum(1)
        mask_sum = torch.where(mask_sum > 0, mask_sum, torch.ones_like(mask_sum))
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_sum
        return - (self.temperature / self.temperature) * mean_log_prob_pos.mean()


# =============================================================================
# HYPERBALL OPTIMIZER
# =============================================================================
class Hyperball(Optimizer):
    def __init__(self, base_optimizer: Optimizer, angular_step_size: float = 0.01, norm_type: str = 'l2',
                 normalize_to: str = 'initial', fixed_norm_value: float = 1.0):
        self.base_optimizer = base_optimizer
        self.angular_step_size = angular_step_size
        self.norm_type = norm_type
        self.normalize_to = normalize_to
        self.fixed_norm_value = fixed_norm_value
        if normalize_to == 'initial':
            self.initial_norms = {}
            for group_idx, group in enumerate(base_optimizer.param_groups):
                for param_idx, param in enumerate(group['params']):
                    if param.requires_grad:
                        key = (group_idx, param_idx)
                        with torch.no_grad():
                            self.initial_norms[key] = param.data.norm(
                                2).item() if norm_type == 'l2' else param.data.abs().max().item()
        self.param_groups = base_optimizer.param_groups
        self.state = base_optimizer.state

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None):
        loss = self.base_optimizer.step(closure)
        for group_idx, group in enumerate(self.base_optimizer.param_groups):
            for param_idx, param in enumerate(group['params']):
                if param.requires_grad and param.grad is not None:
                    key = (group_idx, param_idx)
                    current_norm = param.data.norm(2) if self.norm_type == 'l2' else param.data.abs().max()
                    target_norm = self.initial_norms.get(key,
                                                         1.0) if self.normalize_to == 'initial' else self.fixed_norm_value
                    if current_norm > 1e-8:
                        new_norm = current_norm * (1 - self.angular_step_size) + target_norm * self.angular_step_size
                        param.data.mul_(new_norm / current_norm)
        return loss

    def zero_grad(self, set_to_none: bool = True):
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return self.base_optimizer.state_dict()  # Simplified for this paste

    def load_state_dict(self, state_dict):
        self.base_optimizer.load_state_dict(state_dict)


# =============================================================================
# CONFIGURATION
# =============================================================================
@dataclass
class Config:
    n_embd: int = 1024
    n_head: int = 16
    n_layer: int = 12
    dropout: float = 0.1
    batch_size: int = 768
    vocab_size: int = 6000
    block_size: int = 10
    mask_prob: float = 0.15 # bak 0.15
    mask_token_id: int = 0
    learning_rate: float = 1e-5
    max_iters: int = 50000
    weight_decay: float = 0.0 #bak 0.0
    grad_clip: float = 1.0
    warmup_iters: int = 3000
    use_mixed_precision: bool = True
    mlm_lambda: float = 0.5 #bak 0.5
    reg_lambda: float = 0.5
    supcon_lambda: float = 0.1 #bak 0.1


config = Config()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# MODEL COMPONENTS
# =============================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.weight * x * torch.rsqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.n_head, self.n_embd = config.n_head, config.n_embd

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = RMSNorm(config.n_embd)
        self.mlp = SwiGLU(config.n_embd, 4 * config.n_embd)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class FastCrossAttentionFusion(nn.Module):
    def __init__(self, n_embd, fusion_dim=384, out_dim=96):
        super().__init__()
        self.proj_h = nn.Linear(n_embd, fusion_dim)
        self.q_proj = nn.Linear(28, fusion_dim // 2)
        self.kv_proj = nn.Linear(fusion_dim, fusion_dim)
        self.out = nn.Linear(fusion_dim // 2, out_dim)

    def forward(self, numeric, player_emb):
        Q = self.q_proj(numeric).unsqueeze(1)
        h_proj = self.proj_h(player_emb)
        K, V = self.kv_proj(h_proj).chunk(2, dim=-1)
        attn_out = torch.matmul(F.softmax(torch.matmul(Q, K.transpose(-2, -1)) / (K.shape[-1] ** 0.5), dim=-1), V)
        return self.out(attn_out.squeeze(1))


class SOTARowTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wte_homeaway = nn.Embedding(2, config.n_embd)
        self.wte_team_rest = nn.Embedding(32, config.n_embd)
        self.wte_games = nn.Embedding(100, config.n_embd)
        self.wte_days = nn.Embedding(250, config.n_embd)
        self.wpe = nn.Embedding(25, config.n_embd)
        self.numeric_proj = nn.Sequential(nn.Linear(28, config.n_embd), nn.SiLU(), nn.Dropout(config.dropout))
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.ln_f = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.cross_attn_fusion = FastCrossAttentionFusion(config.n_embd, fusion_dim=384, out_dim=96)
        self.pool_attn = nn.Sequential(nn.Linear(config.n_embd, 32), nn.Tanh(), nn.Linear(32, 1))

        combined_dim = config.n_embd + 96
        self.reg_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(combined_dim, 128), nn.SiLU(), nn.Dropout(0.5), nn.Linear(128, 64), nn.SiLU(),
                          nn.Dropout(0.4), nn.Linear(64, 1)),
            nn.Linear(combined_dim, 1)
        ])
        self.apply(self._init_weights)
        self.reg_loss_fn = WarmupWeightedMAELoss()

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, numeric_features, targets=None, reg_targets=None):
        B, T = idx.size()
        tok_emb = torch.cat([self.wte(idx[:, :10]), self.wte_homeaway(idx[:, 10]).unsqueeze(1),
                             self.wte_team_rest(idx[:, 11:13]), self.wte_games(idx[:, 13]).unsqueeze(1),
                             self.wte_days(idx[:, 14]).unsqueeze(1), self.wte_games(idx[:, 15:25])], dim=1)
        x = tok_emb + self.wpe(torch.arange(0, 25, device=idx.device)) + self.numeric_proj(numeric_features).unsqueeze(
            1).expand(-1, T, -1)
        x = self.drop(x)
        for block in self.blocks: x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss_mlm = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1),
                                   ignore_index=-100) if targets is not None else None

        x_pool = (x * F.softmax(self.pool_attn(x).squeeze(-1), dim=1).unsqueeze(-1)).sum(dim=1)
        combined = torch.cat([x_pool, self.cross_attn_fusion(numeric_features, x)], dim=-1)
        reg_pred = torch.stack([head(combined).squeeze(-1) for head in self.reg_heads], dim=-1).mean(dim=-1)
        loss_reg = self.reg_loss_fn(reg_pred, reg_targets) if reg_targets is not None else None

        return logits, reg_pred, loss_mlm, loss_reg, combined

class MemoryMappedLineupDataset(Dataset):
    def __init__(self, config, cache_dir):
        self.config = config
        self.length = int(np.load(os.path.join(cache_dir, 'length.npy')))
        self.lineup_mmap = np.memmap(os.path.join(cache_dir, 'lineup.dat'), dtype='int16', mode='r',
                                     shape=(self.length, 25))
        self.numeric_mmap = np.memmap(os.path.join(cache_dir, 'numeric.dat'), dtype='float16', mode='r',
                                      shape=(self.length, 28))
        self.margin_mmap = np.memmap(os.path.join(cache_dir, 'margin.dat'), dtype='float16', mode='r',
                                     shape=(self.length,))
        self.act_ou_mmap = np.memmap(os.path.join(cache_dir, 'act_ou.dat'), dtype='int8', mode='r',
                                     shape=(self.length,))

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        x = torch.from_numpy(self.lineup_mmap[idx].copy())  # int16 ndarray (shape 25,)
        mask = torch.rand(x.shape) < self.config.mask_prob
        mlm_targets = x.clone()
        mlm_targets[~mask] = -100
        x[mask] = self.config.mask_token_id

        return {
            'x': x.long(),  # Critical for embeddings
            'numeric': torch.from_numpy(self.numeric_mmap[idx].copy()),
            'mlm_targets': mlm_targets.long(),  # Critical for cross_entropy
            'reg': torch.tensor(self.margin_mmap[idx]),  # ← Fixed: handles scalar np.float16 correctly
            'act_ou': torch.tensor(self.act_ou_mmap[idx])
        }

def prepare_batch_arrays(df_batch):
    """Convert a pandas batch to the four numpy arrays needed for memmaps."""
    n = len(df_batch)

    # ----- lineup tokens (int16 now, shape (n, 25)) -----
    lineup = np.zeros((n, 25), dtype=np.int16)

    # First 10: categorical player IDs (vocab < 6000)
    lineup[:, :10] = np.stack([df_batch[c].values.astype(np.int16) for c in global_config.CATEGORICAL_COLS], axis=1)

    # HomeAway (0 or 1)
    lineup[:, 10] = df_batch['HomeAway'].fillna(0).values.astype(np.int16)

    # Team rest days (0-30)
    lineup[:, 11:13] = np.clip(np.round(df_batch[['Team1_RestDays', 'Team2_RestDays']].fillna(7).values), 0, 30).astype(np.int16)

    # Team1 games played (0-99)
    lineup[:, 13] = np.clip(df_batch['Team1_GamesPlayed'].fillna(0).values, 0, 99).astype(np.int16)

    # Days into season (0-249)
    lineup[:, 14] = np.clip(df_batch['DaysIntoSeason'].fillna(0).values, 0, 249).astype(np.int16)

    # Per-player games played (10 tokens, 0-99 each)
    lineup[:, 15:25] = np.stack([
        np.clip(df_batch[f'p{i}_GamesPlayed'].fillna(0).values, 0, 99).astype(np.int16) for i in range(1, 11)
    ], axis=1)

    # ----- numeric features (unchanged, float16) -----
    numeric_list = []
    for i in range(10):
        col = f'{global_config.CATEGORICAL_COLS[i]}_PrePts'
        if col in df_batch.columns:
            numeric_list.append(np.clip((df_batch[col].fillna(20).values - 10) / 30, 0, 1))
        else:
            numeric_list.append(np.zeros(n, dtype=np.float16))

    numeric_list.extend([
        np.clip((df_batch['VegasLine'].fillna(230).values - 190) / 60, 0, 1),
        np.clip((df_batch['TotalPrePts'].fillna(200).values - 100) / 200, 0, 1),
        df_batch['HomeAway'].fillna(0).values.astype(np.float16),
        np.clip(df_batch['Team1_RestDays'].fillna(7).values / 10, 0, 1),
        np.clip(df_batch['Team2_RestDays'].fillna(7).values / 10, 0, 1),
        np.clip(df_batch['Team1_GamesPlayed'].fillna(0).values / 82, 0, 1),
        np.clip(df_batch['Team2_GamesPlayed'].fillna(0).values / 82, 0, 1),
        np.clip(df_batch['DaysIntoSeason'].fillna(0).values / 200, 0, 1),
    ])
    for i in range(1, 11):
        numeric_list.append(np.clip(df_batch[f'p{i}_GamesPlayed'].fillna(0).values / 82, 0, 1))

    numeric = np.stack(numeric_list, axis=1).astype(np.float16)

    # ----- regression target (float16) -----
    margin = ((df_batch[global_config.TARGET_COL_REGRESSION].values -
               df_batch['VegasLine'].fillna(230).values) / 10.0).astype(np.float16)

    # ----- ActOU (int8) -----
    act_ou = df_batch['ActOU'].values.astype(np.int8)

    return lineup, numeric, margin, act_ou

def create_memory_mapped_datasets(train_cache, val_cache, parquet_path, config):
    """Create train/val memmaps in chunks without ever loading the full dataset."""
    train_length_path = os.path.join(train_cache, 'length.npy')
    val_length_path = os.path.join(val_cache, 'length.npy')

    # Skip if both caches already exist
    if os.path.exists(train_length_path) and os.path.exists(val_length_path):
        print("Memmap caches already exist — skipping creation.")
        return

    os.makedirs(train_cache, exist_ok=True)
    os.makedirs(val_cache, exist_ok=True)

    pf = pq.ParquetFile(parquet_path)

    needed_cols = (global_config.CATEGORICAL_COLS +
                   [global_config.TARGET_COL_REGRESSION, global_config.DATE_COL,
                    'HomeAway', 'Team1_RestDays', 'Team2_RestDays', 'Team1_GamesPlayed',
                    'Team2_GamesPlayed', 'DaysIntoSeason', 'VegasLine', 'TotalPrePts', 'ActOU'] +
                   [f'p{i}_PrePts' for i in range(1, 11)] +
                   [f'p{i}_GamesPlayed' for i in range(1, 11)])

    batch_size = 100_000_000  # Adjust based on your RAM — 1M rows is usually safe

    val_start = pd.to_datetime(global_config.VAL_START)
    val_end = pd.to_datetime(global_config.VAL_END)

    # ==================== FIRST PASS: COUNT ROWS ====================
    print("First pass: counting rows...")
    train_rows = val_rows = 0
    total_batches = (pf.metadata.num_rows + batch_size - 1) // batch_size  # approx for tqdm
    for batch in tqdm(pf.iter_batches(batch_size=batch_size, columns=needed_cols), total=total_batches,
                      desc="Counting"):
        dfb = batch.to_pandas()
        dfb[global_config.DATE_COL] = pd.to_datetime(dfb[global_config.DATE_COL])
        valid = dfb[global_config.TARGET_COL_REGRESSION] > 100
        dfb = dfb[valid]

        if len(dfb) == 0:
            continue

        val_mask = (dfb[global_config.DATE_COL] >= val_start) & (dfb[global_config.DATE_COL] <= val_end)
        train_rows += len(dfb[~val_mask])
        val_rows += len(dfb[val_mask])

        del dfb
        gc.collect()

    print(f"Counted → Train: {train_rows:,} rows | Val: {val_rows:,} rows")

    # ==================== CREATE MEMMAPS ====================
    train_lineup = np.memmap(os.path.join(train_cache, 'lineup.dat'), dtype='int16', mode='w+', shape=(train_rows, 25))
    train_numeric = np.memmap(os.path.join(train_cache, 'numeric.dat'), dtype='float16', mode='w+', shape=(train_rows, 28))
    train_margin = np.memmap(os.path.join(train_cache, 'margin.dat'), dtype='float16', mode='w+', shape=(train_rows,))
    train_act_ou = np.memmap(os.path.join(train_cache, 'act_ou.dat'), dtype='int8', mode='w+', shape=(train_rows,))

    val_lineup = np.memmap(os.path.join(val_cache, 'lineup.dat'), dtype='int16', mode='w+', shape=(val_rows, 25))
    val_numeric = np.memmap(os.path.join(val_cache, 'numeric.dat'), dtype='float16', mode='w+', shape=(val_rows, 28))
    val_margin = np.memmap(os.path.join(val_cache, 'margin.dat'), dtype='float16', mode='w+', shape=(val_rows,))
    val_act_ou = np.memmap(os.path.join(val_cache, 'act_ou.dat'), dtype='int8', mode='w+', shape=(val_rows,))

    np.save(train_length_path, train_rows)
    np.save(val_length_path, val_rows)

    # ==================== SECOND PASS: WRITE DATA ====================
    # Second pass with progress bar
    print("Second pass: writing to memmaps...")
    train_idx = val_idx = 0
    for batch in tqdm(pf.iter_batches(batch_size=batch_size, columns=needed_cols), total=total_batches, desc="Writing"):
        dfb = batch.to_pandas()
        dfb[global_config.DATE_COL] = pd.to_datetime(dfb[global_config.DATE_COL])
        valid = dfb[global_config.TARGET_COL_REGRESSION] > 100
        dfb = dfb[valid]

        if len(dfb) == 0:
            del dfb
            gc.collect()
            continue

        val_mask = (dfb[global_config.DATE_COL] >= val_start) & (dfb[global_config.DATE_COL] <= val_end)
        train_batch = dfb[~val_mask]
        val_batch = dfb[val_mask]

        # Free the big original batch ASAP
        del dfb
        gc.collect()

        # ===== PROCESS TRAIN FIRST =====
        if len(train_batch) > 0:
            lineup_arr, numeric_arr, margin_arr, act_ou_arr = prepare_batch_arrays(train_batch)
            end = train_idx + len(train_batch)
            train_lineup[train_idx:end] = lineup_arr
            train_numeric[train_idx:end] = numeric_arr
            train_margin[train_idx:end] = margin_arr
            train_act_ou[train_idx:end] = act_ou_arr
            train_idx = end

            # Free train-specific stuff immediately
            del train_batch, lineup_arr, numeric_arr, margin_arr, act_ou_arr
            gc.collect()

        # ===== THEN PROCESS VAL =====
        if len(val_batch) > 0:
            lineup_arr, numeric_arr, margin_arr, act_ou_arr = prepare_batch_arrays(val_batch)
            end = val_idx + len(val_batch)
            val_lineup[val_idx:end] = lineup_arr
            val_numeric[val_idx:end] = numeric_arr
            val_margin[val_idx:end] = margin_arr
            val_act_ou[val_idx:end] = act_ou_arr
            val_idx = end

            # Free val-specific stuff
            del val_batch, lineup_arr, numeric_arr, margin_arr, act_ou_arr
            gc.collect()

    # Final flush
    for arr in [train_lineup, train_numeric, train_margin, train_act_ou,
                val_lineup, val_numeric, val_margin, val_act_ou]:
        arr.flush()

    print("Memmap creation complete.")



# class MemoryMappedLineupDataset(Dataset):
#     def __init__(self, df, config, cache_dir):
#         os.makedirs(cache_dir, exist_ok=True)
#         self.config, self.cache_dir = config, cache_dir
#         if df is not None:
#             n_rows = len(df)
#             self.lineup_mmap = np.memmap(os.path.join(cache_dir, 'lineup.dat'), dtype='int64', mode='w+',
#                                          shape=(n_rows, 25))
#             # ↓↓↓ CHANGED TO float16 ↓↓↓
#             self.numeric_mmap = np.memmap(os.path.join(cache_dir, 'numeric.dat'), dtype='float16', mode='w+',
#                                           shape=(n_rows, 28))
#             # ↓↓↓ ALSO float16 for regression target (normalized small values) ↓↓↓
#             self.margin_mmap = np.memmap(os.path.join(cache_dir, 'margin.dat'), dtype='float16', mode='w+',
#                                          shape=(n_rows,))
#             self.act_ou_mmap = np.memmap(os.path.join(cache_dir, 'act_ou.dat'), dtype='int8', mode='w+',
#                                          shape=(n_rows,))
#
#             # --- POPULATE (unchanged logic, just final astype to float16) ---
#             # 1. Tokens (same as before)
#             self.lineup_mmap[:] = np.concatenate([
#                 np.stack([df[c].values.astype(np.int64) for c in global_config.CATEGORICAL_COLS], axis=1),
#                 df['HomeAway'].fillna(0).values.astype(np.int64)[:, None],
#                 np.clip(np.round(df[['Team1_RestDays', 'Team2_RestDays']].fillna(7).values), 0, 30).astype(np.int64),
#                 np.clip(df['Team1_GamesPlayed'].fillna(0).values.astype(np.int64), 0, 99)[:, None],
#                 np.clip(df['DaysIntoSeason'].fillna(0).values, 0, 249).astype(np.int64)[:, None],
#                 np.stack(
#                     [np.clip(df[f'p{i}_GamesPlayed'].fillna(0).values, 0, 99).astype(np.int64) for i in range(1, 11)],
#                     axis=1)
#             ], axis=1)
#
#             # 2. Numeric - final stack as float16
#             numeric_list = []
#             for i in range(10):
#                 numeric_list.append(
#                     np.clip((df[f'{global_config.CATEGORICAL_COLS[i]}_PrePts'].fillna(20).values - 10) / 30, 0, 1)
#                     if f'{global_config.CATEGORICAL_COLS[i]}_PrePts' in df else np.zeros(n_rows, dtype=np.float16)
#                 )
#             numeric_list.extend([
#                 np.clip((df['VegasLine'].fillna(230).values - 190) / 60, 0, 1),
#                 np.clip((df['TotalPrePts'].fillna(200).values - 100) / 200, 0, 1),
#                 df['HomeAway'].fillna(0).values,
#                 np.clip(df['Team1_RestDays'].fillna(7).values / 10, 0, 1),
#                 np.clip(df['Team2_RestDays'].fillna(7).values / 10, 0, 1),
#                 np.clip(df['Team1_GamesPlayed'].fillna(0).values / 82, 0, 1),
#                 np.clip(df['Team2_GamesPlayed'].fillna(0).values / 82, 0, 1),
#                 np.clip(df['DaysIntoSeason'].fillna(0).values / 200, 0, 1)
#             ])
#             for i in range(1, 11):
#                 numeric_list.append(np.clip(df[f'p{i}_GamesPlayed'].fillna(0).values / 82, 0, 1))
#             # ↓↓↓ Explicit float16 ↓↓↓
#             self.numeric_mmap[:] = np.stack(numeric_list, axis=1).astype(np.float16)
#
#             # 3. Targets - margin now float16
#             self.margin_mmap[:] = (df[global_config.TARGET_COL_REGRESSION].values - df['VegasLine'].fillna(230).values) / 10.0
#             self.margin_mmap[:] = self.margin_mmap[:].astype(np.float16)  # Ensure cast
#             self.act_ou_mmap[:] = df['ActOU'].values.astype(np.int8)
#
#             for m in [self.lineup_mmap, self.numeric_mmap, self.margin_mmap, self.act_ou_mmap]: m.flush()
#             self.length = n_rows
#             np.save(os.path.join(cache_dir, 'length.npy'), n_rows)
#         else:
#             self.length = int(np.load(os.path.join(cache_dir, 'length.npy')))
#             self.lineup_mmap = np.memmap(os.path.join(cache_dir, 'lineup.dat'), dtype='int64', mode='r',
#                                          shape=(self.length, 25))
#             # ↓↓↓ float16 on read ↓↓↓
#             self.numeric_mmap = np.memmap(os.path.join(cache_dir, 'numeric.dat'), dtype='float16', mode='r',
#                                           shape=(self.length, 28))
#             self.margin_mmap = np.memmap(os.path.join(cache_dir, 'margin.dat'), dtype='float16', mode='r',
#                                          shape=(self.length,))
#             self.act_ou_mmap = np.memmap(os.path.join(cache_dir, 'act_ou.dat'), dtype='int8', mode='r',
#                                          shape=(self.length,))
#
#     def __len__(self):
#         return self.length
#
#     def __getitem__(self, idx):
#         x = torch.from_numpy(self.lineup_mmap[idx].copy())
#         mask = torch.rand(x.shape) < self.config.mask_prob
#         mlm_targets = x.clone()
#         mlm_targets[~mask] = -100
#         x[mask] = self.config.mask_token_id
#         # numeric and reg_target now naturally float16 tensors
#         return {'x': x,
#                 'numeric': torch.from_numpy(self.numeric_mmap[idx].copy()),
#                 'mlm_targets': mlm_targets,
#                 'reg': torch.from_numpy(self.margin_mmap[idx].copy()),  # ← also float16
#                 'act_ou': torch.tensor(self.act_ou_mmap[idx])}

# =============================================================================
# DATASET
# =============================================================================
# class MemoryMappedLineupDataset(Dataset):
#     def __init__(self, df, config, cache_dir):
#         os.makedirs(cache_dir, exist_ok=True)
#         self.config, self.cache_dir = config, cache_dir
#         if df is not None:
#             n_rows = len(df)
#             self.lineup_mmap = np.memmap(os.path.join(cache_dir, 'lineup.dat'), dtype='int64', mode='w+',
#                                          shape=(n_rows, 25))
#             self.numeric_mmap = np.memmap(os.path.join(cache_dir, 'numeric.dat'), dtype='float32', mode='w+',
#                                           shape=(n_rows, 28))
#             self.margin_mmap = np.memmap(os.path.join(cache_dir, 'margin.dat'), dtype='float32', mode='w+',
#                                          shape=(n_rows,))
#             self.act_ou_mmap = np.memmap(os.path.join(cache_dir, 'act_ou.dat'), dtype='int8', mode='w+',
#                                          shape=(n_rows,))
#
#             # --- POPULATE (Simplified for brevity but functionally identical) ---
#             # 1. Tokens
#             self.lineup_mmap[:] = np.concatenate([
#                 np.stack([df[c].values.astype(np.int64) for c in global_config.CATEGORICAL_COLS], axis=1),
#                 df['HomeAway'].fillna(0).values.astype(np.int64)[:, None],
#                 np.clip(np.round(df[['Team1_RestDays', 'Team2_RestDays']].fillna(7).values), 0, 30).astype(np.int64),
#                 np.clip(df['Team1_GamesPlayed'].fillna(0).values.astype(np.int64), 0, 99)[:, None],
#                 np.clip(df['DaysIntoSeason'].fillna(0).values, 0, 249).astype(np.int64)[:, None],
#                 np.stack(
#                     [np.clip(df[f'p{i}_GamesPlayed'].fillna(0).values, 0, 99).astype(np.int64) for i in range(1, 11)],
#                     axis=1)
#             ], axis=1)
#
#             # 2. Numeric
#             numeric_list = []
#             for i in range(10): numeric_list.append(
#                 np.clip((df[f'{global_config.CATEGORICAL_COLS[i]}_PrePts'].fillna(20).values - 10) / 30, 0,
#                         1) if f'{global_config.CATEGORICAL_COLS[i]}_PrePts' in df else np.zeros(n_rows))
#             numeric_list.extend([
#                 np.clip((df['VegasLine'].fillna(230).values.astype(np.float32) - 190) / 60, 0, 1),
#                 np.clip((df['TotalPrePts'].fillna(200).values - 100) / 200, 0, 1),
#                 df['HomeAway'].fillna(0).values.astype(np.float32),
#                 np.clip(df['Team1_RestDays'].fillna(7).values / 10, 0, 1),
#                 np.clip(df['Team2_RestDays'].fillna(7).values / 10, 0, 1),
#                 np.clip(df['Team1_GamesPlayed'].fillna(0).values / 82, 0, 1),
#                 np.clip(df['Team2_GamesPlayed'].fillna(0).values / 82, 0, 1),
#                 np.clip(df['DaysIntoSeason'].fillna(0).values / 200, 0, 1)
#             ])
#             for i in range(1, 11): numeric_list.append(np.clip(df[f'p{i}_GamesPlayed'].fillna(0).values / 82, 0, 1))
#             self.numeric_mmap[:] = np.stack(numeric_list, axis=1).astype(np.float32)
#
#             # 3. Targets
#             self.margin_mmap[:] = (df[global_config.TARGET_COL_REGRESSION].values - df['VegasLine'].fillna(
#                 230).values).astype(np.float32) / 10.0
#             self.act_ou_mmap[:] = df['ActOU'].values.astype(np.int8)
#
#             for m in [self.lineup_mmap, self.numeric_mmap, self.margin_mmap, self.act_ou_mmap]: m.flush()
#             self.length = n_rows
#             np.save(os.path.join(cache_dir, 'length.npy'), n_rows)
#         else:
#             self.length = int(np.load(os.path.join(cache_dir, 'length.npy')))
#             self.lineup_mmap = np.memmap(os.path.join(cache_dir, 'lineup.dat'), dtype='int64', mode='r',
#                                          shape=(self.length, 25))
#             self.numeric_mmap = np.memmap(os.path.join(cache_dir, 'numeric.dat'), dtype='float32', mode='r',
#                                           shape=(self.length, 28))
#             self.margin_mmap = np.memmap(os.path.join(cache_dir, 'margin.dat'), dtype='float32', mode='r',
#                                          shape=(self.length,))
#             self.act_ou_mmap = np.memmap(os.path.join(cache_dir, 'act_ou.dat'), dtype='int8', mode='r',
#                                          shape=(self.length,))
#
#     def __len__(self):
#         return self.length
#
#     def __getitem__(self, idx):
#         x = torch.from_numpy(self.lineup_mmap[idx].copy())
#         mask = torch.rand(x.shape) < self.config.mask_prob
#         mlm_targets = x.clone();
#         mlm_targets[~mask] = -100;
#         x[mask] = self.config.mask_token_id
#         return {'x': x, 'numeric': torch.from_numpy(self.numeric_mmap[idx].copy()), 'mlm_targets': mlm_targets,
#                 'reg': torch.tensor(self.margin_mmap[idx]), 'act_ou': torch.tensor(self.act_ou_mmap[idx])}


# =============================================================================
# MAIN TRAIN LOOP
# =============================================================================
def train():
    setup_torch_compile()
    print("=" * 80 + "\nFULLY OPTIMIZED: CUDA GRAPHS + SUPCON + DUAL-CHECKPOINT\n" + "=" * 80)

    # path = global_config.DATA_PATH
    # print(f"Loading data from {path}...")
    # needed_cols = global_config.CATEGORICAL_COLS + [global_config.TARGET_COL_REGRESSION, global_config.DATE_COL,
    #                                                 'HomeAway', 'Team1_RestDays', 'Team2_RestDays', 'Team1_GamesPlayed',
    #                                                 'Team2_GamesPlayed', 'DaysIntoSeason', 'VegasLine', 'TotalPrePts',
    #                                                 'ActOU'] + [f'p{i}_PrePts' for i in range(1, 11)] + [
    #                   f'p{i}_GamesPlayed' for i in range(1, 11)]
    # table = pq.read_table(path, columns=needed_cols)
    # full_df = table.to_pandas()
    # full_df[global_config.DATE_COL] = pd.to_datetime(full_df[global_config.DATE_COL])
    # full_df = full_df[full_df[global_config.TARGET_COL_REGRESSION] > 100]
    #
    # val_start, val_end = pd.to_datetime(global_config.VAL_START), pd.to_datetime(global_config.VAL_END)
    # val_mask = (full_df[global_config.DATE_COL] >= val_start) & (full_df[global_config.DATE_COL] <= val_end)
    # train_df, val_df = full_df[~val_mask].copy(), full_df[val_mask].copy()
    # del full_df;
    # gc.collect()
    #
    # train_cache, val_cache = os.path.join(global_config.OUTPUT_DIR, 'mmap_train'), os.path.join(
    #     global_config.OUTPUT_DIR, 'mmap_val')
    # train_dataset = MemoryMappedLineupDataset(None, config, train_cache) if os.path.exists(
    #     os.path.join(train_cache, 'length.npy')) else MemoryMappedLineupDataset(train_df, config, train_cache)
    # val_dataset = MemoryMappedLineupDataset(None, config, val_cache) if os.path.exists(
    #     os.path.join(val_cache, 'length.npy')) else MemoryMappedLineupDataset(val_df, config, val_cache)
    #
    # train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=0, pin_memory=True,
    #                           drop_last=True)
    # val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    path = global_config.DATA_PATH
    print(f"Preparing memory-mapped datasets from {path}...")
    train_cache = os.path.join(global_config.OUTPUT_DIR, 'mmap_train')
    val_cache = os.path.join(global_config.OUTPUT_DIR, 'mmap_val')

    create_memory_mapped_datasets(train_cache, val_cache, path, config)

    train_dataset = MemoryMappedLineupDataset(config, train_cache)
    val_dataset = MemoryMappedLineupDataset(config, val_cache)

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True,
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)

    model = SOTARowTransformer(config).to(device)
    model = torch.compile(model, backend="cudagraphs")

    base_opt = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay, fused=True)
    optimizer = Hyperball(base_opt, angular_step_size=0.5)
    scaler = GradScaler('cuda')
    criterion_supcon = SupConLoss(temperature=0.1).to(device)

    iter_num, best_val_loss, best_val_acc = 0, float('inf'), 0.0
    ckpt_path = os.path.join(global_config.OUTPUT_DIR, "sota_row_fast_v2_best_total.pt")

    # Simple resume logic
    if os.path.exists(ckpt_path):
        print(f"Resuming from {ckpt_path}...")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)  # Fixed for safety
        model.load_state_dict(ckpt['model']) if not hasattr(model, '_orig_mod') else model._orig_mod.load_state_dict(
            ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        iter_num = ckpt.get('iter_num', 0)

    model.train()
    t0 = time.time()
    train_iter = iter(train_loader)

    while iter_num < config.max_iters:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader); batch = next(train_iter)

        x, numeric = batch['x'].to(device, non_blocking=True), batch['numeric'].to(device, non_blocking=True)
        mlm_targets, reg_targets = batch['mlm_targets'].to(device, non_blocking=True), batch['reg'].to(device,
                                                                                                       non_blocking=True)
        act_ou_batch = batch['act_ou'].to(device, non_blocking=True)

        with autocast(device_type='cuda', dtype=torch.float16):
            _, reg_pred, l_mlm, l_reg, embeddings = model(x, numeric, targets=mlm_targets, reg_targets=reg_targets)
            l_supcon = criterion_supcon(embeddings, act_ou_batch)
            loss = (config.mlm_lambda * l_mlm) + (config.reg_lambda * l_reg) + (config.supcon_lambda * l_supcon)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer);
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        scaler.step(optimizer);
        scaler.update();
        optimizer.zero_grad(set_to_none=True)

        if iter_num % 100 == 0:
            train_acc = ((reg_pred > 0).long() == act_ou_batch).float().mean().item()
            print(
                f"[{iter_num}] Loss: {loss.item():.4f} (MLM: {l_mlm.item():.4f} Reg: {l_reg.item():.4f} SC: {l_supcon.item():.4f}) Acc: {train_acc:.4f} | {(time.time() - t0) * 10:.0f}ms")
            t0 = time.time()

        if iter_num % 1000 == 0 and iter_num > 0:
            model.eval()
            v_losses = {'reg': [], 'mlm': [], 'acc': []}
            with torch.no_grad():
                for i, vb in enumerate(val_loader):
                    if i >= 200: break
                    vx, vn = vb['x'].to(device, non_blocking=True), vb['numeric'].to(device, non_blocking=True)
                    vr, vm = vb['reg'].to(device, non_blocking=True), vb['mlm_targets'].to(device, non_blocking=True)
                    va = vb['act_ou'].to(device, non_blocking=True)

                    # ← ADD THIS LINE AND INDENT THE FORWARD CALL
                    with autocast(device_type='cuda', dtype=torch.float16):
                        _, vl_reg_pred, vl_mlm, vl_reg, _ = model(vx, vn, targets=vm, reg_targets=vr)

                    v_losses['reg'].append(vl_reg.item())
                    v_losses['mlm'].append(vl_mlm.item())
                    v_losses['acc'].append(((vl_reg_pred > 0).long() == va).float().mean().item())

            avg_mlm, avg_reg, val_acc = np.mean(v_losses['mlm']), np.mean(v_losses['reg']), np.mean(v_losses['acc'])
            val_loss = config.mlm_lambda * avg_mlm + config.reg_lambda * avg_reg
            print(f"\n--- VAL: {val_loss:.4f} (MLM: {avg_mlm:.4f} Reg: {avg_reg:.4f} Acc: {val_acc:.4f}) ---\n")

            # SAVE 1: BEST TOTAL (Standard)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                print("★ BEST TOTAL SAVED")
                state = model._orig_mod.state_dict() if hasattr(model, '_orig_mod') else model.state_dict()
                torch.save({'model': state, 'optimizer': optimizer.state_dict(), 'iter_num': iter_num}, ckpt_path)

            # SAVE 2: BEST ACCURACY (The Money Maker)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                print(f"★ BEST ACCURACY SAVED ({best_val_acc:.4f})")
                state = model._orig_mod.state_dict() if hasattr(model, '_orig_mod') else model.state_dict()
                torch.save({'model': state, 'optimizer': optimizer.state_dict(), 'iter_num': iter_num,
                            'best_acc': best_val_acc},
                           os.path.join(global_config.OUTPUT_DIR, "sota_row_fast_v2_best_acc.pt"))

            model.train()
        iter_num += 1


if __name__ == "__main__":
    train()