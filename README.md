# 🏀 NBA DFS Machine Learning Pipeline

End-to-end machine learning system for predicting NBA player fantasy scores, featuring transformer pre-training, LightGBM ensembles, walk-forward validation, and automated DraftKings lineup optimization.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)
![LightGBM](https://img.shields.io/badge/LightGBM-4.0+-green)

## 🏗️ Pipeline Architecture

```
┌──────────────┐    ┌──────────────────┐    ┌───────────────────┐
│  Data Layer  │───▶│ Feature Engine    │───▶│ Model Training    │
│              │    │                  │    │                   │
│ • NBA API    │    │ • 100+ rolling   │    │ • MLM Pre-train   │
│ • Box Scores │    │   statistics     │    │ • Row Transformer │
│ • Vegas Odds │    │ • Vegas interact.│    │ • LightGBM Head   │
│ • Ownership  │    │ • Positional ctx │    │ • Walk-Forward    │
└──────────────┘    └──────────────────┘    └───────┬───────────┘
                                                     │
                    ┌──────────────────┐    ┌───────▼───────────┐
                    │  DraftKings      │◀───│ Lineup Optimizer  │
                    │  Submission      │    │                   │
                    │                  │    │ • PuLP ILP        │
                    │ • CSV upload     │    │ • GA Evolution    │
                    │ • Multi-lineup   │    │ • Salary/Position │
                    └──────────────────┘    └───────────────────┘
```

## ⚡ Key Features

### Data Collection & Processing
- **NBA API Integration** — Automated box score collection across 7+ NBA seasons (2017-2025)
- **Vegas Odds Ingestion** — Over/under lines, spreads, and implied totals
- **Ownership Data** — Historical DraftKings ownership percentages
- **Injury Reports** — Real-time injury status integration

### Feature Engineering (100+ Features)
- Rolling player statistics (3, 5, 10, 20 game windows)
- Vegas odds × salary interaction features
- Positional context (starter/bench, minutes projection)
- Team pace and defensive rating adjustments
- Home/away splits with rest day effects

### Model Architecture
- **Masked Language Model (MLM) Pre-Training** — Learn player representations from lineup context
- **SOTA Row-Level Transformer** — 1024-dim, 12-layer, 16-head transformer
- **LightGBM Ensemble** — Gradient-boosted trees on transformer embeddings
- **Multi-Target Training** — Simultaneous prediction of DK points, ownership, and over/under

### Optimization
- **Walk-Forward Validation** — Temporal cross-validation preventing data leakage
- **Genetic Algorithm Feature Selection** — DEAP-based evolutionary feature search
- **Optuna Hyperparameter Tuning** — Bayesian optimization of LGBM parameters
- **PuLP Lineup Optimization** — Integer linear programming for DraftKings salary constraints

## 📊 Results

| Metric | Value |
|--------|-------|
| Player Prediction MAE | ~8.2 DK points |
| Spearman Rank Correlation | 0.42 |
| Walk-Forward Win Rate | Competitive with top-20 projections |
| Feature Count | 100+ engineered features |
| Training Data | 7+ NBA seasons, 2,000+ game dates |

## 📁 Project Structure

```
nba-ml-pipeline/
├── data_collection/
│   ├── collect_boxscores.py       # NBA API box score collector
│   ├── collect_vegas_odds.py      # Vegas odds scraper
│   └── collect_ownership.py       # DK ownership data
├── feature_engineering/
│   ├── build_features.py          # 100+ feature computation
│   ├── add_vegas_features.py      # Vegas interaction features
│   └── technical_indicators.py    # Rolling statistical features
├── models/
│   ├── train_mlm.py               # Masked language model pre-training
│   ├── train_transformer.py       # SOTA row transformer training
│   ├── train_lgbm.py              # LightGBM ensemble training
│   └── walk_forward.py            # Walk-forward validation framework
├── optimization/
│   ├── lineup_optimizer.py        # PuLP-based DK lineup optimizer
│   ├── ga_feature_selection.py    # Genetic algorithm feature search
│   └── optuna_tuning.py           # Hyperparameter optimization
├── config.py                      # Pipeline configuration
├── requirements.txt               # Dependencies
└── README.md
```

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Collect data
python data_collection/collect_boxscores.py --seasons 2020-2025

# Build features
python feature_engineering/build_features.py

# Train models with walk-forward validation
python models/walk_forward.py --folds 5

# Generate optimized lineups for today
python optimization/lineup_optimizer.py --date today --n-lineups 20
```

## 🛠️ Technologies
Python, PyTorch, LightGBM, XGBoost, Optuna, PuLP, DEAP, SHAP, Pandas, NumPy, scikit-learn, nba_api

## 📝 License
MIT License

## 👤 Author
**Steve Knieriem** — Independent ML Engineer
[LinkedIn](https://www.linkedin.com/in/steve-knieriem-03b80476/)
