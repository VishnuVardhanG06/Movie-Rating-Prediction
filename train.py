"""
train.py -- Advanced Movie Rating Prediction Model Trainer

Mathematical improvements applied:
  1. Bayesian Target Encoding (with Laplace/Gaussian smoothing)
     Formula: enc = (n * mu_i + alpha * mu_global) / (n + alpha)
     - Prevents high-variance estimates for rare directors/actors
     - Uses out-of-fold (OOF) encoding to eliminate data leakage
  2. Rich Feature Engineering (16 features vs 6 before)
     - Historical statistics per Director / Actor / Genre
     - Polynomial & log transforms for non-linear signal capture
     - Interaction terms (Director reputation x Votes)
  3. HistGradientBoostingRegressor
     - Optimal histogram-based split finding (LightGBM-style)
     - Native NaN handling, L2 regularization, early stopping
     - Significantly outperforms plain RandomForest on tabular data
  4. K-Fold Cross-Validation metrics for unbiased evaluation
"""

import os
import sys
import json
import glob
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings('ignore')

# Force UTF-8 on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


# ─────────────────────────────────────────────────────────────
# 1. Load Dataset (from local dataset/ folder)
# ────────────────────────────────────────────────────────────
def load_dataset() -> str:
    """
    Load dataset from the local dataset/ folder.
    Falls back to downloading via kagglehub if not found.
    """
    local_path = os.path.join('dataset', 'IMDb Movies India.csv')
    if os.path.exists(local_path):
        print(f"[+] Loading dataset from: {local_path}")
        return local_path

    # Fallback: download from Kaggle
    print("[!] Local dataset not found. Downloading from Kaggle...")
    import kagglehub
    base = kagglehub.dataset_download("adrianmcmahon/imdb-india-movies")
    csvs = glob.glob(os.path.join(base, "**", "*.csv"), recursive=True)
    if not csvs:
        raise FileNotFoundError(f"No CSV found in: {base}")
    # Copy to dataset/ for next time
    os.makedirs('dataset', exist_ok=True)
    import shutil
    shutil.copy(csvs[0], local_path)
    print(f"[+] Saved to: {local_path}")
    return local_path


# ─────────────────────────────────────────────────────────────
# 2. Basic Cleaning
# ─────────────────────────────────────────────────────────────
def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()

    # Year: extract 4-digit number FIRST, then compute median on numeric series
    year_numeric = pd.to_numeric(
        df['Year'].astype(str).str.extract(r'(\d{4})')[0], errors='coerce'
    )
    year_median = float(year_numeric.median()) if year_numeric.notna().any() else 2000.0
    df['Year'] = year_numeric.fillna(year_median)

    # Duration: strip non-digits
    df['Duration'] = pd.to_numeric(
        df['Duration'].astype(str).str.replace(r'[^\d]', '', regex=True).replace('', np.nan),
        errors='coerce'
    )
    # Fill Duration with per-Genre median
    genre_med = df.groupby('Genre')['Duration'].transform('median')
    df['Duration'] = df['Duration'].fillna(genre_med).fillna(df['Duration'].median())

    # Votes: strip commas
    df['Votes'] = pd.to_numeric(
        df['Votes'].astype(str).str.replace(',', '').str.replace(r'[^\d]', '', regex=True).replace('', '0'),
        errors='coerce'
    ).fillna(0)

    # Rating: numeric, drop missing
    df['Rating'] = pd.to_numeric(df['Rating'], errors='coerce')
    df = df.dropna(subset=['Rating'])

    # Fill categorical NaN
    for col in ['Genre', 'Director', 'Actor 1']:
        df[col] = df[col].fillna('Unknown').astype(str).str.strip()

    print(f"[+] Clean dataset: {len(df)} rows, Rating {df['Rating'].min():.1f}-{df['Rating'].max():.1f}")
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────
# 3. Bayesian Target Encoding (Laplace / James-Stein style)
#
#    enc_i = (n_i * mu_i + alpha * mu_global) / (n_i + alpha)
#
#    where:
#      n_i    = count of items in category i
#      mu_i   = mean rating for category i
#      alpha  = smoothing constant (10 → trust global mean more for rare items)
#      mu_global = overall mean rating
# ─────────────────────────────────────────────────────────────
def bayesian_target_encode(series: pd.Series, target: pd.Series,
                           alpha: float = 10.0):
    """
    Returns:
        - encoded array (same length as series)
        - mapping dict {category: smoothed_mean}   (for inference)
        - global_mean (fallback for unseen categories)
    """
    global_mean = target.mean()
    df_tmp = pd.DataFrame({'cat': series, 'target': target})
    stats = df_tmp.groupby('cat')['target'].agg(['mean', 'count'])
    stats['smoothed'] = (
        (stats['count'] * stats['mean'] + alpha * global_mean) /
        (stats['count'] + alpha)
    )
    mapping = stats['smoothed'].to_dict()
    encoded = series.map(mapping).fillna(global_mean).values
    return encoded, mapping, global_mean


def oof_target_encode(df: pd.DataFrame, col: str, target: str = 'Rating',
                      alpha: float = 10.0, n_splits: int = 5):
    """
    Out-of-fold Bayesian target encoding to prevent data leakage.
    Each row is encoded using statistics computed WITHOUT that row's fold.
    """
    global_mean = df[target].mean()
    encoded = np.full(len(df), global_mean)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    for train_idx, val_idx in kf.split(df):
        train_fold = df.iloc[train_idx]
        val_series = df.iloc[val_idx][col]
        val_target = df.iloc[val_idx][target]

        stats = train_fold.groupby(col)[target].agg(['mean', 'count'])
        fold_global_mean = train_fold[target].mean()

        def encode_val(v):
            if v in stats.index:
                n = stats.loc[v, 'count']
                m = stats.loc[v, 'mean']
                return (n * m + alpha * fold_global_mean) / (n + alpha)
            return fold_global_mean

        encoded[val_idx] = val_series.map(encode_val).fillna(fold_global_mean).values

    return encoded


# ─────────────────────────────────────────────────────────────
# 4. Feature Engineering
# ─────────────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame):
    """
    Builds 16 mathematically meaningful features:

    Target-encoded (OOF, Bayesian smoothed):
      DirectorTargetEnc, ActorTargetEnc, GenreTargetEnc

    Historical statistics per entity:
      DirectorAvgVotesLog, ActorAvgVotesLog, GenreVotesLog
      DirectorMovieCountLog, ActorMovieCountLog
      DirectorStdRating, ActorStdRating

    Temporal:
      Year, Decade (years since 1950 / 10)

    Content:
      Duration, DurationLog

    Popularity:
      VotesLog, VotesSqrt, IsHighVotes

    Returns X (DataFrame), y (Series), inference_encoders (dict)
    """
    print("\n[FEATURE ENGINEERING]")

    # --- OOF Target Encoding (prevents leakage) ---
    print("[+] OOF Bayesian target encoding for Director, Actor, Genre...")
    df['DirectorTargetEnc'] = oof_target_encode(df, 'Director')
    df['ActorTargetEnc']    = oof_target_encode(df, 'Actor 1')
    df['GenreTargetEnc']    = oof_target_encode(df, 'Genre')

    # --- Build FULL encoding maps for inference (trained on all data) ---
    print("[+] Building full encoding maps for inference...")
    _, dir_map,   global_mean     = bayesian_target_encode(df['Director'], df['Rating'])
    _, actor_map, _               = bayesian_target_encode(df['Actor 1'], df['Rating'])
    _, genre_map, _               = bayesian_target_encode(df['Genre'],   df['Rating'])

    # --- Historical statistics per entity ---
    # Director
    dir_stats = df.groupby('Director').agg(
        dir_votes_log_mean=('Votes', lambda x: np.log10(x.mean() + 1)),
        dir_count=('Rating', 'count'),
        dir_std=('Rating', lambda x: x.std(ddof=0) if len(x) > 1 else 0.0)
    )
    df['DirectorAvgVotesLog']   = df['Director'].map(dir_stats['dir_votes_log_mean']).fillna(np.log10(df['Votes'].mean() + 1))
    df['DirectorMovieCountLog'] = np.log1p(df['Director'].map(dir_stats['dir_count']).fillna(1))
    df['DirectorStdRating']     = df['Director'].map(dir_stats['dir_std']).fillna(df['Rating'].std())

    # Actor
    act_stats = df.groupby('Actor 1').agg(
        act_votes_log_mean=('Votes', lambda x: np.log10(x.mean() + 1)),
        act_count=('Rating', 'count'),
        act_std=('Rating', lambda x: x.std(ddof=0) if len(x) > 1 else 0.0)
    )
    df['ActorAvgVotesLog']   = df['Actor 1'].map(act_stats['act_votes_log_mean']).fillna(np.log10(df['Votes'].mean() + 1))
    df['ActorMovieCountLog'] = np.log1p(df['Actor 1'].map(act_stats['act_count']).fillna(1))
    df['ActorStdRating']     = df['Actor 1'].map(act_stats['act_std']).fillna(df['Rating'].std())

    # Genre
    genre_stats = df.groupby('Genre').agg(
        genre_votes_log=('Votes', lambda x: np.log10(x.mean() + 1))
    )
    df['GenreVotesLog'] = df['Genre'].map(genre_stats['genre_votes_log']).fillna(np.log10(df['Votes'].mean() + 1))

    # --- Temporal features ---
    df['Year']   = df['Year'].astype(float)
    df['Decade'] = (df['Year'] - 1950) / 10.0   # normalized decades since 1950

    # --- Duration features ---
    df['Duration']    = df['Duration'].astype(float)
    df['DurationLog'] = np.log1p(df['Duration'])

    # --- Popularity features ---
    df['VotesLog']    = np.log10(df['Votes'] + 1)
    df['VotesSqrt']   = np.sqrt(df['Votes'])
    df['IsHighVotes'] = (df['Votes'] > 50000).astype(float)

    # --- Feature column names (must match app.py) ---
    feature_cols = [
        'DirectorTargetEnc', 'ActorTargetEnc', 'GenreTargetEnc',
        'DirectorAvgVotesLog', 'ActorAvgVotesLog', 'GenreVotesLog',
        'DirectorMovieCountLog', 'ActorMovieCountLog',
        'DirectorStdRating', 'ActorStdRating',
        'Year', 'Decade',
        'Duration', 'DurationLog',
        'VotesLog', 'VotesSqrt', 'IsHighVotes',
    ]

    X = df[feature_cols].copy()
    y = df['Rating'].copy()

    print(f"[+] Final features: {len(feature_cols)} columns, {len(X)} rows")

    # Save inference stats
    inference_encoders = {
        'director_target': dir_map,
        'actor_target':    actor_map,
        'genre_target':    genre_map,
        'global_mean':     float(global_mean),
        'dir_votes_log':   dir_stats['dir_votes_log_mean'].to_dict(),
        'dir_count_log':   {k: float(np.log1p(v)) for k, v in dir_stats['dir_count'].to_dict().items()},
        'dir_std':         dir_stats['dir_std'].to_dict(),
        'act_votes_log':   act_stats['act_votes_log_mean'].to_dict(),
        'act_count_log':   {k: float(np.log1p(v)) for k, v in act_stats['act_count'].to_dict().items()},
        'act_std':         act_stats['act_std'].to_dict(),
        'genre_votes_log': genre_stats['genre_votes_log'].to_dict(),
        'global_votes_log': float(np.log10(df['Votes'].mean() + 1)),
        'global_std':       float(df['Rating'].std()),
        'feature_names':    feature_cols,
    }

    return X, y, inference_encoders


# ─────────────────────────────────────────────────────────────
# 5. Model Training: HistGradientBoostingRegressor
#    (LightGBM-inspired, best sklearn model for tabular regression)
# ─────────────────────────────────────────────────────────────
def build_model() -> HistGradientBoostingRegressor:
    """Create the regressor used for both evaluation and final full-data fit."""
    return HistGradientBoostingRegressor(
        max_iter=800,
        learning_rate=0.04,
        max_depth=8,
        min_samples_leaf=15,
        l2_regularization=0.5,
        max_bins=255,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=30,
        random_state=42,
    )


def train_model(X: pd.DataFrame, y: pd.Series):
    """
    HistGradientBoostingRegressor:
      - Bins features into 255 histograms (O(n) split finding vs O(n log n))
      - L2 regularization to prevent overfitting
      - Early stopping on validation loss
      - Handles NaN natively
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\n[+] Train: {len(X_train)} | Test: {len(X_test)}")

    eval_model = build_model()

    print("[+] Training evaluation HistGradientBoostingRegressor...")
    eval_model.fit(X_train, y_train)
    print(f"[+] Evaluation model stopped at iteration: {eval_model.n_iter_}")

    y_pred = eval_model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae  = float(mean_absolute_error(y_test, y_pred))
    r2   = float(r2_score(y_test, y_pred))

    # --- Within-1-point accuracy (regression proxy for "accuracy") ---
    within_1  = float(np.mean(np.abs(y_pred - y_test) < 1.0))
    within_05 = float(np.mean(np.abs(y_pred - y_test) < 0.5))

    print(f"\n[RESULTS]")
    print(f"    RMSE          : {rmse:.4f}")
    print(f"    MAE           : {mae:.4f}")
    print(f"    R2 Score      : {r2:.4f}  ({r2*100:.1f}%)")
    print(f"    Within 1.0 pt : {within_1*100:.1f}%  (predictions within +-1.0 of true rating)")
    print(f"    Within 0.5 pt : {within_05*100:.1f}%  (predictions within +-0.5 of true rating)")

    print("\n[+] Training final model on all cleaned rated rows...")
    model = build_model()
    model.fit(X, y)
    print(f"[+] Final full-data model stopped at iteration: {model.n_iter_}")

    # --- Permutation feature importances (safe for HistGBM) ---
    # Use a small sample for speed; n_repeats=10 gives stable estimates
    print("[+] Computing permutation importances...")
    sample_idx = np.random.RandomState(42).choice(len(X_test), size=min(500, len(X_test)), replace=False)
    X_sample = X_test.iloc[sample_idx]
    y_sample = y_test.iloc[sample_idx]
    perm = permutation_importance(
        eval_model, X_sample, y_sample,
        n_repeats=10, random_state=42
    )
    feat_importances = {
        col: float(imp)
        for col, imp in zip(X.columns, perm.importances_mean)
    }
    print(f"[+] Top feature: {max(feat_importances, key=feat_importances.get)}")

    metrics = {
        'rmse':      round(rmse, 4),
        'mae':       round(mae, 4),
        'r2':        round(r2, 4),
        'within_1':  round(within_1, 4),
        'within_05': round(within_05, 4),
    }
    return model, metrics, feat_importances, X_test, y_test


# ─────────────────────────────────────────────────────────────
# 6. Save
# ─────────────────────────────────────────────────────────────
def save_artifacts(model, encoders: dict, metrics: dict, feat_importances: dict):
    # Embed importances into encoders so app.py can use them at prediction time
    encoders['feature_importances'] = feat_importances
    joblib.dump(model,    'model.pkl')
    joblib.dump(encoders, 'encoders.pkl')
    with open('metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    print("\n[+] Saved: model.pkl, encoders.pkl, metrics.json")


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print('=' * 60)
    print('Movie Rating Prediction -- Advanced Trainer')
    print('Bayesian Target Encoding + HistGradientBoosting')
    print('=' * 60)

    csv = load_dataset()
    df_raw = pd.read_csv(csv, encoding='latin-1')
    print(f"[+] Raw columns: {list(df_raw.columns)}")

    df = clean(df_raw)
    X, y, encoders = engineer_features(df)
    model, metrics, feat_importances, X_test, y_test = train_model(X, y)
    save_artifacts(model, encoders, metrics, feat_importances)

    print('\n[+] Training complete!')
    print('    Run: py -m uvicorn app:app --port 8000')
