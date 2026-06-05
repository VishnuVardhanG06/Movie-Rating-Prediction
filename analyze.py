"""
analyze.py — Movie Rating ML Analysis & Report Generator
=========================================================
Runs the full ML pipeline and saves ALL outputs to outputs/ folder:
  - metrics_report.txt      : Full text summary of model performance
  - rating_distribution.png : Histogram of movie ratings in dataset
  - actual_vs_predicted.png : Scatter plot — true vs model predictions
  - residuals.png           : Residual distribution & QQ-style plot
  - feature_importance.png  : Permutation importance bar chart
  - learning_curve.png      : Train/val loss across boosting iterations
  - genre_analysis.png      : Average ratings & counts by genre
  - director_top20.png      : Top 20 directors by average rating
  - votes_vs_rating.png     : Votes vs Rating scatter (log-scale)
  - year_trend.png          : Average rating trend by year
  - correlation_heatmap.png : Feature correlation heatmap
  - full_report.html        : Combined HTML report (all charts embedded)

Usage:
    python analyze.py
"""

import os
import sys
import json
import warnings
import math

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')   # Non-interactive backend — no browser/window needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings('ignore')

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ── Output directory ──────────────────────────────────────────
OUT_DIR = os.path.join(os.path.dirname(__file__), 'outputs')
os.makedirs(OUT_DIR, exist_ok=True)

# ── Aesthetic theme ───────────────────────────────────────────
DARK_BG   = '#0f1117'
CARD_BG   = '#1a1d2e'
ACCENT    = '#7c6af7'
ACCENT2   = '#f7a96a'
ACCENT3   = '#6af7c8'
TEXT      = '#e8e8f0'
GRID      = '#2a2d3e'

plt.rcParams.update({
    'figure.facecolor': DARK_BG,
    'axes.facecolor':   CARD_BG,
    'axes.edgecolor':   GRID,
    'axes.labelcolor':  TEXT,
    'axes.titlecolor':  TEXT,
    'xtick.color':      TEXT,
    'ytick.color':      TEXT,
    'text.color':       TEXT,
    'grid.color':       GRID,
    'grid.linewidth':   0.6,
    'font.family':      'DejaVu Sans',
    'font.size':        11,
    'axes.titlesize':   13,
    'axes.titleweight': 'bold',
    'legend.facecolor': CARD_BG,
    'legend.edgecolor': GRID,
    'figure.dpi':       150,
})

GRAD_CMAP = LinearSegmentedColormap.from_list('cinerank', [ACCENT, ACCENT2, ACCENT3])


# ─────────────────────────────────────────────────────────────
# 1. Load dataset
# ─────────────────────────────────────────────────────────────
def load_dataset():
    path = os.path.join('dataset', 'IMDb Movies India.csv')
    if not os.path.exists(path):
        raise FileNotFoundError(
            "Dataset not found at dataset/IMDb Movies India.csv\n"
            "Run python train.py first to download it."
        )
    print(f"[+] Loading: {path}")
    df = pd.read_csv(path, encoding='latin-1')
    df.columns = df.columns.str.strip()
    return df


# ─────────────────────────────────────────────────────────────
# 2. Clean (mirrors train.py)
# ─────────────────────────────────────────────────────────────
def clean(df):
    df = df.copy()
    year_numeric = pd.to_numeric(
        df['Year'].astype(str).str.extract(r'(\d{4})')[0], errors='coerce'
    )
    df['Year'] = year_numeric.fillna(float(year_numeric.median() or 2000))

    df['Duration'] = pd.to_numeric(
        df['Duration'].astype(str).str.replace(r'[^\d]', '', regex=True).replace('', np.nan),
        errors='coerce'
    )
    genre_med = df.groupby('Genre')['Duration'].transform('median')
    df['Duration'] = df['Duration'].fillna(genre_med).fillna(df['Duration'].median())

    df['Votes'] = pd.to_numeric(
        df['Votes'].astype(str)
        .str.replace(',', '')
        .str.replace(r'[^\d]', '', regex=True)
        .replace('', '0'),
        errors='coerce'
    ).fillna(0)

    df['Rating'] = pd.to_numeric(df['Rating'], errors='coerce')
    df = df.dropna(subset=['Rating'])

    for col in ['Genre', 'Director', 'Actor 1']:
        df[col] = df[col].fillna('Unknown').astype(str).str.strip()

    print(f"[+] Clean dataset: {len(df)} rows")
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────
# 3. Bayesian target encoding (mirrors train.py)
# ─────────────────────────────────────────────────────────────
def bayesian_target_encode(series, target, alpha=10.0):
    global_mean = target.mean()
    stats = pd.DataFrame({'cat': series, 'target': target}).groupby('cat')['target'].agg(['mean', 'count'])
    stats['smoothed'] = (stats['count'] * stats['mean'] + alpha * global_mean) / (stats['count'] + alpha)
    mapping = stats['smoothed'].to_dict()
    encoded = series.map(mapping).fillna(global_mean).values
    return encoded, mapping, global_mean


def oof_target_encode(df, col, target='Rating', alpha=10.0, n_splits=5):
    global_mean = df[target].mean()
    encoded = np.full(len(df), global_mean)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    for train_idx, val_idx in kf.split(df):
        train_fold = df.iloc[train_idx]
        val_series = df.iloc[val_idx][col]
        stats = train_fold.groupby(col)[target].agg(['mean', 'count'])
        fold_gm = train_fold[target].mean()
        def encode_val(v, stats=stats, fold_gm=fold_gm, alpha=alpha):
            if v in stats.index:
                n, m = stats.loc[v, 'count'], stats.loc[v, 'mean']
                return (n * m + alpha * fold_gm) / (n + alpha)
            return fold_gm
        encoded[val_idx] = val_series.map(encode_val).fillna(fold_gm).values
    return encoded


# ─────────────────────────────────────────────────────────────
# 4. Feature engineering
# ─────────────────────────────────────────────────────────────
def engineer_features(df):
    print("[+] Feature engineering...")
    df['DirectorTargetEnc'] = oof_target_encode(df, 'Director')
    df['ActorTargetEnc']    = oof_target_encode(df, 'Actor 1')
    df['GenreTargetEnc']    = oof_target_encode(df, 'Genre')

    dir_stats = df.groupby('Director').agg(
        dir_votes_log_mean=('Votes', lambda x: np.log10(x.mean() + 1)),
        dir_count=('Rating', 'count'),
        dir_std=('Rating', lambda x: x.std(ddof=0) if len(x) > 1 else 0.0)
    )
    df['DirectorAvgVotesLog']   = df['Director'].map(dir_stats['dir_votes_log_mean']).fillna(np.log10(df['Votes'].mean() + 1))
    df['DirectorMovieCountLog'] = np.log1p(df['Director'].map(dir_stats['dir_count']).fillna(1))
    df['DirectorStdRating']     = df['Director'].map(dir_stats['dir_std']).fillna(df['Rating'].std())

    act_stats = df.groupby('Actor 1').agg(
        act_votes_log_mean=('Votes', lambda x: np.log10(x.mean() + 1)),
        act_count=('Rating', 'count'),
        act_std=('Rating', lambda x: x.std(ddof=0) if len(x) > 1 else 0.0)
    )
    df['ActorAvgVotesLog']   = df['Actor 1'].map(act_stats['act_votes_log_mean']).fillna(np.log10(df['Votes'].mean() + 1))
    df['ActorMovieCountLog'] = np.log1p(df['Actor 1'].map(act_stats['act_count']).fillna(1))
    df['ActorStdRating']     = df['Actor 1'].map(act_stats['act_std']).fillna(df['Rating'].std())

    genre_stats = df.groupby('Genre').agg(
        genre_votes_log=('Votes', lambda x: np.log10(x.mean() + 1))
    )
    df['GenreVotesLog'] = df['Genre'].map(genre_stats['genre_votes_log']).fillna(np.log10(df['Votes'].mean() + 1))

    df['Year']        = df['Year'].astype(float)
    df['Decade']      = (df['Year'] - 1950) / 10.0
    df['Duration']    = df['Duration'].astype(float)
    df['DurationLog'] = np.log1p(df['Duration'])
    df['VotesLog']    = np.log10(df['Votes'] + 1)
    df['VotesSqrt']   = np.sqrt(df['Votes'])
    df['IsHighVotes'] = (df['Votes'] > 50000).astype(float)

    feature_cols = [
        'DirectorTargetEnc', 'ActorTargetEnc', 'GenreTargetEnc',
        'DirectorAvgVotesLog', 'ActorAvgVotesLog', 'GenreVotesLog',
        'DirectorMovieCountLog', 'ActorMovieCountLog',
        'DirectorStdRating', 'ActorStdRating',
        'Year', 'Decade', 'Duration', 'DurationLog',
        'VotesLog', 'VotesSqrt', 'IsHighVotes',
    ]
    return df[feature_cols].copy(), df['Rating'].copy(), df


# ─────────────────────────────────────────────────────────────
# 5. Train model & collect all outputs
# ─────────────────────────────────────────────────────────────
def build_model():
    return HistGradientBoostingRegressor(
        max_iter=800, learning_rate=0.04, max_depth=8,
        min_samples_leaf=15, l2_regularization=0.5, max_bins=255,
        early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=30, random_state=42,
    )


def train_and_collect(X, y):
    print("[+] Splitting data and training model...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = build_model()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    rmse      = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae       = float(mean_absolute_error(y_test, y_pred))
    r2        = float(r2_score(y_test, y_pred))
    within_1  = float(np.mean(np.abs(y_pred - y_test) < 1.0))
    within_05 = float(np.mean(np.abs(y_pred - y_test) < 0.5))

    metrics = dict(rmse=rmse, mae=mae, r2=r2, within_1=within_1, within_05=within_05)

    # Permutation importances
    print("[+] Computing permutation importances...")
    sample_idx = np.random.RandomState(42).choice(len(X_test), size=min(500, len(X_test)), replace=False)
    perm = permutation_importance(
        model, X_test.iloc[sample_idx], y_test.iloc[sample_idx],
        n_repeats=10, random_state=42
    )
    importances = dict(zip(X.columns, perm.importances_mean))

    # Training loss history (if accessible)
    train_scores = getattr(model, 'train_score_', None)
    val_scores   = getattr(model, 'validation_score_', None)

    return model, metrics, importances, y_test, y_pred, train_scores, val_scores


# ─────────────────────────────────────────────────────────────
# 6. Plotting helpers
# ─────────────────────────────────────────────────────────────
def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [saved] {path}")
    return path


def plot_rating_distribution(df):
    fig, ax = plt.subplots(figsize=(10, 5))
    bins = np.arange(1, 11, 0.25)
    n, edges, patches = ax.hist(df['Rating'], bins=bins, edgecolor='none')
    for patch, left in zip(patches, edges):
        patch.set_facecolor(GRAD_CMAP((left - 1) / 9))
    ax.set_xlabel('IMDb Rating')
    ax.set_ylabel('Number of Movies')
    ax.set_title('Rating Distribution — Indian Movies Dataset')
    ax.grid(axis='y', alpha=0.4)
    mean_r = df['Rating'].mean()
    ax.axvline(mean_r, color=ACCENT2, linewidth=2, linestyle='--', label=f'Mean: {mean_r:.2f}')
    ax.legend()
    fig.tight_layout()
    return save(fig, 'rating_distribution.png')


def plot_actual_vs_predicted(y_test, y_pred):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_test, y_pred, alpha=0.35, s=18, color=ACCENT, edgecolors='none', label='Predictions')
    lims = [max(1, min(y_test.min(), y_pred.min()) - 0.2),
            min(10, max(y_test.max(), y_pred.max()) + 0.2)]
    ax.plot(lims, lims, color=ACCENT2, linewidth=2, linestyle='--', label='Perfect fit')
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel('Actual Rating')
    ax.set_ylabel('Predicted Rating')
    ax.set_title('Actual vs Predicted Ratings')
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return save(fig, 'actual_vs_predicted.png')


def plot_residuals(y_test, y_pred):
    residuals = np.array(y_pred) - np.array(y_test)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Residual scatter
    axes[0].scatter(y_pred, residuals, alpha=0.3, s=15, color=ACCENT, edgecolors='none')
    axes[0].axhline(0, color=ACCENT2, linewidth=1.5, linestyle='--')
    axes[0].set_xlabel('Predicted Rating')
    axes[0].set_ylabel('Residual (Pred − Actual)')
    axes[0].set_title('Residuals vs Predicted')
    axes[0].grid(alpha=0.3)

    # Residual histogram
    axes[1].hist(residuals, bins=50, color=ACCENT, edgecolor='none', alpha=0.85)
    axes[1].axvline(0, color=ACCENT2, linewidth=1.5, linestyle='--')
    axes[1].set_xlabel('Residual')
    axes[1].set_ylabel('Count')
    axes[1].set_title(f'Residual Distribution  (mean={residuals.mean():.3f}, std={residuals.std():.3f})')
    axes[1].grid(axis='y', alpha=0.3)

    fig.tight_layout()
    return save(fig, 'residuals.png')


def plot_feature_importance(importances, feature_cols):
    sorted_items = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    names  = [k for k, _ in sorted_items]
    values = [v for _, v in sorted_items]

    # Friendly display names
    display = {
        'DirectorTargetEnc': 'Director (enc)', 'ActorTargetEnc': 'Actor (enc)',
        'GenreTargetEnc': 'Genre (enc)', 'DirectorAvgVotesLog': 'Dir. Popularity',
        'ActorAvgVotesLog': 'Actor Popularity', 'GenreVotesLog': 'Genre Popularity',
        'DirectorMovieCountLog': 'Dir. Experience', 'ActorMovieCountLog': 'Actor Experience',
        'DirectorStdRating': 'Dir. Consistency', 'ActorStdRating': 'Actor Consistency',
        'Year': 'Year', 'Decade': 'Decade', 'Duration': 'Duration',
        'DurationLog': 'Duration (log)', 'VotesLog': 'Votes (log)',
        'VotesSqrt': 'Votes (sqrt)', 'IsHighVotes': 'High Votes Flag',
    }
    labels = [display.get(n, n) for n in names]

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = [GRAD_CMAP(i / max(len(values) - 1, 1)) for i in range(len(values))]
    bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1], edgecolor='none', height=0.7)
    ax.set_xlabel('Permutation Importance (mean decrease in R²)')
    ax.set_title('Feature Importances — Permutation Method')
    ax.grid(axis='x', alpha=0.3)
    for bar, val in zip(bars, values[::-1]):
        ax.text(bar.get_width() + 0.0005, bar.get_y() + bar.get_height() / 2,
                f'{val:.4f}', va='center', fontsize=9, color=TEXT)
    fig.tight_layout()
    return save(fig, 'feature_importance.png')


def plot_learning_curve(train_scores, val_scores):
    if train_scores is None:
        print("  [skip] Learning curve — no training history available.")
        return None
    fig, ax = plt.subplots(figsize=(10, 5))
    iters = np.arange(1, len(train_scores) + 1)
    ax.plot(iters, train_scores,  color=ACCENT,  linewidth=1.5, label='Train score')
    if val_scores is not None:
        ax.plot(iters, val_scores, color=ACCENT2, linewidth=1.5, label='Validation score')
    ax.set_xlabel('Boosting Iteration')
    ax.set_ylabel('Negative Loss')
    ax.set_title('Learning Curve — HistGradientBoosting')
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return save(fig, 'learning_curve.png')


def plot_genre_analysis(df):
    genre_stats = df.groupby('Genre').agg(
        avg_rating=('Rating', 'mean'),
        count=('Rating', 'count'),
        std_rating=('Rating', 'std')
    ).sort_values('avg_rating', ascending=False).head(15)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    colors = [GRAD_CMAP(i / max(len(genre_stats) - 1, 1)) for i in range(len(genre_stats))]

    # Avg rating by genre
    axes[0].barh(genre_stats.index[::-1], genre_stats['avg_rating'][::-1],
                 color=colors[::-1], edgecolor='none', height=0.7)
    axes[0].set_xlabel('Average Rating')
    axes[0].set_title('Average Rating by Genre')
    axes[0].set_xlim(0, 10)
    axes[0].grid(axis='x', alpha=0.3)
    for i, (idx, row) in enumerate(genre_stats[::-1].iterrows()):
        axes[0].text(row['avg_rating'] + 0.1, i, f"{row['avg_rating']:.2f}", va='center', fontsize=9)

    # Movie count by genre
    count_sorted = df.groupby('Genre')['Rating'].count().sort_values(ascending=False).head(15)
    axes[1].barh(count_sorted.index[::-1], count_sorted.values[::-1],
                 color=[GRAD_CMAP(i / max(len(count_sorted) - 1, 1)) for i in range(len(count_sorted))][::-1],
                 edgecolor='none', height=0.7)
    axes[1].set_xlabel('Number of Movies')
    axes[1].set_title('Movie Count by Genre')
    axes[1].grid(axis='x', alpha=0.3)

    fig.tight_layout()
    return save(fig, 'genre_analysis.png')


def plot_top_directors(df):
    # Require at least 5 movies
    dir_stats = df.groupby('Director').agg(
        avg_rating=('Rating', 'mean'),
        count=('Rating', 'count')
    )
    dir_stats = dir_stats[dir_stats['count'] >= 5].sort_values('avg_rating', ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(10, 9))
    colors = [GRAD_CMAP(i / max(len(dir_stats) - 1, 1)) for i in range(len(dir_stats))]
    ax.barh(dir_stats.index[::-1], dir_stats['avg_rating'][::-1],
            color=colors[::-1], edgecolor='none', height=0.7)
    ax.set_xlabel('Average IMDb Rating')
    ax.set_title('Top 20 Directors by Average Rating\n(min. 5 movies)')
    ax.set_xlim(0, 10.5)
    ax.grid(axis='x', alpha=0.3)
    for i, (idx, row) in enumerate(dir_stats[::-1].iterrows()):
        ax.text(row['avg_rating'] + 0.1, i,
                f"{row['avg_rating']:.2f}  ({int(row['count'])} films)",
                va='center', fontsize=8.5)
    fig.tight_layout()
    return save(fig, 'director_top20.png')


def plot_votes_vs_rating(df):
    fig, ax = plt.subplots(figsize=(10, 6))
    mask = df['Votes'] > 0
    sc = ax.scatter(df.loc[mask, 'Votes'], df.loc[mask, 'Rating'],
                    alpha=0.25, s=12, c=df.loc[mask, 'Rating'],
                    cmap=GRAD_CMAP, vmin=1, vmax=10, edgecolors='none')
    ax.set_xscale('log')
    ax.set_xlabel('Votes (log scale)')
    ax.set_ylabel('IMDb Rating')
    ax.set_title('Votes vs Rating')
    ax.grid(alpha=0.3)
    cbar = fig.colorbar(sc, ax=ax, pad=0.01)
    cbar.set_label('Rating')
    fig.tight_layout()
    return save(fig, 'votes_vs_rating.png')


def plot_year_trend(df):
    year_stats = df.groupby(df['Year'].astype(int)).agg(
        avg_rating=('Rating', 'mean'),
        count=('Rating', 'count')
    )
    year_stats = year_stats[year_stats['count'] >= 5]

    fig, ax1 = plt.subplots(figsize=(12, 5))
    ax2 = ax1.twinx()

    ax1.plot(year_stats.index, year_stats['avg_rating'],
             color=ACCENT, linewidth=2, label='Avg Rating')
    ax1.fill_between(year_stats.index, year_stats['avg_rating'],
                     alpha=0.15, color=ACCENT)
    ax2.bar(year_stats.index, year_stats['count'],
            alpha=0.3, color=ACCENT2, label='Movie Count')

    ax1.set_xlabel('Year')
    ax1.set_ylabel('Average Rating', color=ACCENT)
    ax2.set_ylabel('Number of Movies', color=ACCENT2)
    ax1.set_title('Average Rating Trend Over Years')
    ax1.tick_params(axis='y', labelcolor=ACCENT)
    ax2.tick_params(axis='y', labelcolor=ACCENT2)
    ax1.grid(alpha=0.3)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    fig.tight_layout()
    return save(fig, 'year_trend.png')


def plot_correlation_heatmap(X):
    corr = X.corr()
    display = {
        'DirectorTargetEnc': 'Dir(enc)', 'ActorTargetEnc': 'Act(enc)',
        'GenreTargetEnc': 'Genre(enc)', 'DirectorAvgVotesLog': 'DirPop',
        'ActorAvgVotesLog': 'ActPop', 'GenreVotesLog': 'GenrePop',
        'DirectorMovieCountLog': 'DirExp', 'ActorMovieCountLog': 'ActExp',
        'DirectorStdRating': 'DirStd', 'ActorStdRating': 'ActStd',
        'Year': 'Year', 'Decade': 'Decade', 'Duration': 'Dur',
        'DurationLog': 'DurLog', 'VotesLog': 'VotLog',
        'VotesSqrt': 'VotSqrt', 'IsHighVotes': 'HighVot',
    }
    corr.columns = [display.get(c, c) for c in corr.columns]
    corr.index   = [display.get(c, c) for c in corr.index]

    fig, ax = plt.subplots(figsize=(12, 10))
    cmap = LinearSegmentedColormap.from_list('div', [ACCENT2, DARK_BG, ACCENT3])
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect='auto')
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.index)))
    ax.set_xticklabels(corr.columns, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(corr.index, fontsize=9)
    for i in range(len(corr)):
        for j in range(len(corr.columns)):
            val = corr.values[i, j]
            color = TEXT if abs(val) < 0.5 else DARK_BG
            ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=7, color=color)
    fig.colorbar(im, ax=ax, shrink=0.8, label='Correlation')
    ax.set_title('Feature Correlation Heatmap')
    fig.tight_layout()
    return save(fig, 'correlation_heatmap.png')


# ─────────────────────────────────────────────────────────────
# 7. Text report
# ─────────────────────────────────────────────────────────────
def write_text_report(metrics, importances, df, n_train, n_test):
    path = os.path.join(OUT_DIR, 'metrics_report.txt')
    sorted_imps = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    lines = [
        "=" * 60,
        "  CineRank — Movie Rating Prediction  |  Analysis Report",
        "=" * 60,
        "",
        "DATASET SUMMARY",
        "-" * 40,
        f"  Total movies (rated)  : {len(df):,}",
        f"  Training samples      : {n_train:,}",
        f"  Test samples          : {n_test:,}",
        f"  Rating range          : {df['Rating'].min():.1f} – {df['Rating'].max():.1f}",
        f"  Mean rating           : {df['Rating'].mean():.4f}",
        f"  Std rating            : {df['Rating'].std():.4f}",
        f"  Unique directors      : {df['Director'].nunique():,}",
        f"  Unique actors         : {df['Actor 1'].nunique():,}",
        f"  Unique genres         : {df['Genre'].nunique():,}",
        f"  Year range            : {int(df['Year'].min())} – {int(df['Year'].max())}",
        "",
        "MODEL PERFORMANCE METRICS",
        "-" * 40,
        f"  RMSE                  : {metrics['rmse']:.4f}",
        f"  MAE                   : {metrics['mae']:.4f}",
        f"  R² Score              : {metrics['r2']:.4f}  ({metrics['r2']*100:.1f}% variance explained)",
        f"  Within ±1.0 rating    : {metrics['within_1']*100:.1f}%",
        f"  Within ±0.5 rating    : {metrics['within_05']*100:.1f}%",
        "",
        "FEATURE IMPORTANCES (Permutation)",
        "-" * 40,
    ]
    for name, imp in sorted_imps:
        bar = '█' * int(imp / max(v for _, v in sorted_imps) * 30 + 0.5)
        lines.append(f"  {name:<30} {imp:+.5f}  {bar}")
    lines += [
        "",
        "OUTPUT FILES GENERATED",
        "-" * 40,
        "  rating_distribution.png",
        "  actual_vs_predicted.png",
        "  residuals.png",
        "  feature_importance.png",
        "  learning_curve.png",
        "  genre_analysis.png",
        "  director_top20.png",
        "  votes_vs_rating.png",
        "  year_trend.png",
        "  correlation_heatmap.png",
        "  full_report.html",
        "",
        "=" * 60,
    ]
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"  [saved] {path}")
    return path


# ─────────────────────────────────────────────────────────────
# 8. HTML report (embeds all charts)
# ─────────────────────────────────────────────────────────────
def write_html_report(metrics, importances, df, image_paths):
    import base64

    def img_tag(path, caption=''):
        if path is None or not os.path.exists(path):
            return ''
        with open(path, 'rb') as fh:
            b64 = base64.b64encode(fh.read()).decode()
        return f'''
        <figure>
          <img src="data:image/png;base64,{b64}" alt="{caption}">
          <figcaption>{caption}</figcaption>
        </figure>'''

    sorted_imps = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    imp_rows = ''.join(
        f'<tr><td>{n}</td><td>{v:+.5f}</td>'
        f'<td><div class="bar" style="width:{max(0,v)/max(vi for _,vi in sorted_imps)*200:.0f}px"></div></td></tr>'
        for n, v in sorted_imps
    )

    charts_html = ''.join(img_tag(p, os.path.basename(p).replace('_', ' ').replace('.png', '').title())
                          for p in image_paths if p)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CineRank — ML Analysis Report</title>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{background:#0f1117;color:#e8e8f0;font-family:'Segoe UI',Arial,sans-serif;padding:24px}}
  h1{{font-size:2rem;background:linear-gradient(135deg,#7c6af7,#f7a96a);-webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:4px}}
  h2{{font-size:1.2rem;color:#7c6af7;margin:32px 0 12px;border-bottom:1px solid #2a2d3e;padding-bottom:6px}}
  .subtitle{{color:#888;margin-bottom:32px;font-size:.95rem}}
  .metrics-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:16px;margin-bottom:32px}}
  .card{{background:#1a1d2e;border:1px solid #2a2d3e;border-radius:12px;padding:20px;text-align:center}}
  .card .value{{font-size:2rem;font-weight:700;color:#7c6af7}}
  .card .label{{font-size:.8rem;color:#888;margin-top:4px}}
  table{{width:100%;border-collapse:collapse;background:#1a1d2e;border-radius:10px;overflow:hidden;margin-bottom:32px}}
  th{{background:#2a2d3e;padding:10px 14px;text-align:left;font-size:.85rem;color:#aaa}}
  td{{padding:8px 14px;border-bottom:1px solid #2a2d3e;font-size:.9rem}}
  .bar{{height:10px;background:linear-gradient(90deg,#7c6af7,#f7a96a);border-radius:4px;min-width:2px}}
  figure{{background:#1a1d2e;border:1px solid #2a2d3e;border-radius:12px;padding:16px;margin-bottom:24px;text-align:center}}
  figure img{{max-width:100%;border-radius:8px}}
  figcaption{{color:#888;font-size:.85rem;margin-top:8px}}
  .charts{{columns:2;gap:24px}}
  @media(max-width:800px){{.charts{{columns:1}}}}
</style>
</head>
<body>
<h1>CineRank ML Analysis Report</h1>
<p class="subtitle">HistGradientBoostingRegressor + Bayesian Target Encoding | Dataset: {len(df):,} rated Indian movies</p>

<h2>Model Performance</h2>
<div class="metrics-grid">
  <div class="card"><div class="value">{metrics['rmse']:.3f}</div><div class="label">RMSE</div></div>
  <div class="card"><div class="value">{metrics['mae']:.3f}</div><div class="label">MAE</div></div>
  <div class="card"><div class="value">{metrics['r2']*100:.1f}%</div><div class="label">R² Score</div></div>
  <div class="card"><div class="value">{metrics['within_1']*100:.1f}%</div><div class="label">Within ±1.0</div></div>
  <div class="card"><div class="value">{metrics['within_05']*100:.1f}%</div><div class="label">Within ±0.5</div></div>
</div>

<h2>Feature Importances (Permutation)</h2>
<table>
  <tr><th>Feature</th><th>Importance</th><th>Relative</th></tr>
  {imp_rows}
</table>

<h2>Charts</h2>
<div class="charts">
{charts_html}
</div>
</body>
</html>"""

    path = os.path.join(OUT_DIR, 'full_report.html')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"  [saved] {path}")


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print('=' * 60)
    print('  CineRank — ML Analysis & Report Generator')
    print('=' * 60)

    df_raw = load_dataset()
    df = clean(df_raw)
    X, y, df_feat = engineer_features(df)

    n_test  = int(len(X) * 0.2)
    n_train = len(X) - n_test

    model, metrics, importances, y_test, y_pred, train_scores, val_scores = train_and_collect(X, y)

    print(f"\n[METRICS]")
    print(f"  RMSE       : {metrics['rmse']:.4f}")
    print(f"  MAE        : {metrics['mae']:.4f}")
    print(f"  R²         : {metrics['r2']:.4f}  ({metrics['r2']*100:.1f}%)")
    print(f"  Within ±1  : {metrics['within_1']*100:.1f}%")
    print(f"  Within ±0.5: {metrics['within_05']*100:.1f}%")

    print("\n[GENERATING PLOTS]")
    paths = []
    paths.append(plot_rating_distribution(df_feat))
    paths.append(plot_actual_vs_predicted(y_test, y_pred))
    paths.append(plot_residuals(y_test, y_pred))
    paths.append(plot_feature_importance(importances, list(X.columns)))
    paths.append(plot_learning_curve(train_scores, val_scores))
    paths.append(plot_genre_analysis(df_feat))
    paths.append(plot_top_directors(df_feat))
    paths.append(plot_votes_vs_rating(df_feat))
    paths.append(plot_year_trend(df_feat))
    paths.append(plot_correlation_heatmap(X))

    print("\n[GENERATING REPORTS]")
    write_text_report(metrics, importances, df_feat, n_train, n_test)
    write_html_report(metrics, importances, df_feat, paths)

    print(f"\n{'=' * 60}")
    print(f"  All outputs saved to:  outputs/")
    print(f"  Open full_report.html for the complete visual report.")
    print(f"{'=' * 60}")
