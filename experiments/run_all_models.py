"""
Run all model comparisons for the paper.
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from pipeline import FEATURE_COLS, add_dopant_features


def run_cv(X, y, groups, model_fn, n_splits=5, seed=42):
    """Run stratified group k-fold CV."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    results = []
    for fold, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = model_fn()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        acc = accuracy_score(y_val, y_pred)
        prec = precision_score(y_val, y_pred, zero_division=0)
        rec = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)

        results.append({'fold': fold+1, 'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1})

    return results


def main():
    script_dir = Path(__file__).parent

    # Load data
    df_train = pd.read_csv(script_dir / 'data/processed_dataset_final.csv')
    df_test = pd.read_csv(script_dir / 'data/processed_test.csv')
    df = pd.concat([df_train, df_test], ignore_index=True)
    df = add_dopant_features(df)

    # Feature columns (no interaction features)
    interaction_features = [
        'nonstoich_x_pressure', 'nonstoich_x_freq', 'nonstoich_x_temp',
        'metal_x_epitaxial', 'metal_x_temp', 'metal_x_pressure',
        'has_metal_phase', 'has_non_stoichiometric'
    ]
    feature_cols = [f for f in FEATURE_COLS if f not in interaction_features]

    # Prepare tabular features
    X_tabular = df[feature_cols].fillna(df[feature_cols].median()).values
    y = df['Nanostructure'].values
    groups = df['Matrix target'].astype(str) + "_" + df['Secondary phase target'].astype(str)

    # Load MACE embeddings
    print("Loading MACE embeddings...")
    from mace_model import MACEEmbedder, extract_mace_embedding

    embedder = MACEEmbedder(model_size='medium')

    all_formulas = set(df['Matrix target'].dropna().unique()) | set(df['Secondary phase target'].dropna().unique())
    emb_cache = {}
    for formula in all_formulas:
        emb = extract_mace_embedding(formula, embedder)
        if emb is not None:
            emb_cache[formula] = emb

    # Build VAN embeddings
    van_embeddings = []
    valid_indices = []
    for idx in range(len(df)):
        row = df.iloc[idx]
        emb1 = emb_cache.get(row['Matrix target'])
        emb2 = emb_cache.get(row['Secondary phase target'])
        if emb1 is not None and emb2 is not None:
            mean_emb = (emb1 + emb2) / 2
            diff_emb = np.abs(emb1 - emb2)
            van_emb = np.concatenate([mean_emb, diff_emb])
            van_embeddings.append(van_emb)
            valid_indices.append(idx)

    van_embeddings = np.array(van_embeddings)
    valid_indices = np.array(valid_indices)

    # PCA
    half_dim = van_embeddings.shape[1] // 2
    pca_mean = PCA(n_components=32, random_state=42)
    pca_diff = PCA(n_components=32, random_state=42)
    mean_reduced = pca_mean.fit_transform(van_embeddings[:, :half_dim])
    diff_reduced = pca_diff.fit_transform(van_embeddings[:, half_dim:])
    van_embeddings_pca = np.hstack([mean_reduced, diff_reduced])

    # Combine features
    X_tabular_valid = X_tabular[valid_indices]
    X_full = np.hstack([X_tabular_valid, van_embeddings_pca])
    y_valid = y[valid_indices]
    groups_valid = groups.iloc[valid_indices]

    print(f"\nTotal valid samples: {len(valid_indices)}")
    print(f"Tabular features: {X_tabular_valid.shape[1]}")
    print(f"MACE features: {van_embeddings_pca.shape[1]}")
    print(f"Total features: {X_full.shape[1]}")

    # Define models
    models = {
        'LightGBM + MACE': (
            X_full,
            lambda: LGBMClassifier(n_estimators=100, max_depth=5, random_state=42, verbose=-1)
        ),
        'LightGBM + Tabular only': (
            X_tabular_valid,
            lambda: LGBMClassifier(n_estimators=100, max_depth=5, random_state=42, verbose=-1)
        ),
        'Random Forest + MACE': (
            X_full,
            lambda: RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
        ),
        'XGBoost + MACE': (
            X_full,
            lambda: XGBClassifier(n_estimators=100, max_depth=5, random_state=42, eval_metric='logloss')
        ),
        'LightGBM + MACE only': (
            van_embeddings_pca,
            lambda: LGBMClassifier(n_estimators=100, max_depth=5, random_state=42, verbose=-1)
        ),
    }

    print("\n" + "="*80)
    print("MODEL COMPARISON (5-Fold Stratified Group CV)")
    print("="*80)

    all_results = {}

    for name, (X, model_fn) in models.items():
        print(f"\nRunning {name}...")
        results = run_cv(X, y_valid, groups_valid, model_fn)

        mean_acc = np.mean([r['acc'] for r in results])
        std_acc = np.std([r['acc'] for r in results])
        mean_prec = np.mean([r['prec'] for r in results])
        mean_rec = np.mean([r['rec'] for r in results])
        mean_f1 = np.mean([r['f1'] for r in results])

        all_results[name] = {
            'acc': mean_acc, 'std': std_acc,
            'prec': mean_prec, 'rec': mean_rec, 'f1': mean_f1,
            'folds': results
        }

        print(f"  Acc: {mean_acc*100:.1f} ± {std_acc*100:.1f}%")
        print(f"  Prec: {mean_prec*100:.1f}%, Rec: {mean_rec*100:.1f}%, F1: {mean_f1*100:.1f}%")

    # Print summary table
    print("\n" + "="*80)
    print("SUMMARY TABLE (for LaTeX)")
    print("="*80)
    print(f"{'Model':<30} {'Acc (%)':<12} {'Prec (%)':<12} {'Rec (%)':<12} {'F1 (%)':<12}")
    print("-"*80)
    for name, res in all_results.items():
        print(f"{name:<30} {res['acc']*100:.1f} ± {res['std']*100:.1f}  {res['prec']*100:.1f}        {res['rec']*100:.1f}        {res['f1']*100:.1f}")

    # Print fold-by-fold for best model
    print("\n" + "="*80)
    print("FOLD-BY-FOLD RESULTS (LightGBM + MACE)")
    print("="*80)
    best_folds = all_results['LightGBM + MACE']['folds']
    print(f"{'Fold':<6} {'Acc (%)':<10} {'Prec (%)':<10} {'Rec (%)':<10} {'F1 (%)':<10}")
    print("-"*50)
    for r in best_folds:
        print(f"{r['fold']:<6} {r['acc']*100:.1f}      {r['prec']*100:.1f}      {r['rec']*100:.1f}      {r['f1']*100:.1f}")


if __name__ == "__main__":
    main()
