"""
Combine train and test data, then do proper stratified group k-fold CV.

This addresses the distribution mismatch between original train/test splits.
"""

import pandas as pd
import numpy as np
import argparse
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)

from pipeline import FEATURE_COLS, add_dopant_features


def main():
    parser = argparse.ArgumentParser(description='Combined Train+Test CV')
    parser.add_argument('--train', type=str, default='data/processed_dataset_final.csv')
    parser.add_argument('--test', type=str, default='data/processed_test.csv')
    parser.add_argument('--n-splits', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--embedding-dim', type=int, default=32)
    parser.add_argument('--mace-size', type=str, default='medium')
    # Hyperparameters
    parser.add_argument('--n-estimators', type=int, default=100)
    parser.add_argument('--max-depth', type=int, default=5)
    parser.add_argument('--learning-rate', type=float, default=0.1)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--no-interaction', action='store_true', default=True)
    parser.add_argument('--classifier', type=str, default='lightgbm')
    args = parser.parse_args()

    script_dir = Path(__file__).parent

    print("="*60)
    print("COMBINED TRAIN+TEST CV")
    print("="*60)

    # Load and combine data
    df_train = pd.read_csv(script_dir / args.train)
    df_test = pd.read_csv(script_dir / args.test)

    print(f"Original train: {len(df_train)} samples")
    print(f"Original test: {len(df_test)} samples")

    # Mark source for later analysis
    df_train['source'] = 'train'
    df_test['source'] = 'test'

    # Combine
    df = pd.concat([df_train, df_test], ignore_index=True)
    print(f"Combined: {len(df)} samples")

    # Check distribution
    phase1_col = 'Matrix target'
    phase2_col = 'Secondary phase target'
    target_col = 'Nanostructure'

    print(f"\nLabel distribution:")
    print(f"  VAN: {(df[target_col]==1).sum()} ({(df[target_col]==1).mean()*100:.1f}%)")
    print(f"  Non-VAN: {(df[target_col]==0).sum()} ({(df[target_col]==0).mean()*100:.1f}%)")

    # Add dopant features
    df = add_dopant_features(df)

    # Determine feature columns
    feature_cols = FEATURE_COLS.copy()
    if args.no_interaction:
        interaction_features = [
            'nonstoich_x_pressure', 'nonstoich_x_freq', 'nonstoich_x_temp',
            'metal_x_epitaxial', 'metal_x_temp', 'metal_x_pressure',
            'has_metal_phase', 'has_non_stoichiometric'
        ]
        feature_cols = [f for f in feature_cols if f not in interaction_features]

    print(f"\nUsing {len(feature_cols)} tabular features")
    print(f"Hyperparams: n_est={args.n_estimators}, depth={args.max_depth}, threshold={args.threshold}")

    # Prepare tabular features
    X_tabular = df[feature_cols].copy()
    X_tabular = X_tabular.fillna(X_tabular.median())

    # Load MACE embeddings
    print("\nLoading MACE embeddings...")
    from mace_model import MACEEmbedder, extract_mace_embedding

    embedder = MACEEmbedder(model_size=args.mace_size)

    all_formulas = set(df[phase1_col].dropna().unique()) | set(df[phase2_col].dropna().unique())

    emb_cache = {}
    for formula in all_formulas:
        emb = extract_mace_embedding(formula, embedder)
        if emb is not None:
            emb_cache[formula] = emb

    print(f"  Cached embeddings: {len(emb_cache)}/{len(all_formulas)} materials")

    # Build VAN embeddings
    van_embeddings = []
    valid_indices = []

    for idx in range(len(df)):
        row = df.iloc[idx]
        emb1 = emb_cache.get(row[phase1_col])
        emb2 = emb_cache.get(row[phase2_col])

        if emb1 is not None and emb2 is not None:
            mean_emb = (emb1 + emb2) / 2
            diff_emb = np.abs(emb1 - emb2)
            van_emb = np.concatenate([mean_emb, diff_emb])
            van_embeddings.append(van_emb)
            valid_indices.append(idx)

    van_embeddings = np.array(van_embeddings)
    valid_indices = np.array(valid_indices)

    print(f"  Valid samples: {len(valid_indices)}/{len(df)}")

    # Apply PCA
    if args.embedding_dim is not None:
        half_dim = van_embeddings.shape[1] // 2
        mean_emb = van_embeddings[:, :half_dim]
        diff_emb = van_embeddings[:, half_dim:]

        pca_mean = PCA(n_components=args.embedding_dim, random_state=args.seed)
        pca_diff = PCA(n_components=args.embedding_dim, random_state=args.seed)

        mean_reduced = pca_mean.fit_transform(mean_emb)
        diff_reduced = pca_diff.fit_transform(diff_emb)
        van_embeddings = np.hstack([mean_reduced, diff_reduced])

    # Combine features
    X_tabular_valid = X_tabular.iloc[valid_indices].values
    X = np.hstack([X_tabular_valid, van_embeddings])

    df_valid = df.iloc[valid_indices].reset_index(drop=True)
    y = df_valid[target_col].values
    groups = df_valid[phase1_col].astype(str) + "_" + df_valid[phase2_col].astype(str)
    sources = df_valid['source'].values

    print(f"  Final feature dim: {X.shape[1]}")
    print(f"  Unique material pairs: {groups.nunique()}")

    # Cross-validation
    print(f"\nRunning {args.n_splits}-Fold Stratified Group CV on combined data...")

    sgkf = StratifiedGroupKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)

    fold_results = []
    all_y_true = []
    all_y_pred = []
    all_y_prob = []
    all_sources = []

    for fold, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        sources_val = sources[val_idx]

        # Create model
        if args.classifier == 'lightgbm':
            from lightgbm import LGBMClassifier
            model = LGBMClassifier(
                n_estimators=args.n_estimators,
                max_depth=args.max_depth,
                learning_rate=args.learning_rate,
                subsample=0.8,
                colsample_bytree=0.8,
                class_weight='balanced',
                random_state=args.seed,
                n_jobs=1,
                verbose=-1,
                deterministic=True
            )
        else:
            from xgboost import XGBClassifier
            model = XGBClassifier(
                n_estimators=args.n_estimators,
                max_depth=args.max_depth,
                learning_rate=args.learning_rate,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=args.seed,
                use_label_encoder=False,
                eval_metric='logloss',
                n_jobs=-1
            )

        model.fit(X_train, y_train)

        # Predict
        y_prob = model.predict_proba(X_val)[:, 1]
        y_pred = (y_prob >= args.threshold).astype(int)

        # Metrics
        acc = accuracy_score(y_val, y_pred)
        prec = precision_score(y_val, y_pred, zero_division=0)
        rec = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        try:
            auc = roc_auc_score(y_val, y_prob)
        except ValueError:
            auc = 0.5

        # Count samples from each source in validation
        n_from_train = (sources_val == 'train').sum()
        n_from_test = (sources_val == 'test').sum()

        fold_results.append({
            'fold': fold + 1,
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'auc': auc,
            'n_train': len(y_train),
            'n_val': len(y_val),
            'val_from_orig_train': n_from_train,
            'val_from_orig_test': n_from_test
        })

        all_y_true.extend(y_val)
        all_y_pred.extend(y_pred)
        all_y_prob.extend(y_prob)
        all_sources.extend(sources_val)

        print(f"  Fold {fold+1}: Acc={acc:.3f}, Prec={prec:.3f}, Rec={rec:.3f}, F1={f1:.3f}, AUC={auc:.3f} "
              f"(val: {n_from_train} orig_train + {n_from_test} orig_test)")

    # Overall metrics
    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)
    all_y_prob = np.array(all_y_prob)
    all_sources = np.array(all_sources)

    overall_acc = accuracy_score(all_y_true, all_y_pred)
    overall_prec = precision_score(all_y_true, all_y_pred, zero_division=0)
    overall_rec = recall_score(all_y_true, all_y_pred, zero_division=0)
    overall_f1 = f1_score(all_y_true, all_y_pred, zero_division=0)
    overall_auc = roc_auc_score(all_y_true, all_y_prob)

    print("\n" + "="*60)
    print("OVERALL RESULTS (Combined Data)")
    print("="*60)
    print(f"  Accuracy:  {overall_acc:.4f}")
    print(f"  Precision: {overall_prec:.4f}")
    print(f"  Recall:    {overall_rec:.4f}")
    print(f"  F1 Score:  {overall_f1:.4f}")
    print(f"  ROC AUC:   {overall_auc:.4f}")

    # Confusion matrix
    cm = confusion_matrix(all_y_true, all_y_pred)
    print(f"\nConfusion Matrix:")
    print(f"                  Predicted")
    print(f"              Non-VAN    VAN")
    print(f"  Actual Non-VAN  {cm[0,0]:4d}    {cm[0,1]:4d}")
    print(f"  Actual VAN      {cm[1,0]:4d}    {cm[1,1]:4d}")

    # Breakdown by original source
    print("\n" + "="*60)
    print("BREAKDOWN BY ORIGINAL SOURCE")
    print("="*60)

    for src in ['train', 'test']:
        mask = all_sources == src
        if mask.sum() > 0:
            src_acc = accuracy_score(all_y_true[mask], all_y_pred[mask])
            src_prec = precision_score(all_y_true[mask], all_y_pred[mask], zero_division=0)
            src_rec = recall_score(all_y_true[mask], all_y_pred[mask], zero_division=0)
            print(f"  {src.upper()}: n={mask.sum()}, Acc={src_acc:.3f}, Prec={src_prec:.3f}, Rec={src_rec:.3f}")

    # Per-fold summary
    print("\n" + "="*60)
    print("PER-FOLD SUMMARY")
    print("="*60)
    print(f"{'Fold':<6} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'F1':>8} {'AUC':>8}")
    print("-"*50)
    for r in fold_results:
        print(f"{r['fold']:<6} {r['accuracy']:>8.4f} {r['precision']:>8.4f} {r['recall']:>8.4f} {r['f1']:>8.4f} {r['auc']:>8.4f}")
    print("-"*50)
    print(f"{'Mean':<6} {np.mean([r['accuracy'] for r in fold_results]):>8.4f} "
          f"{np.mean([r['precision'] for r in fold_results]):>8.4f} "
          f"{np.mean([r['recall'] for r in fold_results]):>8.4f} "
          f"{np.mean([r['f1'] for r in fold_results]):>8.4f} "
          f"{np.mean([r['auc'] for r in fold_results]):>8.4f}")
    print(f"{'Std':<6} {np.std([r['accuracy'] for r in fold_results]):>8.4f} "
          f"{np.std([r['precision'] for r in fold_results]):>8.4f} "
          f"{np.std([r['recall'] for r in fold_results]):>8.4f} "
          f"{np.std([r['f1'] for r in fold_results]):>8.4f} "
          f"{np.std([r['auc'] for r in fold_results]):>8.4f}")


if __name__ == "__main__":
    main()
