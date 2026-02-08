"""
Simple example demonstrating VAN prediction.

Usage:
    python example.py
"""

import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from pipeline import FEATURE_COLS, add_dopant_features
from mace_model import MACEEmbedder, extract_mace_embedding
from sklearn.decomposition import PCA


def main():
    print("="*60)
    print("SynthVANet Example: VAN Formation Prediction")
    print("="*60)

    # Load data
    data_dir = Path(__file__).parent / 'data'
    df_train = pd.read_csv(data_dir / 'processed_dataset_final.csv')
    df_test = pd.read_csv(data_dir / 'processed_test.csv')

    print(f"\nDataset: {len(df_train)} train + {len(df_test)} test = {len(df_train)+len(df_test)} total")
    print(f"VAN rate: {df_train['Nanostructure'].mean()*100:.1f}%")

    # Add dopant features
    df_train = add_dopant_features(df_train)
    df_test = add_dopant_features(df_test)

    # Prepare tabular features (no interaction features)
    interaction_features = [
        'nonstoich_x_pressure', 'nonstoich_x_freq', 'nonstoich_x_temp',
        'metal_x_epitaxial', 'metal_x_temp', 'metal_x_pressure',
        'has_metal_phase', 'has_non_stoichiometric'
    ]
    feature_cols = [f for f in FEATURE_COLS if f not in interaction_features]

    X_train_tab = df_train[feature_cols].fillna(df_train[feature_cols].median()).values
    X_test_tab = df_test[feature_cols].fillna(df_test[feature_cols].median()).values
    y_train = df_train['Nanostructure'].values
    y_test = df_test['Nanostructure'].values

    print(f"\nTabular features: {len(feature_cols)}")

    # Load MACE embeddings
    print("\nLoading MACE-MP embeddings (this may take a minute)...")
    embedder = MACEEmbedder(model_size='medium')

    # Cache embeddings
    all_formulas = set(df_train['Matrix target'].unique()) | set(df_train['Secondary phase target'].unique())
    all_formulas |= set(df_test['Matrix target'].unique()) | set(df_test['Secondary phase target'].unique())

    emb_cache = {}
    for formula in all_formulas:
        emb = extract_mace_embedding(formula, embedder)
        if emb is not None:
            emb_cache[formula] = emb

    print(f"Cached {len(emb_cache)} material embeddings")

    # Build VAN embeddings for train
    def get_van_embeddings(df):
        embeddings = []
        for idx in range(len(df)):
            row = df.iloc[idx]
            emb1 = emb_cache.get(row['Matrix target'])
            emb2 = emb_cache.get(row['Secondary phase target'])
            if emb1 is not None and emb2 is not None:
                mean_emb = (emb1 + emb2) / 2
                diff_emb = np.abs(emb1 - emb2)
                embeddings.append(np.concatenate([mean_emb, diff_emb]))
        return np.array(embeddings)

    train_embs = get_van_embeddings(df_train)
    test_embs = get_van_embeddings(df_test)

    # Apply PCA
    print("\nApplying PCA to reduce embedding dimension...")
    half_dim = train_embs.shape[1] // 2
    pca_mean = PCA(n_components=32, random_state=42)
    pca_diff = PCA(n_components=32, random_state=42)

    train_mean = pca_mean.fit_transform(train_embs[:, :half_dim])
    train_diff = pca_diff.fit_transform(train_embs[:, half_dim:])
    test_mean = pca_mean.transform(test_embs[:, :half_dim])
    test_diff = pca_diff.transform(test_embs[:, half_dim:])

    X_train_mace = np.hstack([train_mean, train_diff])
    X_test_mace = np.hstack([test_mean, test_diff])

    # Combine features
    X_train = np.hstack([X_train_tab, X_train_mace])
    X_test = np.hstack([X_test_tab, X_test_mace])

    print(f"Final feature dimension: {X_train.shape[1]}")

    # Train model
    print("\nTraining LightGBM model...")
    model = LGBMClassifier(n_estimators=100, max_depth=5, random_state=42, verbose=-1)
    model.fit(X_train, y_train)

    # Evaluate
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    test_prec = precision_score(y_test, y_test_pred)
    test_rec = recall_score(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred)

    print("\n" + "="*60)
    print("Results")
    print("="*60)
    print(f"Training accuracy:   {train_acc*100:.1f}%")
    print(f"Test accuracy:       {test_acc*100:.1f}%")
    print(f"Test precision:      {test_prec*100:.1f}%")
    print(f"Test recall:         {test_rec*100:.1f}%")
    print(f"Test F1 score:       {test_f1*100:.1f}%")

    # Show some predictions
    print("\n" + "="*60)
    print("Sample Predictions (first 10 test samples)")
    print("="*60)
    for i in range(min(10, len(df_test))):
        true_label = "VAN" if y_test[i] == 1 else "Non-VAN"
        pred_label = "VAN" if y_test_pred[i] == 1 else "Non-VAN"
        correct = "✓" if y_test[i] == y_test_pred[i] else "✗"
        mat1 = df_test.iloc[i]['Matrix target']
        mat2 = df_test.iloc[i]['Secondary phase target']
        print(f"{i+1:2d}. {mat1} + {mat2}")
        print(f"    True: {true_label:8s} | Pred: {pred_label:8s} {correct}")


if __name__ == "__main__":
    main()
