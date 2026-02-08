"""
MACE-MP-0 + LightGBM hybrid model for VAN classification.

This module uses MACE-MP-0 (Multi-Atomic Cluster Expansion) pretrained
embeddings combined with LightGBM for VAN classification.

MACE-MP-0 is a foundation model trained on Materials Project data,
providing universal representations for materials across the periodic table.

Requirements:
    pip install mace-torch pymatgen ase

Usage:
    from mace_model import run_mace_cv
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import warnings

# Check for required packages
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    warnings.warn("PyTorch not installed. Install with: pip install torch")

try:
    from mace.calculators import mace_mp
    MACE_AVAILABLE = True
except ImportError:
    MACE_AVAILABLE = False
    warnings.warn("MACE not installed. Install with: pip install mace-torch")

try:
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor
    PYMATGEN_AVAILABLE = True
except ImportError:
    PYMATGEN_AVAILABLE = False
    warnings.warn("Pymatgen not installed. Install with: pip install pymatgen")

try:
    from ase import Atoms
    ASE_AVAILABLE = True
except ImportError:
    ASE_AVAILABLE = False
    warnings.warn("ASE not installed. Install with: pip install ase")

# Import shared utilities
try:
    from cgcnn import (
        CIF_CACHE_DIR, load_structure,
        get_cgcnn_logger, log_once, reset_logged_warnings, get_warning_summary
    )
except ImportError:
    CIF_CACHE_DIR = Path(__file__).parent / 'data' / 'cif_files'

    def load_structure(cif_path: Path) -> Optional['Structure']:
        if not PYMATGEN_AVAILABLE:
            return None
        try:
            return Structure.from_file(str(cif_path))
        except Exception:
            return None

    def log_once(level, msg_type, key, message):
        pass

    def reset_logged_warnings():
        pass

    def get_warning_summary():
        return {}


# ==========================================
# MACE Embedding Extraction
# ==========================================

class MACEEmbedder:
    """
    Extract embeddings from MACE-MP-0 pretrained model.

    MACE-MP-0 provides universal representations learned from
    DFT calculations across the Materials Project database.
    """

    def __init__(self, model_size: str = "medium", device: str = None):
        """
        Initialize MACE embedder.

        Args:
            model_size: 'small', 'medium', or 'large'
            device: 'cuda' or 'cpu'. Auto-detected if None.
        """
        if not MACE_AVAILABLE:
            raise ImportError(
                "MACE not installed. Install with: pip install mace-torch"
            )
        if not ASE_AVAILABLE:
            raise ImportError(
                "ASE not installed. Install with: pip install ase"
            )

        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_size = model_size

        # Load pretrained MACE-MP model
        # float32 is sufficient for embedding extraction (model trained in float32)
        print(f"  Loading MACE-MP ({model_size}) model...")
        self.calculator = mace_mp(
            model=model_size,
            device=self.device,
            default_dtype="float32"
        )
        print(f"  MACE-MP loaded on {self.device}")

        # Embedding dimension depends on model size
        # Medium model typically has 128 or 256 dim descriptors
        self._embedding_dim = None  # Will be determined from first structure

    @property
    def embedding_dim(self) -> int:
        """Get embedding dimension (determined from first structure)."""
        return self._embedding_dim

    def _structure_to_ase(self, structure: 'Structure') -> 'Atoms':
        """Convert pymatgen Structure to ASE Atoms."""
        return AseAtomsAdaptor.get_atoms(structure)

    def get_structure_embedding(self, structure: 'Structure') -> Optional[np.ndarray]:
        """
        Get embedding for a single structure.

        Uses MACE's get_descriptors() to extract learned representations.

        Args:
            structure: Pymatgen Structure object

        Returns:
            Embedding array or None if failed
        """
        try:
            # Convert to ASE atoms
            atoms = self._structure_to_ase(structure)

            # Attach calculator
            atoms.calc = self.calculator

            # Get descriptors (per-atom features)
            descriptors = self.calculator.get_descriptors(atoms)

            # descriptors shape: (n_atoms, descriptor_dim)
            # Global mean pooling over atoms
            embedding = np.mean(descriptors, axis=0)

            # Update embedding dimension if not set
            if self._embedding_dim is None:
                self._embedding_dim = len(embedding)

            return embedding

        except Exception as e:
            log_once('warning', 'mace_embedding', str(e),
                    f"Failed to get MACE embedding: {e}")
            return None


def check_dependencies() -> Dict[str, bool]:
    """Check if all required dependencies are available."""
    return {
        'torch': TORCH_AVAILABLE,
        'mace': MACE_AVAILABLE,
        'pymatgen': PYMATGEN_AVAILABLE,
        'ase': ASE_AVAILABLE,
        'all': all([TORCH_AVAILABLE, MACE_AVAILABLE, PYMATGEN_AVAILABLE, ASE_AVAILABLE])
    }


# ==========================================
# Embedding Cache and Extraction
# ==========================================

_MACE_EMBEDDING_CACHE: Dict[str, np.ndarray] = {}


def extract_mace_embedding(
    formula: str,
    embedder: MACEEmbedder,
    cif_dir: Path = None
) -> Optional[np.ndarray]:
    """
    Extract MACE embedding for a material formula.

    Args:
        formula: Chemical formula (e.g., 'BaTiO3')
        embedder: MACEEmbedder instance
        cif_dir: Directory containing CIF files

    Returns:
        Embedding array or None if failed
    """
    global _MACE_EMBEDDING_CACHE

    # Check cache first
    if formula in _MACE_EMBEDDING_CACHE:
        return _MACE_EMBEDDING_CACHE[formula]

    cif_dir = cif_dir or CIF_CACHE_DIR

    # Try to load structure from CIF
    cif_path = cif_dir / f"{formula}.cif"
    if not cif_path.exists():
        log_once('warning', 'mace_cif_missing', formula,
                f"CIF file not found: {cif_path}")
        return None

    structure = load_structure(cif_path)
    if structure is None:
        return None

    # Extract embedding
    embedding = embedder.get_structure_embedding(structure)
    if embedding is not None:
        _MACE_EMBEDDING_CACHE[formula] = embedding

    return embedding


def extract_van_embedding_mace(
    phase1: str,
    phase2: str,
    embedder: MACEEmbedder,
    cif_dir: Path = None
) -> Optional[np.ndarray]:
    """
    Extract combined embedding for a VAN material pair.

    Uses symmetric aggregation: [mean(emb1, emb2), |emb1 - emb2|]
    This ensures the embedding is invariant to phase ordering.

    Args:
        phase1: First phase formula
        phase2: Second phase formula
        embedder: MACEEmbedder instance
        cif_dir: Directory containing CIF files

    Returns:
        Combined embedding of shape (2 * embedding_dim,) or None
    """
    emb1 = extract_mace_embedding(phase1, embedder, cif_dir)
    emb2 = extract_mace_embedding(phase2, embedder, cif_dir)

    if emb1 is None or emb2 is None:
        return None

    # Symmetric aggregation
    mean_emb = (emb1 + emb2) / 2
    diff_emb = np.abs(emb1 - emb2)

    return np.concatenate([mean_emb, diff_emb])


# ==========================================
# Cross-Validation with MACE + XGBoost
# ==========================================

def run_mace_cv(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
    verbose: bool = True,
    use_tabular: bool = True,
    embedding_dim: int = None,
    model_size: str = "medium",
    train_dedup: str = 'none',
    classifier: str = 'lightgbm'
) -> Dict[str, Any]:
    """
    Run MACE + classifier cross-validation.

    This approach:
    1. Extracts pretrained MACE embeddings for all materials
    2. Optionally reduces embedding dimension via PCA
    3. Combines embeddings with tabular features (optional)
    4. Optionally deduplicates training set
    5. Trains classifier on combined features

    Args:
        df: Input DataFrame with material formulas and target
        n_splits: Number of CV folds
        random_state: Random seed
        verbose: Print progress
        use_tabular: Whether to combine with tabular features
        embedding_dim: Target embedding dimension (None=full, or 32, 16, etc.)
        model_size: MACE model size ('small', 'medium', 'large')
        train_dedup: Training set dedup strategy: 'none', 'unique', or 'max-N'
        classifier: Classifier to use: 'lightgbm' (default) or 'xgboost'

    Returns:
        Dict with fold_results, overall_metrics, feature_importances, predictions
    """
    deps = check_dependencies()
    if not deps['all']:
        missing = [k for k, v in deps.items() if not v and k != 'all']
        raise ImportError(
            f"Missing dependencies: {missing}. "
            "Install with: pip install mace-torch pymatgen ase"
        )

    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.decomposition import PCA
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score, confusion_matrix
    )
    from baseline import get_model

    # Column names
    phase1_col = 'Matrix target'
    phase2_col = 'Secondary phase target'
    target_col = 'Nanostructure'
    group_cols = [phase1_col, phase2_col]

    if verbose:
        print(f"\n{'='*60}")
        print(f"Running {n_splits}-Fold MACE + {classifier.upper()} Cross-Validation")
        print(f"{'='*60}")

    # Initialize embedder
    if verbose:
        print(f"  Loading MACE-MP pretrained model ({model_size})...")

    embedder = MACEEmbedder(model_size=model_size)

    if verbose:
        print(f"  Device: {embedder.device}")

    # Get all unique formulas
    all_formulas = set(df[phase1_col].dropna().unique()) | set(df[phase2_col].dropna().unique())

    # Pre-extract embeddings for all formulas
    if verbose:
        print(f"  Extracting MACE embeddings...")

    embedding_cache = {}
    for formula in all_formulas:
        emb = extract_mace_embedding(formula, embedder)
        if emb is not None:
            embedding_cache[formula] = emb

    if verbose:
        print(f"  Cached embeddings: {len(embedding_cache)}/{len(all_formulas)} materials")
        if embedder.embedding_dim:
            print(f"  MACE embedding dim: {embedder.embedding_dim}")

    # Prepare target and groups
    y = df[target_col].values
    groups = df[group_cols[0]].astype(str) + "_" + df[group_cols[1]].astype(str)

    # Prepare tabular features if needed
    if use_tabular:
        from pipeline import FEATURE_COLS, add_dopant_features
        df = add_dopant_features(df)
        X_tabular = df[FEATURE_COLS].copy()
        X_tabular = X_tabular.fillna(X_tabular.median())
        tabular_dim = len(FEATURE_COLS)
    else:
        X_tabular = None
        tabular_dim = 0

    # Extract VAN embeddings for all samples
    van_embeddings = []
    valid_indices = []

    for idx in range(len(df)):
        row = df.iloc[idx]
        phase1 = row[phase1_col]
        phase2 = row[phase2_col]

        # Get embeddings from cache
        emb1 = embedding_cache.get(phase1)
        emb2 = embedding_cache.get(phase2)

        if emb1 is not None and emb2 is not None:
            # Symmetric aggregation
            mean_emb = (emb1 + emb2) / 2
            diff_emb = np.abs(emb1 - emb2)
            van_emb = np.concatenate([mean_emb, diff_emb])
            van_embeddings.append(van_emb)
            valid_indices.append(idx)

    van_embeddings = np.array(van_embeddings)
    valid_indices = np.array(valid_indices)

    if verbose:
        print(f"  Valid samples: {len(valid_indices)}/{len(df)}")
        print(f"  MACE embedding dim (raw): {van_embeddings.shape[1]}")

    # Apply PCA to embeddings if specified
    raw_half_dim = van_embeddings.shape[1] // 2
    if embedding_dim is not None and embedding_dim < raw_half_dim:
        half_dim = raw_half_dim

        # Split into mean and diff components
        mean_emb = van_embeddings[:, :half_dim]
        diff_emb = van_embeddings[:, half_dim:]

        # Apply PCA to each half
        pca_mean = PCA(n_components=embedding_dim, random_state=random_state)
        pca_diff = PCA(n_components=embedding_dim, random_state=random_state)

        mean_reduced = pca_mean.fit_transform(mean_emb)
        diff_reduced = pca_diff.fit_transform(diff_emb)
        van_embeddings = np.hstack([mean_reduced, diff_reduced])

        if verbose:
            print(f"  PCA reduced: {half_dim * 2} -> {van_embeddings.shape[1]} (each half: {half_dim} -> {embedding_dim})")
            print(f"    Mean PCA variance explained: {pca_mean.explained_variance_ratio_.sum():.4f}")
            print(f"    Diff PCA variance explained: {pca_diff.explained_variance_ratio_.sum():.4f}")

    # Combine with tabular features
    if use_tabular:
        X_tab_valid = X_tabular.iloc[valid_indices].values
        X_combined = np.hstack([X_tab_valid, van_embeddings])
    else:
        X_combined = van_embeddings

    if verbose:
        print(f"  Combined features: {X_combined.shape[1]} (tabular: {tabular_dim}, MACE: {van_embeddings.shape[1]})")

    # Filter targets and groups
    y_valid = y[valid_indices]
    groups_valid = groups.iloc[valid_indices]

    # Create feature names
    feature_names = []
    if use_tabular:
        from pipeline import FEATURE_COLS
        feature_names.extend(FEATURE_COLS)
    feature_names.extend([f'mace_{i}' for i in range(van_embeddings.shape[1])])

    # Cross-validation
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    fold_results = []
    all_predictions = []
    all_probabilities = []
    all_true = []
    feature_importances_sum = np.zeros(X_combined.shape[1])

    for fold_idx, (train_idx, test_idx) in enumerate(sgkf.split(X_combined, y_valid, groups_valid)):
        if verbose:
            print(f"\n--- Fold {fold_idx + 1}/{n_splits} ---")

        X_train = X_combined[train_idx]
        X_test = X_combined[test_idx]
        y_train = y_valid[train_idx]
        y_test = y_valid[test_idx]
        groups_train = groups_valid.iloc[train_idx]

        # Apply training set deduplication if specified
        if train_dedup != 'none':
            orig_train_size = len(X_train)

            if train_dedup == 'unique':
                np.random.seed(random_state + fold_idx)
                unique_groups = groups_train.unique()
                dedup_indices = []
                for g in unique_groups:
                    group_mask = (groups_train == g).values
                    group_indices = np.where(group_mask)[0]
                    selected = np.random.choice(group_indices)
                    dedup_indices.append(selected)
                dedup_indices = np.array(dedup_indices)

            elif train_dedup.startswith('max-'):
                max_n = int(train_dedup.split('-')[1])
                np.random.seed(random_state + fold_idx)
                unique_groups = groups_train.unique()
                dedup_indices = []
                for g in unique_groups:
                    group_mask = (groups_train == g).values
                    group_indices = np.where(group_mask)[0]
                    if len(group_indices) <= max_n:
                        dedup_indices.extend(group_indices)
                    else:
                        selected = np.random.choice(group_indices, size=max_n, replace=False)
                        dedup_indices.extend(selected)
                dedup_indices = np.array(dedup_indices)
            else:
                dedup_indices = np.arange(len(X_train))

            X_train = X_train[dedup_indices]
            y_train = y_train[dedup_indices]

            if verbose:
                print(f"  Train dedup ({train_dedup}): {orig_train_size} -> {len(X_train)}")

        if verbose:
            print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

        # Train classifier
        xgb_model = get_model(classifier, random_state=random_state)
        xgb_model.fit(X_train, y_train)

        # Predict
        y_pred = xgb_model.predict(X_test)
        y_prob = xgb_model.predict_proba(X_test)[:, 1]

        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)

        if verbose:
            print(f"  Acc={acc:.4f}, F1={f1:.4f}, AUC={auc:.4f}")

        fold_results.append({
            'accuracy': acc,
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1,
            'auc': auc
        })

        all_predictions.extend(y_pred)
        all_probabilities.extend(y_prob)
        all_true.extend(y_test)

        # Accumulate feature importance
        feature_importances_sum += xgb_model.feature_importances_

    # Calculate overall metrics
    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)
    all_true = np.array(all_true)

    overall_metrics = {
        'accuracy': accuracy_score(all_true, all_predictions),
        'precision': precision_score(all_true, all_predictions),
        'recall': recall_score(all_true, all_predictions),
        'f1': f1_score(all_true, all_predictions),
        'auc': roc_auc_score(all_true, all_probabilities)
    }

    # Average feature importance
    avg_importance = feature_importances_sum / n_splits
    feature_importances = dict(zip(feature_names, avg_importance))

    # Print summary
    if verbose:
        print(f"\n{'='*60}")
        print(f"MACE + {classifier.upper()} Cross-Validation Results")
        print(f"{'='*60}")
        accs = [r['accuracy'] for r in fold_results]
        f1s = [r['f1'] for r in fold_results]
        aucs = [r['auc'] for r in fold_results]
        print(f"  ACCURACY: {np.mean(accs):.4f} (+/- {np.std(accs):.4f})")
        print(f"  F1: {np.mean(f1s):.4f} (+/- {np.std(f1s):.4f})")
        print(f"  AUC: {np.mean(aucs):.4f} (+/- {np.std(aucs):.4f})")

        print(f"\nOverall Metrics:")
        for k, v in overall_metrics.items():
            print(f"  {k.capitalize()}: {v:.4f}")

    return {
        'fold_results': fold_results,
        'overall_metrics': overall_metrics,
        'feature_importances': feature_importances,
        'predictions': {
            'y_true': all_true,
            'y_pred': all_predictions,
            'y_prob': all_probabilities
        },
        'confusion_matrix': confusion_matrix(all_true, all_predictions)
    }


# ==========================================
# Main Entry Point
# ==========================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='MACE + XGBoost CV')
    parser.add_argument('--input', type=str, default='data/processed_dataset_final.csv',
                        help='Input CSV file')
    parser.add_argument('--n-splits', type=int, default=5, help='Number of CV folds')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--embedding-dim', type=int, default=None,
                        help='PCA target dim per half (None=full)')
    parser.add_argument('--model-size', type=str, default='medium',
                        choices=['small', 'medium', 'large'],
                        help='MACE model size')
    parser.add_argument('--train-dedup', type=str, default='none',
                        help="Training dedup: 'none', 'unique', or 'max-N'")
    args = parser.parse_args()

    # Check dependencies
    deps = check_dependencies()
    print("MACE Dependencies:")
    for name, available in deps.items():
        status = "OK" if available else "MISSING"
        print(f"  {name}: {status}")

    if not deps['all']:
        print("\nInstall missing dependencies:")
        print("  pip install mace-torch pymatgen ase")
        exit(1)

    # Load data
    script_dir = Path(__file__).parent
    input_path = script_dir / args.input

    df = pd.read_csv(input_path)
    print(f"\nLoaded {len(df)} samples from {input_path}")

    # Run CV
    results = run_mace_cv(
        df,
        n_splits=args.n_splits,
        random_state=args.seed,
        embedding_dim=args.embedding_dim,
        model_size=args.model_size,
        train_dedup=args.train_dedup
    )

    print(f"\nFinal Accuracy: {results['overall_metrics']['accuracy']:.4f}")
    print(f"Final F1: {results['overall_metrics']['f1']:.4f}")
    print(f"Final AUC: {results['overall_metrics']['auc']:.4f}")

    # Print confusion matrix
    cm = results['confusion_matrix']
    print(f"\nConfusion Matrix:")
    print(f"                  Predicted")
    print(f"              Non-VAN    VAN")
    print(f"  Actual Non-VAN   {cm[0,0]:3d}      {cm[0,1]:3d}")
    print(f"  Actual VAN        {cm[1,0]:3d}     {cm[1,1]:3d}")

    # Print top feature importances
    print(f"\n{'='*60}")
    print(f"FEATURE IMPORTANCE (Top 15)")
    print(f"{'='*60}")
    sorted_imp = sorted(results['feature_importances'].items(),
                       key=lambda x: -x[1])[:15]
    max_imp = sorted_imp[0][1] if sorted_imp else 1
    for name, imp in sorted_imp:
        bar = '#' * int(50 * imp / max_imp)
        print(f"  {name:25s} {imp:.4f} {bar}")
