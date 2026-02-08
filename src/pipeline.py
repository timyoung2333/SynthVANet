"""
ML Pipeline for VAN classification.

This module handles:
1. Data loading and preprocessing
2. Group-based cross-validation (prevents data leakage)
3. Model training and evaluation
4. Results reporting

Usage:
    python pipeline.py
    python pipeline.py --model xgboost
    python pipeline.py --model cgcnn --n-splits 5
"""

import pandas as pd
import numpy as np
import argparse
import warnings
from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
from sklearn.impute import SimpleImputer

from baseline import get_model, get_model_name, needs_scaling, get_feature_importance, AVAILABLE_MODELS

# ==========================================
# Training Set Deduplication (Optional)
# ==========================================

def apply_train_dedup(
    df_train: pd.DataFrame,
    y_train: np.ndarray,
    strategy: str = 'none',
    random_state: int = 42
) -> tuple:
    """
    Apply deduplication strategy to training set only.
    Validation set should remain unchanged to reflect real data distribution.

    Args:
        df_train: Training DataFrame
        y_train: Training labels
        strategy: One of:
            - 'none': Keep all data (default)
            - 'unique': Keep only one sample per material pair
            - 'max-N': Limit to N samples per pair (e.g., 'max-5')
        random_state: Random seed for sampling

    Returns:
        (df_train_dedup, y_train_dedup, train_indices)
    """
    if strategy == 'none':
        return df_train, y_train, np.arange(len(df_train))

    # Create group key
    group_col = df_train['Matrix target'].astype(str) + "_" + df_train['Secondary phase target'].astype(str)

    original_count = len(df_train)

    if strategy == 'unique':
        # Keep one random sample per pair
        np.random.seed(random_state)
        indices = df_train.groupby(group_col).apply(
            lambda g: g.sample(n=1, random_state=random_state).index[0]
        ).values
    elif strategy.startswith('max-'):
        try:
            max_n = int(strategy.split('-')[1])
        except (IndexError, ValueError):
            raise ValueError(f"Invalid strategy: {strategy}. Use 'max-N' e.g., 'max-5'")

        def sample_indices(g):
            if len(g) <= max_n:
                return g.index.tolist()
            return g.sample(n=max_n, random_state=random_state).index.tolist()

        indices = []
        for idx_list in df_train.groupby(group_col).apply(sample_indices):
            indices.extend(idx_list)
        indices = np.array(indices)
    else:
        raise ValueError(f"Unknown strategy: {strategy}. Use 'none', 'unique', or 'max-N'")

    df_dedup = df_train.loc[indices].reset_index(drop=True)
    y_dedup = y_train[df_train.index.get_indexer(indices)]

    return df_dedup, y_dedup, indices


# Check for CGCNN availability
try:
    from cgcnn import (
        check_dependencies as check_cgcnn_deps,
        CGCNNClassifier, VANDataset, prepare_cif_cache,
        structure_to_graph, load_structure, CIF_CACHE_DIR,
        get_cgcnn_logger, get_warning_summary, reset_logged_warnings,
        _cgcnn_logger, extract_cgcnn_embeddings
    )
    import torch
    from torch.utils.data import DataLoader
    from torch_geometric.data import Batch
    CGCNN_AVAILABLE = check_cgcnn_deps()['all']
except ImportError:
    CGCNN_AVAILABLE = False
    _cgcnn_logger = None
    get_warning_summary = None
    reset_logged_warnings = None
    extract_cgcnn_embeddings = None

# Check for CHGNet availability
try:
    from chgnet_model import (
        check_dependencies as check_chgnet_deps,
        run_chgnet_cv,
        run_chgnet_finetune_cv
    )
    CHGNET_AVAILABLE = check_chgnet_deps()['all']
except ImportError:
    CHGNET_AVAILABLE = False
    run_chgnet_cv = None
    run_chgnet_finetune_cv = None

# Check for MACE availability
try:
    from mace_model import (
        check_dependencies as check_mace_deps,
        run_mace_cv
    )
    MACE_AVAILABLE = check_mace_deps()['all']
except ImportError:
    MACE_AVAILABLE = False
    run_mace_cv = None

warnings.filterwarnings('ignore')


# ==========================================
# Configuration
# ==========================================

# Features to use for modeling (tabular models)
FEATURE_COLS = [
    # Process parameters
    'Temperature (C)',
    'Pressure (mTorr)',
    'Energy density (J/cm2)',
    'Frequency (Hz)',
    'Wavelength (nm)',

    # Substrate features
    'a_sub_eff',
    'cte_sub',
    'is_epitaxial_sub',
    'lattice_mismatch',
    'cte_mismatch',

    # Target phase features (symmetric)
    'a_phase_max',
    'a_phase_min',
    'a_phase_diff',
    'a_phase_ratio',
    'band_gap_avg',
    'band_gap_diff',
    'density_avg',
    'density_diff',

    # Structure type features
    'structure_match',
    'has_fluorite',
    'has_other',
    'has_perovskite',
    'has_spinel',

    # Dopant features (from error analysis)
    'total_dopant_count',
    'has_complex_dopant',

    # Metal phase features
    'has_metal_phase',

    # Non-stoichiometric compound feature
    'has_non_stoichiometric',

    # Interaction features for non-stoichiometric compounds
    'nonstoich_x_pressure',
    'nonstoich_x_freq',
    'nonstoich_x_temp',

    # Metal phase interaction features (Au/Ag need epitaxial + high temp)
    'metal_x_epitaxial',
    'metal_x_temp',
    'metal_x_pressure',
]


# ==========================================
# Feature Engineering (from Error Analysis)
# ==========================================

import re

def count_dopants(formula: str) -> int:
    """
    Count number of dopant elements (stoichiometry < 1) in a formula.

    Examples:
        La0.7Sr0.3MnO3 -> 2 (La=0.7, Sr=0.3)
        BaTiO3 -> 0 (all integer coefficients)
        Ce0.9Gd0.1O1.95 -> 2 (Ce=0.9, Gd=0.1)
    """
    if pd.isna(formula):
        return 0
    matches = re.findall(r'([A-Z][a-z]?)([0-9.]+)', str(formula))
    dopants = [m for m in matches if float(m[1]) < 1]
    return len(dopants)


def is_non_stoichiometric(formula: str) -> bool:
    """
    Check if formula has non-integer stoichiometry coefficients.

    This indicates the compound is non-stoichiometric (e.g., oxygen deficient,
    or with mixed oxidation states), which affects its physical properties
    and VAN formation behavior.

    Examples:
        Fe2.2Zn0.8O4 -> True (2.2 and 0.8 are not integers)
        La0.7Sr0.3MnO3 -> True (0.7 and 0.3 are not integers)
        CoFe2O4 -> False (all integer coefficients)
        BaTiO3 -> False (all integer coefficients)
        Ce0.9Gd0.1O1.95 -> True (0.9, 0.1, 1.95 are not integers)
    """
    if pd.isna(formula):
        return False

    formula_str = str(formula)
    # Find all numeric coefficients (including decimals)
    matches = re.findall(r'([A-Z][a-z]?)([0-9.]+)', formula_str)

    for element, coef in matches:
        try:
            value = float(coef)
            # Check if it's not an integer (has decimal part)
            if value != int(value):
                return True
        except ValueError:
            continue

    return False


def is_metal_phase(formula: str) -> bool:
    """
    Check if formula is a pure metal or nitride (non-oxide).

    Examples:
        Fe, Co, Au, Ag -> True (pure metals)
        TiN, ZrN, TaN -> True (nitrides without oxygen)
        BaTiO3, CoFe2O4 -> False (oxides)
    """
    if pd.isna(formula):
        return False
    formula = str(formula).strip()
    # Pure metals
    if formula in ['Fe', 'Co', 'Au', 'Ag', 'Ni', 'Cu', 'Pt', 'Si', 'NiFe', 'FeCo']:
        return True
    # Nitrides without oxygen
    if 'N' in formula and 'O' not in formula:
        return True
    return False


# ==========================================
# Chemistry-based Features (from Gemini analysis)
# ==========================================

# Element sets for classification
NOBLE_METALS = {'Au', 'Pt', 'Ag', 'Ir', 'Pd', 'Rh', 'Ru', 'Os'}
ACTIVE_METALS = {'Ni', 'Co', 'Fe', 'Cu', 'Mn', 'Cr', 'Ti', 'Zn'}
MAGNETIC_TM = {'Fe', 'Co', 'Ni', 'Mn'}

# Known ionic conductors (manually curated)
IONIC_CONDUCTORS = {
    'CeO2', 'GDC', 'SDC',  # Ceria-based
    'YSZ', 'ZrO2',  # Zirconia-based
    'BaZrO3', 'BaZr0.8Y0.2O3',  # Barium zirconate
    'LSGM', 'LaGaO3',  # Lanthanum gallate
    'LLZO',  # Lithium lanthanum zirconate
}

# Phase change materials
PHASE_CHANGE_MATERIALS = {'VO2', 'V2O3', 'Ti2O3', 'NbO2'}


def extract_elements(formula: str) -> set:
    """Extract element symbols from a chemical formula."""
    if pd.isna(formula):
        return set()
    # Match element symbols (capital letter optionally followed by lowercase)
    elements = re.findall(r'([A-Z][a-z]?)', str(formula))
    return set(elements)


def contains_noble_metal(formula: str) -> bool:
    """Check if formula contains noble metals (Au, Pt, Ag, Ir, Pd)."""
    elements = extract_elements(formula)
    return bool(elements & NOBLE_METALS)


def contains_active_metal(formula: str) -> bool:
    """Check if formula contains active metals (Ni, Co, Fe, Cu, etc.)."""
    elements = extract_elements(formula)
    return bool(elements & ACTIVE_METALS)


def contains_magnetic_tm(formula: str) -> bool:
    """Check if formula contains magnetic transition metals (Fe, Co, Ni, Mn)."""
    elements = extract_elements(formula)
    return bool(elements & MAGNETIC_TM)


def is_ionic_conductor(formula: str) -> bool:
    """Check if formula is a known ionic conductor."""
    if pd.isna(formula):
        return False
    formula_str = str(formula).strip()
    # Direct match
    if formula_str in IONIC_CONDUCTORS:
        return True
    # Check for CeO2-based (includes doped versions like Ce0.9Gd0.1O2)
    if 'Ce' in formula_str and 'O' in formula_str and len(extract_elements(formula_str)) <= 4:
        return True
    # Check for BaZr-based
    if 'Ba' in formula_str and 'Zr' in formula_str and 'O' in formula_str:
        return True
    return False


def is_phase_change_material(formula: str) -> bool:
    """Check if formula is a phase change material (e.g., VO2)."""
    if pd.isna(formula):
        return False
    formula_str = str(formula).strip()
    if formula_str in PHASE_CHANGE_MATERIALS:
        return True
    # VO2 variants
    if formula_str.startswith('V') and 'O' in formula_str and len(extract_elements(formula_str)) <= 2:
        return True
    return False


def add_dopant_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add dopant-related features discovered from error analysis.

    Features added:
        - dopant_count_matrix: Number of dopants in matrix phase
        - dopant_count_secondary: Number of dopants in secondary phase
        - total_dopant_count: Total dopants in both phases
        - has_complex_dopant: 1 if total_dopant_count >= 2
        - has_metal_phase: 1 if either phase is metal/nitride
    """
    df = df.copy()

    # Count dopants in each phase
    df['dopant_count_matrix'] = df['Matrix target'].apply(count_dopants)
    df['dopant_count_secondary'] = df['Secondary phase target'].apply(count_dopants)
    df['total_dopant_count'] = df['dopant_count_matrix'] + df['dopant_count_secondary']

    # Binary: has complex dopant (2+ dopants strongly predicts VAN)
    df['has_complex_dopant'] = (df['total_dopant_count'] >= 2).astype(int)

    # Metal phase detection
    df['has_metal_phase'] = (
        df['Matrix target'].apply(is_metal_phase) |
        df['Secondary phase target'].apply(is_metal_phase)
    ).astype(int)

    # Non-stoichiometric compound detection (e.g., Fe2.2Zn0.8O4)
    # These have different physical behavior from their stoichiometric counterparts
    df['has_non_stoichiometric'] = (
        df['Matrix target'].apply(is_non_stoichiometric) |
        df['Secondary phase target'].apply(is_non_stoichiometric)
    ).astype(int)

    # Interaction features: non-stoichiometric compounds behave differently
    # at different process conditions (helps distinguish Fe2.2Zn0.8O4 from CoFe2O4)
    df['nonstoich_x_pressure'] = df['has_non_stoichiometric'] * df['Pressure (mTorr)']
    df['nonstoich_x_freq'] = df['has_non_stoichiometric'] * df['Frequency (Hz)']
    df['nonstoich_x_temp'] = df['has_non_stoichiometric'] * df['Temperature (C)']

    # Metal secondary phase interactions
    # Au/Ag/etc need epitaxial substrates and high temp to form VAN
    df['metal_x_epitaxial'] = df['has_metal_phase'] * df['is_epitaxial_sub']
    df['metal_x_temp'] = df['has_metal_phase'] * df['Temperature (C)']
    df['metal_x_pressure'] = df['has_metal_phase'] * df['Pressure (mTorr)']

    return df

# Target column (1 = VAN, 0 = non-VAN)
TARGET_COL = 'Nanostructure'

# Columns for grouping (prevent data leakage)
GROUP_COLS = ['Matrix target', 'Secondary phase target']


# ==========================================
# Data Loading
# ==========================================

def load_data(input_path: str) -> pd.DataFrame:
    """Load dataset from CSV."""
    print(f"Loading data from: {input_path}")
    df = pd.read_csv(input_path)
    print(f"  Total samples: {len(df)}")
    return df


def prepare_tabular_features(
    df: pd.DataFrame,
    feature_cols: List[str] = None
) -> Tuple[pd.DataFrame, np.ndarray, pd.Series, List[str]]:
    """
    Prepare tabular features for ML models.

    Returns:
        X: Feature matrix (imputed)
        y: Target vector
        groups: Group labels for CV
        feature_names: List of feature names used
    """
    feature_cols = feature_cols or FEATURE_COLS

    # Add dopant/metal features (from error analysis)
    df = add_dopant_features(df)

    # Check target distribution
    print(f"\nTarget distribution:")
    print(f"  VAN (1): {(df[TARGET_COL] == 1).sum()}")
    print(f"  Non-VAN (0): {(df[TARGET_COL] == 0).sum()}")

    # Select available features
    available_features = [col for col in feature_cols if col in df.columns]
    missing_features = [col for col in feature_cols if col not in df.columns]

    if missing_features:
        print(f"\nWarning: Missing features: {missing_features}")

    print(f"\nUsing {len(available_features)} features")

    # Extract features and target
    X = df[available_features].copy()
    y = df[TARGET_COL].values

    # Create group labels (material combinations stay together)
    groups = df[GROUP_COLS[0]].astype(str) + "_" + df[GROUP_COLS[1]].astype(str)
    print(f"Number of unique groups: {groups.nunique()}")

    # Impute missing values
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X)
    X = pd.DataFrame(X_imputed, columns=available_features)

    return X, y, groups, available_features


# ==========================================
# CGCNN Cross-Validation
# ==========================================

def run_cgcnn_cv(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
    n_epochs: int = 50,
    batch_size: int = 32,
    lr: float = 1e-3,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Run CGCNN cross-validation using crystal graph embeddings.

    Args:
        df: DataFrame with 'Matrix target', 'Secondary phase target', 'Nanostructure' columns
        n_splits: Number of CV folds
        random_state: Random seed
        n_epochs: Training epochs per fold
        batch_size: Batch size for training
        lr: Learning rate
        verbose: Print progress

    Returns:
        Dict with fold_results, overall_metrics, predictions
    """
    if not CGCNN_AVAILABLE:
        raise ImportError(
            "CGCNN requires PyTorch and PyTorch Geometric. "
            "Install with: pip install torch torch-geometric pymatgen mp-api"
        )

    if verbose:
        print(f"\n{'='*60}")
        print(f"Running {n_splits}-Fold CGCNN Cross-Validation")
        print(f"{'='*60}")

    # Reset warning deduplication at start of run
    if reset_logged_warnings is not None:
        reset_logged_warnings()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if verbose:
        print(f"  Device: {device}")

    # Prepare groups and target
    y = df[TARGET_COL].values
    groups = df[GROUP_COLS[0]].astype(str) + "_" + df[GROUP_COLS[1]].astype(str)

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    fold_results = []
    all_y_true = []
    all_y_pred = []
    all_y_prob = []

    for fold, (train_idx, val_idx) in enumerate(sgkf.split(df, y, groups)):
        df_train = df.iloc[train_idx].reset_index(drop=True)
        df_val = df.iloc[val_idx].reset_index(drop=True)
        y_train, y_val = y[train_idx], y[val_idx]
        groups_val = groups.iloc[val_idx]

        if verbose:
            print(f"\n  Fold {fold+1}: train={len(df_train)}, val={len(df_val)}")

        # Create datasets
        train_dataset = VANDataset(df_train, CIF_CACHE_DIR)
        val_dataset = VANDataset(df_val, CIF_CACHE_DIR)

        # Custom collate function for paired graphs
        def collate_fn(batch):
            graphs1, graphs2, targets = [], [], []
            for g1, g2, t in batch:
                if g1 is not None and g2 is not None:
                    graphs1.append(g1)
                    graphs2.append(g2)
                    targets.append(t)
            if not graphs1:
                return None, None, None
            return Batch.from_data_list(graphs1), Batch.from_data_list(graphs2), torch.tensor(targets)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

        # Create model
        model = CGCNNClassifier().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = torch.nn.CrossEntropyLoss()

        # Training loop
        for epoch in range(n_epochs):
            model.train()
            for batch in train_loader:
                g1, g2, targets = batch
                if g1 is None:
                    continue
                g1, g2, targets = g1.to(device), g2.to(device), targets.to(device)

                optimizer.zero_grad()
                outputs = model(g1, g2)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

        # Validation
        model.eval()
        fold_y_true, fold_y_pred, fold_y_prob = [], [], []

        with torch.no_grad():
            for batch in val_loader:
                g1, g2, targets = batch
                if g1 is None:
                    continue
                g1, g2, targets = g1.to(device), g2.to(device), targets.to(device)

                outputs = model(g1, g2)
                probs = torch.softmax(outputs, dim=1)[:, 1]
                preds = outputs.argmax(dim=1)

                fold_y_true.extend(targets.cpu().numpy())
                fold_y_pred.extend(preds.cpu().numpy())
                fold_y_prob.extend(probs.cpu().numpy())

        # Fold metrics
        if len(fold_y_true) > 0:
            fold_acc = accuracy_score(fold_y_true, fold_y_pred)
            fold_f1 = f1_score(fold_y_true, fold_y_pred, average='weighted')
            fold_auc = roc_auc_score(fold_y_true, fold_y_prob) if len(np.unique(fold_y_true)) > 1 else 0.5

            fold_results.append({
                'fold': fold + 1,
                'accuracy': fold_acc,
                'f1': fold_f1,
                'auc': fold_auc,
                'n_train': len(df_train),
                'n_val': len(fold_y_true),
                'n_groups_val': groups_val.nunique()
            })

            all_y_true.extend(fold_y_true)
            all_y_pred.extend(fold_y_pred)
            all_y_prob.extend(fold_y_prob)

            if verbose:
                print(f"    Acc={fold_acc:.3f}, F1={fold_f1:.3f}, AUC={fold_auc:.3f}")

    # Overall metrics
    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)
    all_y_prob = np.array(all_y_prob)

    overall_metrics = {
        'accuracy': accuracy_score(all_y_true, all_y_pred),
        'precision': precision_score(all_y_true, all_y_pred, average='weighted'),
        'recall': recall_score(all_y_true, all_y_pred, average='weighted'),
        'f1': f1_score(all_y_true, all_y_pred, average='weighted'),
        'auc': roc_auc_score(all_y_true, all_y_prob)
    }

    # Print warning summary and log file location
    if verbose:
        from cgcnn import _cgcnn_logger
        if _cgcnn_logger is not None:
            for handler in _cgcnn_logger.handlers:
                if hasattr(handler, 'baseFilename'):
                    print(f"\n>>> CGCNN issues logged to: {handler.baseFilename}")

        # Print warning summary
        if get_warning_summary is not None:
            summary = get_warning_summary()
            if summary:
                print(f"\n>>> Warning Summary:")
                for msg_type, count in sorted(summary.items()):
                    print(f"    {msg_type}: {count} unique issues")

    return {
        'fold_results': fold_results,
        'overall_metrics': overall_metrics,
        'feature_importances': {},  # CGCNN doesn't have traditional feature importance
        'predictions': (all_y_true, all_y_pred, all_y_prob)
    }


# ==========================================
# CGCNN Hybrid Model (CGCNN Embedding + XGBoost)
# ==========================================

def run_cgcnn_hybrid_cv(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
    n_epochs: int = 50,
    h_fea_len: int = 32,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Run hybrid CGCNN + XGBoost cross-validation.

    This approach:
    1. Trains CGCNN on crystal structure graphs
    2. Extracts embeddings from trained CGCNN
    3. Combines embeddings with tabular features
    4. Trains XGBoost on combined features

    Args:
        df: Input DataFrame
        n_splits: Number of CV folds
        random_state: Random seed
        n_epochs: Number of CGCNN training epochs (default: 50)
        h_fea_len: CGCNN hidden feature dimension (default: 32)
        verbose: Print progress

    Returns:
        Dict with fold_results, overall_metrics, feature_importances, predictions
    """
    if not CGCNN_AVAILABLE:
        raise RuntimeError(
            "CGCNN dependencies not available. "
            "Install with: pip install torch torch-geometric pymatgen mp-api"
        )

    if verbose:
        print(f"\n{'='*60}")
        print(f"Running {n_splits}-Fold Hybrid (CGCNN + XGBoost) Cross-Validation")
        print(f"  CGCNN: {n_epochs} epochs, embedding dim={h_fea_len}")
        print(f"{'='*60}")

    # Reset warning deduplication at start of run
    if reset_logged_warnings is not None:
        reset_logged_warnings()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if verbose:
        print(f"  Device: {device}")

    # Prepare groups and target
    y = df[TARGET_COL].values
    groups = df[GROUP_COLS[0]].astype(str) + "_" + df[GROUP_COLS[1]].astype(str)

    # Prepare tabular features
    X_tabular = df[FEATURE_COLS].copy()
    X_tabular = X_tabular.fillna(X_tabular.median())

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    fold_results = []
    all_y_true = []
    all_y_pred = []
    all_y_prob = []
    all_importances = []

    # Custom collate function for graph batching
    def collate_van(batch):
        graphs1, graphs2, targets = zip(*batch)
        valid_mask = [(g1 is not None and g2 is not None) for g1, g2 in zip(graphs1, graphs2)]

        if not any(valid_mask):
            return None, None, None

        valid_graphs1 = [g for g, m in zip(graphs1, valid_mask) if m]
        valid_graphs2 = [g for g, m in zip(graphs2, valid_mask) if m]
        valid_targets = [t for t, m in zip(targets, valid_mask) if m]

        batch1 = Batch.from_data_list(valid_graphs1)
        batch2 = Batch.from_data_list(valid_graphs2)
        targets_tensor = torch.tensor(valid_targets, dtype=torch.long)

        return batch1, batch2, targets_tensor

    for fold_idx, (train_idx, test_idx) in enumerate(sgkf.split(X_tabular, y, groups)):
        if verbose:
            print(f"\n--- Fold {fold_idx + 1}/{n_splits} ---")

        # Split data
        df_train = df.iloc[train_idx]
        df_test = df.iloc[test_idx]
        X_train_tab = X_tabular.iloc[train_idx].values
        X_test_tab = X_tabular.iloc[test_idx].values
        y_train = y[train_idx]
        y_test = y[test_idx]

        # Create datasets for CGCNN
        train_dataset = VANDataset(df_train)
        test_dataset = VANDataset(df_test)

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_van)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, collate_fn=collate_van)

        # Train CGCNN
        if verbose:
            print(f"  Training CGCNN ({n_epochs} epochs, h_fea_len={h_fea_len})...")

        cgcnn_model = CGCNNClassifier(h_fea_len=h_fea_len)

        # Simple training loop
        cgcnn_model = cgcnn_model.to(device)
        optimizer = torch.optim.Adam(cgcnn_model.parameters(), lr=1e-3)
        criterion = torch.nn.CrossEntropyLoss()

        for epoch in range(n_epochs):
            cgcnn_model.train()
            for batch in train_loader:
                graph1, graph2, targets = batch
                if graph1 is None:
                    continue

                graph1 = graph1.to(device)
                graph2 = graph2.to(device)
                targets = targets.to(device)

                optimizer.zero_grad()
                outputs = cgcnn_model(graph1, graph2)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

        # Extract embeddings for train and test
        if verbose:
            print(f"  Extracting CGCNN embeddings...")

        # Re-create loaders without shuffle for consistent indexing
        train_loader_eval = DataLoader(train_dataset, batch_size=32, shuffle=False, collate_fn=collate_van)
        test_loader_eval = DataLoader(test_dataset, batch_size=32, shuffle=False, collate_fn=collate_van)

        train_emb, _, train_valid_idx = extract_cgcnn_embeddings(cgcnn_model, train_loader_eval, device)
        test_emb, _, test_valid_idx = extract_cgcnn_embeddings(cgcnn_model, test_loader_eval, device)

        if len(train_emb) == 0 or len(test_emb) == 0:
            print(f"  Warning: No valid embeddings for fold {fold_idx + 1}, skipping...")
            continue

        # Combine embeddings with tabular features
        # Only use samples with valid CGCNN embeddings
        X_train_combined = np.hstack([
            X_train_tab[train_valid_idx],
            train_emb
        ])
        X_test_combined = np.hstack([
            X_test_tab[test_valid_idx],
            test_emb
        ])
        y_train_valid = y_train[train_valid_idx]
        y_test_valid = y_test[test_valid_idx]

        if verbose:
            print(f"  Combined features: {X_train_combined.shape[1]} "
                  f"(tabular: {X_train_tab.shape[1]}, CGCNN: {train_emb.shape[1]})")
            print(f"  Valid samples: train={len(y_train_valid)}, test={len(y_test_valid)}")

        # Train LightGBM on combined features
        if verbose:
            print(f"  Training LightGBM on combined features...")

        xgb_model = get_model('lightgbm', random_state=random_state)
        xgb_model.fit(X_train_combined, y_train_valid)

        # Predict
        y_pred = xgb_model.predict(X_test_combined)
        y_prob = xgb_model.predict_proba(X_test_combined)[:, 1]

        # Calculate metrics
        fold_metrics = {
            'accuracy': accuracy_score(y_test_valid, y_pred),
            'precision': precision_score(y_test_valid, y_pred, average='weighted'),
            'recall': recall_score(y_test_valid, y_pred, average='weighted'),
            'f1': f1_score(y_test_valid, y_pred, average='weighted'),
            'auc': roc_auc_score(y_test_valid, y_prob)
        }

        if verbose:
            print(f"  Fold {fold_idx + 1} Results: Acc={fold_metrics['accuracy']:.4f}, "
                  f"F1={fold_metrics['f1']:.4f}, AUC={fold_metrics['auc']:.4f}")

        fold_results.append(fold_metrics)
        all_y_true.extend(y_test_valid)
        all_y_pred.extend(y_pred)
        all_y_prob.extend(y_prob)

        # Feature importance (for combined features)
        if hasattr(xgb_model, 'feature_importances_'):
            # Create feature names: tabular + cgcnn_emb_0, cgcnn_emb_1, ...
            feature_names = list(FEATURE_COLS) + [f'cgcnn_emb_{i}' for i in range(train_emb.shape[1])]
            all_importances.append(dict(zip(feature_names, xgb_model.feature_importances_)))

    if not fold_results:
        raise RuntimeError("No valid folds completed")

    # Print summary
    if verbose:
        print(f"\n{'='*60}")
        print(f"CGCNN Hybrid Model Cross-Validation Results")
        print(f"{'='*60}")
        for metric in ['accuracy', 'f1', 'auc']:
            values = [f[metric] for f in fold_results]
            print(f"  {metric.upper()}: {np.mean(values):.4f} (+/- {np.std(values):.4f})")

    # Overall metrics
    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)
    all_y_prob = np.array(all_y_prob)

    overall_metrics = {
        'accuracy': accuracy_score(all_y_true, all_y_pred),
        'precision': precision_score(all_y_true, all_y_pred, average='weighted'),
        'recall': recall_score(all_y_true, all_y_pred, average='weighted'),
        'f1': f1_score(all_y_true, all_y_pred, average='weighted'),
        'auc': roc_auc_score(all_y_true, all_y_prob)
    }

    if verbose:
        print(f"\nOverall Metrics:")
        for metric, value in overall_metrics.items():
            print(f"  {metric.capitalize()}: {value:.4f}")

    # Average feature importance
    avg_importance = {}
    if all_importances:
        for key in all_importances[0]:
            avg_importance[key] = np.mean([imp[key] for imp in all_importances])

    # Print warning summary
    if verbose and get_warning_summary is not None:
        summary = get_warning_summary()
        if summary:
            print(f"\n>>> Warning Summary:")
            for msg_type, count in sorted(summary.items()):
                print(f"    {msg_type}: {count} unique issues")

    return {
        'fold_results': fold_results,
        'overall_metrics': overall_metrics,
        'feature_importances': avg_importance,
        'predictions': (all_y_true, all_y_pred, all_y_prob)
    }


# ==========================================
# Tabular Cross-Validation
# ==========================================

def run_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: pd.Series,
    model_name: str,
    n_splits: int = 5,
    random_state: int = 42,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Run StratifiedGroupKFold cross-validation.

    This ensures:
    1. Same material combinations never appear in both train and test
    2. Class balance is maintained across folds

    Returns:
        Dict with fold_results, overall_metrics, feature_importances, predictions
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"Running {n_splits}-Fold Stratified Group CV: {model_name}")
        print(f"{'='*60}")

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    fold_results = []
    all_y_true = []
    all_y_pred = []
    all_y_prob = []
    feature_importances = np.zeros(X.shape[1])

    for fold, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        groups_val = groups.iloc[val_idx]

        # Get fresh model instance
        model = get_model(model_name, random_state)
        if model is None:
            raise ValueError(f"Could not create model: {model_name}")

        # Scale if needed
        if needs_scaling(model):
            scaler = StandardScaler()
            X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
            X_val = pd.DataFrame(scaler.transform(X_val), columns=X.columns)

        # Train
        model.fit(X_train, y_train)

        # Predict
        y_pred = model.predict(X_val)
        y_prob = model.predict_proba(X_val)[:, 1]

        # Collect
        all_y_true.extend(y_val)
        all_y_pred.extend(y_pred)
        all_y_prob.extend(y_prob)

        # Fold metrics
        fold_acc = accuracy_score(y_val, y_pred)
        fold_f1 = f1_score(y_val, y_pred, average='weighted')
        fold_auc = roc_auc_score(y_val, y_prob) if len(np.unique(y_val)) > 1 else 0.5

        fold_results.append({
            'fold': fold + 1,
            'accuracy': fold_acc,
            'f1': fold_f1,
            'auc': fold_auc,
            'n_train': len(train_idx),
            'n_val': len(val_idx),
            'n_groups_val': groups_val.nunique()
        })

        # Feature importance
        importance = get_feature_importance(model, list(X.columns))
        if importance:
            for i, col in enumerate(X.columns):
                feature_importances[i] += importance.get(col, 0)

        if verbose:
            print(f"  Fold {fold+1}: Acc={fold_acc:.3f}, F1={fold_f1:.3f}, "
                  f"AUC={fold_auc:.3f}, Val groups={groups_val.nunique()}")

    # Average feature importances
    feature_importances /= n_splits

    # Overall metrics
    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)
    all_y_prob = np.array(all_y_prob)

    overall_metrics = {
        'accuracy': accuracy_score(all_y_true, all_y_pred),
        'precision': precision_score(all_y_true, all_y_pred, average='weighted'),
        'recall': recall_score(all_y_true, all_y_pred, average='weighted'),
        'f1': f1_score(all_y_true, all_y_pred, average='weighted'),
        'auc': roc_auc_score(all_y_true, all_y_prob)
    }

    return {
        'fold_results': fold_results,
        'overall_metrics': overall_metrics,
        'feature_importances': dict(zip(X.columns, feature_importances)),
        'predictions': (all_y_true, all_y_pred, all_y_prob)
    }


# ==========================================
# Results Reporting
# ==========================================

def print_results(results: Dict[str, Any], model_name: str):
    """Print CV results."""
    fold_results = results['fold_results']
    overall_metrics = results['overall_metrics']
    feature_importances = results['feature_importances']

    # Handle both tuple and dict formats for predictions
    preds = results['predictions']
    if isinstance(preds, dict):
        y_true = preds['y_true']
        y_pred = preds['y_pred']
    else:
        y_true, y_pred, _ = preds

    print(f"\n{'='*60}")
    print(f"RESULTS: {model_name}")
    print(f"{'='*60}")

    # Per-fold
    df_folds = pd.DataFrame(fold_results)
    print("\nPer-Fold Results:")
    print(df_folds.to_string(index=False))

    # Overall
    print(f"\nOverall Metrics:")
    print(f"  Accuracy:  {overall_metrics['accuracy']:.4f}")
    print(f"  Precision: {overall_metrics['precision']:.4f}")
    print(f"  Recall:    {overall_metrics['recall']:.4f}")
    print(f"  F1 Score:  {overall_metrics['f1']:.4f}")
    print(f"  ROC AUC:   {overall_metrics['auc']:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print(f"\nConfusion Matrix:")
    print(f"                  Predicted")
    print(f"              Non-VAN    VAN")
    print(f"  Actual Non-VAN  {cm[0,0]:4d}    {cm[0,1]:4d}")
    print(f"  Actual VAN      {cm[1,0]:4d}    {cm[1,1]:4d}")

    # Feature importance (top 15)
    if feature_importances:
        print(f"\n{'='*60}")
        print("FEATURE IMPORTANCE (Top 15)")
        print(f"{'='*60}")

        sorted_imp = sorted(feature_importances.items(), key=lambda x: x[1], reverse=True)
        max_imp = sorted_imp[0][1] if sorted_imp else 1

        for feat, imp in sorted_imp[:15]:
            bar = '#' * int(imp * 50 / max_imp) if max_imp > 0 else ''
            print(f"  {feat:25s} {imp:.4f} {bar}")


def compare_models(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: pd.Series,
    models: List[str] = None,
    n_splits: int = 5,
    random_state: int = 42
) -> pd.DataFrame:
    """Compare multiple models."""
    models = models or AVAILABLE_MODELS

    print(f"\n{'='*60}")
    print("MODEL COMPARISON")
    print(f"{'='*60}")

    results = []

    for model_name in models:
        try:
            print(f"\n>>> Training {model_name}...")
            cv_results = run_cv(X, y, groups, model_name, n_splits, random_state)
            results.append({
                'model': model_name,
                **cv_results['overall_metrics']
            })
        except Exception as e:
            print(f"  Error: {e}")
            continue

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")

    df_results = pd.DataFrame(results)
    print(df_results.to_string(index=False))

    if len(df_results) > 0:
        best_idx = df_results['f1'].idxmax()
        best_model = df_results.loc[best_idx, 'model']
        print(f"\nBest model by F1 score: {best_model}")

    return df_results


# ==========================================
# Foundation Model Comparison (Same K-Fold)
# ==========================================

def compare_foundation_models(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
    embedding_dim: int = 32,
    mace_size: str = 'medium',
    verbose: bool = True,
    classifier: str = 'lightgbm'
) -> Dict[str, Any]:
    """
    Compare CHGNet and MACE on identical k-fold splits.

    This ensures fair comparison by using the same train/test splits
    for both models.

    Args:
        df: Input DataFrame
        n_splits: Number of CV folds
        random_state: Random seed
        embedding_dim: PCA target dim per half
        mace_size: MACE model size
        verbose: Print progress
        classifier: Classifier to use: 'lightgbm' (default) or 'xgboost'

    Returns:
        Dict with comparison results
    """
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.decomposition import PCA
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    # Column names
    phase1_col = 'Matrix target'
    phase2_col = 'Secondary phase target'
    target_col = 'Nanostructure'

    if verbose:
        print(f"\n{'='*60}")
        print("FOUNDATION MODEL COMPARISON (Same K-Fold Splits)")
        print(f"{'='*60}")

    # Add dopant features
    df = add_dopant_features(df)

    # Prepare target and groups
    y = df[target_col].values
    groups = df[phase1_col].astype(str) + "_" + df[phase2_col].astype(str)

    # Prepare tabular features
    X_tabular = df[FEATURE_COLS].copy()
    X_tabular = X_tabular.fillna(X_tabular.median())

    # Get all unique formulas
    all_formulas = set(df[phase1_col].dropna().unique()) | set(df[phase2_col].dropna().unique())

    # ========== Extract CHGNet embeddings ==========
    chgnet_embeddings = {}
    if CHGNET_AVAILABLE:
        if verbose:
            print("\n[1/2] Extracting CHGNet embeddings...")
        from chgnet_model import CHGNetEmbedder, extract_chgnet_embedding, CIF_CACHE_DIR as CHGNET_CIF_DIR
        chgnet_embedder = CHGNetEmbedder()
        for formula in all_formulas:
            emb = extract_chgnet_embedding(formula, CHGNET_CIF_DIR, chgnet_embedder)
            if emb is not None:
                chgnet_embeddings[formula] = emb
        if verbose:
            print(f"  CHGNet: {len(chgnet_embeddings)}/{len(all_formulas)} materials")

    # ========== Extract MACE embeddings ==========
    mace_embeddings = {}
    if MACE_AVAILABLE:
        if verbose:
            print("\n[2/2] Extracting MACE embeddings...")
        from mace_model import MACEEmbedder, extract_mace_embedding, CIF_CACHE_DIR as MACE_CIF_DIR
        mace_embedder = MACEEmbedder(model_size=mace_size)
        for formula in all_formulas:
            emb = extract_mace_embedding(formula, mace_embedder, MACE_CIF_DIR)
            if emb is not None:
                mace_embeddings[formula] = emb
        if verbose:
            print(f"  MACE: {len(mace_embeddings)}/{len(all_formulas)} materials")

    # ========== Build feature matrices ==========
    def build_van_embeddings(embedding_cache, name):
        """Build VAN embeddings from single-phase embeddings."""
        van_embs = []
        valid_idx = []
        for idx in range(len(df)):
            row = df.iloc[idx]
            p1, p2 = row[phase1_col], row[phase2_col]
            if p1 in embedding_cache and p2 in embedding_cache:
                emb1, emb2 = embedding_cache[p1], embedding_cache[p2]
                mean_emb = (emb1 + emb2) / 2
                diff_emb = np.abs(emb1 - emb2)
                van_embs.append(np.concatenate([mean_emb, diff_emb]))
                valid_idx.append(idx)
        return np.array(van_embs), np.array(valid_idx)

    # Build embeddings
    chgnet_van, chgnet_valid = build_van_embeddings(chgnet_embeddings, 'CHGNet')
    mace_van, mace_valid = build_van_embeddings(mace_embeddings, 'MACE')

    # Find common valid indices
    common_valid = np.intersect1d(chgnet_valid, mace_valid)
    if verbose:
        print(f"\n  Common valid samples: {len(common_valid)}/{len(df)}")

    # Re-index to common valid
    chgnet_mask = np.isin(chgnet_valid, common_valid)
    mace_mask = np.isin(mace_valid, common_valid)
    chgnet_van = chgnet_van[chgnet_mask]
    mace_van = mace_van[mace_mask]

    # Apply PCA
    def apply_pca(embeddings, dim, name):
        half = embeddings.shape[1] // 2
        if dim is None or dim >= half:
            return embeddings
        pca_mean = PCA(n_components=dim, random_state=random_state)
        pca_diff = PCA(n_components=dim, random_state=random_state)
        mean_red = pca_mean.fit_transform(embeddings[:, :half])
        diff_red = pca_diff.fit_transform(embeddings[:, half:])
        if verbose:
            print(f"  {name} PCA: {embeddings.shape[1]} -> {dim*2}")
        return np.hstack([mean_red, diff_red])

    chgnet_van = apply_pca(chgnet_van, embedding_dim, 'CHGNet')
    mace_van = apply_pca(mace_van, embedding_dim, 'MACE')

    # Filter data to common valid
    y_valid = y[common_valid]
    groups_valid = groups.iloc[common_valid]
    X_tab_valid = X_tabular.iloc[common_valid].values

    # Combine features
    X_chgnet = np.hstack([X_tab_valid, chgnet_van])
    X_mace = np.hstack([X_tab_valid, mace_van])

    if verbose:
        print(f"\n  Feature dims: CHGNet={X_chgnet.shape[1]}, MACE={X_mace.shape[1]}")

    # ========== Cross-validation on SAME splits ==========
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    chgnet_results = []
    mace_results = []

    if verbose:
        print(f"\n{'='*60}")
        print("Running {}-Fold CV on IDENTICAL splits".format(n_splits))
        print(f"{'='*60}")

    for fold_idx, (train_idx, test_idx) in enumerate(sgkf.split(X_chgnet, y_valid, groups_valid)):
        y_train, y_test = y_valid[train_idx], y_valid[test_idx]

        # Train CHGNet model
        X_train_c, X_test_c = X_chgnet[train_idx], X_chgnet[test_idx]
        model_c = get_model(classifier, random_state=random_state)
        model_c.fit(X_train_c, y_train)
        y_pred_c = model_c.predict(X_test_c)
        y_prob_c = model_c.predict_proba(X_test_c)[:, 1]
        acc_c = accuracy_score(y_test, y_pred_c)
        f1_c = f1_score(y_test, y_pred_c)
        auc_c = roc_auc_score(y_test, y_prob_c)

        # Train MACE model
        X_train_m, X_test_m = X_mace[train_idx], X_mace[test_idx]
        model_m = get_model(classifier, random_state=random_state)
        model_m.fit(X_train_m, y_train)
        y_pred_m = model_m.predict(X_test_m)
        y_prob_m = model_m.predict_proba(X_test_m)[:, 1]
        acc_m = accuracy_score(y_test, y_pred_m)
        f1_m = f1_score(y_test, y_pred_m)
        auc_m = roc_auc_score(y_test, y_prob_m)

        chgnet_results.append({'acc': acc_c, 'f1': f1_c, 'auc': auc_c})
        mace_results.append({'acc': acc_m, 'f1': f1_m, 'auc': auc_m})

        if verbose:
            winner_acc = 'CHGNet' if acc_c > acc_m else ('MACE' if acc_m > acc_c else 'TIE')
            print(f"\nFold {fold_idx+1}/{n_splits}:")
            print(f"  CHGNet: Acc={acc_c:.4f}, F1={f1_c:.4f}, AUC={auc_c:.4f}")
            print(f"  MACE:   Acc={acc_m:.4f}, F1={f1_m:.4f}, AUC={auc_m:.4f}")
            print(f"  Winner: {winner_acc}")

    # ========== Summary ==========
    if verbose:
        print(f"\n{'='*60}")
        print("COMPARISON SUMMARY")
        print(f"{'='*60}")

        chgnet_acc = np.mean([r['acc'] for r in chgnet_results])
        chgnet_f1 = np.mean([r['f1'] for r in chgnet_results])
        chgnet_auc = np.mean([r['auc'] for r in chgnet_results])

        mace_acc = np.mean([r['acc'] for r in mace_results])
        mace_f1 = np.mean([r['f1'] for r in mace_results])
        mace_auc = np.mean([r['auc'] for r in mace_results])

        print(f"\n{'Model':<10} {'Accuracy':>10} {'F1':>10} {'AUC':>10}")
        print("-" * 42)
        print(f"{'CHGNet':<10} {chgnet_acc:>10.4f} {chgnet_f1:>10.4f} {chgnet_auc:>10.4f}")
        print(f"{'MACE':<10} {mace_acc:>10.4f} {mace_f1:>10.4f} {mace_auc:>10.4f}")
        print("-" * 42)

        # Determine overall winner
        chgnet_wins = sum([1 for c, m in zip(chgnet_results, mace_results) if c['acc'] > m['acc']])
        mace_wins = sum([1 for c, m in zip(chgnet_results, mace_results) if m['acc'] > c['acc']])
        ties = n_splits - chgnet_wins - mace_wins

        print(f"\nFold wins: CHGNet={chgnet_wins}, MACE={mace_wins}, Ties={ties}")
        if chgnet_acc > mace_acc:
            print(f"Overall Winner: CHGNet (+{(chgnet_acc - mace_acc)*100:.2f}% accuracy)")
        elif mace_acc > chgnet_acc:
            print(f"Overall Winner: MACE (+{(mace_acc - chgnet_acc)*100:.2f}% accuracy)")
        else:
            print("Overall: TIE")

    return {
        'chgnet_results': chgnet_results,
        'mace_results': mace_results,
        'n_samples': len(common_valid),
        'n_splits': n_splits
    }


def compare_classifiers(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
    embedding_dim: int = 32,
    mace_size: str = 'medium',
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Compare XGBoost vs MLP on MACE embeddings with identical k-fold splits.

    Args:
        df: Input DataFrame
        n_splits: Number of CV folds
        random_state: Random seed
        embedding_dim: PCA target dim per half
        mace_size: MACE model size
        verbose: Print progress

    Returns:
        Dict with comparison results
    """
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    phase1_col = 'Matrix target'
    phase2_col = 'Secondary phase target'
    target_col = 'Nanostructure'

    if verbose:
        print(f"\n{'='*70}")
        print("CLASSIFIER COMPARISON: XGBoost vs MLP (Same MACE Embeddings)")
        print(f"{'='*70}")

    # Add dopant features
    df = add_dopant_features(df)

    # Prepare target and groups
    y = df[target_col].values
    groups = df[phase1_col].astype(str) + "_" + df[phase2_col].astype(str)

    # Prepare tabular features
    X_tabular = df[FEATURE_COLS].copy()
    X_tabular = X_tabular.fillna(X_tabular.median())

    # Get all unique formulas
    all_formulas = set(df[phase1_col].dropna().unique()) | set(df[phase2_col].dropna().unique())

    # Extract MACE embeddings
    if verbose:
        print("\nExtracting MACE embeddings...")

    from mace_model import MACEEmbedder, extract_mace_embedding, CIF_CACHE_DIR as MACE_CIF
    mace_embedder = MACEEmbedder(model_size=mace_size)
    mace_embs = {}
    for f in all_formulas:
        emb = extract_mace_embedding(f, mace_embedder, MACE_CIF)
        if emb is not None:
            mace_embs[f] = emb

    if verbose:
        print(f"  MACE: {len(mace_embs)}/{len(all_formulas)} materials")

    # Build VAN embeddings
    van_embs = []
    valid_idx = []
    for i in range(len(df)):
        p1, p2 = df.iloc[i][phase1_col], df.iloc[i][phase2_col]
        if p1 in mace_embs and p2 in mace_embs:
            e1, e2 = mace_embs[p1], mace_embs[p2]
            van_embs.append(np.concatenate([(e1+e2)/2, np.abs(e1-e2)]))
            valid_idx.append(i)

    van_embs = np.array(van_embs)
    valid_idx = np.array(valid_idx)

    if verbose:
        print(f"  Valid samples: {len(valid_idx)}/{len(df)}")

    # Apply PCA
    half = van_embs.shape[1] // 2
    if embedding_dim and embedding_dim < half:
        pca1 = PCA(n_components=embedding_dim, random_state=random_state)
        pca2 = PCA(n_components=embedding_dim, random_state=random_state)
        van_embs = np.hstack([
            pca1.fit_transform(van_embs[:, :half]),
            pca2.fit_transform(van_embs[:, half:])
        ])
        if verbose:
            print(f"  PCA: {half*2} -> {van_embs.shape[1]}")

    # Filter and combine
    y_valid = y[valid_idx]
    groups_valid = groups.iloc[valid_idx]
    X_tab_valid = X_tabular.iloc[valid_idx].values
    X_combined = np.hstack([X_tab_valid, van_embs])

    if verbose:
        print(f"  Combined features: {X_combined.shape[1]}")

    # Cross-validation
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    xgb_results = []
    mlp_results = []

    if verbose:
        print(f"\n{'='*70}")
        print(f"Running {n_splits}-Fold CV on IDENTICAL splits")
        print(f"{'='*70}")

    for fold_idx, (train_idx, test_idx) in enumerate(sgkf.split(X_combined, y_valid, groups_valid)):
        X_train, X_test = X_combined[train_idx], X_combined[test_idx]
        y_train, y_test = y_valid[train_idx], y_valid[test_idx]

        # Scale features (needed for MLP)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # XGBoost (doesn't need scaling, but use original)
        model_xgb = get_model('xgboost', random_state=random_state)
        model_xgb.fit(X_train, y_train)
        pred_xgb = model_xgb.predict(X_test)
        prob_xgb = model_xgb.predict_proba(X_test)[:, 1]
        acc_xgb = accuracy_score(y_test, pred_xgb)
        f1_xgb = f1_score(y_test, pred_xgb)
        auc_xgb = roc_auc_score(y_test, prob_xgb)

        # MLP (needs scaling)
        model_mlp = get_model('mlp', random_state=random_state)
        model_mlp.fit(X_train_scaled, y_train)
        pred_mlp = model_mlp.predict(X_test_scaled)
        prob_mlp = model_mlp.predict_proba(X_test_scaled)[:, 1]
        acc_mlp = accuracy_score(y_test, pred_mlp)
        f1_mlp = f1_score(y_test, pred_mlp)
        auc_mlp = roc_auc_score(y_test, prob_mlp)

        xgb_results.append({'acc': acc_xgb, 'f1': f1_xgb, 'auc': auc_xgb})
        mlp_results.append({'acc': acc_mlp, 'f1': f1_mlp, 'auc': auc_mlp})

        if verbose:
            winner = 'XGBoost' if acc_xgb > acc_mlp else ('MLP' if acc_mlp > acc_xgb else 'TIE')
            print(f"\nFold {fold_idx+1}/{n_splits}:")
            print(f"  XGBoost: Acc={acc_xgb:.4f}, F1={f1_xgb:.4f}, AUC={auc_xgb:.4f}")
            print(f"  MLP:     Acc={acc_mlp:.4f}, F1={f1_mlp:.4f}, AUC={auc_mlp:.4f}")
            print(f"  Winner: {winner}")

    # Summary
    if verbose:
        print(f"\n{'='*70}")
        print("COMPARISON SUMMARY")
        print(f"{'='*70}")

        xgb_acc = np.mean([r['acc'] for r in xgb_results])
        xgb_f1 = np.mean([r['f1'] for r in xgb_results])
        xgb_auc = np.mean([r['auc'] for r in xgb_results])

        mlp_acc = np.mean([r['acc'] for r in mlp_results])
        mlp_f1 = np.mean([r['f1'] for r in mlp_results])
        mlp_auc = np.mean([r['auc'] for r in mlp_results])

        print(f"\n{'Model':<10} {'Accuracy':>10} {'F1':>10} {'AUC':>10}")
        print("-" * 42)
        print(f"{'XGBoost':<10} {xgb_acc:>10.4f} {xgb_f1:>10.4f} {xgb_auc:>10.4f}")
        print(f"{'MLP':<10} {mlp_acc:>10.4f} {mlp_f1:>10.4f} {mlp_auc:>10.4f}")
        print("-" * 42)

        xgb_wins = sum([1 for x, m in zip(xgb_results, mlp_results) if x['acc'] > m['acc']])
        mlp_wins = sum([1 for x, m in zip(xgb_results, mlp_results) if m['acc'] > x['acc']])
        ties = n_splits - xgb_wins - mlp_wins

        print(f"\nFold wins: XGBoost={xgb_wins}, MLP={mlp_wins}, Ties={ties}")
        if xgb_acc > mlp_acc:
            print(f"Overall Winner: XGBoost (+{(xgb_acc - mlp_acc)*100:.2f}% accuracy)")
        elif mlp_acc > xgb_acc:
            print(f"Overall Winner: MLP (+{(mlp_acc - xgb_acc)*100:.2f}% accuracy)")
        else:
            print("Overall: TIE")

    return {
        'xgb_results': xgb_results,
        'mlp_results': mlp_results,
        'n_samples': len(valid_idx),
        'n_splits': n_splits
    }


# ==========================================
# Main
# ==========================================

ALL_MODELS = AVAILABLE_MODELS + ['cgcnn', 'cgcnn_hybrid', 'chgnet', 'chgnet_finetune', 'mace', 'compare', 'compare_clf']


def main():
    parser = argparse.ArgumentParser(description='VAN Classification Pipeline')
    parser.add_argument('--input', '-i', type=str,
                        default='data/processed_dataset_final.csv',
                        help='Input CSV file path')
    parser.add_argument('--model', '-m', type=str, default='all',
                        help=f'Model to train. Options: {ALL_MODELS + ["all"]}')
    parser.add_argument('--n-splits', '-k', type=int, default=5,
                        help='Number of CV folds')
    parser.add_argument('--seed', '-s', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--save-importance', action='store_true',
                        help='Save feature importance to CSV')
    # CGCNN-specific arguments
    parser.add_argument('--epochs', type=int, default=50,
                        help='Training epochs for CGCNN')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size for CGCNN')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate for CGCNN')
    parser.add_argument('--prepare-cif', action='store_true',
                        help='Download CIF files before CGCNN training')
    parser.add_argument('--mp-api-key', type=str, default=None,
                        help='Materials Project API key for CIF download')
    # CHGNet-specific arguments
    parser.add_argument('--embedding-dim', type=int, default=None,
                        help='CHGNet/MACE embedding dim per phase (default=full). Total dim = 2*embedding_dim. E.g., 32->64 total')
    # MACE-specific arguments
    parser.add_argument('--mace-size', type=str, default='medium',
                        choices=['small', 'medium', 'large'],
                        help="MACE model size: 'small', 'medium', 'large'")
    # Training data deduplication (optional)
    parser.add_argument('--train-dedup', type=str, default='none',
                        help="Training set dedup strategy: 'none', 'unique', or 'max-N' (e.g., 'max-5')")
    # Classifier choice for foundation models
    parser.add_argument('--classifier', '-c', type=str, default='lightgbm',
                        choices=['lightgbm', 'xgboost'],
                        help="Classifier for foundation models: 'lightgbm' (default) or 'xgboost'")
    args = parser.parse_args()

    # Resolve path
    script_dir = Path(__file__).parent
    input_path = script_dir / args.input

    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        return

    # Load data
    df = load_data(str(input_path))

    # Handle CGCNN separately
    if args.model == 'cgcnn':
        if not CGCNN_AVAILABLE:
            print("Error: CGCNN dependencies not available.")
            print("Install with: pip install torch torch-geometric pymatgen mp-api")
            return

        # Prepare CIF files if requested
        if args.prepare_cif:
            if not args.mp_api_key:
                # Try to get from config
                try:
                    from config import MP_API_KEY
                    args.mp_api_key = MP_API_KEY
                except ImportError:
                    print("Error: --mp-api-key required for CIF download")
                    return
            prepare_cif_cache(df, args.mp_api_key)

        # Run CGCNN CV
        results = run_cgcnn_cv(
            df,
            n_splits=args.n_splits,
            random_state=args.seed,
            n_epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr
        )
        print_results(results, 'cgcnn')

    elif args.model == 'cgcnn_hybrid':
        # CGCNN Hybrid (CGCNN + XGBoost) model
        if not CGCNN_AVAILABLE:
            print("Error: CGCNN Hybrid model requires CGCNN dependencies.")
            print("Install with: pip install torch torch-geometric pymatgen mp-api")
            return

        # Prepare CIF files if requested
        if args.prepare_cif:
            if not args.mp_api_key:
                try:
                    from config import MP_API_KEY
                    args.mp_api_key = MP_API_KEY
                except ImportError:
                    print("Error: --mp-api-key required for CIF download")
                    return
            prepare_cif_cache(df, args.mp_api_key)

        # Run CGCNN hybrid CV
        results = run_cgcnn_hybrid_cv(
            df,
            n_splits=args.n_splits,
            random_state=args.seed,
            n_epochs=args.epochs
        )
        print_results(results, 'cgcnn_hybrid')

        # Save feature importance
        if args.save_importance and results['feature_importances']:
            imp_df = pd.DataFrame([
                {'feature': k, 'importance': v}
                for k, v in results['feature_importances'].items()
            ]).sort_values('importance', ascending=False)
            output_path = script_dir / 'feature_importance_cgcnn_hybrid.csv'
            imp_df.to_csv(output_path, index=False)
            print(f"\nFeature importance saved to: {output_path}")

    elif args.model == 'chgnet':
        # CHGNet + XGBoost model (pretrained embeddings)
        if not CHGNET_AVAILABLE:
            print("Error: CHGNet model requires CHGNet dependencies.")
            print("Install with: pip install chgnet pymatgen")
            return

        # Run CHGNet CV
        results = run_chgnet_cv(
            df,
            n_splits=args.n_splits,
            random_state=args.seed,
            embedding_dim=args.embedding_dim,
            train_dedup=args.train_dedup,
            classifier=args.classifier
        )
        dim_str = f"_dim{args.embedding_dim}" if args.embedding_dim else ""
        print_results(results, f'chgnet{dim_str}')

        # Save feature importance
        if args.save_importance and results['feature_importances']:
            imp_df = pd.DataFrame([
                {'feature': k, 'importance': v}
                for k, v in results['feature_importances'].items()
            ]).sort_values('importance', ascending=False)
            output_path = script_dir / 'feature_importance_chgnet.csv'
            imp_df.to_csv(output_path, index=False)
            print(f"\nFeature importance saved to: {output_path}")

    elif args.model == 'chgnet_finetune':
        # CHGNet finetuning model (neural net classifier on embeddings)
        if not CHGNET_AVAILABLE:
            print("Error: CHGNet model requires CHGNet dependencies.")
            print("Install with: pip install chgnet pymatgen")
            return

        # Run CHGNet finetune CV
        results = run_chgnet_finetune_cv(
            df,
            n_splits=args.n_splits,
            random_state=args.seed,
            n_epochs=args.epochs,
            lr=args.lr,
            freeze_backbone=True  # Only train classification head
        )
        print_results(results, 'chgnet_finetune')

    elif args.model == 'mace':
        # MACE-MP-0 + XGBoost model (pretrained embeddings)
        if not MACE_AVAILABLE:
            print("Error: MACE model requires MACE dependencies.")
            print("Install with: pip install mace-torch pymatgen ase")
            return

        # Run MACE CV
        results = run_mace_cv(
            df,
            n_splits=args.n_splits,
            random_state=args.seed,
            embedding_dim=args.embedding_dim,
            model_size=args.mace_size,
            train_dedup=args.train_dedup,
            classifier=args.classifier
        )
        dim_str = f"_dim{args.embedding_dim}" if args.embedding_dim else ""
        size_str = f"_{args.mace_size}" if args.mace_size != 'medium' else ""
        print_results(results, f'mace{size_str}{dim_str}')

        # Save feature importance
        if args.save_importance and results['feature_importances']:
            imp_df = pd.DataFrame([
                {'feature': k, 'importance': v}
                for k, v in results['feature_importances'].items()
            ]).sort_values('importance', ascending=False)
            output_path = script_dir / 'feature_importance_mace.csv'
            imp_df.to_csv(output_path, index=False)
            print(f"\nFeature importance saved to: {output_path}")

    elif args.model == 'compare':
        # Compare CHGNet vs MACE on identical k-fold splits
        if not CHGNET_AVAILABLE or not MACE_AVAILABLE:
            print("Error: Both CHGNet and MACE are required for comparison.")
            if not CHGNET_AVAILABLE:
                print("  CHGNet: pip install chgnet pymatgen")
            if not MACE_AVAILABLE:
                print("  MACE: pip install mace-torch pymatgen ase")
            return

        # Run comparison
        embed_dim = args.embedding_dim if args.embedding_dim else 32
        compare_foundation_models(
            df,
            n_splits=args.n_splits,
            random_state=args.seed,
            embedding_dim=embed_dim,
            mace_size=args.mace_size,
            classifier=args.classifier
        )

    elif args.model == 'compare_clf':
        # Compare XGBoost vs MLP on MACE embeddings
        if not MACE_AVAILABLE:
            print("Error: MACE is required for classifier comparison.")
            print("  Install with: pip install mace-torch pymatgen ase")
            return

        embed_dim = args.embedding_dim if args.embedding_dim else 32
        compare_classifiers(
            df,
            n_splits=args.n_splits,
            random_state=args.seed,
            embedding_dim=embed_dim,
            mace_size=args.mace_size
        )

    elif args.model == 'all':
        # Prepare tabular features
        X, y, groups, feature_names = prepare_tabular_features(df)

        # Compare all baseline models (tabular only by default)
        compare_models(X, y, groups, AVAILABLE_MODELS, args.n_splits, args.seed)

        # Also run CGCNN if available
        if CGCNN_AVAILABLE:
            print(f"\n{'='*60}")
            print(">>> Also training CGCNN...")
            try:
                cgcnn_results = run_cgcnn_cv(
                    df,
                    n_splits=args.n_splits,
                    random_state=args.seed,
                    n_epochs=args.epochs
                )
                print(f"\nCGCNN Results:")
                print(f"  Accuracy: {cgcnn_results['overall_metrics']['accuracy']:.4f}")
                print(f"  F1:       {cgcnn_results['overall_metrics']['f1']:.4f}")
                print(f"  AUC:      {cgcnn_results['overall_metrics']['auc']:.4f}")
            except Exception as e:
                print(f"  CGCNN failed: {e}")

            # Run CGCNN hybrid model
            print(f"\n{'='*60}")
            print(">>> Also training CGCNN Hybrid (CGCNN + XGBoost)...")
            try:
                cgcnn_hybrid_results = run_cgcnn_hybrid_cv(
                    df,
                    n_splits=args.n_splits,
                    random_state=args.seed,
                    n_epochs=args.epochs
                )
                print(f"\nCGCNN Hybrid Results:")
                print(f"  Accuracy: {cgcnn_hybrid_results['overall_metrics']['accuracy']:.4f}")
                print(f"  F1:       {cgcnn_hybrid_results['overall_metrics']['f1']:.4f}")
                print(f"  AUC:      {cgcnn_hybrid_results['overall_metrics']['auc']:.4f}")
            except Exception as e:
                print(f"  CGCNN Hybrid failed: {e}")

        # Run CHGNet model
        if CHGNET_AVAILABLE:
            print(f"\n{'='*60}")
            print(f">>> Also training CHGNet + {args.classifier.upper()}...")
            try:
                chgnet_results = run_chgnet_cv(
                    df,
                    n_splits=args.n_splits,
                    random_state=args.seed,
                    classifier=args.classifier
                )
                print(f"\nCHGNet Results:")
                print(f"  Accuracy: {chgnet_results['overall_metrics']['accuracy']:.4f}")
                print(f"  F1:       {chgnet_results['overall_metrics']['f1']:.4f}")
                print(f"  AUC:      {chgnet_results['overall_metrics']['auc']:.4f}")
            except Exception as e:
                print(f"  CHGNet failed: {e}")
        else:
            print("\nNote: CHGNet not available (install with: pip install chgnet)")

        if not CGCNN_AVAILABLE:
            print("\nNote: CGCNN/CGCNN-Hybrid not available (missing dependencies)")

    else:
        # Single tabular model
        X, y, groups, feature_names = prepare_tabular_features(df)
        results = run_cv(X, y, groups, args.model, args.n_splits, args.seed)
        print_results(results, args.model)

        # Save feature importance
        if args.save_importance and results['feature_importances']:
            imp_df = pd.DataFrame([
                {'feature': k, 'importance': v}
                for k, v in results['feature_importances'].items()
            ]).sort_values('importance', ascending=False)
            output_path = script_dir / f'feature_importance_{args.model}.csv'
            imp_df.to_csv(output_path, index=False)
            print(f"\nFeature importance saved to: {output_path}")


if __name__ == "__main__":
    main()
