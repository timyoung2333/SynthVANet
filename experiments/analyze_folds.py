"""
Analyze which material pairs are in each fold and what makes Fold 2 hard.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold

from pipeline import FEATURE_COLS, add_dopant_features


def main():
    script_dir = Path(__file__).parent

    # Load and combine data
    df_train = pd.read_csv(script_dir / 'data/processed_dataset_final.csv')
    df_test = pd.read_csv(script_dir / 'data/processed_test.csv')
    df = pd.concat([df_train, df_test], ignore_index=True)

    phase1_col = 'Matrix target'
    phase2_col = 'Secondary phase target'
    target_col = 'Nanostructure'

    # Create groups
    groups = df[phase1_col].astype(str) + "_" + df[phase2_col].astype(str)
    y = df[target_col].values

    print("=" * 60)
    print("FOLD ANALYSIS")
    print("=" * 60)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    for fold, (train_idx, val_idx) in enumerate(sgkf.split(df, y, groups)):
        print(f"\n{'='*60}")
        print(f"FOLD {fold + 1}")
        print(f"{'='*60}")

        df_val = df.iloc[val_idx]
        y_val = y[val_idx]

        print(f"Val size: {len(val_idx)}")
        print(f"VAN: {sum(y_val)} ({sum(y_val)/len(y_val)*100:.1f}%)")
        print(f"Non-VAN: {len(y_val)-sum(y_val)} ({(len(y_val)-sum(y_val))/len(y_val)*100:.1f}%)")

        # Unique material pairs
        val_pairs = groups.iloc[val_idx].unique()
        print(f"Unique material pairs: {len(val_pairs)}")

        # Show material pairs
        print(f"\nMaterial pairs in this fold:")
        for pair in val_pairs[:15]:
            mat1, mat2 = pair.split('_')
            n_samples = (groups.iloc[val_idx] == pair).sum()
            van_rate = df_val[groups.iloc[val_idx].values == pair][target_col].mean()
            print(f"  {mat1} + {mat2}: {n_samples} samples, VAN rate={van_rate:.0%}")

        if len(val_pairs) > 15:
            print(f"  ... and {len(val_pairs) - 15} more pairs")

        # Check for specific material types
        print(f"\nMaterial analysis:")

        # Noble metals
        noble_metals = ['Au', 'Ag', 'Pt', 'Pd', 'Ir', 'Rh', 'Ru', 'Os']
        has_noble = df_val.apply(lambda row:
            any(nm in str(row[phase1_col]) for nm in noble_metals) or
            any(nm in str(row[phase2_col]) for nm in noble_metals), axis=1)
        print(f"  Contains noble metal: {has_noble.sum()} ({has_noble.mean()*100:.1f}%)")

        # Magnetic materials
        magnetic_markers = ['Fe', 'Co', 'Ni', 'Mn']
        has_magnetic = df_val.apply(lambda row:
            any(m in str(row[phase1_col]) for m in magnetic_markers) or
            any(m in str(row[phase2_col]) for m in magnetic_markers), axis=1)
        print(f"  Contains magnetic TM: {has_magnetic.sum()} ({has_magnetic.mean()*100:.1f}%)")

        # Ionic conductors
        ionic_conductors = ['CeO2', 'ZrO2', 'YSZ', 'Gd2O3', 'Sm2O3']
        has_ionic = df_val.apply(lambda row:
            any(ic in str(row[phase1_col]) for ic in ionic_conductors) or
            any(ic in str(row[phase2_col]) for ic in ionic_conductors), axis=1)
        print(f"  Contains ionic conductor: {has_ionic.sum()} ({has_ionic.mean()*100:.1f}%)")

        # Ferroelectric materials
        ferroelectric = ['BaTiO3', 'PbTiO3', 'BiFeO3', 'BFO', 'BTO', 'PZT']
        has_ferro = df_val.apply(lambda row:
            any(fe in str(row[phase1_col]) for fe in ferroelectric) or
            any(fe in str(row[phase2_col]) for fe in ferroelectric), axis=1)
        print(f"  Contains ferroelectric: {has_ferro.sum()} ({has_ferro.mean()*100:.1f}%)")

        # Spinel structures (common VAN secondary phases)
        spinels = ['CoFe2O4', 'NiFe2O4', 'MnFe2O4', 'Fe3O4', 'CFO', 'NFO']
        has_spinel = df_val.apply(lambda row:
            any(sp in str(row[phase1_col]) for sp in spinels) or
            any(sp in str(row[phase2_col]) for sp in spinels), axis=1)
        print(f"  Contains spinel: {has_spinel.sum()} ({has_spinel.mean()*100:.1f}%)")


if __name__ == "__main__":
    main()
