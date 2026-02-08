# SynthVANet: Machine Learning for VAN Synthesis Prediction

Predicting vertically aligned nanocomposite (VAN) formation using MACE embeddings and machine learning.

## Overview

This repository contains the implementation of SynthVANet, a data-driven framework for predicting VAN formation in thin films synthesized via pulsed laser deposition (PLD). By combining pretrained atomistic foundation models (MACE-MP) with tabular growth parameters, we achieve 85-86% accuracy in predicting VAN vs non-VAN outcomes.

## Key Results

- **Best Model**: XGBoost + MACE embeddings (85.9% accuracy)
- **Dataset**: 676 experimental records, 190 unique material pairs
- **Evaluation**: 5-fold stratified group cross-validation (prevents material pair leakage)

## Installation

```bash
conda create -n synthvan python=3.11
conda activate synthvan
pip install -r requirements.txt
```

## Quick Start

```bash
# Run model comparison
python experiments/run_all_models.py

# Analyze results
python experiments/analyze_folds.py
```

## Repository Structure

```
SynthVANet/
├── data/                          # Dataset files
│   ├── processed_dataset_final.csv
│   └── processed_test.csv
├── src/                           # Core source code
│   ├── pipeline.py               # Feature engineering
│   ├── mace_model.py            # MACE embedding extraction
│   └── train.py                 # Training utilities
├── experiments/                  # Experiment scripts
│   ├── run_all_models.py       # Model comparison
│   └── analyze_folds.py        # Error analysis
└── results/                      # Results and figures
```

## Citation

If you use this code, please cite:

```bibtex
@article{synthvanet2024,
  title={SynthVANet: Machine Learning for Vertically Aligned Nanocomposite Synthesis},
  author={Your Name},
  journal={Under Review},
  year={2024}
}
```

## License

MIT License
