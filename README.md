# Adaptive Digital Addiction Drift Engine (ADDE)

## Overview
A Hierarchical Bayesian Sequential Framework for Personalized Behavioral Drift Detection.
Unlike traditional static classifiers that rely on screen-time thresholds, ADDE models behavioral drift as a hidden state transition process, tracking:
1. Reinforcement loop emergence
2. Behavioral distribution shifts
3. Hidden psychological state transitions
4. Personalized transition acceleration

## Architecture Modules
1. **Data Generator** (`src/data_generator.py`): Synthetic behavior simulation mimicking clinical addiction paths.
2. **Feature Engineering** (`src/feature_engineering.py`): Transforms session logs into predictive features.
3. **Association Mining** (`src/association_mining.py`): Extracts reinforcement patterns via FP-Growth.
4. **Archetype Clustering** (`src/archetype_clustering.py`): GMM soft-clustering into behavioral archetypes.
5. **Hierarchical HMM** (`src/hierarchical_hmm.py`): Dirichlet-prior sequentially updated personalized HMM.
6. **Drift Acceleration** (`src/drift_acceleration.py`): First and second-order acceleration risk metric $\Delta P_u(t)$.
7. **Explainable Risk Scoring** (`src/risk_scoring.py`): AdaBoost ensemble with logic mapping (via SHAP philosophy).
8. **Intervention Engine** (`src/intervention_engine.py`): Dynamic interventions driven by risk thresholds.
9. **Evaluation** (`src/evaluation.py`): k-fold CV benchmarking.
10. **Visualization** (`src/visualization.py`): Generates publication-ready metrics.

## Running the Pipeline
```bash
python src/main.py
```
Outputs are generated in the `data/` and `visuals/` directories.
