import os
import pandas as pd
from src.data_generator import BehavioralDataGenerator
from src.feature_engineering import FeatureEngineer
from src.association_mining import AssociationMiner
from src.archetype_clustering import ArchetypeClustering
from src.hierarchical_hmm import HierarchicalBayesianHMM
from src.drift_acceleration import DriftAccelerationMetric
from src.risk_scoring import EnsembleRiskScorer
from src.intervention_engine import InterventionEngine
from src.evaluation import Evaluator
from src.visualization import Visualizer

def run_pipeline():
    print("=== ADAPTIVE DIGITAL ADDICTION DRIFT ENGINE (ADDE) ===")
    
    # Ensure directories
    os.makedirs('data', exist_ok=True)
    os.makedirs('visuals', exist_ok=True)
    
    # 1. Data Generation
    print("\n--- 1. Data Generation ---")
    gen = BehavioralDataGenerator(n_users=100, t_windows=30)
    df_raw, _ = gen.generate_dataset()
    df_raw.to_csv('data/synthetic_logs.csv', index=False)
    print(f"Generated {len(df_raw)} raw session logs.")
    
    # 2. Feature Engineering
    print("\n--- 2. Feature Engineering ---")
    fe = FeatureEngineer()
    df_feat = fe.engineer_features()
    df_feat.to_csv('data/engineered_features.csv', index=False)
    
    # 3. Association Mining (FP-Growth)
    print("\n--- 3. Association Mining ---")
    miner = AssociationMiner()
    rules = miner.mine_rules()
    df_reinf = miner.extract_reinforcement_features()
    df_merged = pd.merge(df_feat, df_reinf, on=['user_id', 'window_idx'])
    df_merged.to_csv('data/features_final.csv', index=False)
    
    feature_cols = ['session_frequency', 'gap_volatility', 'scroll_acceleration', 
                    'night_engagement_ratio', 'behavioral_entropy', 'reinforcement_intensity']
    
    # 4. Archetype Clustering (GMM)
    print("\n--- 4. Archetype Clustering (GMM) ---")
    cluster = ArchetypeClustering()
    df_arch, means, cols = cluster.fit_predict()
    interpretations = cluster.interpret_archetypes(df_arch, means, cols)
    df_arch.to_csv('data/user_archetypes.csv', index=False)
    
    # 5. Probabilistic Modeling (Hierarchical HMM & Drift)
    print("\n--- 5. Hierarchical Bayesian HMM & Drift Acceleration ---")
    hmm = HierarchicalBayesianHMM()
    hmm.fit_global_prior(df_merged, feature_cols)
    
    drifter = DriftAccelerationMetric()
    df_drift = drifter.apply_to_population(df_merged, hmm, feature_cols)
    df_final = pd.merge(df_merged, df_drift, on=['user_id', 'window_idx'])
    df_final.to_csv('data/features_with_drift.csv', index=False)
    
    # 6. Ensemble Risk Scoring & Interventions
    print("\n--- 6. Ensemble Risk Scoring ---")
    scorer = EnsembleRiskScorer()
    df_risk = scorer.prepare_data(df_final, df_arch)
    scorer.train(df_risk)
    
    # Generate risk scores for all entries
    X = df_risk[scorer.feature_cols]
    df_final['risk_score'] = scorer.clf.predict_proba(X)[:, 1]
    
    print("\n--- Intervention Engine Test ---")
    engine = InterventionEngine()
    # Test on a high-risk sample
    high_risk_sample = df_final[df_final['risk_score'] > 0.8].iloc[0] if not df_final[df_final['risk_score'] > 0.8].empty else df_final.iloc[-1]
    rec = engine.recommend(
        risk_score=high_risk_sample['risk_score'],
        drift_accel_1=high_risk_sample['drift_accel_1'],
        feature_dict=high_risk_sample.to_dict()
    )
    print(f"Sample High Risk Intervention: {rec}")
    
    # 7. Evaluation
    print("\n--- 7. Evaluation & Benchmarking ---")
    evaluator = Evaluator(df_risk, scorer.feature_cols, 'label')
    evaluator.benchmark()
    evaluator.early_detection_gain(
        adde_predictions=df_final['risk_score'], 
        true_labels=df_final['true_state'], 
        user_ids=df_final['user_id']
    )
    
    # 8. Visualization
    print("\n--- 8. Visualization ---")
    viz = Visualizer()
    viz.plot_reinforcement_heatmap(df_final)
    # Plot for rapid drift user
    df_user = df_final[df_final['user_id'] == 0] # Assume 0 is a user
    viz.plot_trajectories(df_user, user_id=0)
    print("Visualizations saved to 'visuals/' directory.")
    
    print("\n=== PIPELINE COMPLETE ===")

if __name__ == "__main__":
    run_pipeline()
