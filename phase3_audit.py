import numpy as np
import pandas as pd
from src.hierarchical_hmm import HierarchicalBayesianHMM
from src.drift_acceleration import DriftAccelerationMetric
from src.evaluation import Evaluator
from src.risk_scoring import EnsembleRiskScorer

def run_phase3_audit():
    import warnings
    warnings.filterwarnings('ignore')
    out = []
    out.append("=== PHASE 3 DIAGNOSTICS ===")

    df = pd.read_csv('data/features_final.csv')
    df_drift = pd.read_csv('data/features_with_drift.csv')
    
    feature_cols = ['session_frequency', 'gap_volatility', 'scroll_acceleration', 
                    'night_engagement_ratio', 'behavioral_entropy', 'reinforcement_intensity']
    
    hmm = HierarchicalBayesianHMM(n_states=4, random_state=42)
    hmm.fit_global_prior(df, feature_cols)
    
    # 1. KL Per Dimension
    out.append("\n--- KL Divergence Per Dimension ---")
    means = hmm.global_hmm.means_
    covars = hmm.global_hmm.covars_  
    d = len(feature_cols)
    
    for i in range(4):
        for j in range(i+1, 4):
            mu_p = means[i]
            # Handle both 2D and 3D covars_ representation of diag matrices
            var_p = covars[i] if covars[i].ndim == 1 else np.diag(covars[i])
            var_p = var_p + 1e-6
            
            mu_q = means[j]
            var_q = covars[j] if covars[j].ndim == 1 else np.diag(covars[j])
            var_q = var_q + 1e-6
            
            kl = 0.5 * np.sum(np.log(var_q / var_p) + (var_p + (mu_p - mu_q)**2) / var_q - 1)
            kl_per_dim = kl / d
            out.append(f"KL(State {i} || State {j}) Per Dim: {kl_per_dim:.4f}")

    # 2. Rebalance Personalization Grid Test
    out.append("\n--- Personalization Matrix Testing ---")
    user_data = df[df['user_id'] == 0]
    baseline_A = hmm.global_hmm.transmat_
    alphas = [20.0, 30.0, 40.0]
    out.append("Global Baseline A:")
    out.append(str(np.round(baseline_A, 3)))
    
    for a in alphas:
        u_hmm = hmm.update_user_posterior(0, user_data, feature_cols, alpha_prior=a)
        frob_norm = np.linalg.norm(u_hmm.transmat_ - baseline_A, ord='fro')
        out.append(f"Alpha = {a}: || A_u - A_global ||_F = {frob_norm:.4f}")

    # 3. Drift Stability Stress Test (False Positive Rate)
    out.append("\n--- Drift Stability Stress Test ---")
    # Identify anomaly windows and check if d1 spiked. 
    # df_drift has 'drift_accel_1' and we can join df for 'is_anomaly' (wait, df_drift should have is_anomaly)
    anomalies = df_drift[df_drift['is_anomaly'] == 1]
    
    if len(anomalies) > 0:
        spurious_spikes = anomalies[anomalies['drift_accel_1'] > 0.3]
        total_spikes = len(spurious_spikes)
        total_windows = len(df_drift)
        fp_rate = total_spikes / total_windows
        out.append(f"Anomalies Injected: {len(anomalies)}")
        out.append(f"Spurious Drift Spikes Detected: {total_spikes}")
        out.append(f"False Positive Drift Rate: {fp_rate*100:.2f}% (Target: < 10%)")
    else:
        out.append("No anomalies detected in dataset.")

    with open('docs/phase3_audit_report.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(out))
    
    print("Phase 3 Diagnostics complete. Check docs/phase3_audit_report.txt")

if __name__ == '__main__':
    run_phase3_audit()
