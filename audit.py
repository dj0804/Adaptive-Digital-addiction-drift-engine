import numpy as np
import pandas as pd
from src.hierarchical_hmm import HierarchicalBayesianHMM

def run_diagnostics():
    import warnings
    warnings.filterwarnings('ignore')
    
    out = []
    out.append("=== PHASE 1 DIAGNOSTICS ===")
    
    df = pd.read_csv('data/features_final.csv')
    feature_cols = ['session_frequency', 'gap_volatility', 'scroll_acceleration', 
                    'night_engagement_ratio', 'behavioral_entropy', 'reinforcement_intensity']
    
    hmm = HierarchicalBayesianHMM(n_states=4, random_state=42)
    hmm.fit_global_prior(df, feature_cols)
    
    out.append("\n--- KL Divergence of HMM Gaussian Emissions ---")
    means = hmm.global_hmm.means_
    covars = hmm.global_hmm.covars_  
    
    for i in range(4):
        for j in range(i+1, 4):
            mu_p = means[i]
            var_p = covars[i] + 1e-6
            mu_q = means[j]
            var_q = covars[j] + 1e-6
            kl = 0.5 * np.sum(np.log(var_q / var_p) + (var_p + (mu_p - mu_q)**2) / var_q - 1)
            out.append(f"KL(State {i} || State {j}): {kl:.2f}")

    out.append("\n--- EM Convergence (Global Prior) ---")
    out.append(f"Model Converged: {hmm.global_hmm.monitor_.converged}")
    out.append(f"History Length: {len(hmm.global_hmm.monitor_.history)}")
    if len(hmm.global_hmm.monitor_.history) > 0:
        history_list = list(hmm.global_hmm.monitor_.history)
        out.append(f"Final 3 LLs: {history_list[-3:]}")

    out.append("\n--- Dirichlet Matrices Sample (User 0) ---")
    out.append(f"Alpha Prior: 50.0")
    out.append("Global A:")
    out.append(str(np.round(hmm.global_hmm.transmat_, 3)))
    
    user_data = df[df['user_id'] == 0]
    u_hmm = hmm.update_user_posterior(0, user_data, feature_cols, alpha_prior=50.0)
    out.append("User 0 A_u:")
    out.append(str(np.round(u_hmm.transmat_, 3)))
    
    out.append("\n--- Drift Acceleration & Smoothness (User 0) ---")
    from src.drift_acceleration import DriftAccelerationMetric
    probs = hmm.predict_state_probabilities(0, user_data, feature_cols)
    metric = DriftAccelerationMetric()
    p_risk, d1, d2 = metric.compute_metrics(probs)
    
    # Smoothness S = 1/T sum(|P(t) - P(t-1)|)
    smoothness = np.mean(np.abs(np.diff(p_risk)))
    out.append(f"Smoothness Metric (S): {smoothness:.4f}")
    out.append("P_risk (First 10): " + str(np.round(p_risk[:10], 3)))
    out.append("Delta P_risk: " + str(np.round(d1[:10], 3)))

    with open('audit_results_post.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(out))

if __name__ == '__main__':
    run_diagnostics()
