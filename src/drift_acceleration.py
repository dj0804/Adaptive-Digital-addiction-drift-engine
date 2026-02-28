import numpy as np
import pandas as pd

class DriftAccelerationMetric:
    """
    Computes first-order and second-order acceleration of addictive state probabilities.
    
    Why acceleration over state probability?
    - P(Z=Compulsive) tells us current risk.
    - Delta P (Acceleration) tells us the momentum. A low probability but high acceleration 
      is a stronger EARLY warning signal of an incoming addictive loop.
    
    Definitions:
    - First-order: Delta P_u(t) = P_u(Addictive | t) - P_u(Addictive | t-1)
    - Second-order: Delta^2 P_u(t) = Delta P_u(t) - Delta P_u(t-1)
    """
    def __init__(self, target_states=[2, 3]): 
        # By default target addictive states (0-indexed). 
        # In HMM, states might be permuted, so we assume we mapped them properly.
        # Let's assume indices 2 and 3 correspond to "Compulsive" and "Addictive"
        self.target_states = target_states

    def compute_metrics(self, state_probs):
        """
        Calculates drift metrics given T x K state probability matrix.
        state_probs: numpy array of shape (T, K)
        Returns:
            first_order: numpy array of shape (T,)
            second_order: numpy array of shape (T,)
        """
        # Sum probability of being in the "high risk" states
        p_risk = np.sum(state_probs[:, self.target_states], axis=1)
        
        first_order = np.zeros_like(p_risk)
        second_order = np.zeros_like(p_risk)
        
        if len(p_risk) > 1:
            first_order[1:] = np.diff(p_risk)
        if len(p_risk) > 2:
            second_order[2:] = np.diff(first_order[1:])
            
        return p_risk, first_order, second_order

    def apply_to_population(self, df_features, hmm_model, feature_cols):
        """Iterates through all users to extract their acceleration metrics for downstream ML."""
        results = []
        for user_id, group in df_features.groupby('user_id'):
            # Ensure model has posterior for user
            hmm_model.update_user_posterior(user_id, group, feature_cols)
            probs = hmm_model.predict_state_probabilities(user_id, group, feature_cols)
            
            # Hack to identify which HMM hidden state index actually represents "Addictive"
            # We sort states by their mean 'session_frequency' (feature index 0) emission
            means = hmm_model.user_hmms[user_id].means_[:, 0]
            sorted_states = np.argsort(means)
            target_states = [sorted_states[-2], sorted_states[-1]] # Top 2 highest frequency states
            self.target_states = target_states
            
            p_risk, d1, d2 = self.compute_metrics(probs)
            
            # Map back to dataframe
            for i, (idx, row) in enumerate(group.iterrows()):
                results.append({
                    'user_id': user_id,
                    'window_idx': row['window_idx'],
                    'risk_state_prob': p_risk[i],
                    'drift_accel_1': d1[i],
                    'drift_accel_2': d2[i]
                })
                
        return pd.DataFrame(results)

if __name__ == "__main__":
    from src.hierarchical_hmm import HierarchicalBayesianHMM
    
    try:
        df = pd.read_csv('data/features_final.csv')
        feature_cols = ['session_frequency', 'gap_volatility', 'scroll_acceleration', 
                        'night_engagement_ratio', 'behavioral_entropy', 'reinforcement_intensity']
        
        hmm = HierarchicalBayesianHMM()
        hmm.fit_global_prior(df, feature_cols)
        
        drifter = DriftAccelerationMetric()
        df_drift = drifter.apply_to_population(df, hmm, feature_cols)
        
        df_final = pd.merge(df, df_drift, on=['user_id', 'window_idx'])
        df_final.to_csv('data/features_with_drift.csv', index=False)
        print(f"Computed drift acceleration for {len(df_final)} records. Saved to data/features_with_drift.csv")
    except FileNotFoundError:
        print("Required features not found. Ensure pipeline is run.")
