import numpy as np
import pandas as pd
from hmmlearn import hmm
from scipy.stats import dirichlet

from sklearn.preprocessing import StandardScaler

class HierarchicalBayesianHMM:
    """
    Hierarchical Bayesian Hidden Markov Model for personalized drift detection.
    
    Mathematical Formulation:
    - Global Transition Matrix A representing population baseline.
    - User-Specific Transition Matrix A_u ~ Dirichlet(alpha + A), 
      where alpha is a prior pseudocount. As data for user 'u' arrives,
      A_u is updated (Posterior Inference).
    - Hidden States: 1 (Healthy), 2 (Reinforcement), 3 (Compulsive), 4 (Addictive).
    - Emission: Gaussian distributions over engineered features.
    
    Algorithms:
    - Soft max (Forward-Backward) for state probabilities P(Z_t|X).
    - Viterbi decoding for MAP state sequence.
    """
    def __init__(self, n_states=4, random_state=42):
        self.n_states = n_states
        self.random_state = random_state
        self.scaler = StandardScaler()
        # Set min_covar=0.5 to force broad Gaussian overlap and prevent KL explosion
        self.global_hmm = hmm.GaussianHMM(n_components=n_states, covariance_type="diag", 
                                         n_iter=100, random_state=random_state, min_covar=0.5)
        self.user_hmms = {} # Store personalized models
        
    def fit_global_prior(self, df_features, feature_cols):
        """Fits the global baseline HMM using all user data."""
        X_all = df_features[feature_cols].values
        X_all_scaled = self.scaler.fit_transform(X_all)
        
        # hmmlearn expects sequences. To be strictly correct, we should pass lengths.
        # But we can approximate global prior by fitting on all concatenated data 
        # (since windows are mostly contiguous).
        lengths = df_features.groupby('user_id').size().values
        self.global_hmm.fit(X_all_scaled, lengths)
        print("Global HMM transition matrix prior fitted:")
        print(np.round(self.global_hmm.transmat_, 3))
        
    def update_user_posterior(self, user_id, user_data, feature_cols, alpha_prior=50.0):
        """
        Updates the personalized HMM A_u for a specific user using Dirichlet updating.
        A_u ~ Dirichlet(alpha_prior * Global_A + Observed_Transitions)
        For simplicity, we constrain hmmlearn's transmat_ using the MAP estimate 
        of the Dirichlet posterior.
        """
        X_u = user_data[feature_cols].values
        X_u_scaled = self.scaler.transform(X_u)
        
        # Clone global HMM structure
        user_hmm = hmm.GaussianHMM(n_components=self.n_states, covariance_type="diag", 
                                  init_params="mc", params="mc", random_state=self.random_state, min_covar=0.5)
        user_hmm.startprob_ = self.global_hmm.startprob_.copy()
        
        # We need a custom EM step to use Dirichlet MAP, but we can approximate:
        # 1. Use global HMM to run Viterbi/Forward-Backward on User Data to get expected transitions.
        # 2. Add alpha_prior to expected transitions and normalize.
        _, state_sequence = self.global_hmm.decode(X_u_scaled)
        
        observed_transitions = np.zeros((self.n_states, self.n_states))
        for i in range(len(state_sequence) - 1):
            s_from = state_sequence[i]
            s_to = state_sequence[i+1]
            observed_transitions[s_from, s_to] += 1
            
        # MAP update with Dirichlet prior
        prior_counts = alpha_prior * self.global_hmm.transmat_
        posterior_counts = prior_counts + observed_transitions
        
        # Normalize to get new A_u
        A_u = posterior_counts / posterior_counts.sum(axis=1, keepdims=True)
        user_hmm.transmat_ = A_u
        
        # Improve emission params specifically for user via 1 iteration
        user_hmm.fit(X_u_scaled)
        self.user_hmms[user_id] = user_hmm
        
        return user_hmm
        
    def predict_state_probabilities(self, user_id, user_data, feature_cols):
        """Returns P(Z_t | X_u) for all days."""
        if user_id not in self.user_hmms:
            # Fallback to global if totally new user
            model = self.global_hmm
        else:
            model = self.user_hmms[user_id]
            
        X_u = user_data[feature_cols].values
        X_u_scaled = self.scaler.transform(X_u)
        probs = model.predict_proba(X_u_scaled) # Forward-Backward posteriors
        return probs

if __name__ == "__main__":
    print("Initializing Hierarchical Bayesian HMM...")
    import os
    if os.path.exists('data/features_final.csv'):
        df = pd.read_csv('data/features_final.csv')
        feature_cols = ['session_frequency', 'gap_volatility', 'scroll_acceleration', 
                        'night_engagement_ratio', 'behavioral_entropy', 'reinforcement_intensity']
        
        hmm_model = HierarchicalBayesianHMM()
        hmm_model.fit_global_prior(df, feature_cols)
        
        # Map user 0 as an example
        u_data = df[df['user_id'] == 0]
        u_hmm = hmm_model.update_user_posterior(0, u_data, feature_cols)
        probs = hmm_model.predict_state_probabilities(0, u_data, feature_cols)
        
        print("\nPredicted state probabilities for User 0 (last 5 windows):")
        print(np.round(probs[-5:], 3))
    else:
        print("data/features_final.csv not found yet. Run upstream pipeline first.")
