import pandas as pd
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

class ArchetypeClustering:
    """
    Gaussian Mixture Model (GMM) to cluster users into probabilistic behavioral archetypes.
    
    Why soft clustering (GMM) instead of hard clustering (K-Means)?
    - Human behavior is not strictly categorical. A user may exhibit overlapping traits
      (e.g., 70% 'Social Connector' and 30% 'Algorithmic Binge Walker').
    - GMM provides a probability distribution P(x) = sum(pi_k * N(x|mu_k, Sigma_k))
      over archetypes, which directly feeds into the Hierarchical Bayesian HMM prior.
    - We use the Expectation-Maximization (EM) algorithm to estimate the parameters.
    """
    def __init__(self, data_path='data/features_final.csv', n_components=4, random_state=42):
        self.data_path = data_path
        self.n_components = n_components
        self.random_state = random_state
        self.gmm = GaussianMixture(n_components=self.n_components, covariance_type='full', random_state=self.random_state)
        self.scaler = StandardScaler()
        
    def load_user_aggregated_data(self):
        df = pd.read_csv(self.data_path)
        # Aggregate features per user (mean over all their time windows)
        feature_cols = ['session_frequency', 'gap_volatility', 'scroll_acceleration', 
                        'night_engagement_ratio', 'behavioral_entropy', 'reinforcement_intensity']
        
        user_df = df.groupby('user_id')[feature_cols].mean().reset_index()
        return df, user_df, feature_cols
        
    def fit_predict(self):
        _, user_df, feature_cols = self.load_user_aggregated_data()
        
        X = user_df[feature_cols].values
        X_scaled = self.scaler.fit_transform(X)
        
        # Fit GMM via EM algorithm
        self.gmm.fit(X_scaled)
        
        # P(cluster | x)
        cluster_probs = self.gmm.predict_proba(X_scaled)
        
        # Add probabilities to dataframe
        for k in range(self.n_components):
            user_df[f'archetype_{k}_prob'] = cluster_probs[:, k]
            
        return user_df, self.gmm.means_, feature_cols

    def interpret_archetypes(self, user_df, centroids_scaled, feature_cols):
        centroids = self.scaler.inverse_transform(centroids_scaled)
        df_centroids = pd.DataFrame(centroids, columns=feature_cols)
        print("Archetype Centroids (Mean Feature Values):")
        print(df_centroids)
        
        # Basic heuristic interpretation based on reinforcement_intensity and frequency
        interpretations = {}
        for k in range(self.n_components):
            profile = "Moderate"
            reinf = df_centroids.loc[k, 'reinforcement_intensity']
            freq = df_centroids.loc[k, 'session_frequency']
            
            if reinf > user_df['reinforcement_intensity'].mean() and freq > user_df['session_frequency'].mean():
                profile = "High-Risk Addictive Binge"
            elif freq < user_df['session_frequency'].mean() and df_centroids.loc[k, 'gap_volatility'] > user_df['gap_volatility'].mean():
                profile = "Erratic / Boredom Scroller"
            elif reinf < user_df['reinforcement_intensity'].mean() and freq < user_df['session_frequency'].mean():
                profile = "Healthy Structured User"
                
            interpretations[k] = profile
            
        print("\nArchetype Interpretations:")
        for k, profile in interpretations.items():
            print(f"Archetype {k}: {profile}")
            
        return interpretations

if __name__ == "__main__":
    print("Fitting GMM Archetype Clustering...")
    clustering = ArchetypeClustering()
    user_df, means, cols = clustering.fit_predict()
    interpretations = clustering.interpret_archetypes(user_df, means, cols)
    user_df.to_csv('data/user_archetypes.csv', index=False)
    print("User archetype probabilities saved to data/user_archetypes.csv")
