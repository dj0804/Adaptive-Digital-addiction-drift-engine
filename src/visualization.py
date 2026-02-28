import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

class Visualizer:
    """
    Generates publication-ready visualizations:
    1. State probability trajectory graph
    2. Drift acceleration plot
    3. Risk score over time
    4. Reinforcement bundle heatmap
    """
    def __init__(self, out_dir='visuals'):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        # Set style for publication ready
        plt.style.use('seaborn-v0_8-whitegrid')
        
    def plot_trajectories(self, df_user, user_id):
        fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
        
        # 1. State probability trajectory
        ax = axes[0]
        # Assuming HMM output state probabilities were merged into df_user as state_0, state_1...
        # Here we just plot the 'risk_state_prob' for simplicity if full posteriors aren't available 
        # But we can also plot 'risk_state_prob'
        ax.plot(df_user['window_idx'], df_user['risk_state_prob'], label='P(Addictive State)', color='red', linewidth=2)
        ax.set_title(f'User {user_id} - Addictive State Probability Trajectory', fontsize=12)
        ax.set_ylabel('Probability')
        ax.legend()
        
        # 2. Drift acceleration
        ax = axes[1]
        ax.plot(df_user['window_idx'], df_user['drift_accel_1'], label='1st Order Acceleration', color='orange', linestyle='--')
        ax.axhline(0, color='black', linewidth=0.8)
        ax.set_title('Drift Acceleration \u0394P(t)', fontsize=12)
        ax.set_ylabel('Acceleration')
        ax.legend()
        
        # 3. Risk score over time
        # Assuming risk_score is calculated and present
        if 'risk_score' in df_user.columns:
            ax = axes[2]
            ax.plot(df_user['window_idx'], df_user['risk_score'], label='Ensemble Risk Score', color='purple', linewidth=2)
            ax.fill_between(df_user['window_idx'], 0.6, 1.0, color='red', alpha=0.1, label='Critical Risk Zone')
            ax.set_title('Ensemble Risk Score over Time', fontsize=12)
            ax.set_ylabel('Risk Score')
            ax.set_xlabel('Time Window (Days)')
            ax.legend()
            
        plt.tight_layout()
        plt.savefig(f"{self.out_dir}/user_{user_id}_trajectory.png", dpi=300)
        plt.close()
        
    def plot_reinforcement_heatmap(self, df):
        """Heatmap of reinforcement intensity over time for a sample of users."""
        sample_users = df['user_id'].unique()[:10]
        df_sample = df[df['user_id'].isin(sample_users)]
        
        pivot_df = df_sample.pivot(index='user_id', columns='window_idx', values='reinforcement_intensity')
        
        plt.figure(figsize=(12, 6))
        sns.heatmap(pivot_df, cmap='YlOrRd', linewidths=.5)
        plt.title('Reinforcement Bundle Intensity Heatmap (Sample Users)')
        plt.xlabel('Time Window')
        plt.ylabel('User ID')
        plt.tight_layout()
        plt.savefig(f"{self.out_dir}/reinforcement_heatmap.png", dpi=300)
        plt.close()

if __name__ == "__main__":
    print("Generating visualizations...")
    # Will be called from main.py after all data is merged
    pass
