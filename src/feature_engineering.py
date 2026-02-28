import pandas as pd
import numpy as np
from scipy.stats import entropy

class FeatureEngineer:
    """
    Transforms raw session logs into aggregated daily/window features.
    
    Features engineered:
    1. Session Frequency (F_t): Total sessions in window t.
    2. Gap Volatility (V_t): Variance of time between consecutive sessions. 
       Psych: Highly erratic usage lacking structure.
    3. Scroll Acceleration (A_t): Diff between max and min scroll velocity within the day.
       Psych: Escalating urgency and mindless consumption.
    4. Night Engagement Ratio (N_t): Proportion of sessions at night.
       Psych: Sleep displacement due to dependence.
    5. Behavioral Entropy (H_t): Shannon entropy of session start hours.
       Psych: Loss of natural circadian routine.
    6. Notification Trigger Ratio (T_t): Proportion of sessions starting from a notification.
    """
    def __init__(self, raw_data_path='data/synthetic_logs.csv'):
        self.raw_data_path = raw_data_path

    def load_data(self):
        df = pd.read_csv(self.raw_data_path)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df

    def _compute_gap_volatility(self, group):
        timestamps = group['timestamp'].dt.tz_localize(None) # ignore timezone issues if any
        if len(timestamps) < 2:
            return 0.0
        gaps = timestamps.diff().dt.total_seconds().dropna()
        if len(gaps) < 2:
            return 0.0
        return np.var(gaps)

    def _compute_entropy(self, group):
        hours = group['timestamp'].dt.hour
        value_counts = hours.value_counts(normalize=True)
        return entropy(value_counts)

    def _compute_scroll_accel(self, group):
        if len(group) < 2:
            return 0.0
        # simple difference between first half and second half mean velocities
        half = len(group) // 2
        v1 = group['scroll_velocity'].iloc[:half].mean()
        v2 = group['scroll_velocity'].iloc[half:].mean()
        return v2 - v1

    def engineer_features(self):
        df = self.load_data()
        
        features = []
        for (user_id, window_idx), group in df.groupby(['user_id', 'window_idx']):
            group = group.sort_values('timestamp')
            
            f_freq = len(group)
            f_gap_vol = self._compute_gap_volatility(group)
            f_scroll_accel = self._compute_scroll_accel(group)
            f_night = group['is_night'].mean()
            f_entropy = self._compute_entropy(group)
            f_notif = group['triggered_by_notification'].mean()
            f_true_state = group['true_state'].iloc[0] # assuming state applies to whole window
            
            # If the anomaly column exists, see if any session in this window was anomalous
            f_anomaly = group['is_anomaly'].max() if 'is_anomaly' in group.columns else 0
            
            # Extract itemsets for Association Rule Mining later
            # itemsets = list of action strings per session
            items = []
            for actions in group['action_sequence']:
                # split by comma
                items.extend(actions.split(','))
            
            # Simple item proportion as placeholder for bundle strength
            f_reel_prop = items.count('watch_reel') / max(len(items), 1)

            features.append({
                'user_id': user_id,
                'window_idx': window_idx,
                'session_frequency': f_freq,
                'gap_volatility': f_gap_vol,
                'scroll_acceleration': f_scroll_accel,
                'night_engagement_ratio': f_night,
                'behavioral_entropy': f_entropy,
                'notification_ratio': f_notif,
                'reel_proportion': f_reel_prop,
                'true_state': f_true_state,
                'is_anomaly': f_anomaly
            })
            
        df_features = pd.DataFrame(features)
        
        # Normalize features globally (e.g. gap_volatility can be huge)
        for col in ['gap_volatility', 'scroll_acceleration', 'session_frequency']:
            df_features[col] = (df_features[col] - df_features[col].mean()) / (df_features[col].std() + 1e-8)
            
        return df_features

if __name__ == "__main__":
    print("Engineering features from raw logs...")
    fe = FeatureEngineer()
    df_feat = fe.engineer_features()
    df_feat.to_csv('data/engineered_features.csv', index=False)
    print(f"Engineered {len(df_feat)} window-level records. Saved to data/engineered_features.csv")
