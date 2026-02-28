import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

class BehavioralDataGenerator:
    """
    Simulates digital behavioral data for N users over T time windows.
    Users transition through 4 hidden states with AR(1) inertia, overlapping distributions,
    user-level heterogenous parameter sampling, label noise, and anomaly bursts.
    """
    def __init__(self, n_users=300, t_windows=30, random_state=42):
        self.n_users = n_users
        self.t_windows = t_windows
        np.random.seed(random_state)
        random.seed(random_state)
        
        self.states = [1, 2, 3, 4]
        
        # 1. EMISSION SCALE RE-CALIBRATION
        # Compress means and expand variance to ensure 0.1 <= KL_per_dim <= 3.0 and D_ij approx 1.0 - 2.5
        self.emission_params = {
            1: {'freq_mean': 5.0,  'freq_std': 4.0, 'scroll_mean': 15.0, 'scroll_std': 10.0, 'night_prob': 0.15, 'notif_prob': 0.20, 'reel_loop_prob': 0.20},
            2: {'freq_mean': 9.0,  'freq_std': 4.5, 'scroll_mean': 22.0, 'scroll_std': 12.0, 'night_prob': 0.25, 'notif_prob': 0.35, 'reel_loop_prob': 0.35},
            3: {'freq_mean': 14.0, 'freq_std': 5.0, 'scroll_mean': 30.0, 'scroll_std': 14.0, 'night_prob': 0.40, 'notif_prob': 0.50, 'reel_loop_prob': 0.50},
            4: {'freq_mean': 20.0, 'freq_std': 6.0, 'scroll_mean': 40.0, 'scroll_std': 16.0, 'night_prob': 0.55, 'notif_prob': 0.65, 'reel_loop_prob': 0.65},
        }
        
        self.rho = 0.6
        
    def _generate_transition_matrix(self, profile_type):
        if profile_type == 'healthy':
            return np.array([
                [0.95, 0.05, 0.00, 0.00],
                [0.50, 0.45, 0.05, 0.00],
                [0.20, 0.30, 0.40, 0.10],
                [0.10, 0.20, 0.30, 0.40]
            ])
        elif profile_type == 'gradual_drift':
            return np.array([
                [0.85, 0.15, 0.00, 0.00],
                [0.10, 0.70, 0.20, 0.00],
                [0.05, 0.15, 0.60, 0.20],
                [0.01, 0.09, 0.20, 0.70]
            ])
        else: # rapid_drift
            return np.array([
                [0.50, 0.40, 0.10, 0.00],
                [0.05, 0.45, 0.40, 0.10],
                [0.01, 0.09, 0.50, 0.40],
                [0.00, 0.05, 0.15, 0.80]
            ])

    def _simulate_user_states(self, profile):
        A = self._generate_transition_matrix(profile)
        states = [1]
        for _ in range(self.t_windows - 1):
            curr_state = states[-1]
            next_state = np.random.choice(self.states, p=A[curr_state-1])
            states.append(next_state)
        return states

    def _generate_action_sequence(self, state_params, state_label, n_actions):
        base_actions = ['open', 'scroll_feed', 'like', 'comment', 'dm', 'close']
        sequence = ['open']
        is_reinforcement = np.random.rand() < state_params['reel_loop_prob']
        
        if is_reinforcement:
            loop_length = int(np.random.normal(2.5 * state_label, state_label))
            loop_length = max(2, loop_length)
            sequence.extend(['watch_reel'] * loop_length)
            rest_actions = max(0, n_actions - loop_length - 2)
        else:
            rest_actions = max(0, n_actions - 2)
            
        if rest_actions > 0:
            sequence.extend(np.random.choice(base_actions[1:-1], size=rest_actions))
        sequence.append('close')
        return sequence

    def generate_dataset(self):
        profiles = ['healthy'] * int(self.n_users * 0.5) + \
                   ['gradual_drift'] * int(self.n_users * 0.3) + \
                   ['rapid_drift'] * int(self.n_users * 0.2)
        np.random.shuffle(profiles)
        
        session_data = []
        user_states = []
        start_date = datetime(2025, 1, 1)
        
        for user_id, profile in enumerate(profiles):
            states = self._simulate_user_states(profile)
            user_states.append({
                'user_id': user_id,
                'profile_type': profile,
                'true_states': states
            })
            
            # STEP 2A: HETEROGENEITY INJECTION (User-Level Parameter Sampling)
            user_emission_params = {}
            for st in self.states:
                p = self.emission_params[st]
                user_emission_params[st] = {
                    'freq_mean': np.random.normal(p['freq_mean'], p['freq_std'] * 0.3),
                    'freq_std': p['freq_std'],
                    'scroll_mean': np.random.normal(p['scroll_mean'], p['scroll_std'] * 0.3),
                    'scroll_std': p['scroll_std'],
                    'night_prob': np.clip(np.random.normal(p['night_prob'], 0.1), 0, 1),
                    'notif_prob': np.clip(np.random.normal(p['notif_prob'], 0.1), 0, 1),
                    'reel_loop_prob': np.clip(np.random.normal(p['reel_loop_prob'], 0.1), 0, 1)
                }

            prev_freq = np.random.normal(user_emission_params[1]['freq_mean'], user_emission_params[1]['freq_std'])
            prev_scroll = np.random.normal(user_emission_params[1]['scroll_mean'], user_emission_params[1]['scroll_std'])
            
            for t_idx, true_state in enumerate(states):
                # STEP 2B: IMPERFECT LABEL NOISE (5% misbehavior)
                if np.random.rand() < 0.05:
                    behavioral_state = np.random.choice(self.states)
                else:
                    behavioral_state = true_state
                    
                params = user_emission_params[behavioral_state]
                window_date = start_date + timedelta(days=t_idx)
                
                epsilon_freq = np.random.normal(0, params['freq_std'] * 1.1)
                curr_freq = self.rho * prev_freq + (1 - self.rho) * params['freq_mean'] + epsilon_freq
                
                epsilon_scroll = np.random.normal(0, params['scroll_std'] * 1.1)
                curr_scroll = self.rho * prev_scroll + (1 - self.rho) * params['scroll_mean'] + epsilon_scroll
                
                # STEP 4: DRIFT STABILITY STRESS TEST (Anomalous Bursts 5% probability)
                is_anomaly = (np.random.rand() < 0.05)
                if is_anomaly:
                    curr_freq += np.random.normal(20, 5) # sudden massive spike
                    curr_scroll += np.random.normal(40, 15)
                    
                n_sessions = int(np.clip(curr_freq, 1, 100))
                
                prev_freq = curr_freq
                prev_scroll = curr_scroll
                
                for sid in range(n_sessions):
                    is_night = np.random.rand() < params['night_prob']
                    if is_night:
                        hour = np.random.choice([0, 1, 2, 3, 4, 22, 23])
                    else:
                        hour = np.random.choice(range(5, 22))
                    
                    minute = np.random.randint(0, 60)
                    timestamp = window_date.replace(hour=hour, minute=minute)
                    
                    triggered = np.random.rand() < params['notif_prob']
                    session_scroll_vel = np.clip(np.random.normal(curr_scroll, params['scroll_std'] * 0.5), 1, 150)
                    
                    n_actions = max(3, int(np.random.normal(4 * behavioral_state, 2)))
                    actions = self._generate_action_sequence(params, behavioral_state, n_actions)
                    duration = len(actions) * np.random.randint(5, 30)
                    
                    session_data.append({
                        'user_id': user_id,
                        'window_idx': t_idx,
                        'date': timestamp.date(),
                        'timestamp': timestamp,
                        'duration_sec': duration,
                        'is_night': int(is_night),
                        'triggered_by_notification': int(triggered),
                        'scroll_velocity': session_scroll_vel,
                        'action_sequence': ",".join(actions),
                        'true_state': true_state, # Ground truth label, even during anomalies
                        'is_anomaly': int(is_anomaly)
                    })
                    
        df_logs = pd.DataFrame(session_data)
        df_logs = df_logs.sort_values(by=['user_id', 'timestamp']).reset_index(drop=True)
        return df_logs, user_states

if __name__ == "__main__":
    import os
    print("Generating Phase 3 synthetic dataset...")
    generator = BehavioralDataGenerator(n_users=100, t_windows=30)
    df, states = generator.generate_dataset()
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/synthetic_logs.csv', index=False)
    print(f"Dataset generated with {len(df)} sessions. Saved to data/synthetic_logs.csv")
