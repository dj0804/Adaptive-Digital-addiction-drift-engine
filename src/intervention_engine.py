import pandas as pd

class InterventionEngine:
    """
    Recommends interventions based on risk score and specific probabilistic thresholds.
    No black-box logic: rules act on explicit derived probabilities.
    """
    def __init__(self, risk_threshold=0.6, accel_threshold=0.1):
        self.risk_threshold = risk_threshold
        self.accel_threshold = accel_threshold
        
    def recommend(self, risk_score, drift_accel_1, feature_dict):
        """
        Determines if an intervention is necessary, and if so, which one.
        """
        if risk_score < self.risk_threshold and drift_accel_1 < self.accel_threshold:
            return "No intervention needed. User is stable."
            
        interventions = []
        
        # High overall risk -> Session timeout
        if risk_score > 0.8:
            interventions.append("PRIORITY ALERT: Compulsive loop detected. Suggest hard Session Timeout.")
            
        # Rapid acceleration -> Velocity warning
        if drift_accel_1 > self.accel_threshold:
            interventions.append("DRIFT ALERT: Risk momentum increasing fast. Recommend Notification Dampening.")
            
        # Feature specific interventions
        if feature_dict.get('night_engagement_ratio', 0) > 0.3:
            interventions.append("BEHAVIORAL TARGET: High sleep displacement. Suggest Night-time Restriction/Wind-down mode.")
            
        if feature_dict.get('reinforcement_intensity', 0) > 0.4:
            interventions.append("BEHAVIORAL TARGET: High reinforcement loops (Reels/Shorts). Suggest disrupting UI feed flow.")
            
        return " | ".join(interventions)
        
if __name__ == "__main__":
    print("Testing Intervention Engine...")
    engine = InterventionEngine()
    features = {'night_engagement_ratio': 0.4, 'reinforcement_intensity': 0.5}
    rec = engine.recommend(0.85, 0.15, features)
    print("Recommendation:", rec)
