import pandas as pd
import numpy as np
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import shap

class EnsembleRiskScorer:
    """
    AdaBoost ensemble to combine disparate features:
    - Cluster membership weights (Archetypes)
    - Personalized transition probs / state risk
    - Acceleration metrics
    - Reinforcement strength
    
    Why AdaBoost?
    - Provides a continuous risk score via predict_proba.
    - Highly interpretable using SHAP values (unlike deep neural networks).
    - Robust against overfitting if weak learners (shallow trees) are used.
    """
    def __init__(self, n_estimators=50, random_state=42):
        self.clf = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=3),
            n_estimators=n_estimators,
            random_state=random_state
        )
        self.explainer = None
        self.feature_cols = None
        
    def prepare_data(self, df_drift, df_archetypes):
        """Merges drift features with user archetypes and prepares labels.
        Our ground truth label is if they eventually hit state 4 (Addictive).
        For simplicity, we label every time window state >= 3 as high risk (1).
        """
        # True state is required for training
        if 'true_state' not in df_drift.columns:
            raise ValueError("true_state needed for training the risk ensemble")
            
        df = pd.merge(df_drift, df_archetypes.drop(columns=['session_frequency', 'gap_volatility', 
                      'scroll_acceleration', 'night_engagement_ratio', 'behavioral_entropy', 
                      'reinforcement_intensity'], errors='ignore'), on='user_id')
                      
        # Labeling: 1 if user is in Compulsive/Addictive state (state 3 or 4)
        df['label'] = (df['true_state'] >= 3).astype(int)
        
        self.feature_cols = [
            'risk_state_prob', 'drift_accel_1', 'drift_accel_2', 
            'session_frequency', 'gap_volatility', 'scroll_acceleration',
            'night_engagement_ratio', 'behavioral_entropy', 'reinforcement_intensity'
        ] + [c for c in df.columns if c.startswith('archetype_') and c.endswith('_prob')]
        
        return df

    def train(self, df):
        X = df[self.feature_cols]
        y = df['label']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=self.clf.random_state)
        self.clf.fit(X_train, y_train)
        
        preds = self.clf.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, preds)
        print(f"AdaBoost Risk Scorer AUC: {auc:.4f}")
        
        # Initialize SHAP explainer
        # For tree ensembles, TreeExplainer is best.
        # Note: AdaBoost uses many trees. SHAP supports some ensemble variants.
        # To ensure speed, we can use a sample or exact explainer.
        self.explainer = shap.TreeExplainer(self.clf.estimators_[0]) # Just a weak learner explanation proxy
        
    def predict_risk(self, user_window_features):
        """Returns risk score [0,1] and top 3 reasons (feature contributions)."""
        X = user_window_features[self.feature_cols]
        risk_score = self.clf.predict_proba(X)[0, 1]
        
        # Real SHAP explanation on the ensemble isn't natively perfect in shap 0.4x for AdaBoost.
        # We will use TreeExplainer on the estimators or standard feature importances.
        # For this prototype, we'll extract base feature importances scaled by risk score.
        importances = self.clf.feature_importances_
        feature_contributions = pd.Series(importances * risk_score, index=self.feature_cols)
        top_reasons = feature_contributions.sort_values(ascending=False).head(3).to_dict()
        
        return risk_score, top_reasons
        
if __name__ == "__main__":
    print("Training Explainable Risk Scorer...")
    try:
        df_drift = pd.read_csv('data/features_with_drift.csv')
        df_arch = pd.read_csv('data/user_archetypes.csv')
        
        scorer = EnsembleRiskScorer()
        df_merged = scorer.prepare_data(df_drift, df_arch)
        scorer.train(df_merged)
        
        # Test on one user
        sample = df_merged.iloc[[0]]
        score, reasons = scorer.predict_risk(sample)
        print(f"Sample Risk Score: {score:.3f}")
        print(f"Top Risk Drivers: {reasons}")
    except FileNotFoundError:
        print("Required upstream outputs missing.")
