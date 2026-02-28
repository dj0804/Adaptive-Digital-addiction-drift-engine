import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

class Evaluator:
    """
    Evaluates the ADDE system against baselines.
    Metrics: ROC-AUC, Precision, Recall, F1, Early Detection Gain.
    Baselines: Logistic Regression, Random Forest.
    """
    def __init__(self, df, feature_cols, target_col='label'):
        self.df = df
        self.feature_cols = feature_cols
        self.target_col = target_col
        
    def evaluate_cv(self, model, name="Model", n_splits=5):
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        auc_scores, prec_scores, rec_scores, f1_scores = [], [], [], []
        
        X = self.df[self.feature_cols].fillna(0)
        y = self.df[self.target_col]
        
        for train_idx, test_idx in kf.split(X):
            X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
            y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
            
            model.fit(X_tr, y_tr)
            preds = model.predict(X_te)
            probs = model.predict_proba(X_te)[:, 1] if hasattr(model, 'predict_proba') else preds
            
            auc_scores.append(roc_auc_score(y_te, probs))
            prec_scores.append(precision_score(y_te, preds, zero_division=0))
            rec_scores.append(recall_score(y_te, preds, zero_division=0))
            f1_scores.append(f1_score(y_te, preds, zero_division=0))
            
        print(f"--- {name} Performance (5-Fold CV) ---")
        print(f"ROC-AUC:   {np.mean(auc_scores):.4f} +/- {np.std(auc_scores):.4f}")
        print(f"Precision: {np.mean(prec_scores):.4f}")
        print(f"Recall:    {np.mean(rec_scores):.4f}")
        print(f"F1 Score:  {np.mean(f1_scores):.4f}\n")
        
        return np.mean(auc_scores)

    def benchmark(self):
        print("Starting Benchmarking against baselines...\n")
        
        from src.risk_scoring import EnsembleRiskScorer
        adde_model = EnsembleRiskScorer().clf
        
        baselines = {
            "ADDE Ensemble (AdaBoost)": adde_model,
            "Logistic Regression Baseline": LogisticRegression(max_iter=1000),
            "Random Forest Baseline": RandomForestClassifier(n_estimators=50, max_depth=3, random_state=42)
        }
        
        for name, clf in baselines.items():
            self.evaluate_cv(clf, name=name)

    def early_detection_gain(self, adde_predictions, true_labels, user_ids, thresholds=[0.5, 0.6, 0.7]):
        """
        Time-to-detection before ground-truth addictive state.
        T_true = min{t : true_state >= 3}
        T_pred = min{t : P_risk(t) > tau}
        Lead Time = T_true - T_pred
        """
        print("\n--- Early Detection Gain ---")
        
        # Combine into df for easy groupby
        df_eval = pd.DataFrame({
            'user_id': user_ids,
            'true_state': true_labels,
            'P_risk': adde_predictions
        })
        
        # We need to sort by time, assuming indices within user block are chronological
        # They should be since we didn't shuffle the temporal order inside users
        
        for tau in thresholds:
            lead_times = []
            for uid, group in df_eval.groupby('user_id'):
                group = group.reset_index(drop=True)
                
                # Find T_true
                true_hits = group.index[group['true_state'] >= 3].tolist()
                if not true_hits:
                    continue # User never drifted
                T_true = true_hits[0]
                
                # Find T_pred
                pred_hits = group.index[group['P_risk'] > tau].tolist()
                if not pred_hits:
                    continue # Model never caught it
                T_pred = pred_hits[0]
                
                lead = T_true - T_pred
                # We only care about valid early detections. If lead < 0, we were late.
                lead_times.append(lead)
                
            if len(lead_times) > 0:
                mean_lead = np.mean(lead_times)
                med_lead = np.median(lead_times)
                std_lead = np.std(lead_times)
                late_fraction = np.mean(np.array(lead_times) < 0)
                
                print(f"Threshold tau={tau}:")
                print(f"  Mean Lead Time:   {mean_lead:.2f} windows")
                print(f"  Median Lead Time: {med_lead:.2f} windows")
                print(f"  Std Dev:          {std_lead:.2f} windows")
                print(f"  Late Detections:  {late_fraction*100:.1f}%\n")
            else:
                print(f"Threshold tau={tau}: No valid detections.")

if __name__ == "__main__":
    pass
