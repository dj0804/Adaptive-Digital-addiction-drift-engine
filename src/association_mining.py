import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules
import numpy as np

class AssociationMiner:
    """
    Applies FP-Growth to extract frequent behavioral itemsets from session logs.
    
    Why FP-Growth over Apriori?
    - FP-Growth uses a compact FP-Tree data structure and a divide-and-conquer strategy.
    - It avoids the costly candidate generation step of Apriori, which requires multiple 
      database scans and produces huge numbers of candidate sets, especially in dense 
      datasets like behavioral logs where actions repeat frequently (e.g., watch_reel loops).
    - It requires only two passes over the dataset.
    
    Output:
    Converts reinforcement loop intensity (lift of certain rules) into user-level numeric features.
    """
    def __init__(self, raw_data_path='data/synthetic_logs.csv', min_support=0.05):
        self.raw_data_path = raw_data_path
        self.min_support = min_support
        
    def load_transactions(self):
        df = pd.read_csv(self.raw_data_path)
        # Each session's action sequence is a transaction
        transactions = []
        user_window_mapping = []
        
        for idx, row in df.iterrows():
            actions = row['action_sequence'].split(',')
            transactions.append(actions)
            user_window_mapping.append((row['user_id'], row['window_idx']))
            
        return transactions, user_window_mapping
        
    def mine_rules(self):
        transactions, mapping = self.load_transactions()
        
        te = TransactionEncoder()
        te_ary = te.fit(transactions).transform(transactions)
        df_trans = pd.DataFrame(te_ary, columns=te.columns_)
        
        # Mine frequent itemsets using FP-Growth
        frequent_itemsets = fpgrowth(df_trans, min_support=self.min_support, use_colnames=True)
        
        if len(frequent_itemsets) == 0:
            print("No frequent itemsets found. Lower min_support.")
            return None
            
        # Generate association rules
        rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.5)
        
        # We are specifically interested in reinforcement loops: 
        # rules where 'watch_reel' -> 'watch_reel', but since a transaction is an unordered set
        # in standard frequent itemset mining, we can't capture order directly.
        # Wait, if a transaction is a set, multiple 'watch_reel's are treated as one item.
        # To fix this, let's treat the transaction as bi-grams of actions.
        return rules

    def extract_reinforcement_features(self):
        """
        Creates a new numerical feature measuring the intensity of reinforcement loops.
        We will formulate transactions as sequential bigrams (action_t -> action_t+1)
        in a session to capture loops like (watch_reel -> watch_reel).
        """
        df = pd.read_csv(self.raw_data_path)
        
        user_window_scores = []
        for (user_id, window_idx), group in df.groupby(['user_id', 'window_idx']):
            loop_count = 0
            total_bigrams = 0
            
            for seq in group['action_sequence']:
                actions = seq.split(',')
                for i in range(len(actions) - 1):
                    total_bigrams += 1
                    if actions[i] == 'watch_reel' and actions[i+1] == 'watch_reel':
                        loop_count += 1
                        
            # Reinforcement loop intensity
            intensity = loop_count / max(total_bigrams, 1)
            user_window_scores.append({
                'user_id': user_id,
                'window_idx': window_idx,
                'reinforcement_intensity': intensity
            })
            
        return pd.DataFrame(user_window_scores)
        
if __name__ == "__main__":
    print("Mining association rules and extracting reinforcement features...")
    miner = AssociationMiner()
    rules = miner.mine_rules()
    if rules is not None:
        print(f"Mined {len(rules)} association rules globally.")
        print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head())
        
    df_reinf = miner.extract_reinforcement_features()
    
    # Merge with engineered features
    df_features = pd.read_csv('data/engineered_features.csv')
    df_merged = pd.merge(df_features, df_reinf, on=['user_id', 'window_idx'])
    df_merged.to_csv('data/features_final.csv', index=False)
    print("Merged reinforcement intensity. Output saved to data/features_final.csv")
