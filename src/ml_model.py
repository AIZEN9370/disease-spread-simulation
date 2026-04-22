import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

class InfectionPredictor:
    def __init__(self, use_rf=False):
        if use_rf:
            self.model = RandomForestClassifier(n_estimators=50, random_state=42)
        else:
            self.model = LogisticRegression(random_state=42)
        
        self.is_trained = False
        
    def synthesize_training_data(self):
        """
        Since we need a model to predict infection probability dynamically, 
        we synthesize a 'historical' dataset representing past pandemic transmission.
        """
        np.random.seed(42)
        n = 5000
        
        # Features
        age = np.random.normal(40, 15, n)
        age = np.clip(age, 5, 90)
        vax = np.random.choice([0, 1], n)
        mask = np.random.choice([0, 1], n)
        freq = np.random.uniform(0.1, 1.0, n)
        dist = np.random.uniform(0.5, 10.0, n)
        
        # Infection rules (High interaction, low dist, unvaxxed, no mask = high risk)
        # Vulnerable age > 60 adds slight risk multiplier.
        risk_score = (freq * 5.0) - (dist * 0.3) - (vax * 2.0) - (mask * 1.5) + (age > 60).astype(int) * 1.0
        
        # Convert to probability via sigmoid trick
        prob = 1 / (1 + np.exp(-risk_score))
        
        # Labeling historically infected based on calculated base physical prob
        infected = np.random.binomial(1, prob)
        
        X = pd.DataFrame({
            'age': age,
            'vaccinated': vax,
            'mask_usage': mask,
            'interaction_frequency': freq,
            'distance': dist
        })
        y = infected
        
        return X, y

    def train(self):
        X, y = self.synthesize_training_data()
        self.model.fit(X, y)
        self.is_trained = True
        
    def predict_probability(self, features_df):
        """
        features_df must contain ['age', 'vaccinated', 'mask_usage', 'interaction_frequency', 'distance']
        Returns array of probabilities (0-1).
        """
        if not self.is_trained:
            self.train()
            
        # [:, 1] gives probability of class 1 (infection)
        return self.model.predict_proba(features_df)[:, 1]
