"""
Credit Scoring Model - Prediction Utility
This script allows you to make predictions on new customer data using the trained models.
"""

import pandas as pd
import pickle
import numpy as np
from pathlib import Path

class CreditScoringPredictor:
    def __init__(self, model_name='random_forest'):
        """
        Initialize the predictor with a trained model.
        
        Parameters:
        - model_name: 'logistic_regression', 'decision_tree', or 'random_forest'
        """
        self.model_name = model_name
        self.model_path = f'models/model_{model_name}.pkl'
        self.scaler_path = 'models/scaler.pkl'
        
        # Load model and scaler
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        if not Path(self.scaler_path).exists():
            raise FileNotFoundError(f"Scaler not found: {self.scaler_path}")
        
        with open(self.model_path, 'rb') as f:
            self.model = pickle.load(f)
        
        with open(self.scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
        
        print(f"✓ Loaded model: {model_name}")
    
    def predict(self, data):
        """
        Make predictions on new data.
        
        Parameters:
        - data: DataFrame with columns [Age, Income, Debt, CreditHistory_Years, PaymentHistory_Percent]
        
        Returns:
        - predictions: 1 (Good credit), 0 (Bad credit)
        - probabilities: Probability scores
        """
        # Scale the data
        data_scaled = self.scaler.transform(data)
        
        # Make predictions
        predictions = self.model.predict(data_scaled)
        probabilities = self.model.predict_proba(data_scaled)
        
        return predictions, probabilities
    
    def predict_single(self, age, income, debt, credit_history_years, payment_history_percent):
        """
        Make prediction for a single customer.
        """
        data = pd.DataFrame({
            'Age': [age],
            'Income': [income],
            'Debt': [debt],
            'CreditHistory_Years': [credit_history_years],
            'PaymentHistory_Percent': [payment_history_percent]
        })
        
        prediction, probability = self.predict(data)
        
        status = "✓ GOOD CREDIT" if prediction[0] == 1 else "✗ BAD CREDIT"
        confidence = max(probability[0]) * 100
        
        print(f"\n{'='*60}")
        print(f"  CUSTOMER CREDIT PREDICTION")
        print(f"{'='*60}")
        print(f"  Age: {age} years")
        print(f"  Income: ${income:,.2f}")
        print(f"  Debt: ${debt:,.2f}")
        print(f"  Credit History: {credit_history_years} years")
        print(f"  Payment History: {payment_history_percent}%")
        print(f"\n  Prediction: {status}")
        print(f"  Confidence: {confidence:.2f}%")
        print(f"{'='*60}\n")
        
        return prediction[0], confidence


# Example Usage
if __name__ == "__main__":
    # Initialize predictor with Random Forest (best model)
    predictor = CreditScoringPredictor(model_name='random_forest')
    
    print("\n" + "="*60)
    print("CREDIT SCORING - PREDICTION EXAMPLES")
    print("="*60)
    
    # Example 1: High income, low debt, good payment history
    print("\nExample 1: High earner with good credit habits")
    predictor.predict_single(
        age=35,
        income=85000,
        debt=15000,
        credit_history_years=10,
        payment_history_percent=95
    )
    
    # Example 2: Low income, high debt, poor payment history
    print("Example 2: Lower income with poor credit habits")
    predictor.predict_single(
        age=28,
        income=35000,
        debt=45000,
        credit_history_years=2,
        payment_history_percent=60
    )
    
    # Example 3: Batch prediction from DataFrame
    print("Example 3: Batch prediction for multiple customers")
    customers_df = pd.DataFrame({
        'Age': [45, 30, 55],
        'Income': [95000, 50000, 120000],
        'Debt': [20000, 35000, 10000],
        'CreditHistory_Years': [15, 3, 20],
        'PaymentHistory_Percent': [95, 75, 98]
    })
    
    print("\nCustomer Data:")
    print(customers_df)
    
    predictions, probabilities = predictor.predict(customers_df)
    
    print("\nPredictions:")
    for i, (pred, proba) in enumerate(zip(predictions, probabilities)):
        status = "GOOD" if pred == 1 else "BAD"
        confidence = max(proba) * 100
        print(f"  Customer {i+1}: {status} (Confidence: {confidence:.2f}%)")
