# Task 1: Credit Scoring Model 💳

## Objective
Build a machine learning model to predict an individual's creditworthiness using financial data.

## What is Credit Scoring?
A credit score predicts how likely a person is to repay borrowed money. Banks and lenders use this to decide loan approval.

## Dataset Features
- **Age**: Customer's age
- **Income**: Annual income
- **Debt**: Total outstanding debt
- **CreditHistory**: Years of credit history
- **PaymentHistory**: Payment record (%)
- **CreditScore**: Target variable (Good/Bad credit)

## Models Used
1. **Logistic Regression** - Linear classification baseline
2. **Decision Tree** - Tree-based classifier
3. **Random Forest** - Ensemble method for better accuracy

## Evaluation Metrics
- **Accuracy**: Overall correctness
- **Precision**: True Positives / (True Positives + False Positives)
- **Recall**: True Positives / (True Positives + False Negatives)
- **F1-Score**: Harmonic mean of Precision & Recall
- **ROC-AUC**: Area under the Receiver Operating Characteristic curve

## Project Structure
```
task1_credit_scoring/
├── data/
│   └── credit_data.csv         # Sample dataset
├── models/
│   ├── model_lr.pkl            # Logistic Regression model
│   ├── model_dt.pkl            # Decision Tree model
│   └── model_rf.pkl            # Random Forest model
├── task1_credit_scoring.ipynb   # Main notebook
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Installation & Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Jupyter Notebook
```bash
jupyter notebook task1_credit_scoring.ipynb
```

## How to Use

### For Prediction
```python
# Load the trained model
import pickle

with open('models/model_rf.pkl', 'rb') as f:
    model = pickle.load(f)

# Make prediction
new_customer = [[35, 50000, 15000, 5, 90]]  # [age, income, debt, credit_history, payment_history]
prediction = model.predict(new_customer)
print("Credit Score:", prediction[0])
```

## Results Summary
The notebook generates:
- ✅ Data distribution plots
- ✅ Feature correlation heatmap
- ✅ Model comparison bar chart
- ✅ ROC-AUC curves for all models
- ✅ Classification reports

## Author
CodeAlpha ML Internship - Task 1

## References
- Scikit-learn Documentation: https://scikit-learn.org/
- Credit Scoring Guide: https://en.wikipedia.org/wiki/Credit_score
