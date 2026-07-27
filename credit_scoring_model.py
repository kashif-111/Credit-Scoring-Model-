"""
Task 1: Credit Scoring Model
CodeAlpha ML Internship

This script predicts creditworthiness using machine learning algorithms.
Models: Logistic Regression, Decision Tree, Random Forest
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix, 
                             classification_report, roc_curve, auc)
import pickle
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("=" * 80)
print("CREDIT SCORING MODEL - CODEALPHA ML INTERNSHIP")
print("=" * 80)

# ============================================================================
# STEP 1: GENERATE SYNTHETIC DATASET
# ============================================================================
print("\n[STEP 1] Generating Credit Dataset...")

np.random.seed(42)
n_samples = 1000

# Generate realistic financial data
data = {
    'Age': np.random.randint(22, 70, n_samples),
    'Income': np.random.randint(20000, 200000, n_samples),
    'Debt': np.random.randint(0, 100000, n_samples),
    'CreditHistory_Years': np.random.randint(0, 40, n_samples),
    'PaymentHistory_Percent': np.random.randint(50, 101, n_samples),
}

# Create target variable based on business logic
df = pd.DataFrame(data)

# Credit Score Logic: 1 = Good, 0 = Bad
df['CreditScore'] = (
    (df['Income'] > 50000).astype(int) * 0.3 +
    (df['Debt'] < 50000).astype(int) * 0.3 +
    (df['PaymentHistory_Percent'] > 80).astype(int) * 0.2 +
    (df['CreditHistory_Years'] > 5).astype(int) * 0.2
) > 0.5

df['CreditScore'] = df['CreditScore'].astype(int)

# Add some noise
noise_idx = np.random.choice(df.index, size=100, replace=False)
df.loc[noise_idx, 'CreditScore'] = 1 - df.loc[noise_idx, 'CreditScore']

print(f"Dataset Shape: {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nDataset Info:\n{df.info()}")
print(f"\nStatistical Summary:\n{df.describe()}")

# ============================================================================
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================
print("\n[STEP 2] Exploratory Data Analysis...")

# Check class distribution
print(f"\nClass Distribution:")
print(df['CreditScore'].value_counts())
print(f"\nPercentage:")
print(df['CreditScore'].value_counts(normalize=True) * 100)

# Visualize class distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Class distribution
df['CreditScore'].value_counts().plot(kind='bar', ax=axes[0], color=['#FF6B6B', '#4ECDC4'])
axes[0].set_title('Credit Score Distribution', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Credit Score (0=Bad, 1=Good)')
axes[0].set_ylabel('Count')

# Pie chart
df['CreditScore'].value_counts().plot(kind='pie', ax=axes[1], autopct='%1.1f%%', 
                                       colors=['#FF6B6B', '#4ECDC4'])
axes[1].set_title('Credit Score Proportion', fontsize=14, fontweight='bold')
axes[1].set_ylabel('')

plt.tight_layout()
plt.savefig('data/class_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Saved: data/class_distribution.png")
plt.close()

# Correlation Analysis
plt.figure(figsize=(10, 6))
correlation_matrix = df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            fmt='.2f', square=True, linewidths=1)
plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('data/correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Saved: data/correlation_heatmap.png")
plt.close()

# Feature distributions by class
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.ravel()

features = df.columns[:-1]  # All except target
for idx, feature in enumerate(features):
    df[df['CreditScore'] == 0][feature].hist(bins=30, alpha=0.6, label='Bad (0)', ax=axes[idx], color='#FF6B6B')
    df[df['CreditScore'] == 1][feature].hist(bins=30, alpha=0.6, label='Good (1)', ax=axes[idx], color='#4ECDC4')
    axes[idx].set_title(f'{feature} Distribution', fontweight='bold')
    axes[idx].set_xlabel(feature)
    axes[idx].set_ylabel('Frequency')
    axes[idx].legend()

plt.tight_layout()
plt.savefig('data/feature_distributions.png', dpi=300, bbox_inches='tight')
print("✓ Saved: data/feature_distributions.png")
plt.close()

# ============================================================================
# STEP 3: DATA PREPROCESSING & FEATURE ENGINEERING
# ============================================================================
print("\n[STEP 3] Data Preprocessing & Feature Engineering...")

# Separate features and target
X = df.drop('CreditScore', axis=1)
y = df['CreditScore']

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Check for missing values
print(f"\nMissing values:\n{X.isnull().sum()}")

# Feature Scaling (Important for Logistic Regression)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

print(f"\nScaled Features (first 5 rows):\n{X_scaled.head()}")

# ============================================================================
# STEP 4: TRAIN-TEST SPLIT
# ============================================================================
print("\n[STEP 4] Splitting Data (80% Train, 20% Test)...")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")
print(f"Train set - Good: {y_train.sum()}, Bad: {len(y_train) - y_train.sum()}")
print(f"Test set - Good: {y_test.sum()}, Bad: {len(y_test) - y_test.sum()}")

# ============================================================================
# STEP 5: MODEL TRAINING
# ============================================================================
print("\n[STEP 5] Training Models...")

models = {}

# 1. Logistic Regression
print("\n  → Training Logistic Regression...")
lr = LogisticRegression(random_state=42, max_iter=1000)
lr.fit(X_train, y_train)
models['Logistic Regression'] = lr
print("     ✓ Logistic Regression trained")

# 2. Decision Tree
print("  → Training Decision Tree...")
dt = DecisionTreeClassifier(random_state=42, max_depth=10)
dt.fit(X_train, y_train)
models['Decision Tree'] = dt
print("     ✓ Decision Tree trained")

# 3. Random Forest
print("  → Training Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10, n_jobs=-1)
rf.fit(X_train, y_train)
models['Random Forest'] = rf
print("     ✓ Random Forest trained")

# ============================================================================
# STEP 6: MODEL EVALUATION
# ============================================================================
print("\n[STEP 6] Model Evaluation...")

results = {}

for model_name, model in models.items():
    print(f"\n{'='*60}")
    print(f"  {model_name.upper()}")
    print(f"{'='*60}")
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    # Store results
    results[model_name] = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'ROC-AUC': roc_auc,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }
    
    print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  ROC-AUC:   {roc_auc:.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\n  Confusion Matrix:")
    print(f"    True Negatives:  {cm[0, 0]}")
    print(f"    False Positives: {cm[0, 1]}")
    print(f"    False Negatives: {cm[1, 0]}")
    print(f"    True Positives:  {cm[1, 1]}")
    
    # Classification Report
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Bad (0)', 'Good (1)']))

# ============================================================================
# STEP 7: MODEL COMPARISON
# ============================================================================
print("\n[STEP 7] Model Comparison...")

comparison_df = pd.DataFrame(results).T
comparison_df = comparison_df[['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']]
print(f"\n{comparison_df}")

# Visualize comparison
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Bar plot for metrics
comparison_df.plot(kind='bar', ax=axes[0], color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8'])
axes[0].set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Score')
axes[0].set_xlabel('Model')
axes[0].legend(loc='lower right')
axes[0].set_ylim([0.7, 1.0])
axes[0].grid(axis='y', alpha=0.3)
plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=45, ha='right')

# ROC Curve
for model_name, model in models.items():
    y_pred_proba = results[model_name]['y_pred_proba']
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = results[model_name]['ROC-AUC']
    axes[1].plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.4f})', linewidth=2)

axes[1].plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].set_title('ROC Curves - All Models', fontsize=14, fontweight='bold')
axes[1].legend(loc='lower right')
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('data/model_comparison.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: data/model_comparison.png")
plt.close()

# ============================================================================
# STEP 8: SAVE MODELS
# ============================================================================
print("\n[STEP 8] Saving Models...")

for model_name, model in models.items():
    filename = f"models/model_{model_name.lower().replace(' ', '_')}.pkl"
    with open(filename, 'wb') as f:
        pickle.dump(model, f)
    print(f"  ✓ Saved: {filename}")

# Save scaler
with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("  ✓ Saved: models/scaler.pkl")

# ============================================================================
# STEP 9: EXAMPLE PREDICTIONS
# ============================================================================
print("\n[STEP 9] Example Predictions on New Data...")

# Sample new customers
sample_data = pd.DataFrame({
    'Age': [35, 50, 25],
    'Income': [80000, 45000, 120000],
    'Debt': [20000, 30000, 5000],
    'CreditHistory_Years': [8, 3, 15],
    'PaymentHistory_Percent': [95, 70, 98]
})

print(f"\nNew Customers (Raw Data):")
print(sample_data)

# Scale the data
sample_scaled = scaler.transform(sample_data)

# Make predictions
print(f"\n{'='*60}")
print("  PREDICTIONS")
print(f"{'='*60}")

for idx, model_name in enumerate(['Logistic Regression', 'Decision Tree', 'Random Forest']):
    model = models[model_name]
    predictions = model.predict(sample_scaled)
    probabilities = model.predict_proba(sample_scaled)
    
    print(f"\n  {model_name}:")
    for i, (pred, proba) in enumerate(zip(predictions, probabilities)):
        credit_status = "✓ GOOD" if pred == 1 else "✗ BAD"
        print(f"    Customer {i+1}: {credit_status} (Confidence: {max(proba)*100:.2f}%)")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*80)
print("SUMMARY")
print("="*80)

best_model_name = comparison_df['ROC-AUC'].idxmax()
best_roc_auc = comparison_df['ROC-AUC'].max()

print(f"\n✓ Best Model: {best_model_name}")
print(f"✓ Best ROC-AUC Score: {best_roc_auc:.4f}")
print(f"✓ Total Models Trained: {len(models)}")
print(f"✓ Total Samples: {len(df)}")
print(f"✓ Training Set: {len(X_train)} samples")
print(f"✓ Testing Set: {len(X_test)} samples")

print("\n✓ All models saved in 'models/' folder")
print("✓ All visualizations saved in 'data/' folder")
print("\n" + "="*80)
print("TASK 1 COMPLETED SUCCESSFULLY!")
print("="*80)
