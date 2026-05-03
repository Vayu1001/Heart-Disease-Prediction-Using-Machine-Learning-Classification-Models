# ============================================================
# Heart Disease Prediction Using Machine Learning
# Full Project Code (with Categorical Encoding)
# ============================================================

# pip install pandas numpy matplotlib seaborn scikit-learn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, roc_curve)

# ============================================================
# STEP 1: Load Dataset
# ============================================================

df = pd.read_csv(r"C:\Users\hp\Desktop\AI project\heart disease projects etails and code\heart (1).csv")
print("=" * 50)
print("STEP 1: Dataset Overview")
print("=" * 50)
print(f"Shape: {df.shape}")
print("\nFirst 5 rows:")
print(df.head())
print("\nData Types:")
print(df.dtypes)
print("\nMissing Values:")
print(df.isnull().sum())
print("\nBasic Statistics:")
print(df.describe())

# ============================================================
# STEP 2: Data Cleaning & Preprocessing
# ============================================================

print("\n" + "=" * 50)
print("STEP 2: Data Cleaning & Preprocessing")
print("=" * 50)

before = len(df)
df = df.drop_duplicates()
print(f"Removed {before - len(df)} duplicate rows. Remaining: {len(df)}")

print("\nTarget Distribution:")
print(df['target'].value_counts())
print("  0 = No Heart Disease | 1 = Heart Disease")

# ── Encode Categorical Variables (required by PDF) ──────────
# cp   (chest pain type) : 0,1,2,3 → one-hot encoded
# thal (thalassemia)     : 1,2,3   → one-hot encoded
print("\nBefore encoding – columns:", df.columns.tolist())
df = pd.get_dummies(df, columns=['cp', 'thal'], drop_first=True)
print("After encoding  – columns:", df.columns.tolist())
print(f"New shape: {df.shape}")
# ────────────────────────────────────────────────────────────

X = df.drop('target', axis=1)
y = df['target']

# Normalize / Scale numeric features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

# Train-Test Split (80/20, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size : {len(X_train)}")
print(f"Test  size : {len(X_test)}")
print(f"Total features after encoding: {X.shape[1]}")

# ============================================================
# STEP 3: Exploratory Data Analysis (EDA)
# ============================================================

print("\n" + "=" * 50)
print("STEP 3: EDA (saving plots)")
print("=" * 50)

# Plot 1: Target Distribution
plt.figure(figsize=(5, 4))
df['target'].value_counts().plot(kind='bar', color=['steelblue', 'tomato'], edgecolor='black')
plt.title('Target Distribution\n(0=No Disease, 1=Disease)')
plt.xlabel('Target'); plt.ylabel('Count'); plt.xticks(rotation=0)
plt.tight_layout(); plt.savefig('plot_01_target_distribution.png'); plt.close()
print("Saved: plot_01_target_distribution.png")

# Plot 2: Age Distribution by Target
plt.figure(figsize=(7, 4))
df[df['target']==0]['age'].plot(kind='hist', alpha=0.6, label='No Disease', color='steelblue', bins=20)
df[df['target']==1]['age'].plot(kind='hist', alpha=0.6, label='Disease',    color='tomato',    bins=20)
plt.title('Age Distribution by Target'); plt.xlabel('Age'); plt.legend()
plt.tight_layout(); plt.savefig('plot_02_age_distribution.png'); plt.close()
print("Saved: plot_02_age_distribution.png")

# Plot 3: Correlation Heatmap (after encoding)
plt.figure(figsize=(14, 10))
sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm',
            linewidths=0.5, annot_kws={"size": 7})
plt.title('Feature Correlation Heatmap (after encoding)')
plt.tight_layout(); plt.savefig('plot_03_correlation_heatmap.png'); plt.close()
print("Saved: plot_03_correlation_heatmap.png")

# Plot 4: Cholesterol vs Age coloured by Target
plt.figure(figsize=(7, 5))
colors = df['target'].map({0: 'steelblue', 1: 'tomato'})
plt.scatter(df['age'], df['chol'], c=colors, alpha=0.6, edgecolors='black', linewidths=0.3)
plt.title('Cholesterol vs Age (Blue=No Disease, Red=Disease)')
plt.xlabel('Age'); plt.ylabel('Cholesterol')
plt.tight_layout(); plt.savefig('plot_04_chol_vs_age.png'); plt.close()
print("Saved: plot_04_chol_vs_age.png")

# Plot 5: Sex vs Target
plt.figure(figsize=(5, 4))
sns.countplot(data=df, x='sex', hue='target', palette=['steelblue', 'tomato'])
plt.title('Sex vs Target (0=Female, 1=Male)'); plt.xlabel('Sex')
plt.legend(title='Target', labels=['No Disease', 'Disease'])
plt.tight_layout(); plt.savefig('plot_05_sex_vs_target.png'); plt.close()
print("Saved: plot_05_sex_vs_target.png")

# ============================================================
# STEP 4: Model Evaluation Helper
# ============================================================

results = {}

def evaluate_model(name, model, X_tr, X_te, y_tr, y_te):
    model.fit(X_tr, y_tr)
    y_pred  = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1]

    metrics = {
        'Accuracy' : round(accuracy_score(y_te, y_pred),  4),
        'Precision': round(precision_score(y_te, y_pred), 4),
        'Recall'   : round(recall_score(y_te, y_pred),    4),
        'F1-Score' : round(f1_score(y_te, y_pred),        4),
        'ROC-AUC'  : round(roc_auc_score(y_te, y_proba),  4),
    }
    results[name] = metrics

    print(f"\n{'─'*40}\nModel: {name}\n{'─'*40}")
    for k, v in metrics.items():
        print(f"  {k:<12}: {v}")
    print("\nClassification Report:")
    print(classification_report(y_te, y_pred, target_names=['No Disease', 'Disease']))

    # Confusion Matrix
    cm = confusion_matrix(y_te, y_pred)
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Disease', 'Disease'],
                yticklabels=['No Disease', 'Disease'])
    plt.title(f'Confusion Matrix – {name}')
    plt.ylabel('Actual'); plt.xlabel('Predicted')
    plt.tight_layout()
    fname = f"plot_cm_{name.replace(' ','_').replace('(','').replace(')','')}.png"
    plt.savefig(fname); plt.close()
    print(f"Confusion matrix saved: {fname}")

    return model, y_proba

# ============================================================
# STEP 5: Train All 4 Models
# ============================================================

print("\n" + "=" * 50)
print("STEP 5: Model Training & Evaluation")
print("=" * 50)

# Model 1: Logistic Regression
lr_model, lr_proba = evaluate_model(
    "Logistic Regression",
    LogisticRegression(max_iter=1000, random_state=42),
    X_train, X_test, y_train, y_test
)

# Model 2: Decision Tree + GridSearchCV
dt_params = {'max_depth': [3, 5, 7, None], 'min_samples_split': [2, 5, 10]}
dt_grid   = GridSearchCV(DecisionTreeClassifier(random_state=42),
                         dt_params, cv=5, scoring='accuracy')
dt_grid.fit(X_train, y_train)
print(f"\nBest Decision Tree params: {dt_grid.best_params_}")
dt_model, dt_proba = evaluate_model(
    "Decision Tree",
    DecisionTreeClassifier(**dt_grid.best_params_, random_state=42),
    X_train, X_test, y_train, y_test
)

# Model 3: Random Forest + GridSearchCV
rf_params = {'n_estimators': [50, 100], 'max_depth': [5, 10, None]}
rf_grid   = GridSearchCV(RandomForestClassifier(random_state=42),
                         rf_params, cv=5, scoring='accuracy')
rf_grid.fit(X_train, y_train)
print(f"\nBest Random Forest params: {rf_grid.best_params_}")
rf_model, rf_proba = evaluate_model(
    "Random Forest",
    RandomForestClassifier(**rf_grid.best_params_, random_state=42),
    X_train, X_test, y_train, y_test
)

# Model 4: Neural Network (Feedforward MLP)
nn_model, nn_proba = evaluate_model(
    "Neural Network MLP",
    MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu',
                  max_iter=500, random_state=42),
    X_train, X_test, y_train, y_test
)

# ============================================================
# STEP 6: Model Comparison
# ============================================================

print("\n" + "=" * 50)
print("STEP 6: Model Comparison")
print("=" * 50)

results_df = pd.DataFrame(results).T
print(results_df.to_string())

results_df.plot(kind='bar', figsize=(11, 5), edgecolor='black', colormap='Set2')
plt.title('Model Comparison – All Metrics')
plt.ylabel('Score'); plt.ylim(0.5, 1.05); plt.xticks(rotation=15)
plt.legend(loc='lower right')
plt.tight_layout(); plt.savefig('plot_06_model_comparison.png'); plt.close()
print("Saved: plot_06_model_comparison.png")

best_model_name = results_df['Accuracy'].idxmax()
print(f"\n✅ Best Model by Accuracy: {best_model_name} "
      f"({results_df.loc[best_model_name,'Accuracy']*100:.2f}%)")

# ============================================================
# STEP 7: ROC Curves (all 4 models)
# ============================================================

plt.figure(figsize=(7, 5))
for name, proba in [("Logistic Regression", lr_proba),
                    ("Decision Tree",       dt_proba),
                    ("Random Forest",       rf_proba),
                    ("Neural Network MLP",  nn_proba)]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC={results[name]['ROC-AUC']})")

plt.plot([0,1],[0,1],'k--', label='Random Classifier')
plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
plt.title('ROC Curves – All Models'); plt.legend(loc='lower right')
plt.tight_layout(); plt.savefig('plot_07_roc_curves.png'); plt.close()
print("Saved: plot_07_roc_curves.png")

# ============================================================
# STEP 8: Feature Importance (Random Forest)
# ============================================================

print("\n" + "=" * 50)
print("STEP 8: Feature Importance")
print("=" * 50)

rf_model.fit(X_train, y_train)
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=False)

plt.figure(figsize=(10, 5))
importances.plot(kind='bar', color='steelblue', edgecolor='black')
plt.title('Feature Importance – Random Forest\n(includes one-hot encoded cp & thal)')
plt.ylabel('Importance Score')
plt.tight_layout(); plt.savefig('plot_08_feature_importance.png'); plt.close()
print("Saved: plot_08_feature_importance.png")
print("\nTop 5 Most Important Features:")
print(importances.head(5).to_string())

# ============================================================
# STEP 9: 5-Fold Cross-Validation
# ============================================================

print("\n" + "=" * 50)
print("STEP 9: 5-Fold Cross-Validation (Random Forest)")
print("=" * 50)

cv_scores = cross_val_score(rf_model, X_scaled, y, cv=5, scoring='accuracy')
print(f"CV Scores : {cv_scores.round(4)}")
print(f"Mean      : {cv_scores.mean():.4f}")
print(f"Std Dev   : {cv_scores.std():.4f}")

# ============================================================
# STEP 10: Predict on a New Patient Sample
# ============================================================

print("\n" + "=" * 50)
print("STEP 10: Sample Prediction")
print("=" * 50)

# Build a blank row with all encoded columns
new_patient = pd.DataFrame(data=[[0]*len(X.columns)], columns=X.columns)

# Fill non-encoded features
new_patient['age']      = 52
new_patient['sex']      = 1
new_patient['trestbps'] = 125
new_patient['chol']     = 212
new_patient['fbs']      = 0
new_patient['restecg']  = 1
new_patient['thalach']  = 168
new_patient['exang']    = 0
new_patient['oldpeak']  = 1.0
new_patient['slope']    = 2
new_patient['ca']       = 2

# Set one-hot columns for cp=0 and thal=3
# cp=0 is the reference category → all cp_* stay 0
# thal=3 → set thal_3 = 1
if 'thal_3' in new_patient.columns:
    new_patient['thal_3'] = 1

sample_scaled = scaler.transform(new_patient)
pred  = rf_model.predict(sample_scaled)[0]
proba = rf_model.predict_proba(sample_scaled)[0][1]

print(f"Prediction : {'Heart Disease Detected' if pred == 1 else 'No Heart Disease'}")
print(f"Probability: {proba*100:.1f}% chance of heart disease")

print("\n" + "=" * 50)
print("Project Complete! All plots saved as PNG files.")
print("=" * 50)
print("\nFiles generated:")
for f in [
    "plot_01_target_distribution.png",
    "plot_02_age_distribution.png",
    "plot_03_correlation_heatmap.png",
    "plot_04_chol_vs_age.png",
    "plot_05_sex_vs_target.png",
    "plot_06_model_comparison.png",
    "plot_07_roc_curves.png",
    "plot_08_feature_importance.png",
    "plot_cm_Logistic_Regression.png",
    "plot_cm_Decision_Tree.png",
    "plot_cm_Random_Forest.png",
    "plot_cm_Neural_Network_MLP.png",
]:
    print(f"  {f}")
