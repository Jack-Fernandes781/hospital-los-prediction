import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
import os
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 11

# Healthcare color palette
HC_BLUE = '#1565C0'
HC_TEAL = '#00838F'
HC_RED = '#C62828'
HC_GREEN = '#2E7D32'
HC_ORANGE = '#EF6C00'

viz_dir = 'visualizations'
if not os.path.exists(viz_dir):
    os.makedirs(viz_dir)

# Load engineered dataset
print("Loading engineered dataset...")
df = pd.read_csv('data/hospital_los_engineered.csv')
print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# ============================================================
# PREPARE FEATURES AND TARGET
# ============================================================
print("\n" + "="*60)
print("PREPARING FEATURES AND TARGET")
print("="*60)

target_col = 'stay_category_encoded'
exclude_cols = ['stay_days', 'stay_category_encoded']
feature_cols = [c for c in df.columns if c not in exclude_cols]

X = df[feature_cols].values
y = df[target_col].values

category_labels = ['Short', 'Standard', 'Extended', 'Long']

print(f"\nFeature matrix shape: {X.shape}")
print(f"Number of features: {len(feature_cols)}")
print(f"\nTarget distribution:")
for code, label in enumerate(category_labels):
    count = (y == code).sum()
    print(f"  {label} ({code}): {count:,} ({count/len(y)*100:.1f}%)")

# ============================================================
# TRAIN/TEST SPLIT
# ============================================================
print("\n" + "="*60)
print("TRAIN/TEST SPLIT")
print("="*60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training set: {X_train.shape[0]:,} samples")
print(f"Test set: {X_test.shape[0]:,} samples")

print(f"\nTraining class distribution:")
for code, label in enumerate(category_labels):
    count = (y_train == code).sum()
    print(f"  {label} ({code}): {count:,} ({count/len(y_train)*100:.1f}%)")

# Scale features for Logistic Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================================
# MODEL 1: RANDOM FOREST (PRIMARY)
# ============================================================
print("\n" + "="*60)
print("MODEL 1: RANDOM FOREST CLASSIFIER (PRIMARY)")
print("="*60)

rf = RandomForestClassifier(
    n_estimators=200, random_state=42, class_weight='balanced',
    max_depth=15, n_jobs=-1
)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)
print(f"\nRandom Forest Accuracy: {rf_accuracy:.4f} ({rf_accuracy*100:.1f}%)")
print(f"\nClassification Report:")
print(classification_report(y_test, rf_pred, target_names=category_labels))

# ============================================================
# MODEL 2: GRADIENT BOOSTING
# ============================================================
print("\n" + "="*60)
print("MODEL 2: GRADIENT BOOSTING CLASSIFIER")
print("="*60)

gbm = GradientBoostingClassifier(
    n_estimators=100, random_state=42, max_depth=4,
    learning_rate=0.1, subsample=0.5, max_features='sqrt'
)
gbm.fit(X_train, y_train)
gbm_pred = gbm.predict(X_test)

gbm_accuracy = accuracy_score(y_test, gbm_pred)
print(f"\nGradient Boosting Accuracy: {gbm_accuracy:.4f} ({gbm_accuracy*100:.1f}%)")
print(f"\nClassification Report:")
print(classification_report(y_test, gbm_pred, target_names=category_labels))

# ============================================================
# MODEL 3: LOGISTIC REGRESSION (BASELINE)
# ============================================================
print("\n" + "="*60)
print("MODEL 3: LOGISTIC REGRESSION (BASELINE)")
print("="*60)

lr = LogisticRegression(
    max_iter=1000, random_state=42, class_weight='balanced'
)
lr.fit(X_train_scaled, y_train)
lr_pred = lr.predict(X_test_scaled)

lr_accuracy = accuracy_score(y_test, lr_pred)
print(f"\nLogistic Regression Accuracy: {lr_accuracy:.4f} ({lr_accuracy*100:.1f}%)")
print(f"\nClassification Report:")
print(classification_report(y_test, lr_pred, target_names=category_labels))

# ============================================================
# SUPPLEMENTARY: RANDOM FOREST REGRESSOR
# ============================================================
print("\n" + "="*60)
print("SUPPLEMENTARY: RANDOM FOREST REGRESSOR")
print("="*60)

y_reg_train = df.loc[df.index.isin(pd.Series(range(len(df))).sample(frac=0.8, random_state=42).values), 'stay_days'].values
y_reg_test = df.loc[~df.index.isin(pd.Series(range(len(df))).sample(frac=0.8, random_state=42).values), 'stay_days'].values

# Use the same split indices
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    df[feature_cols].values, df['stay_days'].values,
    test_size=0.2, random_state=42
)

rf_reg = RandomForestRegressor(
    n_estimators=200, random_state=42, max_depth=15, n_jobs=-1
)
rf_reg.fit(X_train_reg, y_train_reg)
rf_reg_pred = rf_reg.predict(X_test_reg)

mae = mean_absolute_error(y_test_reg, rf_reg_pred)
rmse = np.sqrt(mean_squared_error(y_test_reg, rf_reg_pred))

print(f"\nRF Regressor - Predicting exact stay days:")
print(f"  MAE:  {mae:.2f} days")
print(f"  RMSE: {rmse:.2f} days")
print(f"  Note: Classification approach is preferred for hospital operations planning")

# ============================================================
# MODEL COMPARISON
# ============================================================
print("\n" + "="*60)
print("MODEL COMPARISON")
print("="*60)

print(f"\n  {'Model':<30} {'Accuracy':>10}")
print(f"  {'-'*42}")
print(f"  {'Random Forest':<30} {rf_accuracy:>9.1%}")
print(f"  {'Gradient Boosting':<30} {gbm_accuracy:>9.1%}")
print(f"  {'Logistic Regression':<30} {lr_accuracy:>9.1%}")

best_name = 'Random Forest'
best_acc = rf_accuracy
if gbm_accuracy > best_acc:
    best_name = 'Gradient Boosting'
    best_acc = gbm_accuracy

print(f"\n  Best model: {best_name} ({best_acc:.1%})")

# ============================================================
# CHART 14: CONFUSION MATRICES
# ============================================================
print("\n" + "="*60)
print("GENERATING VISUALIZATION: Confusion Matrices")
print("="*60)

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 7))

# Random Forest
cm_rf = confusion_matrix(y_test, rf_pred)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', xticklabels=category_labels,
            yticklabels=category_labels, ax=ax1, cbar_kws={'shrink': 0.8})
ax1.set_xlabel('Predicted', fontsize=12)
ax1.set_ylabel('Actual', fontsize=12)
ax1.set_title(f'Random Forest\nAccuracy: {rf_accuracy:.1%}', fontsize=14, fontweight='bold')

# Gradient Boosting
cm_gbm = confusion_matrix(y_test, gbm_pred)
sns.heatmap(cm_gbm, annot=True, fmt='d', cmap='Greens', xticklabels=category_labels,
            yticklabels=category_labels, ax=ax2, cbar_kws={'shrink': 0.8})
ax2.set_xlabel('Predicted', fontsize=12)
ax2.set_ylabel('Actual', fontsize=12)
ax2.set_title(f'Gradient Boosting\nAccuracy: {gbm_accuracy:.1%}', fontsize=14, fontweight='bold')

# Logistic Regression
cm_lr = confusion_matrix(y_test, lr_pred)
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Oranges', xticklabels=category_labels,
            yticklabels=category_labels, ax=ax3, cbar_kws={'shrink': 0.8})
ax3.set_xlabel('Predicted', fontsize=12)
ax3.set_ylabel('Actual', fontsize=12)
ax3.set_title(f'Logistic Regression\nAccuracy: {lr_accuracy:.1%}', fontsize=14, fontweight='bold')

plt.suptitle('Stay Category Prediction: Confusion Matrices', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{viz_dir}/14_confusion_matrices.png', dpi=300, bbox_inches='tight')
print(f"   Saved: {viz_dir}/14_confusion_matrices.png")
plt.close()

# ============================================================
# CHART 15: FEATURE IMPORTANCE
# ============================================================
print("\nGENERATING VISUALIZATION: Feature Importance")

fig, ax = plt.subplots(figsize=(12, 10))

feature_importance = pd.Series(rf.feature_importances_, index=feature_cols)
top_features = feature_importance.nlargest(20).sort_values(ascending=True)

bars = ax.barh(range(len(top_features)), top_features.values, color=HC_BLUE,
               edgecolor='black', linewidth=0.5)
ax.set_yticks(range(len(top_features)))
ax.set_yticklabels(top_features.index)

for bar in bars:
    width = bar.get_width()
    ax.text(width + 0.002, bar.get_y() + bar.get_height()/2, f'{width:.3f}',
            va='center', fontsize=9)

ax.set_xlabel('Feature Importance', fontsize=12)
ax.set_title('Random Forest: Top 20 Feature Importances', fontsize=16, fontweight='bold')
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{viz_dir}/15_feature_importance.png', dpi=300, bbox_inches='tight')
print(f"   Saved: {viz_dir}/15_feature_importance.png")
plt.close()

# ============================================================
# CHART 16: MODEL COMPARISON BAR CHART
# ============================================================
print("\nGENERATING VISUALIZATION: Model Comparison")

fig, ax = plt.subplots(figsize=(10, 7))

models = ['Random Forest', 'Gradient Boosting', 'Logistic Regression']
accuracies = [rf_accuracy, gbm_accuracy, lr_accuracy]
colors = [HC_BLUE, HC_GREEN, HC_ORANGE]

bars = ax.bar(models, [a * 100 for a in accuracies], color=colors,
              edgecolor='black', linewidth=0.5, width=0.6)

for bar, acc in zip(bars, accuracies):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, height + 0.3,
            f'{acc:.1%}', ha='center', va='bottom', fontsize=14, fontweight='bold')

ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_title('Model Comparison: Stay Category Prediction Accuracy', fontsize=16, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
ax.set_ylim(0, max(accuracies) * 100 + 10)

plt.tight_layout()
plt.savefig(f'{viz_dir}/16_model_comparison.png', dpi=300, bbox_inches='tight')
print(f"   Saved: {viz_dir}/16_model_comparison.png")
plt.close()

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "="*60)
print("ML MODEL SUMMARY")
print("="*60)

print(f"\n  Task: Predict hospital stay category (Short/Standard/Extended/Long)")
print(f"  Dataset: {len(df):,} patient records")
print(f"  Features: {len(feature_cols)} features")
print(f"  Train/Test: {len(X_train):,}/{len(X_test):,} (80/20 stratified split)")

print(f"\n  Classification Results:")
print(f"    Random Forest:       {rf_accuracy:.1%}")
print(f"    Gradient Boosting:   {gbm_accuracy:.1%}")
print(f"    Logistic Regression: {lr_accuracy:.1%}")

print(f"\n  Regression Results (RF Regressor):")
print(f"    MAE:  {mae:.2f} days")
print(f"    RMSE: {rmse:.2f} days")

print(f"\n  Best classifier: {best_name} ({best_acc:.1%})")

print(f"\n  Top 5 most important features:")
top5 = feature_importance.nlargest(5)
for i, (feat, imp) in enumerate(top5.items(), 1):
    print(f"    {i}. {feat}: {imp:.4f}")

print(f"\n  Charts generated:")
print(f"    14_confusion_matrices.png")
print(f"    15_feature_importance.png")
print(f"    16_model_comparison.png")

print("\n" + "="*60)
print("ML Modeling Complete!")
print("="*60)
