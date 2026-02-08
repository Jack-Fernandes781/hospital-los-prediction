import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ========================================
# HOSPITAL LOS: FEATURE ENGINEERING
# ========================================

# Load cleaned dataset
print("Loading cleaned hospital LOS dataset...")
df = pd.read_csv('data/hospital_los_cleaned.csv')
print(f"Original shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# ============================================================
# 1. ENCODE CATEGORICAL VARIABLES
# ============================================================
print("\n" + "="*60)
print("1. ENCODING CATEGORICAL VARIABLES")
print("="*60)

# --- Ordinal encoding for Age ---
age_order = {'0-10': 0, '11-20': 1, '21-30': 2, '31-40': 3, '41-50': 4,
             '51-60': 5, '61-70': 6, '71-80': 7, '81-90': 8, '91-100': 9}
df['age_encoded'] = df['age'].map(age_order)
print(f"\n  Age (ordinal): {age_order}")

# --- Ordinal encoding for Severity ---
severity_order = {'Minor': 0, 'Moderate': 1, 'Extreme': 2}
df['severity_encoded'] = df['severity_of_illness'].map(severity_order)
print(f"  Severity (ordinal): {severity_order}")

# --- One-hot encoding for Department ---
dept_dummies = pd.get_dummies(df['department'], prefix='dept')
df = pd.concat([df, dept_dummies], axis=1)
print(f"  Department (one-hot): {list(dept_dummies.columns)}")

# --- One-hot encoding for Ward Facility Code ---
ward_dummies = pd.get_dummies(df['ward_facility_code'], prefix='ward')
df = pd.concat([df, ward_dummies], axis=1)
print(f"  Ward (one-hot): {list(ward_dummies.columns)}")

# --- One-hot encoding for Admission Type ---
adm_dummies = pd.get_dummies(df['admission_type'], prefix='admission')
df = pd.concat([df, adm_dummies], axis=1)
print(f"  Admission Type (one-hot): {list(adm_dummies.columns)}")

# --- One-hot encoding for Gender ---
gender_dummies = pd.get_dummies(df['gender'], prefix='gender')
df = pd.concat([df, gender_dummies], axis=1)
print(f"  Gender (one-hot): {list(gender_dummies.columns)}")

# --- One-hot encoding for Health Conditions ---
health_dummies = pd.get_dummies(df['health_conditions'], prefix='health')
df = pd.concat([df, health_dummies], axis=1)
print(f"  Health Conditions (one-hot): {list(health_dummies.columns)}")

# --- Binary encoding for Insurance ---
df['insurance_binary'] = (df['insurance'] == 'Yes').astype(int)
print(f"  Insurance (binary): Yes=1, No=0")

# --- One-hot encoding for Doctor ---
doctor_dummies = pd.get_dummies(df['doctor_name'], prefix='doctor')
df = pd.concat([df, doctor_dummies], axis=1)
print(f"  Doctor (one-hot): {list(doctor_dummies.columns)}")

# ============================================================
# 2. CREATE ENGINEERED FEATURES
# ============================================================
print("\n" + "="*60)
print("2. CREATING ENGINEERED FEATURES")
print("="*60)

# Deposit per visitor
df['deposit_per_visitor'] = df['admission_deposit'] / (df['visitors_with_patient'] + 1)
print(f"\n  deposit_per_visitor:")
print(f"    Mean: {df['deposit_per_visitor'].mean():.2f}")
print(f"    Median: {df['deposit_per_visitor'].median():.2f}")

# Rooms per staff
df['rooms_per_staff'] = df['available_extra_rooms'] / (df['staff_available'] + 1)
print(f"\n  rooms_per_staff:")
print(f"    Mean: {df['rooms_per_staff'].mean():.2f}")
print(f"    Median: {df['rooms_per_staff'].median():.2f}")

# Is high severity (Extreme)
df['is_high_severity'] = (df['severity_of_illness'] == 'Extreme').astype(int)
print(f"\n  is_high_severity:")
print(f"    High severity patients: {df['is_high_severity'].sum():,} ({df['is_high_severity'].mean()*100:.1f}%)")

# Is emergency
df['is_emergency'] = (df['admission_type'] == 'Emergency').astype(int)
print(f"\n  is_emergency:")
print(f"    Emergency admissions: {df['is_emergency'].sum():,} ({df['is_emergency'].mean()*100:.1f}%)")

# Has chronic condition (anything other than 'None' and 'Other')
df['has_chronic_condition'] = (~df['health_conditions'].isin(['None', 'Other'])).astype(int)
print(f"\n  has_chronic_condition:")
print(f"    Chronic condition patients: {df['has_chronic_condition'].sum():,} ({df['has_chronic_condition'].mean()*100:.1f}%)")

# Deposit quartile
df['deposit_quartile'] = pd.qcut(df['admission_deposit'], q=4, labels=[0, 1, 2, 3]).astype(int)
print(f"\n  deposit_quartile:")
for q in range(4):
    count = (df['deposit_quartile'] == q).sum()
    subset = df[df['deposit_quartile'] == q]['admission_deposit']
    print(f"    Q{q}: {count:,} patients (${subset.min():,.0f} - ${subset.max():,.0f})")

# ============================================================
# 3. ENCODE TARGET VARIABLE
# ============================================================
print("\n" + "="*60)
print("3. ENCODING TARGET VARIABLE")
print("="*60)

stay_category_map = {'Short': 0, 'Standard': 1, 'Extended': 2, 'Long': 3}
df['stay_category_encoded'] = df['stay_category'].map(stay_category_map)
print(f"\n  Stay Category Encoding: {stay_category_map}")
for cat, code in stay_category_map.items():
    count = (df['stay_category_encoded'] == code).sum()
    print(f"    {cat} ({code}): {count:,} ({count/len(df)*100:.1f}%)")

# ============================================================
# 4. DROP UNNECESSARY COLUMNS
# ============================================================
print("\n" + "="*60)
print("4. DROPPING UNNECESSARY COLUMNS")
print("="*60)

drop_cols = ['patient_id', 'department', 'ward_facility_code', 'doctor_name',
             'age', 'gender', 'admission_type', 'severity_of_illness',
             'health_conditions', 'insurance', 'stay_category']

existing_drop = [c for c in drop_cols if c in df.columns]
df = df.drop(columns=existing_drop)
print(f"\n  Dropped columns: {existing_drop}")
print(f"  Remaining columns: {len(df.columns)}")

# ============================================================
# 5. SAVE ENGINEERED DATASET
# ============================================================
print("\n" + "="*60)
print("5. SAVING ENGINEERED DATASET")
print("="*60)

df.to_csv('data/hospital_los_engineered.csv', index=False)
print(f"\n  Saved: data/hospital_los_engineered.csv")
print(f"  Shape: {df.shape}")
print(f"  Columns: {list(df.columns)}")

# ------ FINAL SUMMARY ------
print("\n" + "="*60)
print("FEATURE ENGINEERING SUMMARY")
print("="*60)
print(f"\n  Total features: {len(df.columns) - 2}")  # minus stay_days and stay_category_encoded
print(f"  Engineered features: 6 (deposit_per_visitor, rooms_per_staff,")
print(f"    is_high_severity, is_emergency, has_chronic_condition, deposit_quartile)")
print(f"  Target: stay_category_encoded (4 classes)")
print(f"  Output: data/hospital_los_engineered.csv ({df.shape[0]:,} x {df.shape[1]})")

print("\n" + "="*60)
print("Feature engineering complete!")
print("="*60)
