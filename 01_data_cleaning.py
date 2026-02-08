import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ========================================
# HOSPITAL LOS PREDICTION: DATA CLEANING
# ========================================

# ------ LOAD RAW DATASET ------
print("Loading hospital LOS dataset...")
df = pd.read_csv('data/hospital_los_raw.csv')
print(f"Original shape: {df.shape}")
print(f"Total records: {len(df):,}")

print(f"\nOriginal columns: {list(df.columns)}")
print(f"\nData types:")
print(df.dtypes)

# ------ RENAME COLUMNS TO SNAKE_CASE ------
print("\n" + "="*60)
print("RENAMING COLUMNS TO SNAKE_CASE")
print("="*60)

df = df.rename(columns={
    'Available Extra Rooms in Hospital': 'available_extra_rooms',
    'Department': 'department',
    'Ward_Facility_Code': 'ward_facility_code',
    'doctor_name': 'doctor_name',
    'staff_available': 'staff_available',
    'patientid': 'patient_id',
    'Age': 'age',
    'gender': 'gender',
    'Type of Admission': 'admission_type',
    'Severity of Illness': 'severity_of_illness',
    'health_conditions': 'health_conditions',
    'Visitors with Patient': 'visitors_with_patient',
    'Insurance': 'insurance',
    'Admission_Deposit': 'admission_deposit',
    'Stay (in days)': 'stay_days'
})

print(f"\nRenamed columns: {list(df.columns)}")

# ------ CHECK MISSING VALUES ------
print("\n" + "="*60)
print("MISSING VALUES CHECK")
print("="*60)

missing = df.isnull().sum()
print(f"\nMissing values per column:")
for col in df.columns:
    count = missing[col]
    pct = count / len(df) * 100
    print(f"  {col:.<35} {count:>6} ({pct:.2f}%)")

total_missing = missing.sum()
print(f"\nTotal missing values: {total_missing}")

# ------ CHECK DUPLICATES ------
print("\n" + "="*60)
print("DUPLICATE CHECK")
print("="*60)

duplicates = df.duplicated().sum()
print(f"\nExact duplicate rows: {duplicates:,}")

id_duplicates = df['patient_id'].duplicated().sum()
print(f"Duplicate patient IDs: {id_duplicates:,}")

# ------ INSPECT NUMERIC RANGES ------
print("\n" + "="*60)
print("NUMERIC COLUMN RANGES")
print("="*60)

numeric_cols = ['available_extra_rooms', 'staff_available', 'visitors_with_patient',
                'admission_deposit', 'stay_days']

for col in numeric_cols:
    print(f"\n  {col}:")
    print(f"    Min: {df[col].min():.2f}  Max: {df[col].max():.2f}  "
          f"Mean: {df[col].mean():.2f}  Median: {df[col].median():.2f}")

# ------ INSPECT CATEGORICAL VALUE COUNTS ------
print("\n" + "="*60)
print("CATEGORICAL VALUE COUNTS")
print("="*60)

cat_cols = ['department', 'ward_facility_code', 'doctor_name', 'age',
            'gender', 'admission_type', 'severity_of_illness',
            'health_conditions', 'insurance']

for col in cat_cols:
    print(f"\n  {col}:")
    counts = df[col].value_counts()
    for val, count in counts.items():
        print(f"    {str(val):.<35} {count:>7} ({count/len(df)*100:.1f}%)")

# ------ CREATE STAY CATEGORY TARGET BINS ------
print("\n" + "="*60)
print("CREATING STAY CATEGORY BINS")
print("="*60)

def categorize_stay(days):
    if days <= 5:
        return 'Short'
    elif days <= 10:
        return 'Standard'
    elif days <= 20:
        return 'Extended'
    else:
        return 'Long'

df['stay_category'] = df['stay_days'].apply(categorize_stay)

print(f"\nStay Category Distribution:")
stay_counts = df['stay_category'].value_counts()
for cat in ['Short', 'Standard', 'Extended', 'Long']:
    count = stay_counts.get(cat, 0)
    print(f"  {cat:.<20} {count:>7} ({count/len(df)*100:.1f}%)")

print(f"\nStay days range per category:")
for cat in ['Short', 'Standard', 'Extended', 'Long']:
    subset = df[df['stay_category'] == cat]['stay_days']
    print(f"  {cat:.<20} {subset.min():.0f} - {subset.max():.0f} days")

# ------ SAVE CLEANED DATASET ------
print("\n" + "="*60)
print("SAVING CLEANED DATASET")
print("="*60)

df.to_csv('data/hospital_los_cleaned.csv', index=False)
print(f"\nSaved: data/hospital_los_cleaned.csv")
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# ------ FINAL SUMMARY ------
print("\n" + "="*60)
print("DATA CLEANING SUMMARY")
print("="*60)
print(f"\n  Total records: {len(df):,}")
print(f"  Total columns: {len(df.columns)}")
print(f"  Missing values: {total_missing}")
print(f"  Duplicate rows: {duplicates:,}")
print(f"  Target variable: stay_category (4 classes)")
print(f"  Output file: data/hospital_los_cleaned.csv")

print("\n" + "="*60)
print("Data cleaning complete!")
print("="*60)
