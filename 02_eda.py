import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Load the cleaned dataset
print("Loading cleaned hospital LOS dataset...")
df = pd.read_csv('data/hospital_los_cleaned.csv')
print(f"Dataset shape: {df.shape}")
print(f"Total records: {len(df):,}\n")

# ============================================================
# 1. TARGET VARIABLE DISTRIBUTION
# ============================================================
print("="*60)
print("1. TARGET VARIABLE DISTRIBUTION")
print("="*60)

print(f"\nStay Days Summary Statistics:")
print(f"  Mean:   {df['stay_days'].mean():.2f} days")
print(f"  Median: {df['stay_days'].median():.0f} days")
print(f"  Std:    {df['stay_days'].std():.2f} days")
print(f"  Min:    {df['stay_days'].min():.0f} days")
print(f"  Max:    {df['stay_days'].max():.0f} days")

print(f"\nStay Category Distribution:")
stay_counts = df['stay_category'].value_counts()
for cat in ['Short', 'Standard', 'Extended', 'Long']:
    count = stay_counts.get(cat, 0)
    print(f"  {cat:.<20} {count:>7} ({count/len(df)*100:.1f}%)")

print(f"\nStay Days Percentiles:")
for pct in [10, 25, 50, 75, 90, 95, 99]:
    print(f"  {pct}th percentile: {df['stay_days'].quantile(pct/100):.0f} days")

# ============================================================
# 2. DEPARTMENT ANALYSIS
# ============================================================
print("\n" + "="*60)
print("2. DEPARTMENT ANALYSIS")
print("="*60)

dept_counts = df['department'].value_counts()
print(f"\nDepartment Distribution:")
for dept, count in dept_counts.items():
    avg_stay = df[df['department'] == dept]['stay_days'].mean()
    print(f"  {dept:.<35} {count:>7} ({count/len(df)*100:.1f}%)  Avg LOS: {avg_stay:.1f} days")

print(f"\nDepartment x Stay Category Crosstab:")
dept_stay = pd.crosstab(df['department'], df['stay_category'], normalize='index') * 100
for dept in dept_stay.index:
    row = dept_stay.loc[dept]
    print(f"  {dept:.<35} Short: {row.get('Short', 0):>5.1f}%  Standard: {row.get('Standard', 0):>5.1f}%  "
          f"Extended: {row.get('Extended', 0):>5.1f}%  Long: {row.get('Long', 0):>5.1f}%")

# ============================================================
# 3. AGE ANALYSIS
# ============================================================
print("\n" + "="*60)
print("3. AGE ANALYSIS")
print("="*60)

age_counts = df['age'].value_counts().sort_index()
print(f"\nAge Group Distribution:")
for age, count in age_counts.items():
    avg_stay = df[df['age'] == age]['stay_days'].mean()
    print(f"  {age:.<20} {count:>7} ({count/len(df)*100:.1f}%)  Avg LOS: {avg_stay:.1f} days")

# ============================================================
# 4. GENDER ANALYSIS
# ============================================================
print("\n" + "="*60)
print("4. GENDER ANALYSIS")
print("="*60)

gender_counts = df['gender'].value_counts()
print(f"\nGender Distribution:")
for gender, count in gender_counts.items():
    avg_stay = df[df['gender'] == gender]['stay_days'].mean()
    print(f"  {gender:.<20} {count:>7} ({count/len(df)*100:.1f}%)  Avg LOS: {avg_stay:.1f} days")

# ============================================================
# 5. ADMISSION TYPE ANALYSIS
# ============================================================
print("\n" + "="*60)
print("5. ADMISSION TYPE ANALYSIS")
print("="*60)

adm_counts = df['admission_type'].value_counts()
print(f"\nAdmission Type Distribution:")
for adm, count in adm_counts.items():
    avg_stay = df[df['admission_type'] == adm]['stay_days'].mean()
    median_stay = df[df['admission_type'] == adm]['stay_days'].median()
    print(f"  {adm:.<20} {count:>7} ({count/len(df)*100:.1f}%)  "
          f"Avg LOS: {avg_stay:.1f}  Median: {median_stay:.0f} days")

# ============================================================
# 6. SEVERITY OF ILLNESS ANALYSIS
# ============================================================
print("\n" + "="*60)
print("6. SEVERITY OF ILLNESS ANALYSIS")
print("="*60)

sev_counts = df['severity_of_illness'].value_counts()
print(f"\nSeverity Distribution:")
for sev, count in sev_counts.items():
    avg_stay = df[df['severity_of_illness'] == sev]['stay_days'].mean()
    print(f"  {sev:.<20} {count:>7} ({count/len(df)*100:.1f}%)  Avg LOS: {avg_stay:.1f} days")

print(f"\nSeverity x Stay Category Crosstab:")
sev_stay = pd.crosstab(df['severity_of_illness'], df['stay_category'], normalize='index') * 100
for sev in ['Minor', 'Moderate', 'Extreme']:
    if sev in sev_stay.index:
        row = sev_stay.loc[sev]
        print(f"  {sev:.<20} Short: {row.get('Short', 0):>5.1f}%  Standard: {row.get('Standard', 0):>5.1f}%  "
              f"Extended: {row.get('Extended', 0):>5.1f}%  Long: {row.get('Long', 0):>5.1f}%")

# ============================================================
# 7. HEALTH CONDITIONS ANALYSIS
# ============================================================
print("\n" + "="*60)
print("7. HEALTH CONDITIONS ANALYSIS")
print("="*60)

health_counts = df['health_conditions'].value_counts()
print(f"\nHealth Conditions Distribution:")
for cond, count in health_counts.items():
    avg_stay = df[df['health_conditions'] == cond]['stay_days'].mean()
    print(f"  {cond:.<30} {count:>7} ({count/len(df)*100:.1f}%)  Avg LOS: {avg_stay:.1f} days")

# ============================================================
# 8. INSURANCE ANALYSIS
# ============================================================
print("\n" + "="*60)
print("8. INSURANCE ANALYSIS")
print("="*60)

ins_counts = df['insurance'].value_counts()
print(f"\nInsurance Distribution:")
for ins, count in ins_counts.items():
    avg_stay = df[df['insurance'] == ins]['stay_days'].mean()
    avg_deposit = df[df['insurance'] == ins]['admission_deposit'].mean()
    print(f"  {ins:.<15} {count:>7} ({count/len(df)*100:.1f}%)  "
          f"Avg LOS: {avg_stay:.1f} days  Avg Deposit: ${avg_deposit:,.0f}")

# ============================================================
# 9. ADMISSION DEPOSIT ANALYSIS
# ============================================================
print("\n" + "="*60)
print("9. ADMISSION DEPOSIT ANALYSIS")
print("="*60)

print(f"\nAdmission Deposit Summary:")
print(f"  Mean:   ${df['admission_deposit'].mean():,.2f}")
print(f"  Median: ${df['admission_deposit'].median():,.2f}")
print(f"  Std:    ${df['admission_deposit'].std():,.2f}")
print(f"  Min:    ${df['admission_deposit'].min():,.2f}")
print(f"  Max:    ${df['admission_deposit'].max():,.2f}")

print(f"\nAverage Deposit by Stay Category:")
for cat in ['Short', 'Standard', 'Extended', 'Long']:
    avg_dep = df[df['stay_category'] == cat]['admission_deposit'].mean()
    print(f"  {cat:.<20} ${avg_dep:,.2f}")

# ============================================================
# 10. AVAILABLE EXTRA ROOMS ANALYSIS
# ============================================================
print("\n" + "="*60)
print("10. AVAILABLE EXTRA ROOMS ANALYSIS")
print("="*60)

print(f"\nExtra Rooms Summary:")
print(f"  Mean:   {df['available_extra_rooms'].mean():.2f}")
print(f"  Median: {df['available_extra_rooms'].median():.0f}")
print(f"  Range:  {df['available_extra_rooms'].min()} - {df['available_extra_rooms'].max()}")

rooms_corr = df['available_extra_rooms'].corr(df['stay_days'])
print(f"\n  Correlation with stay_days: {rooms_corr:.4f}")

# ============================================================
# 11. DOCTOR ANALYSIS
# ============================================================
print("\n" + "="*60)
print("11. DOCTOR ANALYSIS")
print("="*60)

doc_counts = df['doctor_name'].value_counts()
print(f"\nDoctor Patient Volume:")
for doc, count in doc_counts.items():
    avg_stay = df[df['doctor_name'] == doc]['stay_days'].mean()
    print(f"  {doc:.<20} {count:>7} patients ({count/len(df)*100:.1f}%)  Avg LOS: {avg_stay:.1f} days")

# ============================================================
# 12. VISITORS ANALYSIS
# ============================================================
print("\n" + "="*60)
print("12. VISITORS WITH PATIENT ANALYSIS")
print("="*60)

print(f"\nVisitors Summary:")
print(f"  Mean:   {df['visitors_with_patient'].mean():.2f}")
print(f"  Median: {df['visitors_with_patient'].median():.0f}")
print(f"  Range:  {df['visitors_with_patient'].min()} - {df['visitors_with_patient'].max()}")

vis_corr = df['visitors_with_patient'].corr(df['stay_days'])
print(f"\n  Correlation with stay_days: {vis_corr:.4f}")

print(f"\nAverage LOS by Visitor Count:")
visitor_groups = df.groupby('visitors_with_patient')['stay_days'].mean()
for visitors, avg in visitor_groups.items():
    count = (df['visitors_with_patient'] == visitors).sum()
    if count > 100:
        print(f"  {visitors} visitors: {avg:.1f} days (n={count:,})")

# ============================================================
# 13. WARD FACILITY CODE ANALYSIS
# ============================================================
print("\n" + "="*60)
print("13. WARD FACILITY CODE ANALYSIS")
print("="*60)

ward_counts = df['ward_facility_code'].value_counts().sort_index()
print(f"\nWard Facility Distribution:")
for ward, count in ward_counts.items():
    avg_stay = df[df['ward_facility_code'] == ward]['stay_days'].mean()
    print(f"  Ward {ward:.<15} {count:>7} ({count/len(df)*100:.1f}%)  Avg LOS: {avg_stay:.1f} days")

# ============================================================
# 14. CROSS-TABULATION: SEVERITY x ADMISSION TYPE
# ============================================================
print("\n" + "="*60)
print("14. CROSS-TAB: SEVERITY x ADMISSION TYPE")
print("="*60)

sev_adm = pd.crosstab(df['severity_of_illness'], df['admission_type'])
print(f"\nCount:")
print(sev_adm.to_string())

sev_adm_avg = df.groupby(['severity_of_illness', 'admission_type'])['stay_days'].mean().unstack()
print(f"\nAverage LOS:")
print(sev_adm_avg.round(1).to_string())

# ============================================================
# 15. KEY INSIGHTS SUMMARY
# ============================================================
print("\n" + "="*60)
print("KEY INSIGHTS SUMMARY")
print("="*60)

most_common_cat = stay_counts.idxmax()
most_common_dept = dept_counts.idxmax()
highest_sev = df.groupby('severity_of_illness')['stay_days'].mean().idxmax()
highest_dept = df.groupby('department')['stay_days'].mean().idxmax()

print(f"""
  1. TARGET DISTRIBUTION:
     - Most common stay category: {most_common_cat} ({stay_counts.max():,} patients, {stay_counts.max()/len(df)*100:.1f}%)
     - Average stay: {df['stay_days'].mean():.1f} days, Median: {df['stay_days'].median():.0f} days

  2. DEPARTMENT:
     - Largest department: {most_common_dept} ({dept_counts.max():,} patients)
     - Highest avg LOS: {highest_dept} ({df[df['department'] == highest_dept]['stay_days'].mean():.1f} days)

  3. SEVERITY:
     - Highest avg LOS severity: {highest_sev} ({df[df['severity_of_illness'] == highest_sev]['stay_days'].mean():.1f} days)

  4. CORRELATIONS:
     - Extra rooms vs stay_days: {rooms_corr:.4f}
     - Visitors vs stay_days: {vis_corr:.4f}

  5. ADMISSION DEPOSIT:
     - Range: ${df['admission_deposit'].min():,.0f} - ${df['admission_deposit'].max():,.0f}
     - Short stays avg: ${df[df['stay_category'] == 'Short']['admission_deposit'].mean():,.0f}
     - Long stays avg: ${df[df['stay_category'] == 'Long']['admission_deposit'].mean():,.0f}
""")

print("="*60)
print("EDA Complete!")
print("="*60)
