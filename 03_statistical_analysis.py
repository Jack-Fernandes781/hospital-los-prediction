import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency, f_oneway
import warnings
warnings.filterwarnings('ignore')

# Load cleaned dataset
print("Loading cleaned hospital LOS dataset...")
df = pd.read_csv('data/hospital_los_cleaned.csv')
print(f"Total records: {len(df):,}")
print(f"Stay categories: {df['stay_category'].value_counts().to_dict()}\n")

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def cramers_v(contingency_table):
    """Calculate Cramer's V effect size for a contingency table."""
    chi2 = chi2_contingency(contingency_table)[0]
    n = contingency_table.sum().sum()
    min_dim = min(contingency_table.shape) - 1
    if min_dim == 0 or n == 0:
        return 0
    return np.sqrt(chi2 / (n * min_dim))

def interpret_cramers_v(v):
    """Interpret Cramer's V effect size."""
    if v < 0.1:
        return "Negligible"
    elif v < 0.2:
        return "Weak"
    elif v < 0.4:
        return "Moderate"
    elif v < 0.6:
        return "Strong"
    else:
        return "Very Strong"

def run_chi_square(name, col):
    """Run chi-square test for a categorical variable vs stay_category."""
    ct = pd.crosstab(df[col], df['stay_category'])
    chi2, p_value, dof, expected = chi2_contingency(ct)
    v = cramers_v(ct)

    print(f"\n  {name} vs Stay Category:")
    print(f"    Chi-square statistic: {chi2:,.2f}")
    print(f"    Degrees of freedom:   {dof}")
    print(f"    P-value:              {p_value:.2e}")
    print(f"    Cramer's V:           {v:.4f} ({interpret_cramers_v(v)})")

    if p_value < 0.001:
        print(f"    Result: HIGHLY SIGNIFICANT (p < 0.001)")
    elif p_value < 0.05:
        print(f"    Result: SIGNIFICANT (p < 0.05)")
    else:
        print(f"    Result: NOT SIGNIFICANT (p >= 0.05)")

    return {
        'Variable': name,
        'Chi-Square': chi2,
        'DOF': dof,
        'P-Value': p_value,
        "Cramer's V": v,
        'Effect Size': interpret_cramers_v(v),
        'Significant': 'Yes' if p_value < 0.05 else 'No'
    }

# ============================================================
# 1. CHI-SQUARE TESTS
# ============================================================
print("="*60)
print("1. CHI-SQUARE TESTS: CATEGORICAL VARIABLES vs STAY CATEGORY")
print("="*60)

chi_results = []

tests = [
    ('Department', 'department'),
    ('Severity of Illness', 'severity_of_illness'),
    ('Admission Type', 'admission_type'),
    ('Insurance', 'insurance'),
    ('Gender', 'gender'),
    ('Age Group', 'age'),
    ('Health Conditions', 'health_conditions'),
    ('Ward Facility Code', 'ward_facility_code'),
]

for name, col in tests:
    result = run_chi_square(name, col)
    chi_results.append(result)

# ============================================================
# 2. ANOVA TESTS
# ============================================================
print("\n" + "="*60)
print("2. ANOVA TESTS: CONTINUOUS VARIABLES ACROSS STAY CATEGORIES")
print("="*60)

anova_results = []

categories = ['Short', 'Standard', 'Extended', 'Long']

def run_anova(name, col):
    """Run one-way ANOVA for a continuous variable across stay categories."""
    groups = [df[df['stay_category'] == cat][col].dropna().values for cat in categories]
    f_stat, p_value = f_oneway(*groups)

    print(f"\n  {name} across Stay Categories:")
    print(f"    F-statistic: {f_stat:,.2f}")
    print(f"    P-value:     {p_value:.2e}")

    for cat in categories:
        subset = df[df['stay_category'] == cat][col]
        print(f"    {cat:.<15} Mean: {subset.mean():>10,.2f}  Std: {subset.std():>10,.2f}")

    if p_value < 0.001:
        print(f"    Result: HIGHLY SIGNIFICANT (p < 0.001)")
    elif p_value < 0.05:
        print(f"    Result: SIGNIFICANT (p < 0.05)")
    else:
        print(f"    Result: NOT SIGNIFICANT (p >= 0.05)")

    return {
        'Variable': name,
        'F-Statistic': f_stat,
        'P-Value': p_value,
        'Significant': 'Yes' if p_value < 0.05 else 'No'
    }

anova_tests = [
    ('Admission Deposit', 'admission_deposit'),
    ('Staff Available', 'staff_available'),
    ('Available Extra Rooms', 'available_extra_rooms'),
    ('Visitors with Patient', 'visitors_with_patient'),
]

for name, col in anova_tests:
    result = run_anova(name, col)
    anova_results.append(result)

# ============================================================
# 3. CHI-SQUARE RESULTS SUMMARY TABLE
# ============================================================
print("\n" + "="*60)
print("3. CHI-SQUARE RESULTS SUMMARY")
print("="*60)

chi_df = pd.DataFrame(chi_results)
cv_header = "Cramer's V"
print(f"\n  {'Variable':<25} {'Chi-Square':>12} {'P-Value':>12} {cv_header:>12} {'Effect':>12} {'Sig?':>6}")
print(f"  {'-'*80}")
for _, row in chi_df.iterrows():
    cv_val = row["Cramer's V"]
    print(f"  {row['Variable']:<25} {row['Chi-Square']:>12,.1f} {row['P-Value']:>12.2e} "
          f"{cv_val:>12.4f} {row['Effect Size']:>12} {row['Significant']:>6}")

# ============================================================
# 4. ANOVA RESULTS SUMMARY TABLE
# ============================================================
print("\n" + "="*60)
print("4. ANOVA RESULTS SUMMARY")
print("="*60)

anova_df = pd.DataFrame(anova_results)
print(f"\n  {'Variable':<25} {'F-Statistic':>15} {'P-Value':>12} {'Sig?':>6}")
print(f"  {'-'*60}")
for _, row in anova_df.iterrows():
    print(f"  {row['Variable']:<25} {row['F-Statistic']:>15,.2f} {row['P-Value']:>12.2e} {row['Significant']:>6}")

# ============================================================
# 5. OVERALL FINDINGS
# ============================================================
print("\n" + "="*60)
print("5. STATISTICAL ANALYSIS FINDINGS")
print("="*60)

sig_chi = sum(1 for r in chi_results if r['Significant'] == 'Yes')
sig_anova = sum(1 for r in anova_results if r['Significant'] == 'Yes')

# Sort by Cramer's V to find strongest predictors
chi_sorted = sorted(chi_results, key=lambda x: x["Cramer's V"], reverse=True)

print(f"\n  Chi-Square Tests: {sig_chi}/{len(chi_results)} variables significantly associated with stay category")
print(f"  ANOVA Tests: {sig_anova}/{len(anova_results)} continuous variables differ across stay categories")

print(f"\n  Strongest categorical predictors (by Cramer's V):")
for i, r in enumerate(chi_sorted[:5], 1):
    v_val = r["Cramer's V"]
    effect = r['Effect Size']
    print(f"    {i}. {r['Variable']} (V = {v_val:.4f}, {effect})")

print(f"\n  Key Takeaways:")
print(f"  - Variables with stronger Cramer's V values are better predictors of LOS category")
print(f"  - Statistically significant results indicate the variable has a real relationship")
print(f"    with length of stay, not due to random chance")
print(f"  - Effect size (Cramer's V) indicates practical significance beyond p-values")

print("\n" + "="*60)
print("Statistical Analysis Complete!")
print("="*60)
