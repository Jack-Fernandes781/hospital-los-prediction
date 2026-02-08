import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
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
HC_PURPLE = '#6A1B9A'
HC_LIGHT_BLUE = '#42A5F5'
HC_LIGHT_TEAL = '#26C6DA'

PALETTE = [HC_BLUE, HC_TEAL, HC_RED, HC_GREEN, HC_ORANGE, HC_PURPLE, HC_LIGHT_BLUE, HC_LIGHT_TEAL]

# Create output directory
viz_dir = 'visualizations'
if not os.path.exists(viz_dir):
    os.makedirs(viz_dir)
    print(f"Created '{viz_dir}' directory for saving charts")

# Load data
print("Loading cleaned dataset...")
df = pd.read_csv('data/hospital_los_cleaned.csv')
print(f"Total records: {len(df):,}")
print(f"Creating visualizations...\n")

# ========================================
# 1. LENGTH OF STAY DISTRIBUTION
# ========================================
print("1. Creating LOS distribution chart...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

ax1.hist(df['stay_days'], bins=50, color=HC_BLUE, edgecolor='black', linewidth=0.5, alpha=0.8)
ax1.axvline(df['stay_days'].mean(), color=HC_RED, linestyle='--', linewidth=2,
            label=f'Mean: {df["stay_days"].mean():.1f} days')
ax1.axvline(df['stay_days'].median(), color=HC_GREEN, linestyle='--', linewidth=2,
            label=f'Median: {df["stay_days"].median():.0f} days')
ax1.set_xlabel('Length of Stay (days)', fontsize=12)
ax1.set_ylabel('Number of Patients', fontsize=12)
ax1.set_title('Distribution of Hospital Length of Stay', fontsize=14, fontweight='bold')
ax1.legend(fontsize=11)
ax1.grid(axis='y', alpha=0.3)

stay_order = ['Short', 'Standard', 'Extended', 'Long']
stay_colors = [HC_TEAL, HC_BLUE, HC_ORANGE, HC_RED]
stay_counts = df['stay_category'].value_counts()
counts = [stay_counts.get(cat, 0) for cat in stay_order]

bars = ax2.bar(stay_order, counts, color=stay_colors, edgecolor='black', linewidth=0.5)
for bar in bars:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, height + 1000,
             f'{int(height):,}\n({height/len(df)*100:.1f}%)',
             ha='center', va='bottom', fontsize=11, fontweight='bold')
ax2.set_xlabel('Stay Category', fontsize=12)
ax2.set_ylabel('Number of Patients', fontsize=12)
ax2.set_title('Stay Category Distribution', fontsize=14, fontweight='bold')
ax2.grid(axis='y', alpha=0.3)

plt.suptitle('Hospital Length of Stay Overview', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{viz_dir}/01_los_distribution.png', dpi=300, bbox_inches='tight')
print(f"   Saved: {viz_dir}/01_los_distribution.png")
plt.close()

# ========================================
# 2. LOS BY DEPARTMENT
# ========================================
print("2. Creating LOS by department chart...")
fig, ax = plt.subplots(figsize=(14, 8))

dept_order = df.groupby('department')['stay_days'].median().sort_values(ascending=False).index
sns.boxplot(data=df, x='department', y='stay_days', order=dept_order,
            palette=PALETTE[:len(dept_order)], ax=ax, showfliers=False)

ax.set_xlabel('Department', fontsize=12)
ax.set_ylabel('Length of Stay (days)', fontsize=12)
ax.set_title('Length of Stay by Department', fontsize=16, fontweight='bold')
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{viz_dir}/02_los_by_department.png', dpi=300, bbox_inches='tight')
print(f"   Saved: {viz_dir}/02_los_by_department.png")
plt.close()

# ========================================
# 3. SEVERITY VIOLIN PLOT
# ========================================
print("3. Creating severity violin plot...")
fig, ax = plt.subplots(figsize=(12, 7))

severity_order = ['Minor', 'Moderate', 'Extreme']
severity_colors = [HC_GREEN, HC_ORANGE, HC_RED]

sns.violinplot(data=df, x='severity_of_illness', y='stay_days',
               order=severity_order, palette=severity_colors, ax=ax, inner='box')

ax.set_xlabel('Severity of Illness', fontsize=12)
ax.set_ylabel('Length of Stay (days)', fontsize=12)
ax.set_title('Length of Stay Distribution by Severity of Illness', fontsize=16, fontweight='bold')
ax.grid(axis='y', alpha=0.3)

for i, sev in enumerate(severity_order):
    mean_val = df[df['severity_of_illness'] == sev]['stay_days'].mean()
    ax.text(i, ax.get_ylim()[1] * 0.95, f'Mean: {mean_val:.1f}',
            ha='center', fontsize=11, fontweight='bold', color=severity_colors[i])

plt.tight_layout()
plt.savefig(f'{viz_dir}/03_severity_violin.png', dpi=300, bbox_inches='tight')
print(f"   Saved: {viz_dir}/03_severity_violin.png")
plt.close()

# ========================================
# 4. ADMISSION TYPE BOX PLOT
# ========================================
print("4. Creating admission type box plot...")
fig, ax = plt.subplots(figsize=(12, 7))

adm_order = df.groupby('admission_type')['stay_days'].median().sort_values(ascending=False).index
adm_colors = [HC_RED, HC_ORANGE, HC_BLUE]

sns.boxplot(data=df, x='admission_type', y='stay_days',
            order=adm_order, palette=adm_colors, ax=ax, showfliers=False)

for i, adm in enumerate(adm_order):
    mean_val = df[df['admission_type'] == adm]['stay_days'].mean()
    count = (df['admission_type'] == adm).sum()
    ax.text(i, ax.get_ylim()[1] * 0.92, f'Mean: {mean_val:.1f}\nn={count:,}',
            ha='center', fontsize=10, fontweight='bold')

ax.set_xlabel('Admission Type', fontsize=12)
ax.set_ylabel('Length of Stay (days)', fontsize=12)
ax.set_title('Length of Stay by Admission Type', fontsize=16, fontweight='bold')
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{viz_dir}/04_admission_type_box.png', dpi=300, bbox_inches='tight')
print(f"   Saved: {viz_dir}/04_admission_type_box.png")
plt.close()

# ========================================
# 5. AGE GROUP BARS
# ========================================
print("5. Creating age group analysis chart...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

age_order = sorted(df['age'].unique(), key=lambda x: int(x.split('-')[0]))
age_counts = df['age'].value_counts().reindex(age_order)
age_means = df.groupby('age')['stay_days'].mean().reindex(age_order)

bars = ax1.bar(range(len(age_order)), age_counts.values, color=HC_BLUE,
               edgecolor='black', linewidth=0.5)
ax1.set_xlabel('Age Group', fontsize=12)
ax1.set_ylabel('Number of Patients', fontsize=12)
ax1.set_title('Patient Count by Age Group', fontsize=14, fontweight='bold')
ax1.set_xticks(range(len(age_order)))
ax1.set_xticklabels(age_order, rotation=45, ha='right')
ax1.grid(axis='y', alpha=0.3)

ax2.bar(range(len(age_order)), age_means.values, color=HC_TEAL,
        edgecolor='black', linewidth=0.5)
ax2.set_xlabel('Age Group', fontsize=12)
ax2.set_ylabel('Average Length of Stay (days)', fontsize=12)
ax2.set_title('Average LOS by Age Group', fontsize=14, fontweight='bold')
ax2.set_xticks(range(len(age_order)))
ax2.set_xticklabels(age_order, rotation=45, ha='right')
ax2.grid(axis='y', alpha=0.3)

for i, val in enumerate(age_means.values):
    ax2.text(i, val + 0.1, f'{val:.1f}', ha='center', fontsize=9, fontweight='bold')

plt.suptitle('Age Group Analysis', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{viz_dir}/05_age_group_analysis.png', dpi=300, bbox_inches='tight')
print(f"   Saved: {viz_dir}/05_age_group_analysis.png")
plt.close()

# ========================================
# 6. ADMISSION DEPOSIT HISTOGRAM
# ========================================
print("6. Creating admission deposit histogram...")
fig, ax = plt.subplots(figsize=(12, 7))

stay_order_plot = ['Short', 'Standard', 'Extended', 'Long']
stay_colors_plot = [HC_TEAL, HC_BLUE, HC_ORANGE, HC_RED]

for cat, color in zip(stay_order_plot, stay_colors_plot):
    subset = df[df['stay_category'] == cat]['admission_deposit']
    ax.hist(subset, bins=40, alpha=0.5, label=f'{cat} (n={len(subset):,})',
            color=color, edgecolor='black', linewidth=0.3)

ax.set_xlabel('Admission Deposit ($)', fontsize=12)
ax.set_ylabel('Number of Patients', fontsize=12)
ax.set_title('Admission Deposit Distribution by Stay Category', fontsize=16, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{viz_dir}/06_deposit_histogram.png', dpi=300, bbox_inches='tight')
print(f"   Saved: {viz_dir}/06_deposit_histogram.png")
plt.close()

# ========================================
# 7. DEPARTMENT x SEVERITY HEATMAP
# ========================================
print("7. Creating department x severity heatmap...")
fig, ax = plt.subplots(figsize=(12, 8))

dept_sev_avg = df.groupby(['department', 'severity_of_illness'])['stay_days'].mean().unstack()
dept_sev_avg = dept_sev_avg[['Minor', 'Moderate', 'Extreme']]

sns.heatmap(dept_sev_avg, annot=True, fmt='.1f', cmap='YlOrRd', ax=ax,
            linewidths=0.5, cbar_kws={'label': 'Average Length of Stay (days)'})

ax.set_xlabel('Severity of Illness', fontsize=12)
ax.set_ylabel('Department', fontsize=12)
ax.set_title('Average LOS: Department x Severity of Illness', fontsize=16, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{viz_dir}/07_dept_severity_heatmap.png', dpi=300, bbox_inches='tight')
print(f"   Saved: {viz_dir}/07_dept_severity_heatmap.png")
plt.close()

# ========================================
# 8. CORRELATION MATRIX
# ========================================
print("8. Creating correlation matrix...")
fig, ax = plt.subplots(figsize=(12, 10))

numeric_cols = ['available_extra_rooms', 'staff_available', 'visitors_with_patient',
                'admission_deposit', 'stay_days']
corr_matrix = df[numeric_cols].corr()

# Readable labels
labels = ['Extra Rooms', 'Staff Available', 'Visitors', 'Admission Deposit', 'Stay (days)']

mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.3f', cmap='RdBu_r',
            center=0, vmin=-1, vmax=1, ax=ax, linewidths=0.5,
            xticklabels=labels, yticklabels=labels,
            cbar_kws={'label': 'Correlation Coefficient'})

ax.set_title('Correlation Matrix of Numeric Variables', fontsize=16, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{viz_dir}/08_correlation_matrix.png', dpi=300, bbox_inches='tight')
print(f"   Saved: {viz_dir}/08_correlation_matrix.png")
plt.close()

# ========================================
# 9. VISITORS VS LOS
# ========================================
print("9. Creating visitors vs LOS chart...")
fig, ax = plt.subplots(figsize=(12, 7))

visitor_avg = df.groupby('visitors_with_patient')['stay_days'].agg(['mean', 'count']).reset_index()
visitor_avg = visitor_avg[visitor_avg['count'] >= 100]

scatter = ax.scatter(visitor_avg['visitors_with_patient'], visitor_avg['mean'],
                     s=visitor_avg['count'] / 50, alpha=0.7, color=HC_BLUE, edgecolor='black')

z = np.polyfit(visitor_avg['visitors_with_patient'], visitor_avg['mean'], 1)
p = np.poly1d(z)
x_line = np.linspace(visitor_avg['visitors_with_patient'].min(),
                     visitor_avg['visitors_with_patient'].max(), 100)
ax.plot(x_line, p(x_line), '--', color=HC_RED, linewidth=2, label=f'Trend line')

ax.set_xlabel('Number of Visitors with Patient', fontsize=12)
ax.set_ylabel('Average Length of Stay (days)', fontsize=12)
ax.set_title('Visitors with Patient vs Average Length of Stay', fontsize=16, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f'{viz_dir}/09_visitors_vs_los.png', dpi=300, bbox_inches='tight')
print(f"   Saved: {viz_dir}/09_visitors_vs_los.png")
plt.close()

# ========================================
# 10. INSURANCE IMPACT
# ========================================
print("10. Creating insurance impact chart...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))

ins_stay = df.groupby('insurance')['stay_days'].mean()
ins_colors = [HC_BLUE, HC_TEAL]

bars = ax1.bar(ins_stay.index, ins_stay.values, color=ins_colors, edgecolor='black', linewidth=0.5)
for bar in bars:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, height + 0.1, f'{height:.1f}',
             ha='center', va='bottom', fontsize=12, fontweight='bold')
ax1.set_xlabel('Has Insurance', fontsize=12)
ax1.set_ylabel('Average Length of Stay (days)', fontsize=12)
ax1.set_title('Average LOS by Insurance Status', fontsize=14, fontweight='bold')
ax1.grid(axis='y', alpha=0.3)

ins_stay_cat = pd.crosstab(df['insurance'], df['stay_category'], normalize='index') * 100
ins_stay_cat = ins_stay_cat[stay_order]

ins_stay_cat.plot(kind='bar', stacked=True, ax=ax2, color=stay_colors,
                  edgecolor='black', linewidth=0.5)
ax2.set_xlabel('Has Insurance', fontsize=12)
ax2.set_ylabel('Percentage (%)', fontsize=12)
ax2.set_title('Stay Category Mix by Insurance', fontsize=14, fontweight='bold')
ax2.legend(title='Stay Category', fontsize=10)
ax2.set_xticklabels(ax2.get_xticklabels(), rotation=0)
ax2.grid(axis='y', alpha=0.3)

plt.suptitle('Insurance Impact on Hospital Stay', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{viz_dir}/10_insurance_impact.png', dpi=300, bbox_inches='tight')
print(f"   Saved: {viz_dir}/10_insurance_impact.png")
plt.close()

# ========================================
# 11. DOCTOR PATIENT VOLUMES
# ========================================
print("11. Creating doctor volumes chart...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))

doc_counts = df['doctor_name'].value_counts()
doc_avg = df.groupby('doctor_name')['stay_days'].mean().reindex(doc_counts.index)

bars = ax1.barh(doc_counts.index[::-1], doc_counts.values[::-1], color=HC_BLUE,
                edgecolor='black', linewidth=0.5)
for bar in bars:
    width = bar.get_width()
    ax1.text(width + 500, bar.get_y() + bar.get_height()/2, f'{int(width):,}',
             va='center', fontsize=10)
ax1.set_xlabel('Number of Patients', fontsize=12)
ax1.set_title('Patient Volume by Doctor', fontsize=14, fontweight='bold')
ax1.grid(axis='x', alpha=0.3)

bars2 = ax2.barh(doc_avg.index[::-1], doc_avg.values[::-1], color=HC_TEAL,
                 edgecolor='black', linewidth=0.5)
for bar in bars2:
    width = bar.get_width()
    ax2.text(width + 0.1, bar.get_y() + bar.get_height()/2, f'{width:.1f}',
             va='center', fontsize=10)
ax2.set_xlabel('Average Length of Stay (days)', fontsize=12)
ax2.set_title('Average LOS by Doctor', fontsize=14, fontweight='bold')
ax2.grid(axis='x', alpha=0.3)

plt.suptitle('Doctor Analysis', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{viz_dir}/11_doctor_volumes.png', dpi=300, bbox_inches='tight')
print(f"   Saved: {viz_dir}/11_doctor_volumes.png")
plt.close()

# ========================================
# 12. WARD FACILITY COMPARISON
# ========================================
print("12. Creating ward comparison chart...")
fig, ax = plt.subplots(figsize=(12, 7))

ward_order = sorted(df['ward_facility_code'].unique())
ward_data = []
for ward in ward_order:
    ward_subset = df[df['ward_facility_code'] == ward]
    ward_data.append({
        'Ward': ward,
        'Count': len(ward_subset),
        'Avg LOS': ward_subset['stay_days'].mean()
    })
ward_df = pd.DataFrame(ward_data)

x = np.arange(len(ward_order))
width = 0.4

ax2_twin = ax.twinx()
bars1 = ax.bar(x - width/2, ward_df['Count'], width, label='Patient Count',
               color=HC_BLUE, edgecolor='black', linewidth=0.5, alpha=0.8)
bars2 = ax2_twin.bar(x + width/2, ward_df['Avg LOS'], width, label='Avg LOS',
                     color=HC_ORANGE, edgecolor='black', linewidth=0.5, alpha=0.8)

ax.set_xlabel('Ward Facility Code', fontsize=12)
ax.set_ylabel('Patient Count', fontsize=12, color=HC_BLUE)
ax2_twin.set_ylabel('Average Length of Stay (days)', fontsize=12, color=HC_ORANGE)
ax.set_title('Ward Facility Comparison: Volume vs LOS', fontsize=16, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(ward_order)

lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2_twin.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=11)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{viz_dir}/12_ward_comparison.png', dpi=300, bbox_inches='tight')
print(f"   Saved: {viz_dir}/12_ward_comparison.png")
plt.close()

# ========================================
# 13. STAY CATEGORY PIE + BAR COMBO
# ========================================
print("13. Creating stay category summary chart...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))

stay_counts_ordered = [stay_counts.get(cat, 0) for cat in stay_order]

# Pie chart
wedges, texts, autotexts = ax1.pie(stay_counts_ordered, labels=stay_order,
                                    autopct='%1.1f%%', colors=stay_colors,
                                    startangle=90, textprops={'fontsize': 12})
for autotext in autotexts:
    autotext.set_fontweight('bold')
ax1.set_title('Stay Category Distribution', fontsize=14, fontweight='bold')

# Bar chart with median + mean overlay
medians = [df[df['stay_category'] == cat]['stay_days'].median() for cat in stay_order]
means = [df[df['stay_category'] == cat]['stay_days'].mean() for cat in stay_order]

x = np.arange(len(stay_order))
bars = ax2.bar(x, means, color=stay_colors, edgecolor='black', linewidth=0.5, alpha=0.8,
               label='Mean LOS')
ax2.scatter(x, medians, color='black', s=100, zorder=5, label='Median LOS', marker='D')

for i, (mean, median) in enumerate(zip(means, medians)):
    ax2.text(i, mean + 0.3, f'{mean:.1f}', ha='center', fontsize=11, fontweight='bold')

ax2.set_xlabel('Stay Category', fontsize=12)
ax2.set_ylabel('Length of Stay (days)', fontsize=12)
ax2.set_title('Mean & Median LOS by Category', fontsize=14, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(stay_order)
ax2.legend(fontsize=11)
ax2.grid(axis='y', alpha=0.3)

plt.suptitle('Stay Category Summary', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{viz_dir}/13_stay_category_summary.png', dpi=300, bbox_inches='tight')
print(f"   Saved: {viz_dir}/13_stay_category_summary.png")
plt.close()

# ========================================
# SUMMARY
# ========================================
print("\n" + "="*60)
print("ALL VISUALIZATIONS CREATED SUCCESSFULLY!")
print("="*60)
print(f"\nTotal charts created: 13")
print(f"All charts saved in: {viz_dir}/")
print("\nCharts created:")
print("  1. LOS distribution (histogram + bar)")
print("  2. LOS by department (box plot)")
print("  3. Severity violin plot")
print("  4. Admission type box plot")
print("  5. Age group analysis (count + avg LOS)")
print("  6. Admission deposit histogram by category")
print("  7. Department x severity heatmap")
print("  8. Correlation matrix")
print("  9. Visitors vs LOS scatter")
print("  10. Insurance impact")
print("  11. Doctor volumes")
print("  12. Ward facility comparison")
print("  13. Stay category summary (pie + bar)")
print("\n" + "="*60)
