# Hospital Length of Stay Prediction

Predicting hospital length of stay (LOS) using patient admission data. This project analyzes ~500,000 patient records to identify key factors influencing hospital stays and builds classification models to predict stay duration categories.

## Dataset

- **Source**: Hospital patient admission records (500,000 rows, 15 features)
- **Target**: Length of stay categorized into 4 bins:
  - **Short** (0-5 days)
  - **Standard** (6-10 days)
  - **Extended** (11-20 days)
  - **Long** (21+ days)

## Project Structure

```
hospital-los-prediction/
├── 01_data_cleaning.py           # Data loading, validation, and target binning
├── 02_eda.py                     # Exploratory data analysis (15 sections)
├── 03_statistical_analysis.py    # Chi-square tests, ANOVA, Cramer's V
├── 04_feature_engineering.py     # Encoding, engineered features
├── 05_create_visualizations.py   # 13 analytical charts
├── 06_ml_model.py                # RF, GBM, LR classifiers + RF regressor
├── data/
│   ├── hospital_los_raw.csv
│   ├── hospital_los_cleaned.csv
│   └── hospital_los_engineered.csv
├── visualizations/               # 16 PNG charts (300 DPI)
├── requirements.txt
└── README.md
```

## Key Findings

### Statistical Analysis
- Chi-square tests reveal significant associations between department, severity, admission type, and length of stay
- ANOVA confirms continuous variables (admission deposit, staff availability) differ across stay categories
- Cramer's V effect sizes quantify practical significance beyond p-values

### Machine Learning Models
- **Random Forest** (primary): Best overall classifier with balanced class weights
- **Gradient Boosting**: Competitive alternative with different bias-variance tradeoff
- **Logistic Regression** (baseline): Simpler model for interpretability comparison
- **RF Regressor** (supplementary): MAE/RMSE metrics for exact day prediction

## Visualizations

13 analytical charts + 3 ML charts covering:
- LOS distribution and stay category breakdown
- Department and severity analysis (box plots, violin plots)
- Age group patterns
- Admission deposit distribution by category
- Department x Severity heatmap
- Correlation matrix
- Visitor impact analysis
- Insurance and ward comparisons
- Confusion matrices, feature importance, model comparison

## How to Run

```bash
pip install -r requirements.txt

python 01_data_cleaning.py
python 02_eda.py
python 03_statistical_analysis.py
python 04_feature_engineering.py
python 05_create_visualizations.py
python 06_ml_model.py
```

Scripts are designed to run sequentially — each builds on outputs from previous steps.

## Tools Used

- **Python**: pandas, NumPy, scikit-learn, SciPy
- **Visualization**: Matplotlib, Seaborn
- **Statistical Tests**: Chi-square, ANOVA, Cramer's V
