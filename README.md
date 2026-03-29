# 🏠 Bengaluru House Price Prediction
**Data Science Project | Ankitha R**

![Dashboard](analysis_dashboard.png)

## Problem Statement
Real estate prices in Bengaluru vary drastically by location, size, and amenities. This project builds an end-to-end ML pipeline to predict house prices (in Lakhs) across 238 Bengaluru localities — helping buyers, sellers, and investors make data-driven decisions.

## Dataset
- **Source:** [Kaggle — Bengaluru House Price Data by AmitabhaChakraborty](https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-data)
- **Records:** 13,320 properties → 11,862 after cleaning
- **Features:** Location, BHK, Area (sqft), Bathrooms, Balcony, Area Type

## Tech Stack
`Python` `Pandas` `NumPy` `Scikit-learn` `Matplotlib` `Seaborn`

## Models Compared
| Model | R² Score | MAE (Lakhs) | RMSE (Lakhs) |
|-------|----------|-------------|--------------|
| Linear Regression | 0.7153 | 26.84 | 43.29 |
| Ridge Regression | 0.7155 | 26.83 | 43.27 |
| Lasso Regression | 0.7142 | 27.08 | 43.37 |
| Random Forest | 0.7568 | 22.48 | 40.01 |
| **Gradient Boosting ✅** | **0.7669** | **22.74** | **39.18** |

## Key Results
- **Best Model:** Gradient Boosting Regressor
- **R² Score:** 0.7669
- **5-Fold CV R²:** 0.7655 ± 0.0282 (stable, no overfitting)
- **Median House Price:** ₹71L
- **Price Range:** ₹13.5L — ₹2100L

## Key Insights
- `sqft` is the strongest predictor of price by far
- Rajaji Nagar, Malleshwaram & Old Airport Road are the most expensive areas
- 3BHK is the sweet spot — most listings, median ₹89L
- Gradient Boosting outperforms all linear models significantly

## Data Cleaning Steps
- Extracted BHK number from size column (e.g. "2 BHK" → 2)
- Parsed sqft ranges like "1200–1400" → took average
- Removed outliers: sqft/BHK < 300, bath > BHK+2
- Grouped 1000+ rare locations into "Other" category

## How to Run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python bengaluru_house_price_prediction.py
```
> Make sure `Bengaluru_House_Data.csv` is in the same folder!

## Resume Bullet Points
> Built an end-to-end ML pipeline (Gradient Boosting, R²=0.77) on 13,320 real Bengaluru property listings — engineered features from raw location/size data and compared 5 regression models with cross-validation.

> Performed data cleaning on real estate dataset (missing values, sqft parsing, outlier removal) and identified sqft and location as top price drivers across 238 Bengaluru localities.
