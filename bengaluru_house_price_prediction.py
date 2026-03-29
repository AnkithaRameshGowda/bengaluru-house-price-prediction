"""
============================================================
  BENGALURU HOUSE PRICE PREDICTION
  Data Science Project | Ankitha R
  Dataset : Real Bengaluru House Data (Kaggle)
            by AmitabhaChakraborty — 13,320 records
  Tools   : Python, Pandas, NumPy, Scikit-learn,
            Matplotlib, Seaborn
============================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# ── 1. LOAD DATA ──────────────────────────────
print("Loading real Bengaluru House Data...")
df = pd.read_csv('Bengaluru_House_Data.csv')
print(f"Shape: {df.shape}")
print(df.head())

# ── 2. DATA CLEANING ──────────────────────────

# Extract BHK number from 'size' (e.g. "2 BHK" -> 2)
df['bhk'] = df['size'].str.extract(r'(\d+)').astype(float)

# Clean total_sqft — handle ranges like "1000-1200" -> mean
def convert_sqft(val):
    try:
        if '-' in str(val):
            parts = str(val).split('-')
            return (float(parts[0]) + float(parts[1])) / 2
        return float(val)
    except:
        return np.nan

df['sqft'] = df['total_sqft'].apply(convert_sqft)

# Drop rows with missing critical values
df.dropna(subset=['price', 'sqft', 'bath', 'bhk', 'location'], inplace=True)

# Price per sqft for outlier removal
df['price_per_sqft'] = df['price'] / df['sqft'] * 100000

# Remove extreme outliers using 5th-95th percentile
Q1 = df['price_per_sqft'].quantile(0.05)
Q3 = df['price_per_sqft'].quantile(0.95)
df = df[(df['price_per_sqft'] >= Q1) & (df['price_per_sqft'] <= Q3)]

# Remove unrealistic entries
df = df[df['sqft'] >= 300]
df = df[df['bath'] <= df['bhk'] + 2]
df = df[df['bhk'] <= 10]

print(f"\nAfter cleaning: {df.shape}")
print(f"Locations: {df['location'].nunique()}")

# Group rare locations as 'Other' (keep top 100)
top_locations = df['location'].value_counts().head(100).index
df['location'] = df['location'].apply(lambda x: x if x in top_locations else 'Other')

# Fill missing balcony with median
df['balcony'] = df['balcony'].fillna(df['balcony'].median())

# ── 3. EDA ────────────────────────────────────
print("\n=== EDA ===")
print(f"Price range  : Rs.{df['price'].min():.1f}L - Rs.{df['price'].max():.1f}L")
print(f"Median price : Rs.{df['price'].median():.1f}L")
print(f"\nMedian price by BHK:")
print(df.groupby('bhk')['price'].median().round(2))
print(f"\nTop 10 expensive locations:")
print(df.groupby('location')['price'].median().sort_values(ascending=False).head(10).round(2))

# ── 4. FEATURE ENGINEERING ────────────────────
le = LabelEncoder()
df['location_enc']  = le.fit_transform(df['location'])
df['area_type_enc'] = LabelEncoder().fit_transform(df['area_type'])
df['bath_per_bhk']  = (df['bath'] / df['bhk']).round(2)
df['sqft_per_room'] = (df['sqft'] / df['bhk']).round(2)

features = ['bhk', 'sqft', 'bath', 'balcony',
            'location_enc', 'area_type_enc',
            'bath_per_bhk', 'sqft_per_room']

X = df[features]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTrain: {X_train.shape} | Test: {X_test.shape}")

# ── 5. MODEL TRAINING ─────────────────────────
models = {
    'Linear Regression':  LinearRegression(),
    'Ridge Regression':   Ridge(alpha=10),
    'Lasso Regression':   Lasso(alpha=1),
    'Random Forest':      RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1),
    'Gradient Boosting':  GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42),
}

results = {}
print("\n--- Model Performance ---")
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    r2   = r2_score(y_test, pred)
    mae  = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    results[name] = {'model': model, 'r2': r2, 'mae': mae, 'rmse': rmse, 'pred': pred}
    print(f"  {name:22s} | R2={r2:.4f} | MAE=Rs.{mae:.2f}L | RMSE=Rs.{rmse:.2f}L")

best_name = max(results, key=lambda k: results[k]['r2'])
best      = results[best_name]
print(f"\nBest Model: {best_name}  |  R2={best['r2']:.4f}")

# ── 6. CROSS VALIDATION ───────────────────────
cv_scores = cross_val_score(best['model'], X, y, cv=5, scoring='r2')
print(f"\n5-Fold CV R2: {cv_scores}")
print(f"Mean CV R2  : {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

# ── 7. PREDICT FUNCTION ───────────────────────
def predict_price(location, bhk, sqft, bath, balcony=1):
    loc_enc = le.transform([location])[0] if location in le.classes_ else 0
    bpb = round(bath / bhk, 2)
    spr = round(sqft / bhk, 2)
    row = pd.DataFrame([{
        'bhk': bhk, 'sqft': sqft, 'bath': bath, 'balcony': balcony,
        'location_enc': loc_enc, 'area_type_enc': 2,
        'bath_per_bhk': bpb, 'sqft_per_room': spr
    }])
    return round(best['model'].predict(row)[0], 2)

print("\n--- Sample Predictions ---")
print(f"  2BHK 1200sqft Whitefield      : Rs.{predict_price('Whitefield', 2, 1200, 2)}L")
print(f"  3BHK 1500sqft Koramangala     : Rs.{predict_price('Koramangala', 3, 1500, 3)}L")
print(f"  1BHK 650sqft  Electronic City : Rs.{predict_price('Electronic City Phase II', 1, 650, 1)}L")
print(f"  4BHK 3000sqft Indiranagar     : Rs.{predict_price('Indira Nagar', 4, 3000, 4)}L")

# ── 8. DASHBOARD ──────────────────────────────
print("\nBuilding dashboard...")
bg   = '#0f1117'
card = '#1a1d27'
c1,c2,c3,c4,c5 = '#00d4ff','#ff6b6b','#ffd93d','#6bcb77','#c77dff'

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.patch.set_facecolor(bg)
for ax in axes.flat:
    ax.set_facecolor(card)
    for sp in ax.spines.values():
        sp.set_edgecolor('#2d3142')
    ax.tick_params(colors='#aaaaaa', labelsize=8)

# Plot 1: Actual vs Predicted
ax = axes[0, 0]
ax.scatter(y_test, best['pred'], alpha=0.3, color=c1, s=15, edgecolors='none')
mn, mx = y_test.min(), y_test.max()
ax.plot([mn, mx], [mn, mx], color=c2, lw=2, linestyle='--', label='Perfect Fit')
ax.set_xlabel('Actual Price (Lakhs)', color='#cccccc', fontsize=8)
ax.set_ylabel('Predicted Price (Lakhs)', color='#cccccc', fontsize=8)
ax.set_title(f'Actual vs Predicted\n{best_name} | R2={best["r2"]:.4f}', color='white', fontsize=10, fontweight='bold')
ax.legend(facecolor=card, labelcolor='white', fontsize=8)

# Plot 2: Model Comparison
ax = axes[0, 1]
names_ = list(results.keys())
r2s_   = [results[n]['r2'] for n in names_]
colors_bar = [c4 if n == best_name else '#2a4a6a' for n in names_]
bars = ax.barh(names_, r2s_, color=colors_bar, edgecolor='none', height=0.5)
ax.set_xlabel('R2 Score', color='#cccccc', fontsize=8)
ax.set_title('Model Comparison - R2 Score', color='white', fontsize=10, fontweight='bold')
ax.set_xlim(0, 1.12)
for bar, val in zip(bars, r2s_):
    ax.text(val+0.01, bar.get_y()+bar.get_height()/2,
            f'{val:.4f}', va='center', color='white', fontsize=8.5, fontweight='bold')

# Plot 3: Feature Importance
ax = axes[0, 2]
rf_model    = results['Random Forest']['model']
importances = pd.Series(rf_model.feature_importances_, index=features).sort_values(ascending=True)
importances.plot(kind='barh', ax=ax, color=c4, edgecolor='none')
ax.set_title('Feature Importance (Random Forest)', color='white', fontsize=10, fontweight='bold')
ax.set_xlabel('Importance Score', color='#cccccc', fontsize=8)

# Plot 4: Median Price by BHK
ax = axes[1, 0]
bhk_price = df[df['bhk'] <= 6].groupby('bhk')['price'].median().reset_index()
ax.bar(bhk_price['bhk'].astype(str), bhk_price['price'],
       color=[c1,c2,c3,c4,c5,c1][:len(bhk_price)], edgecolor='none', alpha=0.9)
ax.set_title('Median Price by BHK', color='white', fontsize=10, fontweight='bold')
ax.set_xlabel('BHK', color='#cccccc', fontsize=8)
ax.set_ylabel('Price (Lakhs)', color='#cccccc', fontsize=8)
for i, val in enumerate(bhk_price['price']):
    ax.text(i, val+1, f'Rs.{val:.0f}L', ha='center', color='white', fontsize=8, fontweight='bold')

# Plot 5: Price Distribution
ax = axes[1, 1]
price_clip = df[df['price'] <= 500]['price']
ax.hist(price_clip, bins=50, color=c3, edgecolor='none', alpha=0.85)
ax.axvline(df['price'].median(), color=c2, linestyle='--', lw=2.5,
           label=f'Median: Rs.{df["price"].median():.0f}L')
ax.set_title('Price Distribution', color='white', fontsize=10, fontweight='bold')
ax.set_xlabel('Price (Lakhs)', color='#cccccc', fontsize=8)
ax.set_ylabel('Count', color='#cccccc', fontsize=8)
ax.legend(facecolor=card, labelcolor='white', fontsize=8)

# Plot 6: Top 10 Expensive Locations
ax = axes[1, 2]
top_locs = df.groupby('location')['price'].median().sort_values(ascending=False).head(10)
ax.barh(top_locs.index[::-1], top_locs.values[::-1], color=c5, edgecolor='none', height=0.6)
ax.set_title('Top 10 Most Expensive Locations', color='white', fontsize=10, fontweight='bold')
ax.set_xlabel('Median Price (Lakhs)', color='#cccccc', fontsize=8)
ax.tick_params(labelsize=7.5)

plt.suptitle('Bengaluru House Price Prediction - ML Dashboard | Real Data',
             color='white', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('analysis_dashboard.png', dpi=150, bbox_inches='tight', facecolor=bg)
print("Dashboard saved: analysis_dashboard.png")

# ── 9. SUMMARY ────────────────────────────────
print("\n============================================================")
print("  PROJECT SUMMARY")
print("============================================================")
print(f"  Dataset        : Real Bengaluru House Data (Kaggle)")
print(f"  Records        : {len(df):,} properties after cleaning")
print(f"  Locations      : {df['location'].nunique()} unique areas")
print(f"  Features Used  : {len(features)}")
print(f"  Best Model     : {best_name}")
print(f"  R2 Score       : {best['r2']:.4f}")
print(f"  MAE            : Rs.{best['mae']:.2f} Lakhs")
print(f"  RMSE           : Rs.{best['rmse']:.2f} Lakhs")
print(f"  CV R2 (5-fold) : {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
print(f"  Median Price   : Rs.{df['price'].median():.1f}L")
print("============================================================")
