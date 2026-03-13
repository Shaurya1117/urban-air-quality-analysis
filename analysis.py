"""
Urban Air Quality & Public Health Impact Analysis
==================================================
Full exploratory data analysis + machine learning pipeline

Sections:
  1. Data Loading & Quality Audit
  2. Exploratory Data Analysis (EDA)
  3. Time Series & Trend Analysis
  4. Policy Intervention Impact Assessment
  5. Health Outcome Modelling
  6. Predictive Modelling (ML Pipeline)
  7. Actionable Insights & Recommendations
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.inspection import permutation_importance
import warnings
warnings.filterwarnings('ignore')

# ─── Style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': '#fafafa',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'font.family': 'DejaVu Sans',
})
PALETTE = ['#E8593C', '#3B8BD4', '#1D9E75', '#BA7517', '#7F77DD',
           '#D4537E', '#5F5E5A', '#378ADD', '#B05535', '#639922',
           '#533AB7', '#0F6E56', '#993C1D', '#3C3489', '#085041']

OUTPUT = "/home/claude/air_quality_project/outputs"

# ════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING & QUALITY AUDIT
# ════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("SECTION 1: DATA LOADING & QUALITY AUDIT")
print("=" * 60)

aqi_df = pd.read_csv("/home/claude/air_quality_project/data/daily_air_quality.csv", parse_dates=["date"])
health_df = pd.read_csv("/home/claude/air_quality_project/data/monthly_health_outcomes.csv")
policy_df = pd.read_csv("/home/claude/air_quality_project/data/policy_interventions.csv")

print(f"\nAQI Dataset: {aqi_df.shape[0]:,} rows × {aqi_df.shape[1]} columns")
print(f"Health Dataset: {health_df.shape[0]:,} rows × {health_df.shape[1]} columns")
print(f"Policy Dataset: {policy_df.shape[0]} rows × {policy_df.shape[1]} columns")
print(f"\nDate range: {aqi_df.date.min().date()} → {aqi_df.date.max().date()}")
print(f"Cities: {sorted(aqi_df.city.unique())}")
print(f"\nMissing values:\n{aqi_df.isnull().sum()[aqi_df.isnull().sum() > 0]}")
print(f"\nPM2.5 summary stats:")
print(aqi_df.groupby('city')['pm25'].describe()[['mean','std','min','max']].round(1).to_string())

# Feature engineering
aqi_df['year'] = aqi_df['date'].dt.year
aqi_df['month'] = aqi_df['date'].dt.month
aqi_df['weekday'] = aqi_df['date'].dt.dayofweek
aqi_df['quarter'] = aqi_df['date'].dt.quarter
aqi_df['is_weekend'] = (aqi_df['weekday'] >= 5).astype(int)
aqi_df['season'] = aqi_df['month'].map({
    12:'Winter',1:'Winter',2:'Winter',
    3:'Spring',4:'Spring',5:'Spring',
    6:'Summer',7:'Summer',8:'Summer',
    9:'Autumn',10:'Autumn',11:'Autumn'
})
aqi_df['who_safe'] = (aqi_df['pm25'] <= 15).astype(int)  # WHO 2021 guideline: 5 μg/m³ annual
aqi_df['above_who'] = aqi_df['pm25'] - 15  # exceedance above WHO guideline
aqi_df['rolling_7d_pm25'] = aqi_df.groupby('city')['pm25'].transform(lambda x: x.rolling(7, min_periods=1).mean())

print("\nFeature engineering complete. Added 9 new columns.")

# ════════════════════════════════════════════════════════════════════════════
# 2. EDA — FIGURE 1: City Comparison Overview
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("SECTION 2: EXPLORATORY DATA ANALYSIS")
print("=" * 60)

city_summary = aqi_df.groupby('city').agg(
    mean_pm25=('pm25','mean'),
    median_pm25=('pm25','median'),
    std_pm25=('pm25','std'),
    mean_aqi=('aqi','mean'),
    pct_good=('aqi_category', lambda x: (x=='Good').mean()*100),
    pct_hazardous=('aqi_category', lambda x: (x=='Hazardous').mean()*100),
    who_exceedance_days=('who_safe', lambda x: (1-x.mean())*100),
    country=('country','first'),
    population_m=('population_millions','first'),
).reset_index().sort_values('mean_pm25', ascending=False)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Urban Air Quality: Global City Comparison (2019–2023)', fontsize=16, fontweight='bold', y=0.98)

# --- Top left: Mean PM2.5 bar chart ---
ax = axes[0, 0]
colors = [PALETTE[i % len(PALETTE)] for i in range(len(city_summary))]
bars = ax.barh(city_summary['city'], city_summary['mean_pm25'], color=colors, edgecolor='white', linewidth=0.5)
ax.axvline(15, color='#E24B4A', linestyle='--', linewidth=1.5, label='WHO 2021 guideline (15 μg/m³)')
ax.axvline(35.4, color='#BA7517', linestyle=':', linewidth=1.5, label='EPA Moderate threshold')
for bar, val in zip(bars, city_summary['mean_pm25']):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, f'{val:.0f}', va='center', fontsize=9)
ax.set_xlabel('Annual Mean PM2.5 (μg/m³)')
ax.set_title('Average PM2.5 by City')
ax.legend(fontsize=9, loc='lower right')
ax.set_xlim(0, city_summary['mean_pm25'].max() * 1.15)

# --- Top right: % Days above WHO guideline ---
ax = axes[0, 1]
sorted_cs = city_summary.sort_values('who_exceedance_days', ascending=True)
colors2 = ['#E24B4A' if v > 80 else '#BA7517' if v > 50 else '#1D9E75' for v in sorted_cs['who_exceedance_days']]
ax.barh(sorted_cs['city'], sorted_cs['who_exceedance_days'], color=colors2)
ax.set_xlabel('% Days Exceeding WHO Guideline')
ax.set_title('WHO Guideline Exceedance Rate')
for i, (_, row) in enumerate(sorted_cs.iterrows()):
    ax.text(row['who_exceedance_days'] + 0.5, i, f"{row['who_exceedance_days']:.0f}%", va='center', fontsize=9)
ax.set_xlim(0, 115)

# --- Bottom left: AQI category distribution (stacked) ---
ax = axes[1, 0]
cat_order = ['Good','Moderate','Unhealthy for Sensitive Groups','Unhealthy','Very Unhealthy','Hazardous']
cat_colors = ['#1D9E75','#639922','#BA7517','#E8593C','#A32D2D','#501313']
cat_pct = aqi_df.groupby(['city','aqi_category']).size().unstack(fill_value=0)
cat_pct = cat_pct.div(cat_pct.sum(axis=1), axis=0) * 100
# Reorder cities by mean_pm25
cat_pct = cat_pct.loc[city_summary['city'].tolist()]
bottom = np.zeros(len(cat_pct))
for cat, col in zip(cat_order, cat_colors):
    if cat in cat_pct.columns:
        vals = cat_pct.get(cat, 0)
        ax.barh(cat_pct.index, vals, left=bottom, color=col, label=cat)
        bottom += vals
ax.set_xlabel('% of Days')
ax.set_title('AQI Category Distribution by City')
ax.legend(loc='lower right', fontsize=8, ncol=1)

# --- Bottom right: Scatter PM2.5 vs Population ---
ax = axes[1, 1]
scatter = ax.scatter(
    city_summary['population_m'],
    city_summary['mean_pm25'],
    c=[PALETTE[i % len(PALETTE)] for i in range(len(city_summary))],
    s=city_summary['population_m'] * 4,
    alpha=0.85, edgecolors='white', linewidth=1.5
)
for _, row in city_summary.iterrows():
    ax.annotate(row['city'], (row['population_m'], row['mean_pm25']),
                textcoords="offset points", xytext=(5, 3), fontsize=8)
ax.axhline(15, color='#E24B4A', linestyle='--', linewidth=1, alpha=0.7)
ax.set_xlabel('City Population (millions)')
ax.set_ylabel('Mean PM2.5 (μg/m³)')
ax.set_title('PM2.5 vs. City Population\n(bubble size = population)')

plt.tight_layout()
plt.savefig(f"{OUTPUT}/fig1_city_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig1_city_comparison.png")

# ════════════════════════════════════════════════════════════════════════════
# EDA — FIGURE 2: Seasonal & Temporal Patterns
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle('Temporal & Seasonal Patterns in Air Quality', fontsize=15, fontweight='bold')

# --- Top left: 7-day rolling avg time series for top 6 cities ---
ax = axes[0, 0]
top6 = city_summary.head(4)['city'].tolist() + ['London','New York']
for i, city in enumerate(top6):
    city_data = aqi_df[aqi_df['city'] == city].sort_values('date')
    monthly = city_data.resample('ME', on='date')['pm25'].mean()
    ax.plot(monthly.index, monthly.values, label=city, color=PALETTE[i], linewidth=1.5, alpha=0.85)
ax.set_xlabel('Date')
ax.set_ylabel('Monthly Mean PM2.5 (μg/m³)')
ax.set_title('Monthly PM2.5 Trends — Selected Cities')
ax.legend(fontsize=9)
ax.axhline(15, color='gray', linestyle=':', alpha=0.6)

# --- Top right: Seasonal box plots ---
ax = axes[0, 1]
seasons = ['Winter','Spring','Summer','Autumn']
season_colors = ['#3B8BD4','#1D9E75','#E8593C','#BA7517']
top4_cities = city_summary.head(6)['city'].tolist()
season_data = aqi_df[aqi_df['city'].isin(top4_cities)]
bp_data = [season_data[season_data['season']==s]['pm25'].values for s in seasons]
bp = ax.boxplot(bp_data, labels=seasons, patch_artist=True, notch=False, showfliers=False)
for patch, color in zip(bp['boxes'], season_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.set_ylabel('PM2.5 (μg/m³)')
ax.set_title('PM2.5 Distribution by Season\n(Top 6 Polluted Cities)')
ax.axhline(15, color='gray', linestyle=':', alpha=0.6, label='WHO guideline')
ax.legend(fontsize=9)

# --- Bottom left: Weekly pattern ---
ax = axes[1, 0]
weekday_labels = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
wd_mean = aqi_df.groupby('weekday')['pm25'].mean()
bars = ax.bar(weekday_labels, wd_mean.values, color=[PALETTE[i] for i in range(7)], edgecolor='white')
ax.set_ylabel('Mean PM2.5 (μg/m³)')
ax.set_title('PM2.5 by Day of Week (All Cities)')
for bar, val in zip(bars, wd_mean.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, f'{val:.1f}', ha='center', fontsize=9)

# --- Bottom right: Year-over-year trend ---
ax = axes[1, 1]
yoy = aqi_df.groupby(['year','city'])['pm25'].mean().unstack()
highlight_cities = ['Delhi','Beijing','London','Stockholm']
for i, city in enumerate(highlight_cities):
    if city in yoy.columns:
        ax.plot(yoy.index, yoy[city], marker='o', label=city, color=PALETTE[i], linewidth=2)
ax.set_xlabel('Year')
ax.set_ylabel('Annual Mean PM2.5 (μg/m³)')
ax.set_title('Year-over-Year PM2.5 Trend')
ax.legend()
ax.set_xticks(range(2019, 2024))

plt.tight_layout()
plt.savefig(f"{OUTPUT}/fig2_temporal_patterns.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig2_temporal_patterns.png")

# ════════════════════════════════════════════════════════════════════════════
# 3. HEALTH IMPACT ANALYSIS — FIGURE 3
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("SECTION 3: HEALTH IMPACT ANALYSIS")
print("=" * 60)

health_city = health_df.groupby('city').agg(
    avg_pm25=('avg_pm25','mean'),
    total_premature_deaths=('estimated_premature_deaths','sum'),
    avg_resp_admits=('respiratory_admits_per_100k','mean'),
    avg_cardio_admits=('cardiovascular_admits_per_100k','mean'),
    avg_asthma_er=('asthma_er_visits_per_100k','mean'),
    total_economic_cost=('economic_cost_usd_million','sum'),
    avg_school_absence=('school_absence_rate_pct','mean'),
).reset_index().sort_values('total_premature_deaths', ascending=False)

print(f"\nTotal estimated premature deaths (all cities, 5yr): {health_city['total_premature_deaths'].sum():,.0f}")
print(f"Total economic cost estimate: ${health_city['total_economic_cost'].sum():,.0f}M")

fig, axes = plt.subplots(2, 2, figsize=(16, 11))
fig.suptitle('Air Pollution: Health & Economic Impacts (2019–2023)', fontsize=15, fontweight='bold')

# --- Premature deaths ---
ax = axes[0, 0]
sorted_hc = health_city.sort_values('total_premature_deaths', ascending=True)
colors_h = ['#E24B4A' if v > sorted_hc['total_premature_deaths'].median() else '#3B8BD4'
            for v in sorted_hc['total_premature_deaths']]
ax.barh(sorted_hc['city'], sorted_hc['total_premature_deaths'], color=colors_h)
ax.set_xlabel('Estimated Premature Deaths (5 years)')
ax.set_title('Premature Deaths Attributed to Air Pollution')
for i, (_, row) in enumerate(sorted_hc.iterrows()):
    ax.text(row['total_premature_deaths'] + 0.5, i, f"{row['total_premature_deaths']:.0f}", va='center', fontsize=9)

# --- Economic cost ---
ax = axes[0, 1]
sorted_ec = health_city.sort_values('total_economic_cost', ascending=True)
ax.barh(sorted_ec['city'], sorted_ec['total_economic_cost'] / 1000,
        color=[PALETTE[i % len(PALETTE)] for i in range(len(sorted_ec))])
ax.set_xlabel('Estimated Economic Cost (USD Billion, 5yr)')
ax.set_title('Economic Cost of Air Pollution')
for i, (_, row) in enumerate(sorted_ec.iterrows()):
    ax.text(row['total_economic_cost']/1000 + 0.01, i, f"${row['total_economic_cost']/1000:.1f}B", va='center', fontsize=9)

# --- Hospital admissions scatter ---
ax = axes[1, 0]
ax.scatter(health_city['avg_pm25'], health_city['avg_resp_admits'],
           color='#E8593C', s=100, alpha=0.8, label='Respiratory', zorder=3)
ax.scatter(health_city['avg_pm25'], health_city['avg_cardio_admits'],
           color='#3B8BD4', s=100, alpha=0.8, label='Cardiovascular', zorder=3)
for _, row in health_city.iterrows():
    ax.annotate(row['city'], (row['avg_pm25'], row['avg_resp_admits']),
                textcoords='offset points', xytext=(4, 2), fontsize=7, color='#5F5E5A')
# Trend line for respiratory
z = np.polyfit(health_city['avg_pm25'], health_city['avg_resp_admits'], 1)
p = np.poly1d(z)
xline = np.linspace(health_city['avg_pm25'].min(), health_city['avg_pm25'].max(), 100)
ax.plot(xline, p(xline), color='#E8593C', linestyle='--', alpha=0.5)
ax.set_xlabel('Average PM2.5 (μg/m³)')
ax.set_ylabel('Admissions per 100k population')
ax.set_title('Hospital Admissions vs. PM2.5')
ax.legend()

# --- PM2.5 vs. school absences ---
ax = axes[1, 1]
monthly_avg = health_df.groupby('city').agg(
    avg_pm25=('avg_pm25','mean'),
    avg_school_abs=('school_absence_rate_pct','mean'),
    avg_worker_loss=('worker_productivity_loss_pct','mean'),
).reset_index()
ax.scatter(monthly_avg['avg_pm25'], monthly_avg['avg_school_abs'],
           color=[PALETTE[i % len(PALETTE)] for i in range(len(monthly_avg))], s=120, alpha=0.9)
for _, row in monthly_avg.iterrows():
    ax.annotate(row['city'], (row['avg_pm25'], row['avg_school_abs']),
                textcoords='offset points', xytext=(4, 2), fontsize=7)
z2 = np.polyfit(monthly_avg['avg_pm25'], monthly_avg['avg_school_abs'], 1)
p2 = np.poly1d(z2)
xline2 = np.linspace(monthly_avg['avg_pm25'].min(), monthly_avg['avg_pm25'].max(), 100)
ax.plot(xline2, p2(xline2), color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel('Average PM2.5 (μg/m³)')
ax.set_ylabel('School Absence Rate (%)')
ax.set_title('School Absenteeism vs. Air Quality')

plt.tight_layout()
plt.savefig(f"{OUTPUT}/fig3_health_impact.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig3_health_impact.png")

# ════════════════════════════════════════════════════════════════════════════
# 4. CORRELATION & FEATURE ANALYSIS — FIGURE 4
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("SECTION 4: CORRELATION ANALYSIS")
print("=" * 60)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle('Pollutant Correlations & Feature Relationships', fontsize=15, fontweight='bold')

# --- Correlation heatmap ---
ax = axes[0]
corr_cols = ['pm25','pm10','no2','o3','co','so2','temperature_c','humidity_pct','wind_speed_ms','aqi']
corr_matrix = aqi_df[corr_cols].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdYlBu_r',
            center=0, ax=ax, square=True, linewidths=0.5,
            cbar_kws={'shrink': 0.7}, annot_kws={'size': 9})
ax.set_title('Pollutant & Meteorological Correlation Matrix')
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=9)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)

# --- Scatter: PM2.5 vs wind speed (coloured by city type) ---
ax = axes[1]
sample = aqi_df.sample(2000, random_state=42)
city_list = sorted(aqi_df['city'].unique())
city_colors_map = {city: PALETTE[i % len(PALETTE)] for i, city in enumerate(city_list)}
for city in aqi_df['city'].unique():
    cdata = sample[sample['city'] == city]
    ax.scatter(cdata['wind_speed_ms'], cdata['pm25'], color=city_colors_map[city],
               alpha=0.25, s=15, label=city)
ax.set_xlabel('Wind Speed (m/s)')
ax.set_ylabel('PM2.5 (μg/m³)')
ax.set_title('PM2.5 vs. Wind Speed\n(wind dispersal effect visible)')
ax.set_ylim(0, 300)
ax.legend(fontsize=7, ncol=2, loc='upper right')
# Add trend line
wind_sorted = sample.sort_values('wind_speed_ms')
z3 = np.polyfit(wind_sorted['wind_speed_ms'], wind_sorted['pm25'], 1)
p3 = np.poly1d(z3)
xline3 = np.linspace(0, sample['wind_speed_ms'].quantile(0.98), 100)
ax.plot(xline3, p3(xline3), color='black', linewidth=2, linestyle='--', label='Trend', zorder=5)

plt.tight_layout()
plt.savefig(f"{OUTPUT}/fig4_correlations.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig4_correlations.png")

# ════════════════════════════════════════════════════════════════════════════
# 5. ML MODEL — FIGURE 5
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("SECTION 5: MACHINE LEARNING — AQI PREDICTION")
print("=" * 60)

# Prepare features
le = LabelEncoder()
ml_df = aqi_df.copy()
ml_df['city_enc'] = le.fit_transform(ml_df['city'])
ml_df['season_enc'] = le.fit_transform(ml_df['season'])

features = ['city_enc','season_enc','month','weekday','year','is_weekend',
            'temperature_c','humidity_pct','wind_speed_ms',
            'industrial_index','green_cover_pct',
            'no2','co','so2']
target = 'pm25'

X = ml_df[features].values
y = ml_df[target].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# Train models
models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=1.0),
    'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42),
}

results = {}
for name, model in models.items():
    if 'Forest' in name or 'Boost' in name:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    else:
        model.fit(X_train_s, y_train)
        y_pred = model.predict(X_test_s)
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    results[name] = {'RMSE': rmse, 'MAE': mae, 'R²': r2, 'preds': y_pred}
    print(f"{name:25s} → RMSE: {rmse:.2f} | MAE: {mae:.2f} | R²: {r2:.3f}")

# Feature importance from best model (RF)
rf_model = models['Random Forest']
perm_imp = permutation_importance(rf_model, X_test, y_test, n_repeats=5, random_state=42)
feat_imp = pd.DataFrame({
    'feature': features,
    'importance': perm_imp.importances_mean,
    'std': perm_imp.importances_std
}).sort_values('importance', ascending=True)

# Plot
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('ML Model Results: PM2.5 Prediction', fontsize=15, fontweight='bold')

# --- Model comparison bar chart ---
ax = axes[0, 0]
model_names = list(results.keys())
r2_scores = [results[m]['R²'] for m in model_names]
rmse_scores = [results[m]['RMSE'] for m in model_names]
x = np.arange(len(model_names))
width = 0.35
b1 = ax.bar(x - width/2, r2_scores, width, color='#3B8BD4', label='R² score', alpha=0.85)
ax2_twin = ax.twinx()
b2 = ax2_twin.bar(x + width/2, rmse_scores, width, color='#E8593C', label='RMSE', alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels([m.replace(' ', '\n') for m in model_names], fontsize=9)
ax.set_ylabel('R² Score', color='#3B8BD4')
ax2_twin.set_ylabel('RMSE (μg/m³)', color='#E8593C')
ax.set_title('Model Performance Comparison')
lines = [b1, b2]
ax.legend(lines, ['R² Score','RMSE'], loc='upper left')
for bar, val in zip(b1, r2_scores):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{val:.3f}', ha='center', fontsize=9)

# --- Actual vs Predicted (best model) ---
ax = axes[0, 1]
best_preds = results['Random Forest']['preds']
ax.scatter(y_test[:1000], best_preds[:1000], alpha=0.3, s=8, color='#3B8BD4')
max_val = max(y_test.max(), best_preds.max())
ax.plot([0, max_val], [0, max_val], 'r--', linewidth=1.5, label='Perfect prediction')
ax.set_xlabel('Actual PM2.5 (μg/m³)')
ax.set_ylabel('Predicted PM2.5 (μg/m³)')
ax.set_title(f'Random Forest: Actual vs Predicted\nR² = {results["Random Forest"]["R²"]:.3f}')
ax.legend()

# --- Feature importance ---
ax = axes[1, 0]
feat_labels = {
    'city_enc': 'City',
    'season_enc': 'Season',
    'month': 'Month',
    'weekday': 'Day of week',
    'year': 'Year',
    'is_weekend': 'Is weekend',
    'temperature_c': 'Temperature',
    'humidity_pct': 'Humidity',
    'wind_speed_ms': 'Wind speed',
    'industrial_index': 'Industrial index',
    'green_cover_pct': 'Green cover',
    'no2': 'NO₂',
    'co': 'CO',
    'so2': 'SO₂',
}
feat_imp['label'] = feat_imp['feature'].map(feat_labels)
colors_fi = ['#E8593C' if v > feat_imp['importance'].quantile(0.7) else '#3B8BD4'
             for v in feat_imp['importance']]
ax.barh(feat_imp['label'], feat_imp['importance'], color=colors_fi, xerr=feat_imp['std'], capsize=3)
ax.set_xlabel('Permutation Importance (mean decrease in R²)')
ax.set_title('Feature Importance — Random Forest\n(Permutation Method)')

# --- Residuals distribution ---
ax = axes[1, 1]
residuals = y_test - best_preds
ax.hist(residuals, bins=60, color='#1D9E75', alpha=0.7, edgecolor='white')
ax.axvline(0, color='#E24B4A', linestyle='--', linewidth=1.5, label='Zero error')
ax.axvline(residuals.mean(), color='#BA7517', linestyle='--', linewidth=1.5, label=f'Mean: {residuals.mean():.1f}')
ax.set_xlabel('Prediction Error (μg/m³)')
ax.set_ylabel('Frequency')
ax.set_title(f'Residuals Distribution\nMAE = {results["Random Forest"]["MAE"]:.2f} μg/m³')
ax.legend()

plt.tight_layout()
plt.savefig(f"{OUTPUT}/fig5_ml_results.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig5_ml_results.png")

# ════════════════════════════════════════════════════════════════════════════
# 6. POLICY IMPACT ANALYSIS — FIGURE 6
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("SECTION 6: POLICY INTERVENTION ANALYSIS")
print("=" * 60)

# Compare before/after for cities with permanent policies
policy_cities = ['Beijing', 'London', 'Los Angeles', 'Mexico City', 'Cairo']
fig, axes = plt.subplots(1, len(policy_cities), figsize=(18, 5))
fig.suptitle('Policy Intervention Impact: PM2.5 Before vs. After', fontsize=14, fontweight='bold')

for i, city in enumerate(policy_cities):
    ax = axes[i]
    city_data = aqi_df[aqi_df['city'] == city].sort_values('date')
    monthly = city_data.resample('ME', on='date')['pm25'].mean().reset_index()
    
    # Get policy start for this city
    city_policies = policy_df[policy_df['city'] == city]
    
    ax.plot(monthly['date'], monthly['pm25'], color=PALETTE[i], linewidth=1.5, alpha=0.8)
    ax.fill_between(monthly['date'], monthly['pm25'], alpha=0.15, color=PALETTE[i])
    
    for _, pol in city_policies.iterrows():
        pol_date = pd.to_datetime(pol['start_date'])
        if pol_date >= monthly['date'].min() and pol_date <= monthly['date'].max():
            ax.axvline(pol_date, color='#E24B4A', linestyle='--', linewidth=1.5)
            ax.text(pol_date, monthly['pm25'].max() * 0.95,
                    pol['policy'][:20] + '...' if len(pol['policy']) > 20 else pol['policy'],
                    rotation=90, fontsize=6, color='#E24B4A', va='top', ha='right')
    
    ax.axhline(15, color='gray', linestyle=':', alpha=0.5, linewidth=1)
    ax.set_title(city, fontsize=11, fontweight='bold')
    ax.set_xlabel('')
    if i == 0:
        ax.set_ylabel('Monthly Mean PM2.5')
    ax.tick_params(axis='x', rotation=45, labelsize=7)

plt.tight_layout()
plt.savefig(f"{OUTPUT}/fig6_policy_impact.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig6_policy_impact.png")

# ════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("ANALYSIS COMPLETE — KEY FINDINGS")
print("=" * 60)

worst = city_summary.iloc[0]
best = city_summary.iloc[-1]
best_model = max(results, key=lambda m: results[m]['R²'])

print(f"""
Key Findings:
─────────────────────────────────────────────────────────
• Most polluted city: {worst['city']} (mean PM2.5: {worst['mean_pm25']:.0f} μg/m³)
• Cleanest city:      {best['city']} (mean PM2.5: {best['mean_pm25']:.0f} μg/m³)
• WHO exceedance:     {city_summary['who_exceedance_days'].mean():.0f}% of days across all cities
• Best ML model:      {best_model} (R² = {results[best_model]['R²']:.3f})
• Economic cost est:  ${health_city['total_economic_cost'].sum()/1000:.0f}B across 15 cities over 5 years
• Top driver of PM2.5 per ML: {feat_imp.iloc[-1]['label']} (importance: {feat_imp.iloc[-1]['importance']:.3f})
─────────────────────────────────────────────────────────
Output figures saved to: {OUTPUT}/
""")
