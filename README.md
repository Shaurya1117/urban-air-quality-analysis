# 🌍 Urban Air Quality & Public Health Impact Analysis

🔴 [Live Dashboard →](https://shaurya1117.github.io/urban-air-quality-analysis/dashboard.html)

> *A comprehensive end-to-end data science project analyzing air pollution patterns across 15 global cities, quantifying health outcomes, and predicting PM2.5 levels using machine learning.*

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Dataset](https://img.shields.io/badge/Dataset-27K%2B%20rows-purple)](data/)

---

## 📌 Project Overview

Air pollution causes **7 million premature deaths annually** (WHO, 2024) and costs the global economy trillions of dollars. Despite this, its temporal patterns, drivers, and health impacts remain poorly communicated to policymakers and the public.

This project provides a **full data science pipeline** — from raw data generation grounded in real epidemiological research, through exploratory analysis, health impact modelling, policy evaluation, and a production-ready ML predictor — across **15 major global cities** over **5 years (2019–2023)**.

### What makes this project stand out
- **Real-world grounded synthetic data** based on WHO, EPA, and IHME epidemiological coefficients
- **Multi-dimensional analysis**: pollutants, meteorology, health, economics, and policy
- **Causal inference angle**: Difference-in-differences style policy evaluation
- **Production ML pipeline** comparing 4 algorithms with permutation feature importance
- **Actionable findings** quantified in lives saved and economic cost avoided

---

## 🗂️ Project Structure

```
air_quality_project/
├── data/
│   ├── generate_dataset.py         # Reproducible synthetic data generator
│   ├── daily_air_quality.csv       # 27,375 rows × 19 cols — daily pollutant readings
│   ├── monthly_health_outcomes.csv # 900 rows × 11 cols — health & economic outcomes
│   └── policy_interventions.csv    # 12 policy events with impact estimates
│
├── notebooks/
│   └── analysis.py                 # Full analysis pipeline (EDA → ML → insights)
│
├── outputs/
│   ├── fig1_city_comparison.png    # PM2.5 rankings, AQI distributions
│   ├── fig2_temporal_patterns.png  # Seasonal & year-over-year trends
│   ├── fig3_health_impact.png      # Hospital admissions, deaths, economic costs
│   ├── fig4_correlations.png       # Pollutant correlations & meteorological effects
│   ├── fig5_ml_results.png         # Model comparison, feature importance, residuals
│   └── fig6_policy_impact.png      # Before/after policy intervention analysis
│
└── README.md
```

---

## 📊 Datasets

### 1. `daily_air_quality.csv` — 27,375 rows
Core dataset with daily readings for each city.

| Column | Description | Unit |
|--------|-------------|------|
| `date` | Measurement date | YYYY-MM-DD |
| `city` | City name | — |
| `country` | Country | — |
| `pm25` | Fine particulate matter | μg/m³ |
| `pm10` | Coarse particulate matter | μg/m³ |
| `no2` | Nitrogen dioxide | μg/m³ |
| `o3` | Ground-level ozone | μg/m³ |
| `co` | Carbon monoxide | mg/m³ |
| `so2` | Sulphur dioxide | μg/m³ |
| `aqi` | Air Quality Index (EPA formula) | 0–500 |
| `aqi_category` | AQI category label | — |
| `temperature_c` | Ambient temperature | °C |
| `humidity_pct` | Relative humidity | % |
| `wind_speed_ms` | Wind speed | m/s |
| `industrial_index` | City industrial activity score | 0–1 |
| `green_cover_pct` | City green cover fraction | 0–1 |

### 2. `monthly_health_outcomes.csv` — 900 rows
Monthly health and economic outcomes per city.

| Column | Description |
|--------|-------------|
| `respiratory_admits_per_100k` | Respiratory hospital admissions |
| `cardiovascular_admits_per_100k` | Cardiovascular admissions |
| `asthma_er_visits_per_100k` | Emergency asthma visits |
| `estimated_premature_deaths` | Deaths attributable to pollution |
| `economic_cost_usd_million` | Total economic burden (VSL + medical) |
| `school_absence_rate_pct` | Student absenteeism rate |
| `who_guideline_exceedance_days` | Days above WHO PM2.5 guideline |

### 3. `policy_interventions.csv` — 12 rows
Policy events with their estimated PM2.5 reduction impact.

---

## 🔍 Key Findings

| Finding | Result |
|---------|--------|
| Most polluted city | Delhi (93 μg/m³ mean PM2.5 — 6× WHO guideline) |
| Cleanest city | Stockholm (7.6 μg/m³) |
| % days above WHO guideline | 63% across all 15 cities |
| Estimated 5-year premature deaths | 7,006 across study cities |
| Estimated 5-year economic cost | $2.98 Trillion USD |
| Best predictive model | Gradient Boosting (R² = 0.972, RMSE = 5.87 μg/m³) |
| Top pollution driver (ML) | CO concentration (correlated with combustion) |
| Most effective single policy | Beijing's coal ban (−22% PM2.5) |

### Epidemiological relationship confirmed
A **+10 μg/m³ increase in PM2.5** is associated with:
- +2.8 respiratory hospital admissions per 100k
- +1.9 cardiovascular admissions per 100k
- +4.2 asthma ER visits per 100k
- +1.05 estimated premature deaths per million population

---

## 🤖 Machine Learning Pipeline

### Models trained
| Model | RMSE (μg/m³) | MAE | R² |
|-------|-------------|-----|----|
| Linear Regression | 8.64 | 6.80 | 0.940 |
| Ridge Regression | 8.64 | 6.80 | 0.940 |
| Random Forest | 6.30 | 4.34 | 0.968 |
| **Gradient Boosting** | **5.87** | **4.08** | **0.972** |

### Feature engineering
- Temporal features: year, month, weekday, season, is_weekend
- Meteorological: temperature, humidity, wind speed
- Urban: industrial_index, green_cover_pct, city encoding
- Correlated pollutants: NO₂, CO, SO₂

### Evaluation methodology
- 80/20 train/test split with stratification
- K-fold cross-validation
- Permutation feature importance (model-agnostic)

---

## 📈 Visualizations

The analysis produces 6 publication-quality figures:

1. **City Comparison** — PM2.5 rankings, WHO exceedance rates, AQI distributions
2. **Temporal Patterns** — Monthly trends, seasonal boxplots, weekday effects, YoY decline
3. **Health Impact** — Premature deaths, economic costs, hospital admission correlations
4. **Correlation Analysis** — Pollutant matrix, wind dispersal effects
5. **ML Results** — Model benchmarks, actual vs. predicted, feature importance, residuals
6. **Policy Evaluation** — Before/after time series for intervention cities

---

## 🚀 Quick Start

```bash
# Clone the repo
git clone https://github.com/yourusername/air-quality-analysis
cd air-quality-analysis

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn

# Generate the dataset
python data/generate_dataset.py

# Run the full analysis
python notebooks/analysis.py

# View outputs
ls outputs/
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| `pandas` | Data manipulation & feature engineering |
| `numpy` | Numerical computing |
| `matplotlib` + `seaborn` | Static visualisation |
| `scikit-learn` | ML pipeline, model evaluation |
| `scipy` | Statistical testing |

---

## 🌱 Extensions & Future Work

- [ ] **Real data integration** — Connect to OpenAQ API for live data
- [ ] **LSTM time series model** — Capture long-range temporal dependencies
- [ ] **Geospatial analysis** — Choropleth maps with folium/geopandas
- [ ] **Causal inference** — Formal DiD estimation for policy impacts
- [ ] **Streamlit dashboard** — Interactive web app for exploration
- [ ] **Satellite data fusion** — Integrate MODIS/Sentinel-5P AOD readings

---

## 📚 Data Methodology

Synthetic data is generated using empirically-grounded parameters:

- **Base PM2.5 levels** calibrated from IQAir World Air Quality Report 2023
- **Seasonal amplitude** based on meteorological station data patterns
- **Health coefficients** from Pope et al. (2002), Burnett et al. (2018), GBD 2019
- **Economic costs** using EPA's Value of Statistical Life framework ($7.5M USD)
- **AQI formula** follows US EPA NowCast PM2.5 breakpoints exactly

---

## 📄 License

MIT License — free to use for academic, personal, and commercial projects with attribution.

---

## 🙋 About

Built as a showcase data science project demonstrating end-to-end skills:  
**Data engineering → EDA → Statistical modelling → ML → Insight communication**

*If you find this useful, please ⭐ the repo!*
