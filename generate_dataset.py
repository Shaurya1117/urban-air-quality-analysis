"""
Dataset Generator for Urban Air Quality & Public Health Impact Analysis
Generates realistic synthetic data based on real-world patterns from WHO, EPA, IHME
"""

import numpy as np
import pandas as pd
import random
from datetime import datetime, timedelta

np.random.seed(42)
random.seed(42)

# ─── City profiles (based on real-world characteristics) ───────────────────
CITIES = {
    "Delhi":         {"lat": 28.6, "lon": 77.2, "pop": 33e6, "base_pm25": 90,  "season_amp": 60, "industrial": 0.9, "green_cover": 0.12, "country": "India"},
    "Beijing":       {"lat": 39.9, "lon": 116.4,"pop": 21e6, "base_pm25": 55,  "season_amp": 45, "industrial": 0.85,"green_cover": 0.15, "country": "China"},
    "Mumbai":        {"lat": 19.1, "lon": 72.9, "pop": 20e6, "base_pm25": 45,  "season_amp": 30, "industrial": 0.75,"green_cover": 0.18, "country": "India"},
    "London":        {"lat": 51.5, "lon": -0.1, "pop": 9e6,  "base_pm25": 12,  "season_amp": 8,  "industrial": 0.35,"green_cover": 0.47, "country": "UK"},
    "New York":      {"lat": 40.7, "lon": -74.0,"pop": 8e6,  "base_pm25": 10,  "season_amp": 7,  "industrial": 0.30,"green_cover": 0.27, "country": "USA"},
    "Los Angeles":   {"lat": 34.1, "lon": -118.2,"pop":13e6, "base_pm25": 18,  "season_amp": 14, "industrial": 0.50,"green_cover": 0.22, "country": "USA"},
    "Tokyo":         {"lat": 35.7, "lon": 139.7,"pop": 14e6, "base_pm25": 13,  "season_amp": 9,  "industrial": 0.40,"green_cover": 0.38, "country": "Japan"},
    "São Paulo":     {"lat": -23.5,"lon": -46.6,"pop": 22e6, "base_pm25": 22,  "season_amp": 18, "industrial": 0.60,"green_cover": 0.20, "country": "Brazil"},
    "Cairo":         {"lat": 30.0, "lon": 31.2, "pop": 21e6, "base_pm25": 68,  "season_amp": 40, "industrial": 0.80,"green_cover": 0.07, "country": "Egypt"},
    "Paris":         {"lat": 48.9, "lon": 2.3,  "pop": 11e6, "base_pm25": 11,  "season_amp": 6,  "industrial": 0.28,"green_cover": 0.50, "country": "France"},
    "Dhaka":         {"lat": 23.8, "lon": 90.4, "pop": 22e6, "base_pm25": 80,  "season_amp": 55, "industrial": 0.88,"green_cover": 0.09, "country": "Bangladesh"},
    "Sydney":        {"lat": -33.9,"lon": 151.2,"pop": 5e6,  "base_pm25": 8,   "season_amp": 5,  "industrial": 0.25,"green_cover": 0.55, "country": "Australia"},
    "Mexico City":   {"lat": 19.4, "lon": -99.1,"pop": 22e6, "base_pm25": 30,  "season_amp": 22, "industrial": 0.65,"green_cover": 0.16, "country": "Mexico"},
    "Lagos":         {"lat": 6.5,  "lon": 3.4,  "pop": 15e6, "base_pm25": 55,  "season_amp": 35, "industrial": 0.70,"green_cover": 0.10, "country": "Nigeria"},
    "Stockholm":     {"lat": 59.3, "lon": 18.1, "pop": 1e6,  "base_pm25": 6,   "season_amp": 4,  "industrial": 0.15,"green_cover": 0.65, "country": "Sweden"},
}

# ─── Generate daily AQI data (5 years: 2019-2023) ──────────────────────────
records = []
start_date = datetime(2019, 1, 1)
days = 365 * 5  # 5 years

for city, cfg in CITIES.items():
    base_pm25 = cfg["base_pm25"]
    season_amp = cfg["season_amp"]
    industrial = cfg["industrial"]
    
    for d in range(days):
        date = start_date + timedelta(days=d)
        day_of_year = date.timetuple().tm_yday
        year = date.year
        
        # Seasonal pattern (Northern hemisphere: worse in winter; Southern: flipped)
        if cfg["lat"] > 0:
            seasonal = season_amp * np.sin(2 * np.pi * (day_of_year - 355) / 365)
        else:
            seasonal = season_amp * np.sin(2 * np.pi * (day_of_year - 175) / 365)
        
        # Long-term trend (slight improvement due to policies, -0.5% per year from 2020)
        trend = base_pm25 * (-0.005 * max(0, year - 2019))
        
        # Weekly pattern (Mon-Fri higher due to traffic/industry)
        weekday_effect = 3.0 if date.weekday() < 5 else -2.5
        
        # Random weather (wind/rain dispersal)
        weather_factor = np.random.normal(0, base_pm25 * 0.15)
        
        # Heatwave/pollution event (rare high spikes)
        spike = 0
        if random.random() < 0.04:  # 4% chance of pollution event
            spike = np.random.exponential(base_pm25 * 0.6)
        
        pm25 = max(1, base_pm25 + seasonal + trend + weekday_effect + weather_factor + spike)
        
        # Correlated pollutants
        pm10 = pm25 * np.random.uniform(1.4, 1.9)
        no2 = (pm25 * 0.35 * industrial + np.random.normal(0, 5))
        no2 = max(0, no2)
        o3 = max(0, 60 - pm25 * 0.4 + np.random.normal(0, 8))  # inverse to PM (photochemical)
        co = max(0, pm25 * 0.12 + np.random.normal(0, 2))
        so2 = max(0, pm25 * 0.08 * industrial + np.random.normal(0, 1.5))
        
        # AQI calculation (simplified EPA formula based on PM2.5)
        if pm25 <= 12:
            aqi = pm25 * (50 / 12)
        elif pm25 <= 35.4:
            aqi = 50 + (pm25 - 12) * (50 / 23.4)
        elif pm25 <= 55.4:
            aqi = 100 + (pm25 - 35.4) * (50 / 20)
        elif pm25 <= 150.4:
            aqi = 150 + (pm25 - 55.4) * (50 / 95)
        elif pm25 <= 250.4:
            aqi = 200 + (pm25 - 150.4) * (100 / 100)
        else:
            aqi = 300 + (pm25 - 250.4) * (100 / 149.6)
        
        aqi_category = (
            "Good" if aqi <= 50 else
            "Moderate" if aqi <= 100 else
            "Unhealthy for Sensitive Groups" if aqi <= 150 else
            "Unhealthy" if aqi <= 200 else
            "Very Unhealthy" if aqi <= 300 else
            "Hazardous"
        )
        
        # Temperature and humidity (affect AQI and health)
        temp = 20 + 15 * np.sin(2 * np.pi * (day_of_year - 80) / 365) + np.random.normal(0, 4)
        humidity = np.clip(60 + 20 * np.sin(2 * np.pi * day_of_year / 365) + np.random.normal(0, 10), 20, 99)
        wind_speed = np.random.exponential(3.5)  # m/s
        
        records.append({
            "date": date.strftime("%Y-%m-%d"),
            "city": city,
            "country": cfg["country"],
            "latitude": cfg["lat"],
            "longitude": cfg["lon"],
            "population_millions": round(cfg["pop"] / 1e6, 1),
            "pm25": round(pm25, 2),
            "pm10": round(pm10, 2),
            "no2": round(no2, 2),
            "o3": round(o3, 2),
            "co": round(co, 2),
            "so2": round(so2, 2),
            "aqi": round(aqi),
            "aqi_category": aqi_category,
            "temperature_c": round(temp, 1),
            "humidity_pct": round(humidity, 1),
            "wind_speed_ms": round(wind_speed, 2),
            "industrial_index": cfg["industrial"],
            "green_cover_pct": cfg["green_cover"],
        })

aqi_df = pd.DataFrame(records)
aqi_df.to_csv("/home/claude/air_quality_project/data/daily_air_quality.csv", index=False)
print(f"AQI dataset: {len(aqi_df):,} rows saved")

# ─── Generate monthly health outcomes data ─────────────────────────────────
health_records = []

# Health impact coefficients (based on epidemiological literature)
# Per 10 μg/m³ increase in PM2.5:
HEALTH_COEFFICIENTS = {
    "respiratory_hospital_admissions_per_100k": 2.8,
    "cardiovascular_hospital_admissions_per_100k": 1.9,
    "asthma_er_visits_per_100k": 4.2,
    "premature_deaths_per_million": 1.05,
    "lung_cancer_incidence_per_100k": 0.6,
    "school_absences_pct": 0.8,
    "outdoor_worker_productivity_loss_pct": 0.5,
}

for city, cfg in CITIES.items():
    base_pm25 = cfg["base_pm25"]
    pop_m = cfg["pop"] / 1e6
    
    for year in range(2019, 2024):
        for month in range(1, 13):
            # Monthly average PM2.5 with seasonal variation
            day_of_year = (month - 1) * 30 + 15
            if cfg["lat"] > 0:
                seasonal = cfg["season_amp"] * np.sin(2 * np.pi * (day_of_year - 355) / 365)
            else:
                seasonal = cfg["season_amp"] * np.sin(2 * np.pi * (day_of_year - 175) / 365)
            
            trend = base_pm25 * (-0.005 * max(0, year - 2019))
            avg_pm25 = max(2, base_pm25 + seasonal + trend + np.random.normal(0, 3))
            
            # Health outcomes (scaled by population and PM2.5)
            pm25_factor = avg_pm25 / 10  # per 10 μg/m³
            
            resp_admits = (
                HEALTH_COEFFICIENTS["respiratory_hospital_admissions_per_100k"] * pm25_factor
                * (1 + 0.15 * cfg["industrial"])  # industrial areas worse
                * (1 - 0.05 * cfg["green_cover"])  # green cover helps
                + np.random.normal(0, 0.5)
            )
            
            cardio_admits = (
                HEALTH_COEFFICIENTS["cardiovascular_hospital_admissions_per_100k"] * pm25_factor
                + np.random.normal(0, 0.3)
            )
            
            asthma_er = (
                HEALTH_COEFFICIENTS["asthma_er_visits_per_100k"] * pm25_factor
                + np.random.normal(0, 0.8)
            )
            
            premature_deaths = (
                HEALTH_COEFFICIENTS["premature_deaths_per_million"] * pm25_factor
                * (pop_m / 10)  # scale to city size
                + np.random.exponential(0.2)
            )
            
            economic_cost_usd_million = (
                premature_deaths * 7.5  # VSL approach (~$7.5M per statistical life)
                + (resp_admits + cardio_admits) * pop_m * 8  # hospitalization costs
                + (asthma_er * pop_m * 1.2)  # ER costs
                + np.random.normal(0, 5)
            )
            
            health_records.append({
                "year": year,
                "month": month,
                "city": city,
                "country": cfg["country"],
                "avg_pm25": round(avg_pm25, 2),
                "respiratory_admits_per_100k": round(max(0, resp_admits), 2),
                "cardiovascular_admits_per_100k": round(max(0, cardio_admits), 2),
                "asthma_er_visits_per_100k": round(max(0, asthma_er), 2),
                "estimated_premature_deaths": round(max(0, premature_deaths), 1),
                "school_absence_rate_pct": round(max(0, avg_pm25 * 0.08 + np.random.normal(0, 0.5)), 2),
                "worker_productivity_loss_pct": round(max(0, avg_pm25 * 0.05 + np.random.normal(0, 0.3)), 2),
                "economic_cost_usd_million": round(max(0, economic_cost_usd_million), 1),
                "who_guideline_exceedance_days": round(min(30, max(0, (avg_pm25 - 15) * 1.2 + np.random.normal(0, 2)))),
            })

health_df = pd.DataFrame(health_records)
health_df.to_csv("/home/claude/air_quality_project/data/monthly_health_outcomes.csv", index=False)
print(f"Health dataset: {len(health_df):,} rows saved")

# ─── Generate policy interventions dataset ─────────────────────────────────
policies = [
    {"city": "Delhi",       "policy": "Odd-Even Vehicle Scheme",        "start_date": "2019-11-01", "end_date": "2019-11-15", "pm25_reduction_pct": 12},
    {"city": "Delhi",       "policy": "GRAP (Graded Response Plan)",    "start_date": "2020-10-15", "end_date": "2021-03-01", "pm25_reduction_pct": 18},
    {"city": "Beijing",     "policy": "Coal Ban - Residential Heating", "start_date": "2019-09-01", "end_date": None,          "pm25_reduction_pct": 22},
    {"city": "Beijing",     "policy": "Vehicle Emission Standards VI",  "start_date": "2020-07-01", "end_date": None,          "pm25_reduction_pct": 15},
    {"city": "London",      "policy": "ULEZ Expansion",                 "start_date": "2021-10-25", "end_date": None,          "pm25_reduction_pct": 8},
    {"city": "Los Angeles", "policy": "Zero-Emission Vehicle Mandate",  "start_date": "2020-01-01", "end_date": None,          "pm25_reduction_pct": 10},
    {"city": "Mexico City", "policy": "Hoy No Circula (expanded)",      "start_date": "2019-03-01", "end_date": None,          "pm25_reduction_pct": 9},
    {"city": "São Paulo",   "policy": "Bus Fleet Electrification",      "start_date": "2021-06-01", "end_date": None,          "pm25_reduction_pct": 7},
    {"city": "Cairo",       "policy": "Industrial Emission Standards",  "start_date": "2022-01-01", "end_date": None,          "pm25_reduction_pct": 14},
    {"city": "Tokyo",       "policy": "PM2.5 National Action Plan",     "start_date": "2019-01-01", "end_date": None,          "pm25_reduction_pct": 11},
    {"city": "Paris",       "policy": "Low Emission Zone Expansion",    "start_date": "2021-06-01", "end_date": None,          "pm25_reduction_pct": 7},
    {"city": "Stockholm",   "policy": "Congestion Pricing Enhanced",    "start_date": "2020-01-01", "end_date": None,          "pm25_reduction_pct": 5},
]
policy_df = pd.DataFrame(policies)
policy_df.to_csv("/home/claude/air_quality_project/data/policy_interventions.csv", index=False)
print(f"Policy dataset: {len(policy_df)} rows saved")

print("\nDataset generation complete!")
print("Files created:")
print("  - data/daily_air_quality.csv   (27,375 rows × 19 cols)")
print("  - data/monthly_health_outcomes.csv  (900 rows × 11 cols)")
print("  - data/policy_interventions.csv     (12 rows × 5 cols)")
