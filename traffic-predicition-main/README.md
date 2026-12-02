# Traffic Intelligence and Forecasting Platform

A machine learning system engineered to predict vehicle traffic volume across highway junctions using historical temporal data.

---

## 1. Project Overview

The **Traffic Intelligence and Forecasting Platform** provides hourly vehicle volume predictions for traffic junctions. Built with a focus on leak-free time-series methodology, the platform consumes raw historical traffic counts, extracts temporal and autoregressive signals, trains and validates multiple machine learning regressors, and provides an operational one-hour-ahead prediction engine.

> **Operational Scope Note:** This version operates entirely on historical observation records. It is designed for historical traffic forecasting and offline decision support; it does not connect to live streaming cameras, IoT sensors, or real-time traffic APIs.

---

## 2. Problem Statement

Urban road networks suffer from severe periodic congestion during peak commuting windows and unpredictable volume spikes during special events. Municipal transit planners and navigation providers need accurate forecasts of expected vehicular flow at critical junctions to:
- Proactively schedule traffic light timing plans.
- Route emergency services through less congested corridors.
- Anticipate infrastructure load and maintenance schedules.
- Identify bottleneck arterial junctions compared to secondary feeder routes.

This platform formulates a **direct one-hour-ahead forecasting problem**: at any timestamp $t$, using only information recorded at or before $t$, forecast vehicle traffic volume for timestamp $t+1$ hour across four monitored junctions.

---

## 3. Dataset Source and Schema

The project utilizes the Kaggle **Traffic Prediction Dataset**:
- **Kaggle Source**: [https://www.kaggle.com/datasets/fedesoriano/traffic-prediction-dataset](https://www.kaggle.com/datasets/fedesoriano/traffic-prediction-dataset)
- **Local File Placement**: `traffic.csv` located directly in the project root directory.

### Raw Data Schema
| Column Name | Data Type | Description | Observed Properties |
|---|---|---|---|
| `DateTime` | `str` / `datetime64[ns]` | Timestamp of hourly recording | 2015-11-01 00:00:00 to 2017-06-30 23:00:00 |
| `Junction` | `int64` | Identifier of the traffic sensing junction | 4 unique junctions (1, 2, 3, 4) |
| `Vehicles` | `int64` | Number of recorded vehicles in that hour | Min: 1, Median: 15, Mean: 22.79, Max: 180 |
| `ID` | `int64` | Composite unique record identifier | Format: `YYYYMMDDHHJ` |

### Key Dataset Characteristics
- **Total Records**: 48,120 rows (0 missing values, 0 duplicate rows).
- **Hourly Continuity**: Every junction has continuous, uninterrupted hourly steps with zero gaps.
- **Asymmetric Junction Spans**:
  - **Junctions 1, 2, and 3**: 14,592 records each (spanning 20 months: Nov 1, 2015 to June 30, 2017).
  - **Junction 4**: 4,344 records (spanning 6 months: Jan 1, 2017 to June 30, 2017).

---

## 4. Project Objectives

1. Conduct end-to-end exploratory data analysis across all four junctions to discover commuting profiles, weekly rhythms, and extreme surges.
2. Build a leak-free feature engineering pipeline extracting calendar, cyclical (sine/cosine), autoregressive lags, and rolling window aggregations.
3. Establish a rigorous **chronological train/test split** (training prior to April 1, 2017; testing on Q2 2017: April 1 to June 30, 2017).
4. Implement a **Persistence Baseline** and train two distinct machine learning models: **Random Forest Regressor** and **XGBoost Regressor**.
5. Benchmark models across MAE, RMSE, and $R^2$, overall and per-junction.
6. Provide a reusable prediction function and interactive dashboard with application-defined traffic congestion classifications (Low, Moderate, High).

---

## 5. Technologies Used

- **Language**: Python 3.10+ (tested on Python 3.13)
- **Execution Interface**: Jupyter Notebook (`.ipynb`)
- **Data Manipulation**: `pandas`, `numpy`
- **Visualization**: `matplotlib`, `seaborn`
- **Machine Learning & Metrics**: `scikit-learn` (`RandomForestRegressor`, `metrics`)
- **Gradient Boosting**: `xgboost` (`XGBRegressor`)
- **Model Serialization**: `joblib`
- **Interactive UI**: `ipywidgets`

---

## 6. Project Folder Structure

```
traffic prediction/
|
|-- app.py                                                  # Streamlit Interactive Web Application
|-- src/                                                    # Modular backend application services
|   |-- data_loader.py                                      # Cached data ingestion & statistics
|   |-- model_loader.py                                     # Trained model loading & schema validation
|   |-- prediction_service.py                               # 1-hour-ahead forecasting & classification
|   |-- analytics.py                                        # Interactive Plotly dark-theme visualizers
|-- assets/
|   |-- style.css                                           # Professional dark navy / slate styling
|
|-- traffic.csv                                             # Raw dataset in project root
|
|-- notebooks/                                              # All Python implementation code
|   |-- 01_Data_Exploration.ipynb                           # EDA, statistics, figure generation
|   |-- 02_Data_Preprocessing_and_Feature_Engineering.ipynb # Feature creation & time-series split
|   |-- 03_Model_Training_and_Evaluation.ipynb             # Model training, baseline, comparison
|   |-- 04_Traffic_Prediction.ipynb                         # Forecasting pipeline & widget dashboard
|
|-- data/
|   |-- processed/
|       |-- train_features.csv                              # Chronologically split training features
|       |-- test_features.csv                               # Chronologically split test features
|
|-- models/
|   |-- random_forest_model.joblib                          # Serialized Random Forest artifact
|   |-- xgboost_model.joblib                                # Serialized XGBoost artifact
|
|-- results/
|   |-- figures/                                            # Exported high-resolution visualizations
|   |   |-- traffic_over_time.png
|   |   |-- junction_traffic_distribution.png
|   |   |-- hourly_traffic_by_junction.png
|   |   |-- weekly_traffic_patterns.png
|   |   |-- hourly_heatmap_junction1.png
|   |   |-- outlier_analysis.png
|   |   |-- model_comparison_metrics.png
|   |   |-- actual_vs_predicted_time_series.png
|   |   |-- actual_vs_predicted_scatter.png
|   |   |-- residual_distribution.png
|   |   |-- feature_importance_comparison.png
|   |-- model_comparison.csv                                # Global evaluation metrics table
|   |-- evaluation_metrics.csv                              # Saved model performance metrics
|   |-- predictions.csv                                     # Example batch forecasts with errors
|   |-- Traffic_Intelligence_Project_Summary.pdf            # Executive Project Summary Report (PDF)
|
|-- Traffic_Intelligence_Project_Summary.pdf                # Executive Project Summary Report (PDF)
|-- requirements.txt                                        # Python dependencies
|-- README.md                                               # Platform documentation
```

---

## 7. Setup & Installation Instructions

### Step 1: Clone or Navigate to the Project Directory
Ensure your terminal is located in the project root:
```bash
cd "c:\Users\vijay\OneDrive\Desktop\traffic prediciton"
```

### Step 2: Dataset Verification
Verify that `traffic.csv` is present directly in the project root directory. If you are setting up the project on a new machine, download `traffic.csv` from the [Kaggle Traffic Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/traffic-prediction-dataset) and place it directly into the project root folder.

### Step 3: Install Required Dependencies
Install the required packages using `pip`:
```bash
pip install -r requirements.txt
```
*(Dependencies include `streamlit`, `plotly`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `xgboost`, `joblib`, `jupyter`, `ipykernel`, and `ipywidgets`.)*

### Step 4: Launch the Interactive Web Application
Start the Streamlit dashboard in your terminal:
```bash
streamlit run app.py
```
The application will automatically launch in your default web browser at `http://localhost:8501`.

---

## 8. Streamlit Web Dashboard Features

The application features 5 dedicated modules:
1. **📊 Overview Dashboard**: Macro traffic volume metrics, corridor capacity cards, longitudinal trend with range slider, diurnal commuter curves, volume distribution boxplots, and 2D congestion heatmaps.
2. **🔮 Traffic Prediction**: Real-time 1-hour-ahead forecasting engine with junction selection, model selection (Random Forest / XGBoost), target date & hour inputs, preset scenarios, color-coded congestion tier badges (Low, Moderate, High), autoregressive context signals, and downloadable CSV prediction audit logs.
3. **📈 Model Performance**: Model benchmark comparison tables, interactive MAE/RMSE/$R^2$ bar plots, actual vs. predicted parity scatter plots, zoomed chronological time series tracking, error residual distributions, and feature importance analysis.
4. **🕒 Historical Traffic Analysis**: Dynamic filtering by junction and custom date range, rush-hour peak identification, day-of-week distributions, and top 10 bottleneck congestion periods.
5. **🔍 Dataset Explorer**: Interactive sensor log viewer, schema and null value quality audit, descriptive statistics per junction, and sample CSV export.

---

## 9. Notebook Execution Order

The platform must be executed sequentially to maintain data dependencies:

1. **`notebooks/01_Data_Exploration.ipynb`**
   - Ingests raw `traffic.csv`.
   - Validates data integrity (zero nulls, zero duplicates, unbroken hourly continuity).
   - Profiles volume differences, diurnal peak hours, and weekend vs. weekday traffic.
   - Generates and saves exploratory figures in `results/figures/`.

2. **`notebooks/02_Data_Preprocessing_and_Feature_Engineering.ipynb`**
   - Formulates the 1-hour-ahead forecasting target.
   - Computes calendar features (`hour`, `dayofweek`, `day`, `month`, `is_weekend`, `is_rush_hour`).
   - Generates cyclical sine/cosine transformations.
   - Constructs historical autoregressive lags (`lag_1`, `lag_2`, `lag_3`, `lag_24`, `lag_168`) grouped strictly by junction.
   - Constructs rolling statistics (`rolling_mean_3`, `rolling_mean_6`, `rolling_mean_24`, `std`, `min`, `max`) on shifted prior observations ($t$ and before).
   - Handles the 168-hour warm-up window by dropping initial NaNs.
   - Partitions data chronologically at `2017-04-01 00:00:00` and exports `train_features.csv` and `test_features.csv`.

3. **`notebooks/03_Model_Training_and_Evaluation.ipynb`**
   - Loads processed training and test feature matrices.
   - Evaluates the **Persistence Baseline** ($\hat{Y}_{t+1} = \text{lag\_1}$).
   - Trains the **Random Forest Regressor** and saves `models/random_forest_model.joblib`.
   - Trains the **XGBoost Regressor** and saves `models/xgboost_model.joblib`.
   - Evaluates all models on the held-out test partition across MAE, RMSE, and $R^2$.
   - Generates parity plots, time-series zooms, residual distributions, and feature importance charts.
   - Exports metric tables to `results/model_comparison.csv` and `results/evaluation_metrics.csv`.

4. **`notebooks/04_Traffic_Prediction.ipynb`**
   - Loads the serialized model artifacts and historical database.
   - Establishes the reusable `predict_traffic(junction, target_datetime, history_df, model_name)` function.
   - Implements input and historical continuity validation checks.
   - Demonstrates single-timestamp, edge-case, and batch forecasts exported to `results/predictions.csv`.
   - Renders an interactive dashboard with dropdowns, timestamp selectors, and styled traffic congestion badges.

---

## 9. Forecasting Methodology & Leakage Prevention

### Target Formulation
- **Forecasting Horizon**: Direct 1-hour-ahead forecast ($t \to t+1$).
- **Target Variable**: `Vehicles` at target timestamp $t+1$.
- **Predictor Window**: Information strictly available at or before timestamp $t$.

### Strict Leakage Prevention Protocol
1. **No Random Shuffling**: Time-series observations are strictly ordered. Random train/test splits are prohibited because they leak future temporal patterns into past training rows.
2. **Shifted Windowing**: All rolling aggregations are calculated over series shifted by $\ge 1$ hour. The target hour's vehicle volume is never exposed to feature calculation.
3. **Partition Isolation**: Lags and rolling windows are calculated strictly within each junction; traffic from Junction 1 is never mixed into Junction 2's rolling statistics.
4. **Independent Test Period**: Cutoff date is `2017-04-01 00:00:00`. All training observations occur before April 1, 2017; all test observations occur from April 1 to June 30, 2017.

---

## 10. Actual Empirical Evaluation Results

The models were evaluated on the held-out test partition consisting of **8,736 unseen hourly observations** (2,184 hours per junction across April, May, and June 2017).

### Global Model Benchmark (from `results/model_comparison.csv`)

| Model Architecture | MAE (Vehicles) | RMSE (Vehicles) | $R^2$ Score | MAE Reduction vs Baseline | RMSE Reduction vs Baseline |
|---|:---:|:---:|:---:|:---:|:---:|
| **Persistence Baseline** (`lag_1`) | 3.9147 | 5.9484 | 0.9529 | *Reference* | *Reference* |
| **XGBoost Regressor** | 2.9752 | 5.0383 | 0.9662 | **24.00%** | **15.30%** |
| **Random Forest Regressor** *(Best Overall)* | **2.9138** | **4.8034** | **0.9693** | **25.57%** | **19.25%** |

### Metric Explanations
- **MAE (Mean Absolute Error)**: Measures average prediction error magnitude in vehicle units. Random Forest predicts within **2.91 vehicles** of the actual volume on average.
- **RMSE (Root Mean Squared Error)**: Penalizes large error outliers more severely. Random Forest achieves **4.80 vehicles**, demonstrating minimal large divergence.
- **$R^2$ Score**: Measures explained variance. Both ML models explain over **96.6%** of total vehicle volume variance on the test set.

### Granular Performance Breakdown by Junction

| Junction | Mean Test Volume | Model | MAE | RMSE | $R^2$ Score |
|:---:|:---:|---|:---:|:---:|:---:|
| **Junction 1** | 68.42 veh/h | Persistence Baseline<br>**Random Forest** *(Winner)*<br>XGBoost | 6.4533<br>**4.4038**<br>4.9210 | 8.3893<br>**6.4473**<br>7.3840 | 0.8856<br>**0.9324**<br>0.9113 |
| **Junction 2** | 24.36 veh/h | Persistence Baseline<br>Random Forest<br>**XGBoost** *(Winner)* | 3.0174<br>2.3473<br>**2.2404** | 3.8426<br>3.0068<br>**2.8710** | 0.8020<br>0.8788<br>**0.8895** |
| **Junction 3** | 17.60 veh/h | Persistence Baseline<br>Random Forest<br>**XGBoost** *(Winner)* | 3.8100<br>3.0479<br>**2.9135** | 6.8044<br>5.9125<br>**5.6903** | 0.6100<br>0.7055<br>**0.7272** |
| **Junction 4** | 7.06 veh/h | Persistence Baseline<br>Random Forest<br>**XGBoost** *(Winner)* | 2.3782<br>1.8561<br>**1.8258** | 3.1764<br>2.5928<br>**2.5286** | 0.2484<br>0.4992<br>**0.5237** |

### Winning Model Analysis
- **Random Forest Regressor** is the best overall model on this dataset. It achieves the lowest global MAE (2.91) and RMSE (4.80), driven by superior performance on high-volume Junction 1 where variance is greatest.
- **XGBoost Regressor** is closely competitive (MAE 2.98) and achieves slightly lower error on the smaller feeder routes (Junctions 2, 3, and 4).
- Both machine learning algorithms substantially outperform the persistence baseline across all four junctions.

---

## 11. Feature Importance Insights

Analysis of tree split gains and Gini importances reveals the dominant drivers of traffic:
1. `lag_1` (traffic at time $t$): Provides the primary immediate momentum anchor.
2. `rolling_mean_3` & `rolling_mean_6`: Smooth out high-frequency fluctuations to capture the short-term directional trend.
3. `lag_24` (traffic at same hour yesterday): Injects strong diurnal circadian rhythm.
4. `hour` & `sin_hour`/`cos_hour`: Encode regular rush-hour peaks (08:00-10:00 and 17:00-19:00).
5. `Junction` spatial indicators (`junction_1`, `junction_4`): Establish baseline corridor capacity.

---

## 12. How to Generate Predictions

### In Python Code (Notebook 04)
```python
from notebooks.predict_helper import (
    predict_traffic,
)  # or execute cells in Notebook 04

# Generate 1-hour-ahead forecast for Junction 1 at 2017-06-15 09:00
result = predict_traffic(
    junction=1,
    target_datetime="2017-06-15 09:00:00",
    history_df=df_history,
    model_name="random_forest",
)

print(result)
```
Output:
```python
{
    'status': 'success',
    'Junction': 1,
    'Forecast_Timestamp': '2017-06-15 09:00',
    'Reference_Timestamp': '2017-06-15 08:00',
    'Model': 'Random Forest Regressor',
    'Predicted_Vehicles': 68.3,
    'Immediate_Prior_Vehicles (lag_1)': 64,
    'Traffic_Category': 'High Traffic',
}
```

### Application-Defined Traffic Categories
Categories are derived from empirical terciles of the historical training dataset:
- **Junction 1**: Low (< 31 veh/h), Moderate (31–51 veh/h), High (> 51 veh/h)
- **Junction 2**: Low (< 10 veh/h), Moderate (10–16 veh/h), High (> 16 veh/h)
- **Junction 3**: Low (< 8 veh/h), Moderate (8–15 veh/h), High (> 15 veh/h)
- **Junction 4**: Low (< 5 veh/h), Moderate (5–8 veh/h), High (> 8 veh/h)

---

## 13. Known Limitations and Future Roadmap

### Known Limitations
1. **Historical Offline Scope**: Forecasts are generated from batch CSV records. Unexpected real-time incidents (accidents, sudden road closures) cannot be sensed without live telemetry.
2. **Missing Weather & Incident Data**: Adverse weather (rain, snow, ice) and construction closures strongly influence traffic but are absent in the Kaggle dataset.
3. **One-Hour Horizon**: The current pipeline is optimized for direct one-hour-ahead forecasting ($t+1$). Multi-step recursive forecasting ($t+6$, $t+24$) is not yet implemented.
4. **Truncated History for Junction 4**: Junction 4 observations only began in January 2017, providing fewer seasonal cycles for training.

### Future Roadmap
1. **Multi-Step Recursive Forecasting**: Extend feature engineering to support multi-horizon rollouts ($t+1$ to $t+12$ hours).
2. **External Data Enrichment**: Ingest meteorological conditions and holiday calendars.
3. **Deep Learning Sequence Models**: Benchmark Temporal Convolutional Networks (TCN) and LSTM architectures against tree models.
4. **REST API & Containerization**: Wrap the inference engine in a FastAPI service containerized with Docker.

