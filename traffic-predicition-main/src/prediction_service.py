import pandas as pd
import numpy as np
from src.model_loader import load_trained_models

# Empirical terciles per junction computed from training data (DateTime < 2017-04-01)
JUNCTION_THRESHOLDS = {
    1: {'low_upper': 31.0, 'high_lower': 51.0, 'name': 'Junction 1 (Primary Arterial Corridor)'},
    2: {'low_upper': 10.0, 'high_lower': 16.0, 'name': 'Junction 2 (Secondary Feeder Route)'},
    3: {'low_upper': 8.0,  'high_lower': 15.0, 'name': 'Junction 3 (Surge & Event Route)'},
    4: {'low_upper': 5.0,  'high_lower': 8.0,  'name': 'Junction 4 (Local Access Corridor)'}
}

def classify_traffic_volume(junction: int, predicted_vehicles: float):
    """Classifies predicted vehicle volume into Low, Moderate, or High congestion tiers."""
    threshold = JUNCTION_THRESHOLDS.get(junction, {'low_upper': 11.0, 'high_lower': 22.0})
    val = float(predicted_vehicles)
    
    if val < threshold['low_upper']:
        return "Low Traffic", "#10b981", "Optimal Flow"
    elif val <= threshold['high_lower']:
        return "Moderate Traffic", "#f59e0b", "Normal Congestion"
    else:
        return "High Traffic", "#ef4444", "Severe Congestion Alert"

def predict_traffic_volume(
    junction: int,
    target_datetime,
    df_history: pd.DataFrame,
    model_choice: str = "rf"
) -> dict:
    """
    Executes real-time 1-hour-ahead traffic volume forecasting.
    
    Parameters:
        junction (int): Junction identifier (1, 2, 3, or 4).
        target_datetime: Future hour t+1 to forecast.
        df_history (pd.DataFrame): Historical traffic records.
        model_choice (str): 'rf' for Random Forest, 'xgb' for XGBoost.
        
    Returns:
        dict: Detailed prediction results, diagnostics, and metadata.
    """
    target_dt = pd.to_datetime(target_datetime)
    
    # 1. Junction validation
    if junction not in [1, 2, 3, 4]:
        return {
            "status": "error",
            "message": f"Invalid Junction '{junction}'. Supported junctions are 1, 2, 3, and 4."
        }
    
    # Prediction origin t is 1 hour before target forecast hour t+1
    current_t = target_dt - pd.Timedelta(hours=1)
    
    # 2. Extract historical records for this junction up to current_t
    j_hist = df_history[(df_history['Junction'] == junction) & (df_history['DateTime'] <= current_t)].sort_values('DateTime')
    
    # 3. Check historical depth requirement (minimum 168 hours / 1 week)
    if len(j_hist) < 168:
        earliest_avail = df_history[df_history['Junction'] == junction]['DateTime'].min()
        return {
            "status": "error",
            "message": (
                f"Insufficient historical data to construct 168-hour lag features for Junction {junction}. "
                f"Earliest available data starts at {earliest_avail}. Please select a target timestamp after "
                f"{earliest_avail + pd.Timedelta(hours=168)}."
            )
        }
    
    # 4. Check for temporal continuity
    latest_hist_dt = j_hist['DateTime'].iloc[-1]
    if latest_hist_dt != current_t:
        return {
            "status": "error",
            "message": (
                f"Historical continuity gap: Expected the most recent observation at {current_t}, "
                f"but the latest record available in dataset is {latest_hist_dt}. "
                "Feature calculation requires unbroken hourly records directly preceding the forecast hour."
            )
        }
    
    # Extract past series values
    v_series = j_hist['Vehicles'].values
    
    # 5. Compute autoregressive lags relative to target_dt
    lag_1 = float(v_series[-1])     # traffic at current_t
    lag_2 = float(v_series[-2])     # traffic at t-1
    lag_3 = float(v_series[-3])     # traffic at t-2
    lag_24 = float(v_series[-24])   # traffic at t-23 (yesterday same hour)
    lag_168 = float(v_series[-168]) # traffic at t-167 (last week same hour)
    
    # 6. Compute rolling window statistics on past observations (up to current_t)
    rolling_mean_3 = float(np.mean(v_series[-3:]))
    rolling_mean_6 = float(np.mean(v_series[-6:]))
    rolling_mean_24 = float(np.mean(v_series[-24:]))
    rolling_std_24 = float(np.std(v_series[-24:], ddof=1)) if len(v_series[-24:]) > 1 else 0.0
    rolling_min_24 = float(np.min(v_series[-24:]))
    rolling_max_24 = float(np.max(v_series[-24:]))
    
    # 7. Compute deterministic calendar features of the target forecast hour
    hour = int(target_dt.hour)
    dayofweek = int(target_dt.dayofweek)
    day = int(target_dt.day)
    month = int(target_dt.month)
    is_weekend = int(dayofweek in [5, 6])
    is_rush_hour = int((is_weekend == 0) and (hour in [8, 9, 10, 17, 18, 19]))
    
    # 8. Compute cyclical harmonic features
    sin_hour = float(np.sin(2 * np.pi * hour / 24.0))
    cos_hour = float(np.cos(2 * np.pi * hour / 24.0))
    sin_dayofweek = float(np.sin(2 * np.pi * dayofweek / 7.0))
    cos_dayofweek = float(np.cos(2 * np.pi * dayofweek / 7.0))
    sin_month = float(np.sin(2 * np.pi * month / 12.0))
    cos_month = float(np.cos(2 * np.pi * month / 12.0))
    
    # 9. Assemble feature dictionary matching exact schema
    feature_dict = {
        'Junction': junction,
        'hour': hour,
        'dayofweek': dayofweek,
        'day': day,
        'month': month,
        'is_weekend': is_weekend,
        'is_rush_hour': is_rush_hour,
        'sin_hour': sin_hour,
        'cos_hour': cos_hour,
        'sin_dayofweek': sin_dayofweek,
        'cos_dayofweek': cos_dayofweek,
        'sin_month': sin_month,
        'cos_month': cos_month,
        'lag_1': lag_1,
        'lag_2': lag_2,
        'lag_3': lag_3,
        'lag_24': lag_24,
        'lag_168': lag_168,
        'rolling_mean_3': rolling_mean_3,
        'rolling_mean_6': rolling_mean_6,
        'rolling_mean_24': rolling_mean_24,
        'rolling_std_24': rolling_std_24,
        'rolling_min_24': rolling_min_24,
        'rolling_max_24': rolling_max_24,
        'junction_1': int(junction == 1),
        'junction_2': int(junction == 2),
        'junction_3': int(junction == 3),
        'junction_4': int(junction == 4)
    }
    
    # 10. Load models
    models_dict = load_trained_models()
    
    if model_choice.lower() in ['random_forest', 'rf']:
        model = models_dict['rf']
        expected_features = models_dict['rf_features']
        active_model_name = "Random Forest Regressor"
    else:
        model = models_dict['xgb']
        expected_features = models_dict['xgb_features']
        active_model_name = "XGBoost Regressor"
        
    X_pred = pd.DataFrame([feature_dict])[expected_features]
    
    # 11. Run inference
    raw_pred = float(model.predict(X_pred)[0])
    pred_val = max(0.0, raw_pred)
    
    # 12. Categorize volume
    category, color_hex, status_tag = classify_traffic_volume(junction, pred_val)
    
    # 13. Check if actual observation exists in ground truth
    actual_match = df_history[(df_history['Junction'] == junction) & (df_history['DateTime'] == target_dt)]
    actual_val = int(actual_match['Vehicles'].iloc[0]) if len(actual_match) > 0 else None
    error_val = round(abs(actual_val - pred_val), 1) if actual_val is not None else None
    
    return {
        "status": "success",
        "junction": junction,
        "junction_name": JUNCTION_THRESHOLDS[junction]['name'],
        "target_timestamp": target_dt.strftime("%Y-%m-%d %H:00"),
        "origin_timestamp": current_t.strftime("%Y-%m-%d %H:00"),
        "model_name": active_model_name,
        "predicted_vehicles": round(pred_val, 1),
        "predicted_vehicles_int": int(round(pred_val)),
        "actual_vehicles": actual_val,
        "absolute_error": error_val,
        "traffic_category": category,
        "category_color": color_hex,
        "status_tag": status_tag,
        "lag_1": int(lag_1),
        "lag_24": int(lag_24),
        "lag_168": int(lag_168),
        "rolling_mean_24": round(rolling_mean_24, 1),
        "rolling_std_24": round(rolling_std_24, 1),
        "is_weekend": bool(is_weekend),
        "is_rush_hour": bool(is_rush_hour)
    }
