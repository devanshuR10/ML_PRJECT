import os
from pathlib import Path
import joblib

try:
    import streamlit as st
    cache_resource = st.cache_resource
except Exception:
    def cache_resource(func):
        return func

def get_root_dir() -> Path:
    if os.path.exists("models/random_forest_model.joblib"):
        return Path(".")
    elif os.path.exists("../models/random_forest_model.joblib"):
        return Path("..")
    current = Path(__file__).resolve().parent.parent
    if (current / "models" / "random_forest_model.joblib").exists():
        return current
    return Path(".")

@cache_resource
def load_trained_models():
    """
    Loads serialized Random Forest and XGBoost model artifacts.
    Returns:
        dict: {
            'rf': rf_model,
            'xgb': xgb_model,
            'rf_features': list of feature names,
            'xgb_features': list of feature names
        }
    """
    root = get_root_dir()
    rf_path = root / "models" / "random_forest_model.joblib"
    xgb_path = root / "models" / "xgboost_model.joblib"
    
    if not rf_path.exists():
        raise FileNotFoundError(f"Random Forest model artifact not found at {rf_path.resolve()}")
    if not xgb_path.exists():
        raise FileNotFoundError(f"XGBoost model artifact not found at {xgb_path.resolve()}")
    
    rf_model = joblib.load(rf_path)
    xgb_model = joblib.load(xgb_path)
    
    rf_features = list(rf_model.feature_names_in_) if hasattr(rf_model, 'feature_names_in_') else []
    xgb_features = list(xgb_model.feature_names_in_) if hasattr(xgb_model, 'feature_names_in_') else []
    
    return {
        'rf': rf_model,
        'xgb': xgb_model,
        'rf_features': rf_features,
        'xgb_features': xgb_features,
        'rf_path': str(rf_path.resolve()),
        'xgb_path': str(xgb_path.resolve())
    }
