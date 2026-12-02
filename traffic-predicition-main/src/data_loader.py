import os
from pathlib import Path
import pandas as pd
import numpy as np

try:
    import streamlit as st
    cache_data = st.cache_data
except Exception:
    def cache_data(func):
        return func

# Robust Root Path Resolution
def get_root_dir() -> Path:
    if os.path.exists("traffic.csv"):
        return Path(".")
    elif os.path.exists("../traffic.csv"):
        return Path("..")
    current = Path(__file__).resolve().parent.parent
    if (current / "traffic.csv").exists():
        return current
    return Path(".")

@cache_data
def load_raw_traffic_data() -> pd.DataFrame:
    """Loads and preprocesses raw historical traffic data from traffic.csv."""
    root = get_root_dir()
    csv_path = root / "traffic.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"traffic.csv not found at {csv_path.resolve()}")
    
    df = pd.read_csv(csv_path)
    df['DateTime'] = pd.to_datetime(df['DateTime'])
    df = df.sort_values(by=['Junction', 'DateTime']).reset_index(drop=True)
    
    # Feature enhancements for quick analytics
    df['Hour'] = df['DateTime'].dt.hour
    df['DayOfWeek'] = df['DateTime'].dt.day_name()
    df['DayOfWeekIdx'] = df['DateTime'].dt.dayofweek
    df['Month'] = df['DateTime'].dt.month_name()
    df['MonthIdx'] = df['DateTime'].dt.month
    df['Year'] = df['DateTime'].dt.year
    df['Date'] = df['DateTime'].dt.date
    df['IsWeekend'] = df['DayOfWeekIdx'].isin([5, 6]).astype(int)
    df['IsRushHour'] = ((df['IsWeekend'] == 0) & (df['Hour'].isin([8, 9, 10, 17, 18, 19]))).astype(int)
    
    return df

@cache_data
def get_dataset_statistics(df: pd.DataFrame) -> dict:
    """Returns high-level metadata and descriptive stats for the dataset."""
    min_date = df['DateTime'].min()
    max_date = df['DateTime'].max()
    total_records = len(df)
    unique_junctions = sorted(df['Junction'].unique().tolist())
    
    junction_summary = df.groupby('Junction').agg(
        Records=('Vehicles', 'count'),
        Start_Date=('DateTime', 'min'),
        End_Date=('DateTime', 'max'),
        Mean_Volume=('Vehicles', 'mean'),
        Median_Volume=('Vehicles', 'median'),
        Std_Volume=('Vehicles', 'std'),
        Min_Volume=('Vehicles', 'min'),
        Max_Volume=('Vehicles', 'max')
    ).reset_index()
    
    return {
        'total_records': total_records,
        'min_date': min_date,
        'max_date': max_date,
        'total_days': (max_date - min_date).days,
        'junctions': unique_junctions,
        'mean_vehicles': round(df['Vehicles'].mean(), 2),
        'median_vehicles': round(df['Vehicles'].median(), 2),
        'max_vehicles': int(df['Vehicles'].max()),
        'missing_values': int(df.isnull().sum().sum()),
        'duplicates': int(df.duplicated(subset=['DateTime', 'Junction']).sum()),
        'junction_summary': junction_summary
    }

@cache_data
def load_processed_test_data() -> pd.DataFrame:
    """Loads the test feature set exported during Notebook 02."""
    root = get_root_dir()
    test_path = root / "data" / "processed" / "test_features.csv"
    if not test_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(test_path)
    df['DateTime'] = pd.to_datetime(df['DateTime'])
    return df

@cache_data
def load_model_evaluation_metrics() -> pd.DataFrame:
    """Loads the model benchmark results exported from Notebook 03."""
    root = get_root_dir()
    metrics_path = root / "results" / "model_comparison.csv"
    if not metrics_path.exists():
        metrics_path = root / "results" / "evaluation_metrics.csv"
    if not metrics_path.exists():
        return pd.DataFrame()
    return pd.read_csv(metrics_path)

@cache_data
def load_batch_predictions() -> pd.DataFrame:
    """Loads batch predictions exported from Notebook 04."""
    root = get_root_dir()
    pred_path = root / "results" / "predictions.csv"
    if not pred_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(pred_path)
    df['DateTime'] = pd.to_datetime(df['DateTime'])
    return df
