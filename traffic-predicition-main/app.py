import os
from pathlib import Path
import datetime
import pandas as pd
import numpy as np
import streamlit as st

# Import backend modules
from src.data_loader import (
    load_raw_traffic_data,
    get_dataset_statistics,
    load_processed_test_data,
    load_model_evaluation_metrics,
    load_batch_predictions
)
from src.model_loader import load_trained_models
from src.prediction_service import (
    predict_traffic_volume,
    JUNCTION_THRESHOLDS
)
from src.analytics import (
    plot_longitudinal_traffic,
    plot_junction_volume_comparison,
    plot_diurnal_hourly_profile,
    plot_traffic_heatmap,
    plot_day_of_week_distribution,
    plot_model_benchmark_comparison,
    plot_actual_vs_predicted_scatter,
    plot_forecast_tracking_zoom,
    plot_residuals_distribution,
    plot_feature_importance_charts
)

# -----------------------------------------------------------------------------
# 1. STREAMLIT CONFIGURATION & THEMING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Traffic Intelligence Platform",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject Custom Dark CSS
def inject_custom_css():
    css_path = Path(__file__).resolve().parent / "assets" / "style.css"
    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        # Fallback inline CSS
        st.markdown("""
        <style>
        .stApp { background-color: #0B1120; color: #F8FAFC; }
        .metric-card { background: #0F172A; border: 1px solid #1E293B; border-radius: 10px; padding: 16px; margin-bottom: 12px; }
        .metric-label { font-size: 11px; text-transform: uppercase; color: #94A3B8; font-weight: 600; }
        .metric-value { font-size: 26px; font-weight: 700; color: #F8FAFC; }
        </style>
        """, unsafe_allow_html=True)

inject_custom_css()

# Initialize session state for prediction tracking
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# Load data and models safely
try:
    df_raw = load_raw_traffic_data()
    dataset_stats = get_dataset_statistics(df_raw)
    models_dict = load_trained_models()
    models_loaded = True
except Exception as e:
    st.error(f"Error initializing system assets: {e}")
    st.stop()

# -----------------------------------------------------------------------------
# 2. SIDEBAR NAVIGATION & SYSTEM STATUS
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div style="padding: 10px 0 20px 0; border-bottom: 1px solid #1E293B; margin-bottom: 15px;">
        <h2 style="margin: 0; color: #38BDF8; font-size: 20px; font-weight: 800; display: flex; align-items: center; gap: 8px;">
            🚦 Traffic Intelligence
        </h2>
        <p style="margin: 4px 0 0 0; color: #94A3B8; font-size: 12px;">AI-Powered Traffic Forecasting System</p>
    </div>
    """, unsafe_allow_html=True)

    page_nav = st.radio(
        "NAVIGATION MENU",
        options=[
            "📊 Overview Dashboard",
            "🔮 Traffic Prediction",
            "📈 Model Performance",
            "🕒 Historical Traffic Analysis",
            "🔍 Dataset Explorer"
        ],
        index=0
    )

    st.markdown("---")
    st.markdown("### System Architecture")
    st.markdown(f"""
    - **Dataset Scope**: 48,120 Records
    - **Time Horizon**: 20 Months
    - **Active Junctions**: 4 Highway Corridors
    - **Active ML Models**: Random Forest, XGBoost
    - **Winning Model**: Random Forest (R² = 0.969)
    """)

    st.markdown("---")
    st.markdown("""
    <div style="background: #0F172A; border: 1px solid #1E293B; border-radius: 8px; padding: 12px; font-size: 11px; color: #94A3B8;">
        <span style="color: #10B981; font-weight: bold;">● System Ready</span><br>
        Models & data pipelines loaded in memory.
    </div>
    """, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 3. PAGE 1: OVERVIEW DASHBOARD
# -----------------------------------------------------------------------------
if page_nav == "📊 Overview Dashboard":
    st.markdown("""
    <div class="app-header">
        <h1 class="app-title">Traffic Intelligence – Overview Dashboard</h1>
        <p class="app-subtitle">Real-time situational awareness and macroscopic traffic flow patterns across urban sensing corridors.</p>
    </div>
    """, unsafe_allow_html=True)

    # Top KPI Metrics Row
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Total Observations</div>
            <div class="metric-value">48,120</div>
            <div class="metric-delta" style="color:#10B981;">100% Complete (0 Nulls)</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Monitored Junctions</div>
            <div class="metric-value">4 Corridors</div>
            <div class="metric-delta" style="color:#38BDF8;">Continuous Sensing</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Average Volume</div>
            <div class="metric-value">{dataset_stats['mean_vehicles']} <span style="font-size:14px; color:#94A3B8;">veh/h</span></div>
            <div class="metric-delta" style="color:#A78BFA;">Median: {dataset_stats['median_vehicles']} veh/h</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Peak Volume Recorded</div>
            <div class="metric-value">{dataset_stats['max_vehicles']} <span style="font-size:14px; color:#94A3B8;">veh/h</span></div>
            <div class="metric-delta" style="color:#EF4444;">Junction 3 Surge</div>
        </div>
        """, unsafe_allow_html=True)
    with c5:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Best ML Model (R²)</div>
            <div class="metric-value">0.9693</div>
            <div class="metric-delta" style="color:#10B981;">Random Forest</div>
        </div>
        """, unsafe_allow_html=True)

    # Junction Capacity Snapshot Cards
    st.markdown("### Corridor Volume Profiles")
    j_cols = st.columns(4)
    for idx, j in enumerate([1, 2, 3, 4]):
        sub = df_raw[df_raw['Junction'] == j]
        m_mean = sub['Vehicles'].mean()
        m_max = sub['Vehicles'].max()
        j_info = JUNCTION_THRESHOLDS[j]
        with j_cols[idx]:
            st.markdown(f"""
            <div class="metric-card" style="border-top: 3px solid {['#38BDF8', '#F59E0B', '#10B981', '#EC4899'][idx]};">
                <div style="font-weight:700; color:#F8FAFC; font-size:14px; margin-bottom:4px;">Junction {j}</div>
                <div style="font-size:11px; color:#94A3B8; margin-bottom:10px;">{j_info['name'].split('(')[1].replace(')', '')}</div>
                <div style="font-size:20px; font-weight:700; color:#38BDF8;">{m_mean:.1f} <span style="font-size:12px; color:#94A3B8;">avg veh/h</span></div>
                <div style="font-size:11px; color:#94A3B8; margin-top:4px;">Max Peak: <strong style="color:#F8FAFC;">{m_max}</strong> veh/h</div>
            </div>
            """, unsafe_allow_html=True)

    # Longitudinal Traffic Time-Series Chart
    st.markdown("---")
    st.markdown("### Longitudinal Traffic Volume Overview")
    t_col1, t_col2 = st.columns([3, 1])
    with t_col2:
        rolling_sel = st.selectbox(
            "Smoothing Window:",
            options=[("Hourly (Raw Unsmoothed)", 1), ("24-Hour Rolling Mean", 24), ("7-Day Moving Average", 168), ("14-Day Moving Average", 336)],
            format_func=lambda x: x[0],
            index=2
        )
        j_filter = st.multiselect("Select Junctions to Display:", options=[1, 2, 3, 4], default=[1, 2, 3, 4])
        
    with t_col1:
        if j_filter:
            fig_long = plot_longitudinal_traffic(df_raw, selected_junctions=j_filter, rolling_hours=rolling_sel[1])
            st.plotly_chart(fig_long, use_container_width=True)
        else:
            st.info("Please select at least one junction to render the time-series plot.")

    # Two column analytics grid
    g_col1, g_col2 = st.columns(2)
    with g_col1:
        st.markdown("### Diurnal Commuter Curves (Hour 0 to 23)")
        fig_diurnal = plot_diurnal_hourly_profile(df_raw, selected_junctions=[1, 2, 3, 4])
        st.plotly_chart(fig_diurnal, use_container_width=True)
        
    with g_col2:
        st.markdown("### Traffic Distribution Across Junctions")
        fig_box = plot_junction_volume_comparison(df_raw)
        st.plotly_chart(fig_box, use_container_width=True)

    # Heatmap Section
    st.markdown("---")
    hm_col1, hm_col2 = st.columns([1, 3])
    with hm_col1:
        st.markdown("### Congestion Density")
        st.write("2D heatmaps illuminate recurrent congestion hot-zones across days of the week and hours of the day.")
        heat_junc = st.selectbox("Select Junction for Heatmap:", options=[1, 2, 3, 4], index=0)
    with hm_col2:
        fig_hm = plot_traffic_heatmap(df_raw, junction=heat_junc)
        st.plotly_chart(fig_hm, use_container_width=True)


# -----------------------------------------------------------------------------
# 4. PAGE 2: TRAFFIC PREDICTION (CORE ENGINE)
# -----------------------------------------------------------------------------
elif page_nav == "🔮 Traffic Prediction":
    st.markdown("""
    <div class="app-header">
        <h1 class="app-title">1-Hour-Ahead Traffic Volume Forecasting Engine</h1>
        <p class="app-subtitle">Real-time inference pipeline executing leak-free feature construction and point forecasts using verified ML models.</p>
    </div>
    """, unsafe_allow_html=True)

    pred_c1, pred_c2 = st.columns([1, 1.3])

    with pred_c1:
        st.markdown("### Configure Forecasting Parameters")
        
        # Scenario Quick Presets
        st.markdown("**Quick Scenario Presets:**")
        preset_cols = st.columns(2)
        preset_choice = None
        with preset_cols[0]:
            if st.button("☀️ Morning Rush (09:00)", use_container_width=True):
                st.session_state.sel_date = datetime.date(2017, 6, 20)
                st.session_state.sel_hour = 9
                st.session_state.sel_junc = 1
            if st.button("🚗 Weekend Surge (15:00)", use_container_width=True):
                st.session_state.sel_date = datetime.date(2017, 6, 24)
                st.session_state.sel_hour = 15
                st.session_state.sel_junc = 2
        with preset_cols[1]:
            if st.button("🌆 Evening Peak (18:00)", use_container_width=True):
                st.session_state.sel_date = datetime.date(2017, 6, 20)
                st.session_state.sel_hour = 18
                st.session_state.sel_junc = 1
            if st.button("🌙 Overnight Low (02:00)", use_container_width=True):
                st.session_state.sel_date = datetime.date(2017, 6, 20)
                st.session_state.sel_hour = 2
                st.session_state.sel_junc = 1

        # Inputs
        sel_junc = st.selectbox(
            "Select Monitored Junction:",
            options=[1, 2, 3, 4],
            format_func=lambda j: f"Junction {j} — {JUNCTION_THRESHOLDS[j]['name'].split('(')[1].replace(')', '')}",
            index=st.session_state.get('sel_junc', 1) - 1
        )
        
        sel_model = st.radio(
            "Select Machine Learning Model:",
            options=[("Random Forest Regressor (Recommended)", "rf"), ("XGBoost Regressor", "xgb")],
            format_func=lambda x: x[0],
            index=0
        )
        
        # Date and Time Selection
        default_date = st.session_state.get('sel_date', datetime.date(2017, 6, 20))
        target_date = st.date_input(
            "Select Target Forecast Date:",
            value=default_date,
            min_value=datetime.date(2015, 11, 8),
            max_value=datetime.date(2017, 6, 30)
        )
        
        default_hour = st.session_state.get('sel_hour', 18)
        target_hour = st.slider(
            "Select Target Forecast Hour (24-Hour Format):",
            min_value=0,
            max_value=23,
            value=default_hour,
            format="%02d:00"
        )
        
        target_timestamp_str = f"{target_date.strftime('%Y-%m-%d')} {target_hour:02d}:00:00"
        st.markdown(f"**Target Prediction Timestamp:** `{target_timestamp_str}`")
        
        predict_btn = st.button("🚀 PREDICT NEXT HOUR", type="primary", use_container_width=True)

    with pred_c2:
        st.markdown("### Forecast Results & Decision Support")
        
        # Run prediction on click or default initial load
        if predict_btn or "last_prediction" not in st.session_state:
            with st.spinner("Reconstructing feature matrix and evaluating model..."):
                res = predict_traffic_volume(
                    junction=sel_junc,
                    target_datetime=target_timestamp_str,
                    df_history=df_raw,
                    model_choice=sel_model[1]
                )
                st.session_state.last_prediction = res
                if res['status'] == 'success':
                    # Append to session history (avoid duplicate consecutive entries)
                    st.session_state.prediction_history.insert(0, {
                        'Timestamp': res['target_timestamp'],
                        'Junction': res['junction'],
                        'Model': res['model_name'],
                        'Predicted': res['predicted_vehicles'],
                        'Actual': res['actual_vehicles'],
                        'Error': res['absolute_error'],
                        'Category': res['traffic_category']
                    })
        else:
            res = st.session_state.last_prediction

        if res['status'] == 'error':
            st.error(f"⚠️ Validation Warning: {res['message']}")
        else:
            cat_color = res['category_color']
            
            # Prominent Result Card
            st.markdown(f"""
            <div class="prediction-hero-card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                    <span style="color: #94A3B8; font-size: 13px; font-weight: 600; text-transform: uppercase;">
                        Predicted Vehicle Traffic (t+1)
                    </span>
                    <span class="pred-badge" style="background-color: {cat_color}; color: white;">
                        {res['traffic_category']}
                    </span>
                </div>
                <div class="pred-val-display">
                    {res['predicted_vehicles']} <span style="font-size: 22px; font-weight: 500; color: #94A3B8;">vehicles / hour</span>
                </div>
                <div style="font-size: 13px; color: #CBD5E0; margin-top: 8px;">
                    Target Window: <strong>{res['target_timestamp']}</strong> | Reference Time (t): <strong>{res['origin_timestamp']}</strong>
                </div>
                <hr style="border:0; border-top: 1px solid #334155; margin: 18px 0;">
                <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px;">
                    <div>
                        <div style="font-size: 11px; color: #94A3B8; font-weight: 600;">ACTIVE MODEL</div>
                        <div style="font-size: 13px; color: #F8FAFC; font-weight: bold; margin-top: 2px;">{res['model_name']}</div>
                    </div>
                    <div>
                        <div style="font-size: 11px; color: #94A3B8; font-weight: 600;">CORRIDOR</div>
                        <div style="font-size: 13px; color: #F8FAFC; font-weight: bold; margin-top: 2px;">Junction {res['junction']}</div>
                    </div>
                    <div>
                        <div style="font-size: 11px; color: #94A3B8; font-weight: 600;">TRAFFIC STATUS</div>
                        <div style="font-size: 13px; color: {cat_color}; font-weight: bold; margin-top: 2px;">{res['status_tag']}</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Contextual Signal Indicators
            st.markdown("#### Autoregressive Context & Historical Drivers")
            ctx1, ctx2, ctx3, ctx4 = st.columns(4)
            with ctx1:
                st.metric("Prior Hour Traffic (t)", f"{res['lag_1']} veh")
            with ctx2:
                st.metric("Yesterday Same Hour (t-23)", f"{res['lag_24']} veh")
            with ctx3:
                st.metric("24h Moving Average", f"{res['rolling_mean_24']} veh")
            with ctx4:
                if res['actual_vehicles'] is not None:
                    st.metric("Actual Ground Truth", f"{res['actual_vehicles']} veh", delta=f"{res['predicted_vehicles'] - res['actual_vehicles']:+.1f} error")
                else:
                    st.metric("24h Volatility (Std)", f"{res['rolling_std_24']} veh")

    # Session Prediction History Table
    st.markdown("---")
    st.markdown("### Session Prediction Audit Log")
    if st.session_state.prediction_history:
        history_df = pd.DataFrame(st.session_state.prediction_history).drop_duplicates()
        st.dataframe(history_df, use_container_width=True)
        csv_hist = history_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            "📥 Download Prediction History (CSV)",
            data=csv_hist,
            file_name="session_traffic_predictions.csv",
            mime="text/csv"
        )
    else:
        st.info("No predictions executed during this session yet.")


# -----------------------------------------------------------------------------
# 5. PAGE 3: MODEL PERFORMANCE & BENCHMARKS
# -----------------------------------------------------------------------------
elif page_nav == "📈 Model Performance":
    st.markdown("""
    <div class="app-header">
        <h1 class="app-title">Machine Learning Model Benchmarking & Validation</h1>
        <p class="app-subtitle">Comparative evaluation of Persistence Baseline, Random Forest Regressor, and XGBoost Regressor on the independent held-out test partition.</p>
    </div>
    """, unsafe_allow_html=True)

    comparison_df = load_model_evaluation_metrics()
    test_features_df = load_processed_test_data()

    # Model Benchmark Cards
    if not comparison_df.empty:
        st.markdown("### Global Test Evaluation Results (Held-Out: April – June 2017)")
        st.dataframe(
            comparison_df.style.highlight_min(subset=['MAE', 'RMSE'], color='#1E3A8A').highlight_max(subset=['R2_Score'], color='#065F46'),
            use_container_width=True
        )

        fig_bars = plot_model_benchmark_comparison(comparison_df)
        st.plotly_chart(fig_bars, use_container_width=True)

    # Parity Plot & Residual Error Distribution
    st.markdown("---")
    st.markdown("### Forecast Error Diagnostics")
    c_diag1, c_diag2 = st.columns(2)
    
    if not test_features_df.empty:
        # Generate predictions on test features if not present
        if 'pred_rf' not in test_features_df.columns and 'rf' in models_dict:
            test_features_df['pred_rf'] = models_dict['rf'].predict(test_features_df[models_dict['rf_features']])
        if 'pred_xgb' not in test_features_df.columns and 'xgb' in models_dict:
            test_features_df['pred_xgb'] = models_dict['xgb'].predict(test_features_df[models_dict['xgb_features']])
            
        with c_diag1:
            fig_scatter = plot_actual_vs_predicted_scatter(test_features_df)
            st.plotly_chart(fig_scatter, use_container_width=True)
            
        with c_diag2:
            fig_res = plot_residuals_distribution(test_features_df)
            st.plotly_chart(fig_res, use_container_width=True)

    # Time-Series Tracking Zoom
    st.markdown("---")
    st.markdown("### Chronological Test Tracking Zoom (14-Day Window)")
    z_junc = st.selectbox("Select Junction for Forecast Tracking:", options=[1, 2, 3, 4], index=0)
    if not test_features_df.empty:
        fig_zoom = plot_forecast_tracking_zoom(test_features_df, junction=z_junc)
        st.plotly_chart(fig_zoom, use_container_width=True)

    # Feature Importance
    st.markdown("---")
    st.markdown("### Model Interpretability: Feature Importance Comparison")
    if 'rf' in models_dict and 'xgb' in models_dict:
        fig_feat = plot_feature_importance_charts(models_dict['rf'], models_dict['xgb'], models_dict['rf_features'])
        st.plotly_chart(fig_feat, use_container_width=True)


# -----------------------------------------------------------------------------
# 6. PAGE 4: HISTORICAL TRAFFIC ANALYSIS
# -----------------------------------------------------------------------------
elif page_nav == "🕒 Historical Traffic Analysis":
    st.markdown("""
    <div class="app-header">
        <h1 class="app-title">Historical Traffic Pattern & Commuting Dynamics</h1>
        <p class="app-subtitle">Deep exploratory profiling of diurnal rhythms, day-of-week trends, and traffic congestion bottlenecks.</p>
    </div>
    """, unsafe_allow_html=True)

    # Filtering Controls
    st.markdown("### Filter Historical Observations")
    f_c1, f_c2 = st.columns([1, 2])
    with f_c1:
        hist_juncs = st.multiselect("Select Junctions:", options=[1, 2, 3, 4], default=[1, 2, 3, 4])
    with f_c2:
        date_range = st.date_input(
            "Select Historical Date Range:",
            value=[datetime.date(2016, 1, 1), datetime.date(2017, 6, 30)],
            min_value=datetime.date(2015, 11, 1),
            max_value=datetime.date(2017, 6, 30)
        )

    if isinstance(date_range, list) and len(date_range) == 2:
        filtered_df = df_raw[
            (df_raw['Junction'].isin(hist_juncs)) &
            (df_raw['Date'] >= date_range[0]) &
            (df_raw['Date'] <= date_range[1])
        ]
    else:
        filtered_df = df_raw[df_raw['Junction'].isin(hist_juncs)]

    # Filtered KPI metrics
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Filtered Records", f"{len(filtered_df):,}")
    with k2:
        st.metric("Filtered Mean Volume", f"{filtered_df['Vehicles'].mean():.1f} veh/h")
    with k3:
        st.metric("Filtered Max Peak", f"{filtered_df['Vehicles'].max():.0f} veh/h")
    with k4:
        st.metric("Rush Hour Avg Volume", f"{filtered_df[filtered_df['IsRushHour'] == 1]['Vehicles'].mean():.1f} veh/h")

    # Diurnal & Day of Week Charts
    st.markdown("---")
    h_c1, h_c2 = st.columns(2)
    with h_c1:
        st.markdown("#### Diurnal Commuter Flow (Hour 00:00 to 23:00)")
        fig_diur = plot_diurnal_hourly_profile(filtered_df, selected_junctions=hist_juncs)
        st.plotly_chart(fig_diur, use_container_width=True)
    with h_c2:
        st.markdown("#### Weekly Volume Distribution (Monday – Sunday)")
        fig_dow = plot_day_of_week_distribution(filtered_df, selected_junctions=hist_juncs)
        st.plotly_chart(fig_dow, use_container_width=True)

    # Top Peak Hours Table
    st.markdown("---")
    st.markdown("#### Top 10 Congestion Peak Periods in Selection")
    top_peaks = filtered_df.sort_values(by='Vehicles', ascending=False).head(10)[['DateTime', 'Junction', 'Vehicles', 'DayOfWeek', 'IsRushHour']]
    st.dataframe(top_peaks, use_container_width=True)


# -----------------------------------------------------------------------------
# 7. PAGE 5: DATASET EXPLORER
# -----------------------------------------------------------------------------
elif page_nav == "🔍 Dataset Explorer":
    st.markdown("""
    <div class="app-header">
        <h1 class="app-title">Dataset Explorer & Data Quality Audit</h1>
        <p class="app-subtitle">Detailed inspection of raw sensor observations, schemas, null values, and summary statistics.</p>
    </div>
    """, unsafe_allow_html=True)

    # Data Quality Cards
    dq1, dq2, dq3, dq4 = st.columns(4)
    with dq1:
        st.metric("Total Records", f"{dataset_stats['total_records']:,}")
    with dq2:
        st.metric("Missing (Null) Values", f"{dataset_stats['missing_values']}", delta="0.0% Missing")
    with dq3:
        st.metric("Duplicate Rows", f"{dataset_stats['duplicates']}", delta="0.0% Duplicates")
    with dq4:
        st.metric("Recorded Timespan", f"{dataset_stats['total_days']} Days")

    st.markdown("---")
    st.markdown("### Raw Sensor Data Preview")
    rows_to_show = st.slider("Select rows to preview:", min_value=10, max_value=200, value=25, step=10)
    st.dataframe(df_raw[['DateTime', 'Junction', 'Vehicles', 'ID', 'Hour', 'DayOfWeek', 'IsWeekend', 'IsRushHour']].head(rows_to_show), use_container_width=True)

    # Descriptive Statistics
    st.markdown("---")
    st.markdown("### Descriptive Statistics by Junction")
    st.dataframe(dataset_stats['junction_summary'], use_container_width=True)

    # CSV Download Section
    st.markdown("---")
    st.markdown("### Export Data")
    csv_bytes = df_raw[['DateTime', 'Junction', 'Vehicles', 'ID']].head(5000).to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Dataset Sample (CSV)",
        data=csv_bytes,
        file_name="traffic_dataset_sample.csv",
        mime="text/csv"
    )
