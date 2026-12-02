import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Dark theme visual styling palette
THEME_LAYOUT = {
    'paper_bgcolor': 'rgba(15, 23, 42, 0.0)',
    'plot_bgcolor': 'rgba(15, 23, 42, 0.6)',
    'font': {'family': 'Inter, Segoe UI, sans-serif', 'color': '#F8FAFC', 'size': 12},
    'margin': {'l': 40, 'r': 20, 't': 45, 'b': 40},
    'hovermode': 'x unified'
}

JUNCTION_COLORS = {
    1: '#38BDF8',  # Sky Blue
    2: '#F59E0B',  # Amber
    3: '#10B981',  # Emerald Green
    4: '#EC4899'   # Pink / Rose
}

def plot_longitudinal_traffic(df: pd.DataFrame, selected_junctions=None, rolling_hours: int = 168):
    """Generates an interactive longitudinal traffic time-series with range slider."""
    if selected_junctions is None:
        selected_junctions = [1, 2, 3, 4]
        
    filtered = df[df['Junction'].isin(selected_junctions)].copy()
    
    fig = go.Figure()
    
    for j in sorted(selected_junctions):
        j_data = filtered[filtered['Junction'] == j].sort_values('DateTime')
        if rolling_hours > 1:
            series = j_data.set_index('DateTime')['Vehicles'].rolling(f'{rolling_hours}h').mean()
            y_vals = series.values
            label = f"Junction {j} ({rolling_hours}h Rolling Mean)"
        else:
            y_vals = j_data['Vehicles'].values
            label = f"Junction {j} (Hourly Volume)"
            
        fig.add_trace(go.Scatter(
            x=j_data['DateTime'],
            y=y_vals,
            name=label,
            mode='lines',
            line={'color': JUNCTION_COLORS.get(j, '#94A3B8'), 'width': 2},
            hovertemplate="<b>%{x|%Y-%m-%d %H:00}</b><br>Volume: %{y:.1f} vehicles<extra></extra>"
        ))
        
    fig.update_layout(
        **THEME_LAYOUT,
        title={'text': "<b>Longitudinal Traffic Volume Overview (Nov 2015 – Jun 2017)</b>", 'font': {'size': 14}},
        xaxis={'title': "Observation Date", 'gridcolor': '#1E293B', 'rangeslider': {'visible': True, 'bgcolor': '#0F172A'}},
        yaxis={'title': "Hourly Vehicle Count", 'gridcolor': '#1E293B'},
        legend={'orientation': 'h', 'y': 1.12, 'x': 0.0, 'bgcolor': 'rgba(15,23,42,0.7)'}
    )
    return fig

def plot_junction_volume_comparison(df: pd.DataFrame):
    """Generates a comparison of traffic distributions across junctions."""
    fig = px.box(
        df,
        x='Junction',
        y='Vehicles',
        color='Junction',
        color_discrete_map={j: JUNCTION_COLORS[j] for j in [1, 2, 3, 4]},
        points=False
    )
    
    # Overlay mean markers
    means = df.groupby('Junction')['Vehicles'].mean().reset_index()
    fig.add_trace(go.Scatter(
        x=means['Junction'],
        y=means['Vehicles'],
        mode='markers+text',
        name='Mean Volume',
        text=[f"Mean: {m:.1f}" for m in means['Vehicles']],
        textposition='top center',
        marker={'symbol': 'diamond', 'size': 10, 'color': '#F8FAFC'}
    ))
    
    fig.update_layout(
        **THEME_LAYOUT,
        title={'text': "<b>Traffic Volume Distribution by Junction</b>", 'font': {'size': 14}},
        xaxis={'title': "Junction Identifier", 'tickvals': [1, 2, 3, 4], 'gridcolor': '#1E293B'},
        yaxis={'title': "Vehicles / Hour", 'gridcolor': '#1E293B'},
        showlegend=False
    )
    return fig

def plot_diurnal_hourly_profile(df: pd.DataFrame, selected_junctions=None):
    """Plots average diurnal hourly commuter profile (0 to 23)."""
    if selected_junctions is None:
        selected_junctions = [1, 2, 3, 4]
        
    hourly = df[df['Junction'].isin(selected_junctions)].groupby(['Junction', 'Hour'])['Vehicles'].mean().reset_index()
    
    fig = go.Figure()
    for j in sorted(selected_junctions):
        j_sub = hourly[hourly['Junction'] == j]
        fig.add_trace(go.Scatter(
            x=j_sub['Hour'],
            y=j_sub['Vehicles'],
            mode='lines+markers',
            name=f"Junction {j}",
            line={'color': JUNCTION_COLORS.get(j, '#94A3B8'), 'width': 2.5},
            marker={'size': 6},
            hovertemplate="Hour %{x}:00<br>Average: %{y:.1f} vehicles<extra></extra>"
        ))
        
    # Commuter rush hour highlight zones
    fig.add_vrect(x0=7.5, x1=10.5, fillcolor="#38BDF8", opacity=0.08, line_width=0, annotation_text="Morning Rush", annotation_position="top left")
    fig.add_vrect(x0=16.5, x1=19.5, fillcolor="#F59E0B", opacity=0.08, line_width=0, annotation_text="Evening Rush", annotation_position="top left")
    
    fig.update_layout(
        **THEME_LAYOUT,
        title={'text': "<b>Diurnal Commuter Profile (Average Volume by Hour of Day)</b>", 'font': {'size': 14}},
        xaxis={'title': "Hour of Day (00:00 – 23:00)", 'tickmode': 'linear', 'tick0': 0, 'dtick': 2, 'gridcolor': '#1E293B'},
        yaxis={'title': "Mean Vehicles / Hour", 'gridcolor': '#1E293B'},
        legend={'orientation': 'h', 'y': 1.12, 'x': 0.0}
    )
    return fig

def plot_traffic_heatmap(df: pd.DataFrame, junction: int):
    """Plots 2D heatmap of Hour of Day vs Day of Week for a junction."""
    sub = df[df['Junction'] == junction]
    pivot = sub.pivot_table(index='DayOfWeekIdx', columns='Hour', values='Vehicles', aggfunc='mean')
    day_labels = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    pivot.index = [day_labels[i] for i in pivot.index]
    
    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=[f"{h:02d}:00" for h in range(24)],
        y=pivot.index,
        colorscale='Viridis',
        colorbar={'title': 'Mean Veh'},
        hovertemplate="<b>%{y} at %{x}</b><br>Mean Volume: %{z:.1f} vehicles<extra></extra>"
    ))
    
    fig.update_layout(
        **THEME_LAYOUT,
        title={'text': f"<b>Congestion Density Heatmap (Junction {junction})</b>", 'font': {'size': 14}},
        xaxis={'title': "Hour of Day", 'gridcolor': '#1E293B'},
        yaxis={'title': "Day of Week", 'autorange': 'reversed'}
    )
    return fig

def plot_day_of_week_distribution(df: pd.DataFrame, selected_junctions=None):
    """Generates average volume grouped bar chart by day of week."""
    if selected_junctions is None:
        selected_junctions = [1, 2, 3, 4]
        
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    weekly = df[df['Junction'].isin(selected_junctions)].groupby(['Junction', 'DayOfWeek'])['Vehicles'].mean().reset_index()
    
    fig = go.Figure()
    for j in sorted(selected_junctions):
        j_sub = weekly[weekly['Junction'] == j].set_index('DayOfWeek').reindex(day_order).reset_index()
        fig.add_trace(go.Bar(
            x=j_sub['DayOfWeek'],
            y=j_sub['Vehicles'],
            name=f"Junction {j}",
            marker_color=JUNCTION_COLORS.get(j, '#94A3B8'),
            hovertemplate="%{x}<br>Junction " + str(j) + ": %{y:.1f} veh/h<extra></extra>"
        ))
        
    fig.update_layout(
        **THEME_LAYOUT,
        barmode='group',
        title={'text': "<b>Average Traffic Volume by Day of Week</b>", 'font': {'size': 14}},
        xaxis={'title': "Day of Week", 'gridcolor': '#1E293B'},
        yaxis={'title': "Mean Vehicles / Hour", 'gridcolor': '#1E293B'},
        legend={'orientation': 'h', 'y': 1.12, 'x': 0.0}
    )
    return fig

def plot_model_benchmark_comparison(comparison_df: pd.DataFrame):
    """Generates interactive comparison bar charts for MAE, RMSE, and R2."""
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=("Mean Absolute Error (Lower is Better)", "Root Mean Squared Error (Lower is Better)", "R² Score (Higher is Better)")
    )
    
    colors = ['#94A3B8', '#38BDF8', '#10B981']  # Baseline, XGB, RF
    
    # MAE
    fig.add_trace(go.Bar(
        x=comparison_df['Model'],
        y=comparison_df['MAE'],
        marker_color=colors,
        text=[f"{v:.2f}" for v in comparison_df['MAE']],
        textposition='auto',
        name='MAE',
        showlegend=False
    ), row=1, col=1)
    
    # RMSE
    fig.add_trace(go.Bar(
        x=comparison_df['Model'],
        y=comparison_df['RMSE'],
        marker_color=colors,
        text=[f"{v:.2f}" for v in comparison_df['RMSE']],
        textposition='auto',
        name='RMSE',
        showlegend=False
    ), row=1, col=2)
    
    # R2 Score
    fig.add_trace(go.Bar(
        x=comparison_df['Model'],
        y=comparison_df['R2_Score'],
        marker_color=colors,
        text=[f"{v:.4f}" for v in comparison_df['R2_Score']],
        textposition='auto',
        name='R²',
        showlegend=False
    ), row=1, col=3)
    
    fig.update_layout(
        **THEME_LAYOUT,
        title={'text': "<b>Held-Out Test Set Performance Benchmark</b>", 'font': {'size': 15}},
        yaxis1={'gridcolor': '#1E293B', 'title': 'MAE (Vehicles)'},
        yaxis2={'gridcolor': '#1E293B', 'title': 'RMSE (Vehicles)'},
        yaxis3={'gridcolor': '#1E293B', 'title': 'R² Score', 'range': [0.90, 1.0]}
    )
    return fig

def plot_actual_vs_predicted_scatter(test_df: pd.DataFrame):
    """Generates parity scatter plot with 1:1 identity line."""
    sample = test_df.sample(min(2000, len(test_df)), random_state=42)
    
    fig = go.Figure()
    
    # 1:1 Reference line
    max_val = max(sample['Vehicles'].max(), 160)
    fig.add_trace(go.Scatter(
        x=[0, max_val],
        y=[0, max_val],
        mode='lines',
        name='Perfect Forecast (1:1)',
        line={'color': '#EF4444', 'dash': 'dash', 'width': 2}
    ))
    
    if 'pred_rf' in sample.columns:
        fig.add_trace(go.Scatter(
            x=sample['Vehicles'],
            y=sample['pred_rf'],
            mode='markers',
            name='Random Forest Forecasts',
            marker={'color': '#10B981', 'size': 5, 'opacity': 0.5},
            hovertemplate="Actual: %{x}<br>RF Pred: %{y:.1f}<extra></extra>"
        ))
        
    if 'pred_xgb' in sample.columns:
        fig.add_trace(go.Scatter(
            x=sample['Vehicles'],
            y=sample['pred_xgb'],
            mode='markers',
            name='XGBoost Forecasts',
            marker={'color': '#38BDF8', 'size': 5, 'opacity': 0.4},
            hovertemplate="Actual: %{x}<br>XGB Pred: %{y:.1f}<extra></extra>"
        ))
        
    fig.update_layout(
        **THEME_LAYOUT,
        title={'text': "<b>Forecast Parity Plot: Actual vs. Predicted Traffic Volume</b>", 'font': {'size': 14}},
        xaxis={'title': "Actual Vehicle Volume", 'gridcolor': '#1E293B', 'range': [0, max_val]},
        yaxis={'title': "Predicted Vehicle Volume", 'gridcolor': '#1E293B', 'range': [0, max_val]},
        legend={'orientation': 'h', 'y': 1.12, 'x': 0.0}
    )
    return fig

def plot_forecast_tracking_zoom(test_df: pd.DataFrame, junction: int, start_date=None, end_date=None):
    """Generates zoomed chronological actual vs predicted time series tracking."""
    sub = test_df[test_df['Junction'] == junction].sort_values('DateTime')
    
    if start_date and end_date:
        sub = sub[(sub['DateTime'] >= pd.to_datetime(start_date)) & (sub['DateTime'] <= pd.to_datetime(end_date))]
    else:
        # Default to a 14-day window in June 2017
        sub = sub[(sub['DateTime'] >= '2017-06-01') & (sub['DateTime'] <= '2017-06-15')]
        
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=sub['DateTime'],
        y=sub['Vehicles'],
        name='Actual Ground Truth',
        mode='lines',
        line={'color': '#F8FAFC', 'width': 2.5}
    ))
    
    if 'pred_rf' in sub.columns:
        fig.add_trace(go.Scatter(
            x=sub['DateTime'],
            y=sub['pred_rf'],
            name='Random Forest',
            mode='lines',
            line={'color': '#10B981', 'width': 1.8, 'dash': 'dot'}
        ))
        
    if 'pred_xgb' in sub.columns:
        fig.add_trace(go.Scatter(
            x=sub['DateTime'],
            y=sub['pred_xgb'],
            name='XGBoost',
            mode='lines',
            line={'color': '#38BDF8', 'width': 1.8, 'dash': 'dash'}
        ))
        
    fig.update_layout(
        **THEME_LAYOUT,
        title={'text': f"<b>Chronological Forecast Tracking (Junction {junction})</b>", 'font': {'size': 14}},
        xaxis={'title': "Timestamp", 'gridcolor': '#1E293B'},
        yaxis={'title': "Vehicles / Hour", 'gridcolor': '#1E293B'},
        legend={'orientation': 'h', 'y': 1.12, 'x': 0.0}
    )
    return fig

def plot_residuals_distribution(test_df: pd.DataFrame):
    """Generates prediction residual error histograms."""
    fig = go.Figure()
    
    if 'pred_rf' in test_df.columns:
        res_rf = test_df['Vehicles'] - test_df['pred_rf']
        fig.add_trace(go.Histogram(
            x=res_rf,
            name='Random Forest Residuals',
            nbinsx=60,
            marker_color='#10B981',
            opacity=0.6
        ))
        
    if 'pred_xgb' in test_df.columns:
        res_xgb = test_df['Vehicles'] - test_df['pred_xgb']
        fig.add_trace(go.Histogram(
            x=res_xgb,
            name='XGBoost Residuals',
            nbinsx=60,
            marker_color='#38BDF8',
            opacity=0.5
        ))
        
    fig.add_vline(x=0, line_dash='dash', line_color='#EF4444', line_width=2, annotation_text="Zero Error")
    
    fig.update_layout(
        **THEME_LAYOUT,
        barmode='overlay',
        title={'text': "<b>Forecast Error (Residual) Distribution (Actual – Predicted)</b>", 'font': {'size': 14}},
        xaxis={'title': "Error in Vehicles", 'gridcolor': '#1E293B', 'range': [-20, 20]},
        yaxis={'title': "Frequency", 'gridcolor': '#1E293B'},
        legend={'orientation': 'h', 'y': 1.12, 'x': 0.0}
    )
    return fig

def plot_feature_importance_charts(rf_model, xgb_model, feature_names):
    """Generates comparative horizontal bar charts for top features."""
    rf_imp = pd.Series(rf_model.feature_importances_, index=feature_names).sort_values(ascending=False).head(10)
    xgb_imp = pd.Series(xgb_model.feature_importances_, index=feature_names).sort_values(ascending=False).head(10)
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Random Forest (MDI Gini Importance)", "XGBoost (Gain Importance)")
    )
    
    fig.add_trace(go.Bar(
        x=rf_imp.values[::-1],
        y=rf_imp.index[::-1],
        orientation='h',
        marker_color='#10B981',
        showlegend=False
    ), row=1, col=1)
    
    fig.add_trace(go.Bar(
        x=xgb_imp.values[::-1],
        y=xgb_imp.index[::-1],
        orientation='h',
        marker_color='#38BDF8',
        showlegend=False
    ), row=1, col=2)
    
    fig.update_layout(
        **THEME_LAYOUT,
        title={'text': "<b>Top 10 Most Influential Predictive Features</b>", 'font': {'size': 14}},
        xaxis1={'gridcolor': '#1E293B', 'title': 'Importance Score'},
        xaxis2={'gridcolor': '#1E293B', 'title': 'Importance Score'}
    )
    return fig

# Backward compatibility alias
plot_model_comparison_bars = plot_model_benchmark_comparison

