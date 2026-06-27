"""
visualizations.py
-----------------
Plotly chart factories for the Tourism Analytics Streamlit dashboard.
"""

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

PAL = px.colors.qualitative.Bold


# ── EDA charts ────────────────────────────────────────────────────

def pie_visit_mode(vm_df: pd.DataFrame) -> go.Figure:
    fig = px.pie(vm_df, names="VisitMode", values="Count",
                 title="Visit Mode Distribution", hole=0.4,
                 color_discrete_sequence=PAL)
    return fig


def bar_rating_by_mode(rm_df: pd.DataFrame) -> go.Figure:
    fig = px.bar(rm_df, x="Visit Mode", y="Avg Rating",
                 color="Visit Mode", title="Average Rating by Visit Mode",
                 error_y="Std Dev", color_discrete_sequence=PAL,
                 labels={"Avg Rating": "Average Rating"})
    fig.update_layout(showlegend=False, yaxis_range=[3.5, 5])
    return fig


def bar_top_attractions(attr_df: pd.DataFrame) -> go.Figure:
    fig = px.bar(attr_df.sort_values("Visit_Count"),
                 x="Visit_Count", y="Attraction", orientation="h",
                 color="AttractionTypeName",
                 title="Top Attractions by Visit Count",
                 labels={"Visit_Count": "Visits", "Attraction": ""},
                 color_discrete_sequence=PAL)
    fig.update_layout(height=500, yaxis_tickfont_size=11)
    return fig


def bar_attraction_types(at_df: pd.DataFrame) -> go.Figure:
    fig = px.bar(at_df, x="AttractionTypeName", y="Visit_Count",
                 color="Avg_Rating", color_continuous_scale="RdYlGn",
                 title="Attraction Types – Visit Count & Avg Rating",
                 labels={"Visit_Count": "Visits",
                         "AttractionTypeName": "Type",
                         "Avg_Rating": "Avg Rating"})
    fig.update_layout(xaxis_tickangle=-35)
    return fig


def bar_continent(cont_df: pd.DataFrame) -> go.Figure:
    fig = px.bar(cont_df, x="ContinentName", y="Transactions",
                 color="Avg_Rating", color_continuous_scale="Blues",
                 title="Transactions by Continent",
                 labels={"Transactions": "Visits",
                         "ContinentName": "Continent"})
    return fig


def histogram_rating(df: pd.DataFrame) -> go.Figure:
    fig = px.histogram(df, x="Rating", nbins=5, color_discrete_sequence=[PAL[0]],
                       title="Rating Distribution",
                       labels={"Rating": "Rating", "count": "Count"})
    fig.update_layout(bargap=0.1)
    return fig


def line_monthly_trend(mt_df: pd.DataFrame) -> go.Figure:
    mt_df = mt_df.copy()
    mt_df["Period"] = mt_df["VisitYear"].astype(str) + "-" + mt_df["VisitMonth"].astype(str).str.zfill(2)
    fig = px.line(mt_df, x="Period", y="Visits", markers=True,
                  title="Monthly Visit Trend",
                  labels={"Period": "Year-Month", "Visits": "Visits"})
    fig.update_layout(xaxis_tickangle=-45)
    return fig


def bar_season(season_df: pd.DataFrame) -> go.Figure:
    order = ["Spring", "Summer", "Autumn", "Winter"]
    season_df["Season"] = pd.Categorical(season_df["Season"], categories=order, ordered=True)
    season_df = season_df.sort_values("Season")
    fig = px.bar(season_df, x="Season", y="Visits",
                 color="Avg_Rating", color_continuous_scale="RdYlGn",
                 title="Visits by Season",
                 labels={"Visits": "Visits", "Avg_Rating": "Avg Rating"})
    return fig


# ── Model result charts ───────────────────────────────────────────

def bar_model_comparison(results: dict, metric: str = "F1") -> go.Figure:
    names = list(results.keys())
    scores = [results[n][metric] for n in names]
    fig = px.bar(x=names, y=scores, color=names,
                 title=f"Model Comparison – {metric}",
                 labels={"x": "Model", "y": metric},
                 color_discrete_sequence=PAL)
    fig.update_layout(showlegend=False,
                      yaxis_range=[0, max(scores) * 1.15])
    return fig


def scatter_actual_vs_pred(y_test, preds, model_name: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(y_test), y=list(preds),
                             mode="markers", opacity=0.4,
                             marker=dict(color=PAL[0], size=4),
                             name="Predictions"))
    rng = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
    fig.add_trace(go.Scatter(x=rng, y=rng, mode="lines",
                             line=dict(color="red", dash="dash"),
                             name="Perfect Fit"))
    fig.update_layout(title=f"{model_name} – Actual vs Predicted Rating",
                      xaxis_title="Actual", yaxis_title="Predicted")
    return fig


def bar_feature_importance(model, feature_names: list, title: str) -> go.Figure:
    if not hasattr(model, "feature_importances_"):
        return go.Figure().update_layout(title="Feature importance not available")
    imp = pd.DataFrame({"Feature": feature_names,
                        "Importance": model.feature_importances_})
    imp = imp.sort_values("Importance")
    fig = px.bar(imp, x="Importance", y="Feature", orientation="h",
                 title=title, color="Importance",
                 color_continuous_scale="Blues")
    return fig


# ── Recommendation display ────────────────────────────────────────

def table_recommendations(rec_df: pd.DataFrame, title: str = "Recommended Attractions") -> go.Figure:
    if rec_df.empty:
        return go.Figure().update_layout(title="No recommendations found")
    cols = [c for c in ["Attraction", "AttractionTypeName", "ContinentName",
                         "AvgRating", "Visits"] if c in rec_df.columns]
    fig = go.Figure(data=[go.Table(
        header=dict(values=[c.replace("_", " ") for c in cols],
                    fill_color=PAL[0], font=dict(color="white", size=13),
                    align="left"),
        cells=dict(values=[rec_df[c].round(2) if rec_df[c].dtype == float
                            else rec_df[c] for c in cols],
                   fill_color="lavender", align="left")
    )])
    fig.update_layout(title=title, height=350)
    return fig
