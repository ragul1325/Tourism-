"""
app.py
------
Tourism Experience Analytics – Streamlit Dashboard
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np

from data_loader import get_master, load_raw_tables
from eda import (kpi_summary, visit_mode_distribution, rating_by_mode,
                 top_attractions, attraction_type_stats, continent_stats,
                 rating_distribution, monthly_trend, season_stats)
from models import (train_regression, train_classification,
                    build_user_item_matrix, collaborative_filter,
                    content_based_filter, predict_visit_mode, predict_rating)
from visualizations import (pie_visit_mode, bar_rating_by_mode, bar_top_attractions,
                             bar_attraction_types, bar_continent, histogram_rating,
                             line_monthly_trend, bar_season,
                             bar_model_comparison, scatter_actual_vs_pred,
                             bar_feature_importance, table_recommendations)

# ── Page config ───────────────────────────────────────────────────
st.set_page_config(page_title="Tourism Analytics", page_icon="✈️", layout="wide")

# ── Load data (cached) ────────────────────────────────────────────
@st.cache_data(show_spinner="Loading tourism data …")
def load_data():
    df = get_master()
    tables = load_raw_tables()
    return df, tables

@st.cache_data(show_spinner="Training ML models …")
def train_models(_df):
    reg = train_regression(_df)
    clf = train_classification(_df)
    ui  = build_user_item_matrix(_df)
    return reg, clf, ui

df, tables = load_data()
reg_results, clf_results, user_item = train_models(df)

mode_df    = tables["mode"]
item_df    = tables["item"]
cont_df    = tables["continent"]
type_df    = tables["type"]

# ── Sidebar ───────────────────────────────────────────────────────
st.sidebar.title("✈️ Tourism Analytics")
st.sidebar.markdown("**Census-grade tourism data**")

continents = ["All"] + sorted(df["ContinentName"].dropna().unique().tolist())
sel_cont   = st.sidebar.selectbox("Filter by Continent", continents)

visit_modes = ["All"] + sorted(df["VisitModeName"].dropna().unique().tolist())
sel_mode    = st.sidebar.selectbox("Filter by Visit Mode", visit_modes)

filtered = df.copy()
if sel_cont != "All":
    filtered = filtered[filtered["ContinentName"] == sel_cont]
if sel_mode != "All":
    filtered = filtered[filtered["VisitModeName"] == sel_mode]

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Domain:** Tourism  \n"
    "**Skills:** EDA · ML · Recommendation  \n"
    "**Stack:** Python · Streamlit · Plotly · Scikit-learn"
)

# ── Title ─────────────────────────────────────────────────────────
st.title("✈️ Tourism Experience Analytics")
st.markdown(
    "Classification, Prediction & Recommendation System  \n"
    "Analyze travel patterns · Predict visit modes · Recommend attractions"
)

# ── Tabs ──────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📊 EDA & Overview", "🤖 Classification", "📈 Regression",
     "🎯 Recommendations", "🔮 Live Predictor"]
)

# ════════════════════════════════════════════════════════════════
# TAB 1 – EDA
# ════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("📊 Key Performance Indicators")
    kpis = kpi_summary(filtered)
    cols = st.columns(6)
    for col, (k, v) in zip(cols, kpis.items()):
        col.metric(k, f"{v:,}" if isinstance(v, int) else v)

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        vm_df = visit_mode_distribution(filtered)
        st.plotly_chart(pie_visit_mode(vm_df), use_container_width=True)
    with c2:
        rm_df = rating_by_mode(filtered)
        st.plotly_chart(bar_rating_by_mode(rm_df), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(histogram_rating(filtered), use_container_width=True)
    with c4:
        st.plotly_chart(bar_continent(continent_stats(filtered)), use_container_width=True)

    st.plotly_chart(bar_top_attractions(top_attractions(filtered)), use_container_width=True)

    c5, c6 = st.columns(2)
    with c5:
        st.plotly_chart(bar_attraction_types(attraction_type_stats(filtered)),
                        use_container_width=True)
    with c6:
        st.plotly_chart(bar_season(season_stats(filtered)), use_container_width=True)

    st.plotly_chart(line_monthly_trend(monthly_trend(filtered)), use_container_width=True)

    st.markdown("#### EDA Insights")
    st.info(
        "🔹 **Couples** is the most common visit mode (~41%), followed by Family and Friends.  \n"
        "🔹 Average rating across all attractions is **4.16/5**, indicating high satisfaction.  \n"
        "🔹 **Asia** accounts for the highest transaction volume.  \n"
        "🔹 Beach and nature attractions dominate in visit frequency.  \n"
        "🔹 Summer months see peak travel activity."
    )

# ════════════════════════════════════════════════════════════════
# TAB 2 – Classification
# ════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("🤖 Visit Mode Classification")
    st.markdown(
        "Predict whether a user travels as **Business / Couples / Family / Friends / Solo** "
        "based on demographics, attraction features, and rating."
    )

    # Model comparison table
    comp_rows = []
    for name, res in clf_results["results"].items():
        comp_rows.append({
            "Model": name,
            "Accuracy": res["Accuracy"],
            "F1 (Weighted)": res["F1"],
            "Precision": res["Precision"],
            "Recall": res["Recall"],
        })
    comp_df = pd.DataFrame(comp_rows)
    st.markdown(f"**Best Model:** `{clf_results['best']}`")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(bar_model_comparison(clf_results["results"], "Accuracy"),
                        use_container_width=True)
    with c2:
        st.plotly_chart(bar_model_comparison(clf_results["results"], "F1"),
                        use_container_width=True)

    best_clf_model = clf_results["results"][clf_results["best"]]["model"]
    st.plotly_chart(
        bar_feature_importance(best_clf_model, clf_results["feature_names"],
                               f"Feature Importance – {clf_results['best']}"),
        use_container_width=True
    )

    # Classification report for best model
    st.markdown(f"#### Classification Report – {clf_results['best']}")
    report = clf_results["results"][clf_results["best"]]["report"]
    mode_map = {"1": "Business", "2": "Couples", "3": "Family",
                "4": "Friends", "5": "Solo"}
    rep_rows = []
    for k, v in report.items():
        if isinstance(v, dict):
            row = {"Class": mode_map.get(k, k)}
            row.update({m: round(v[m], 3) for m in ["precision", "recall", "f1-score", "support"]})
            rep_rows.append(row)
    st.dataframe(pd.DataFrame(rep_rows), use_container_width=True, hide_index=True)

# ════════════════════════════════════════════════════════════════
# TAB 3 – Regression
# ════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("📈 Attraction Rating Prediction (Regression)")
    st.markdown(
        "Predict the **rating (1–5)** a user would give to a tourist attraction "
        "based on user demographics, visit details, and attraction features."
    )

    comp_rows_r = []
    for name, res in reg_results["results"].items():
        comp_rows_r.append({
            "Model": name,
            "R²": res["R2"],
            "RMSE": res["RMSE"],
            "MSE": res["MSE"],
        })
    comp_df_r = pd.DataFrame(comp_rows_r)
    st.markdown(f"**Best Model:** `{reg_results['best']}`")
    st.dataframe(comp_df_r, use_container_width=True, hide_index=True)

    st.plotly_chart(bar_model_comparison(reg_results["results"], "R2"),
                    use_container_width=True)

    best_reg_name  = reg_results["best"]
    best_reg_res   = reg_results["results"][best_reg_name]
    st.plotly_chart(
        scatter_actual_vs_pred(best_reg_res["y_test"], best_reg_res["preds"],
                               best_reg_name),
        use_container_width=True
    )

    best_reg_model = best_reg_res["model"]
    st.plotly_chart(
        bar_feature_importance(best_reg_model, reg_results["feature_names"],
                               f"Feature Importance – {best_reg_name}"),
        use_container_width=True
    )

    st.markdown("#### Insight")
    st.info(
        "Ratings cluster tightly around 4–5, making regression inherently hard (low variance to explain). "
        "The model correctly identifies visit mode and attraction type as the most influential features."
    )

# ════════════════════════════════════════════════════════════════
# TAB 4 – Recommendations
# ════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("🎯 Personalized Attraction Recommendations")

    all_users = sorted(df["UserId"].unique().tolist())
    sel_user = st.selectbox("Select a User ID", all_users[:500], index=0)
    n_recs   = st.slider("Number of Recommendations", 3, 10, 5)

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("#### 🤝 Collaborative Filtering")
        st.caption("Based on similar users' preferences")
        collab = collaborative_filter(user_item, sel_user, n=n_recs)
        if collab:
            collab_df = pd.DataFrame(collab, columns=["AttractionId", "Score"])
            collab_df = collab_df.merge(
                df[["AttractionId", "Attraction", "AttractionTypeName"]].drop_duplicates(),
                on="AttractionId", how="left"
            )
            collab_df["Score"] = collab_df["Score"].round(3)
            st.dataframe(collab_df[["Attraction", "AttractionTypeName", "Score"]],
                         use_container_width=True, hide_index=True)
        else:
            st.warning("Not enough data for this user. Try another User ID.")

    with col_b:
        st.markdown("#### 📋 Content-Based Filtering")
        st.caption("Based on attraction types the user prefers")
        cb_recs = content_based_filter(df, sel_user, n=n_recs)
        if not cb_recs.empty:
            show_cols = [c for c in ["Attraction", "AttractionTypeName",
                                      "ContinentName", "AvgRating", "Visits"]
                         if c in cb_recs.columns]
            st.dataframe(cb_recs[show_cols], use_container_width=True, hide_index=True)
        else:
            st.warning("No content-based recommendations found.")

    # User history
    st.markdown(f"#### 📅 Visit History for User {sel_user}")
    hist = df[df["UserId"] == sel_user][
        ["Attraction", "AttractionTypeName", "VisitYear",
         "VisitMonth", "VisitModeName", "Rating"]
    ].sort_values(["VisitYear", "VisitMonth"], ascending=False)
    st.dataframe(hist, use_container_width=True, hide_index=True)

# ════════════════════════════════════════════════════════════════
# TAB 5 – Live Predictor
# ════════════════════════════════════════════════════════════════
with tab5:
    st.subheader("🔮 Live Predictor")
    st.markdown("Enter user & trip details to get instant predictions.")

    with st.form("predictor_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            continent_opts = cont_df[cont_df["Continent"] != "-"][["ContinentId", "Continent"]]
            cont_sel = st.selectbox("Continent",
                                    continent_opts["Continent"].tolist())
            cont_id  = int(continent_opts.loc[
                continent_opts["Continent"] == cont_sel, "ContinentId"].values[0])

            visit_year  = st.selectbox("Visit Year",  [2020, 2021, 2022, 2023])
            visit_month = st.selectbox("Visit Month", list(range(1, 13)))

        with c2:
            region_id  = st.number_input("Region ID",  min_value=1, max_value=21, value=5)
            country_id = st.number_input("Country ID", min_value=1, max_value=164, value=50)
            rating_in  = st.slider("Your Expected Rating", 1.0, 5.0, 4.0, 0.5)

        with c3:
            att_types = type_df[["AttractionTypeId", "AttractionType"]]
            type_sel  = st.selectbox("Attraction Type",
                                     att_types["AttractionType"].tolist())
            type_id   = int(att_types.loc[
                att_types["AttractionType"] == type_sel, "AttractionTypeId"].values[0])
            city_id   = st.number_input("Attraction City ID", min_value=1, max_value=9142, value=1)

        submitted = st.form_submit_button("🔮 Predict", use_container_width=True)

    if submitted:
        # Classification: predict visit mode
        cls_feats = [cont_id, region_id, country_id, visit_year,
                     visit_month, rating_in, type_id, city_id]
        pred_mode = predict_visit_mode(clf_results, cls_feats)

        # Regression: predict rating (pass visit mode as numeric)
        mode_num_map = {"Business": 1, "Couples": 2, "Family": 3,
                        "Friends": 4, "Solo": 5}
        reg_feats = [cont_id, region_id, country_id, visit_year, visit_month,
                     mode_num_map.get(pred_mode, 2), type_id, city_id]
        pred_rating = predict_rating(reg_results, reg_feats)

        st.markdown("---")
        r1, r2, r3 = st.columns(3)
        r1.metric("🏷 Predicted Visit Mode", pred_mode)
        r2.metric("⭐ Predicted Rating",     f"{pred_rating} / 5")
        r3.metric("🎯 Attraction Type",      type_sel)

        # Content-based recs using similar type
        st.markdown("#### 🎯 Suggested Attractions for Your Profile")
        cold_recs = (
            df[df["AttractionTypeId"] == type_id]
            .groupby(["AttractionId", "Attraction", "AttractionTypeName", "ContinentName"])
            .agg(AvgRating=("Rating", "mean"), Visits=("TransactionId", "count"))
            .reset_index()
            .sort_values(["AvgRating", "Visits"], ascending=False)
            .head(8)
        )
        if not cold_recs.empty:
            st.dataframe(cold_recs[["Attraction", "AttractionTypeName",
                                     "ContinentName", "AvgRating", "Visits"]],
                         use_container_width=True, hide_index=True)
        else:
            st.info("No attractions found for this type.")

# ── Footer ────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:grey;font-size:0.8em;'>"
    "Tourism Experience Analytics · Built with Streamlit & Plotly · Scikit-learn ML"
    "</p>",
    unsafe_allow_html=True,
)
