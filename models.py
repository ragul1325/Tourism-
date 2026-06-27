"""
models.py
---------
Regression, Classification, and Recommendation models for Tourism Analytics.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, r2_score, mean_squared_error
)
from sklearn.metrics.pairwise import cosine_similarity


REG_FEATURES  = ["ContinentId", "RegionId", "CountryId", "VisitYear",
                 "VisitMonth", "VisitMode", "AttractionTypeId", "AttractionCityId"]
CLS_FEATURES  = ["ContinentId", "RegionId", "CountryId", "VisitYear",
                 "VisitMonth", "Rating", "AttractionTypeId", "AttractionCityId"]
REG_TARGET    = "Rating"
CLS_TARGET    = "VisitMode"


def train_regression(df: pd.DataFrame) -> dict:
    data = df[REG_FEATURES + [REG_TARGET]].dropna()
    X = data[REG_FEATURES]
    y = data[REG_TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Random Forest":   RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "Ridge Regression": Ridge(alpha=1.0),
    }
    results = {}
    best_model, best_r2 = None, -999
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        r2   = r2_score(y_test, preds)
        rmse = mean_squared_error(y_test, preds) ** 0.5
        mse  = mean_squared_error(y_test, preds)
        results[name] = {"model": model, "R2": round(r2, 4),
                         "RMSE": round(rmse, 4), "MSE": round(mse, 4),
                         "preds": preds, "y_test": y_test}
        if r2 > best_r2:
            best_r2, best_model = r2, name
    return {"results": results, "best": best_model,
            "X_test": X_test, "feature_names": REG_FEATURES}


def train_classification(df: pd.DataFrame) -> dict:
    data = df[CLS_FEATURES + [CLS_TARGET]].dropna()
    X = data[CLS_FEATURES]
    y = data[CLS_TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42, solver="saga"),
    }
    results = {}
    best_model, best_f1 = None, -999
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc  = accuracy_score(y_test, preds)
        f1   = f1_score(y_test, preds, average="weighted", zero_division=0)
        prec = precision_score(y_test, preds, average="weighted", zero_division=0)
        rec  = recall_score(y_test, preds, average="weighted", zero_division=0)
        rep  = classification_report(y_test, preds, zero_division=0, output_dict=True)
        results[name] = {"model": model, "Accuracy": round(acc, 4),
                         "F1": round(f1, 4), "Precision": round(prec, 4),
                         "Recall": round(rec, 4), "report": rep,
                         "preds": preds, "y_test": y_test}
        if f1 > best_f1:
            best_f1, best_model = f1, name
    return {"results": results, "best": best_model,
            "feature_names": CLS_FEATURES, "X_test": X_test}


def build_user_item_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df.pivot_table(index="UserId", columns="AttractionId",
                          values="Rating", fill_value=0)


def collaborative_filter(user_item: pd.DataFrame, user_id: int, n: int = 5) -> list:
    """
    User-based collaborative filtering via cosine similarity.
    Samples up to 2000 users to keep memory manageable.
    """
    if user_id not in user_item.index:
        return []

    other_users = [u for u in user_item.index if u != user_id]
    if len(other_users) > 2000:
        np.random.seed(42)
        other_users = list(np.random.choice(other_users, 2000, replace=False))

    subset_idx = [user_id] + other_users
    subset = user_item.loc[subset_idx]

    sim_matrix = cosine_similarity(subset)
    sim_df = pd.DataFrame(sim_matrix, index=subset.index, columns=subset.index)
    user_sims = sim_df[user_id].drop(user_id).sort_values(ascending=False)
    top_users = user_sims.head(20).index

    visited = set(user_item.columns[user_item.loc[user_id] > 0])
    candidate_scores = {}
    for uid in top_users:
        sim = user_sims[uid]
        for attr_id in user_item.columns:
            if attr_id in visited:
                continue
            rating = user_item.loc[uid, attr_id]
            if rating > 0:
                candidate_scores[attr_id] = candidate_scores.get(attr_id, 0) + sim * rating

    ranked = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:n]


def content_based_filter(df: pd.DataFrame, user_id: int, n: int = 5) -> pd.DataFrame:
    user_history = df[df["UserId"] == user_id]
    if user_history.empty:
        return (df.groupby(["AttractionId", "Attraction", "AttractionTypeName"])
                .agg(AvgRating=("Rating", "mean"), Visits=("TransactionId", "count"))
                .reset_index()
                .sort_values("AvgRating", ascending=False).head(n))

    fav_types = user_history["AttractionTypeId"].value_counts().index[:3]
    visited_attractions = set(user_history["AttractionId"])
    candidates = df[
        (df["AttractionTypeId"].isin(fav_types)) &
        (~df["AttractionId"].isin(visited_attractions))
    ]
    recs = (candidates
            .groupby(["AttractionId", "Attraction", "AttractionTypeName", "ContinentName"])
            .agg(AvgRating=("Rating", "mean"), Visits=("TransactionId", "count"))
            .reset_index()
            .sort_values(["AvgRating", "Visits"], ascending=False).head(n))
    return recs


def predict_visit_mode(clf_results: dict, features: list) -> str:
    best_name = clf_results["best"]
    model = clf_results["results"][best_name]["model"]
    pred = model.predict([features])[0]
    mode_map = {1: "Business", 2: "Couples", 3: "Family", 4: "Friends", 5: "Solo"}
    return mode_map.get(int(pred), "Unknown")


def predict_rating(reg_results: dict, features: list) -> float:
    best_name = reg_results["best"]
    model = reg_results["results"][best_name]["model"]
    pred = model.predict([features])[0]
    return round(float(np.clip(pred, 1, 5)), 2)
