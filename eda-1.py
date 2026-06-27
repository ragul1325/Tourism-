"""
eda.py
------
Exploratory Data Analysis computations for Tourism Analytics.
"""

import pandas as pd
import numpy as np


def kpi_summary(df: pd.DataFrame) -> dict:
    return {
        "Total Transactions":  int(df["TransactionId"].nunique()),
        "Unique Users":        int(df["UserId"].nunique()),
        "Unique Attractions":  int(df["AttractionId"].nunique()),
        "Avg Rating":          round(df["Rating"].mean(), 2),
        "Continents":          int(df["ContinentId"].nunique()),
        "Countries":           int(df["CountryId"].nunique()),
    }


def visit_mode_distribution(df: pd.DataFrame) -> pd.DataFrame:
    vc = df["VisitModeName"].value_counts().reset_index()
    vc.columns = ["VisitMode", "Count"]
    vc["Percentage"] = (vc["Count"] / vc["Count"].sum() * 100).round(2)
    return vc


def rating_by_mode(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("VisitModeName")["Rating"]
        .agg(["mean", "median", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "Avg Rating", "median": "Median",
                         "std": "Std Dev", "count": "Count",
                         "VisitModeName": "Visit Mode"})
        .sort_values("Avg Rating", ascending=False)
    )


def top_attractions(df: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    return (
        df.groupby(["AttractionId", "Attraction", "AttractionTypeName"])
        .agg(Avg_Rating=("Rating", "mean"),
             Visit_Count=("TransactionId", "count"))
        .reset_index()
        .sort_values("Visit_Count", ascending=False)
        .head(n)
    )


def attraction_type_stats(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("AttractionTypeName")
        .agg(Avg_Rating=("Rating", "mean"),
             Visit_Count=("TransactionId", "count"),
             Unique_Users=("UserId", "nunique"))
        .reset_index()
        .sort_values("Visit_Count", ascending=False)
    )


def continent_stats(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("ContinentName")
        .agg(Users=("UserId", "nunique"),
             Transactions=("TransactionId", "count"),
             Avg_Rating=("Rating", "mean"))
        .reset_index()
        .sort_values("Transactions", ascending=False)
    )


def rating_distribution(df: pd.DataFrame) -> pd.Series:
    return df["Rating"].value_counts().sort_index()


def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["VisitYear", "VisitMonth"])
        .agg(Visits=("TransactionId", "count"),
             Avg_Rating=("Rating", "mean"))
        .reset_index()
        .sort_values(["VisitYear", "VisitMonth"])
    )


def season_stats(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("Season")
        .agg(Visits=("TransactionId", "count"),
             Avg_Rating=("Rating", "mean"))
        .reset_index()
    )
