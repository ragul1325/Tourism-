"""
data_loader.py
--------------
Loads, merges, and cleans all Tourism dataset Excel files.
"""

import os
import pandas as pd
import numpy as np


DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def _read(filename: str) -> pd.DataFrame:
    return pd.read_excel(os.path.join(DATA_DIR, filename))


def load_raw_tables() -> dict:
    """Load every Excel file and return a dict of DataFrames."""
    return {
        "transaction": _read("Transaction.xlsx"),
        "user":        _read("User.xlsx"),
        "item":        _read("Updated_Item.xlsx"),
        "city":        _read("City.xlsx"),
        "country":     _read("Country.xlsx"),
        "region":      _read("Region.xlsx"),
        "continent":   _read("Continent.xlsx"),
        "type":        _read("Type.xlsx"),
        "mode":        _read("Mode.xlsx"),
    }


def build_master(tables: dict) -> pd.DataFrame:
    """
    Join all tables into one master DataFrame.
    Returns cleaned, feature-engineered DataFrame.
    """
    tx   = tables["transaction"].copy()
    user = tables["user"].copy()
    item = tables["item"].copy()
    mode = tables["mode"].copy()
    cont = tables["continent"].copy()
    reg  = tables["region"].copy()
    cty  = tables["country"].copy()
    city = tables["city"].copy()
    atyp = tables["type"].copy()

    # --- Merge ---
    df = (
        tx
        .merge(user, on="UserId", how="left")
        .merge(item[["AttractionId", "AttractionTypeId",
                      "AttractionCityId", "Attraction", "AttractionAddress"]],
               on="AttractionId", how="left")
        .merge(mode.rename(columns={"VisitModeId": "VisitMode",
                                    "VisitMode": "VisitModeName"}),
               on="VisitMode", how="left")
        .merge(cont.rename(columns={"Continent": "ContinentName"}),
               on="ContinentId", how="left")
        .merge(reg[["RegionId", "Region"]],  on="RegionId",  how="left")
        .merge(cty[["CountryId", "Country"]], on="CountryId", how="left")
        .merge(city[["CityId", "CityName"]], on="CityId",    how="left")
        .merge(atyp.rename(columns={"AttractionType": "AttractionTypeName"}),
               on="AttractionTypeId", how="left")
    )

    # --- Clean ---
    # Drop placeholder "-" rows
    for col in ["VisitModeName", "ContinentName", "Region", "Country"]:
        df = df[df[col].notna() & (df[col] != "-")]

    # Clip rating 1-5
    df["Rating"] = df["Rating"].clip(1, 5)

    # Drop exact duplicates
    df = df.drop_duplicates(subset=["UserId", "AttractionId", "VisitYear", "VisitMonth"])

    # --- Feature Engineering ---
    # Attraction-level stats
    attr_stats = (
        df.groupby("AttractionId")
        .agg(AvgRating=("Rating", "mean"),
             VisitCount=("TransactionId", "count"))
        .reset_index()
    )
    df = df.merge(attr_stats, on="AttractionId", how="left")

    # Season feature
    df["Season"] = df["VisitMonth"].map(
        {12: "Winter", 1: "Winter", 2: "Winter",
         3: "Spring", 4: "Spring", 5: "Spring",
         6: "Summer", 7: "Summer", 8: "Summer",
         9: "Autumn", 10: "Autumn", 11: "Autumn"}
    )

    df = df.reset_index(drop=True)
    return df


def get_master() -> pd.DataFrame:
    """Convenience one-liner for the Streamlit app."""
    return build_master(load_raw_tables())
