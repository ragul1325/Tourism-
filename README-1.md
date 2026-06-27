# ✈️ Tourism Experience Analytics

**Classification, Prediction & Recommendation System**  
Domain: Tourism | Stack: Python · Pandas · Scikit-learn · Streamlit · Plotly

---

## Problem Statement

Tourism agencies aim to enhance user experiences by leveraging data to provide
personalized recommendations, predict user satisfaction, and classify travel behavior.

---

## Project Structure

```
tourism_project/
│
├── app.py                # Streamlit dashboard (entry point)
├── data_loader.py        # Load, merge & clean all Excel tables
├── eda.py                # EDA computation functions
├── models.py             # Regression, Classification, Recommendation models
├── visualizations.py     # Plotly chart factories
├── requirements.txt
├── README.md
└── data/                 # Place all .xlsx files here
    ├── Transaction.xlsx
    ├── User.xlsx
    ├── Updated_Item.xlsx
    ├── City.xlsx
    ├── Country.xlsx
    ├── Region.xlsx
    ├── Continent.xlsx
    ├── Type.xlsx
    └── Mode.xlsx
```

---

## Setup & Run

```bash
# 1. Clone / unzip project
cd tourism_project

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place all .xlsx files in data/

# 4. Run dashboard
streamlit run app.py
```

---

## Objectives & Approach

### 1. Regression – Predict Attraction Rating
- **Model:** Random Forest Regressor, Ridge Regression
- **Features:** ContinentId, RegionId, CountryId, VisitYear, VisitMonth,
  VisitMode, AttractionTypeId, AttractionCityId
- **Target:** Rating (1–5)
- **Metrics:** R², RMSE, MSE

### 2. Classification – Predict Visit Mode
- **Models:** Random Forest, Gradient Boosting, Logistic Regression
- **Features:** User demographics + attraction features + rating
- **Target:** VisitMode (Business / Couples / Family / Friends / Solo)
- **Metrics:** Accuracy, F1, Precision, Recall

### 3. Recommendation System
- **Collaborative Filtering:** Cosine similarity on User-Item rating matrix
- **Content-Based Filtering:** Match attraction types to user preferences

---

## Dashboard Tabs

| Tab | Content |
|-----|---------|
| 📊 EDA & Overview | KPIs, visit mode pie, rating distribution, trends |
| 🤖 Classification | Model comparison, feature importance, classification report |
| 📈 Regression | Model comparison, actual vs predicted scatter |
| 🎯 Recommendations | Collaborative + content-based recs per user |
| 🔮 Live Predictor | Input user details → get predicted mode + rating + attractions |

---

## Key EDA Insights

- **Couples** is the most frequent visit mode (~41%)
- Average rating is **4.16/5** — high overall satisfaction
- **Beach and nature** attractions see highest traffic
- **Asia** leads in transaction volume
- **Summer** is peak travel season

---

## Coding Standards

Follows [PEP 8](https://www.python.org/dev/peps/pep-0008/) with modular design.
Each file has a single responsibility.
