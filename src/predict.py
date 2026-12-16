import json
import joblib
import pandas as pd
from src.config import MODEL_PATH
from src.data_loader import load_raw_data
from src.preprocessing import clean_data
def load_model():
    """Load the trained model from models/best_model.joblib."""
    return joblib.load(MODEL_PATH)
def load_feature_columns():
    """Load the list of the columns names (in the right order) that the model expects."""
    with open(MODEL_PATH.parent/ "feature_columns.json") as f:
        return json.load(f)
def get_year_defaults(feature_cols):
    """Median value of every column for every year, used to fill in whatever the user does not type."""
    df = clean_data(load_raw_data())
    medians = df[feature_cols].groupby(df["year"]).median()
    medians["year"] = medians.index
    return medians
def build_input_row(user_values, year, region, income_group, regulation_stage, feature_cols = None, defaults = None):
    """Make a one-row table with all 65 columns, in the order the model expects."""
    if feature_cols is None:
        feature_cols = load_feature_columns()
    if defaults is None:
        defaults = get_year_defaults(feature_cols)
    row = defaults.loc[year].copy()
    for name, value in user_values.items():
        if name not in feature_cols:
            raise ValueError(f"Unknown column: {name} ")
        row[name] = value
    choices = {"region" : region, "income_group": income_group, "ai_regulation_stage" : regulation_stage}
    for prefix, chosen in choices.items():
        for col in feature_cols:
            if col.startswith(prefix + "_"):
                row[col] = 0
        chosen_col = f"{prefix}_{chosen}"
        if chosen_col in feature_cols:
            row[chosen_col] = 1
    return pd.DataFrame([row[feature_cols]])
def predict_index(user_values, year, region, income_group, regulation_stage, model = None, feature_cols = None, defaults = None):
    """Predict the AI Growth Index (0-100) for one country-year."""
    if model is None:
        model = load_model()
        X = build_input_row(user_values, year, region, income_group, regulation_stage, feature_cols, defaults)
        prediction = float(model.predict(X) [0])
        return round(min(max(prediction, 0), 100), 2)