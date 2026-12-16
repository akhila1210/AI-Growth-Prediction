import pandas as pd
from src.config import TARGET, DROP_COLS, CATEGORICAL, SPLIT_YEAR, LEAK_COLS
def clean_data(df):
    """Drop unneeded columns, fill blanks with the median of the same year, and encode text columns."""
    df = df.copy()
    df = df.drop(columns = DROP_COLS)
    for col in df.columns[df.isna().any()]:
        year_median = df.groupby("year")[col].transform("median")
        df[col] = df[col].fillna(year_median)
    df = pd.get_dummies(df, columns = CATEGORICAL, drop_first = True, dtype = int)
    return df
def split_by_time(df, drop_leak = True) : 
    """Split by year: train = years up to SPLIT_YEAR, test = later years.
    Returns X_train, X_test, y_train, y_test."""
    if drop_leak:
        df = df.drop(columns = LEAK_COLS)
    train = df[df["year"] <= SPLIT_YEAR]
    test = df[df["year"] > SPLIT_YEAR]
    X_train = train.drop(columns = [TARGET])
    X_test = test.drop(columns = [TARGET])
    y_train = train[TARGET]
    y_test = test[TARGET]
    return X_train, X_test, y_train, y_test