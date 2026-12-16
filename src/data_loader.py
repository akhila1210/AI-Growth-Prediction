import pandas as pd
from src.config import RAW_DATA, CLEAN_DATA
def load_raw_data():
    """Load the orginal dataset (4553 rows, 67 columns)."""
    return pd.read_csv(RAW_DATA)
def load_clean_data():
    """Load the cleaned dataset made by the cleaning notebook (4553 rows, 72 columns)."""
    return pd.read_csv(CLEAN_DATA)