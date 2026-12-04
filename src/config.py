from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw" / "ai_growth_dataset_large.csv"
CLEAN_DATA = ROOT / "data" / "processed" / "ai_growth_clean.csv"
MODEL_PATH = ROOT / "models" / "best_model.joblib"

TARGET = "ai_growth_index"
DROP_COLS = ["record_id", "country", "ai_growth_yoy_change"]  # id and leakage
CATEGORICAL = ["region", "income_group", "ai_regulation_stage"]
SPLIT_YEAR = 2018   # train: up to 2018, test: after