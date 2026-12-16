import json
import joblib
import pandas as pd
from xgboost import XGBRegressor
from src.config import ROOT, MODEL_PATH
from src.data_loader import load_raw_data
from src.preprocessing import clean_data, split_by_time
from src.evaluate import print_scores, plot_actual_vs_predicted
def main():
    print("1. Loading and cleaning the data...")
    df = clean_data(load_raw_data())
    print("2. Splitting by time...")
    X_train, X_test, y_train, y_test = split_by_time(df)
    print(" Train:", X_train.shape, "| Test:", X_test.shape)
    print("3. Training XGBoost...")
    model = XGBRegressor(
        n_estimators = 300,
        learning_rate = 0.05,
        max_depth = 4,
        random_state = 42,
    )
    model.fit(X_train, y_train)
    print("4. Scoring on the test years...")
    pred = model.predict(X_test)
    print_scores(" XGBoost", y_test, pred)
    figure_path = ROOT / "reports" / "figures" / "actual_vs_predicted.png"
    figure_path.parent.mkdir(parents = True, exist_ok = True)
    plot_actual_vs_predicted(y_test, pred, save_path = figure_path)
    print("5. Retraining on ALL years (1996-2024) for the app...")
    final_model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        random_state=42,
    )
    X_all = pd.concat([X_train, X_test])              
    y_all = pd.concat([y_train, y_test])              
    final_model.fit(X_all, y_all)                     

    print("6. Saving the model and its columns...")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)                        # save the all-years model
    with open(MODEL_PATH.parent / "feature_columns.json", "w") as f:
        json.dump(list(X_train.columns), f, indent=2)
        print("Done. Model saved to:", MODEL_PATH)
if __name__ == "__main__":
    main()