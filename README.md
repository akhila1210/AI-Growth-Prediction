# AI Growth Index Prediction

An end-to-end machine learning project that predicts a country's **AI Growth Index (0-100)** from 65 indicators such as cloud adoption, AI talent, and digital infrastructure. It covers data exploration, cleaning, model comparison, a saved model, and a small Streamlit web app.

> **Note:** the dataset is **synthetic** (simulated with Python). The results show how the method works, not real-world facts.

## Overview

- **Problem type:** regression (predicting a number between 0 and 100)
- **Models compared:** Linear Regression, Random Forest, XGBoost, and a Linear + XGBoost hybrid
- **Evaluation:** time-based split (train on 1996-2018, test on 2019-2024) using RMSE, MAE, and R²
- **Extras:** a leakage test, feature importance, and a web app where you enter a few indicators and get a prediction

## Dataset

|           |                                      |
| --------- | ------------------------------------ |
| Rows      | 4,553 (one row per country per year) |
| Columns   | 67                                   |
| Countries | 157                                  |
| Years     | 1996-2024                            |
| Target    | `ai_growth_index`                    |

The columns cover these groups: economy, digital infrastructure, research and talent, business and funding, government and policy, society, and AI use in industries.

**How it was made:** `scripts/make_ai_growth_dataset.py` generates the data with a fixed random seed, so it can be recreated exactly. The relationships between columns were designed on purpose (for example, more cloud adoption and AI engineers lead to a higher index, with a growth boom after about 2012), and noise and about 2% missing values were added to practice data cleaning.

**What this means:** a model trained on this data rediscovers the rules used to build it. It is a safe way to practice the full workflow, but it says nothing about the real world.

## Method

1. **Exploration** (`notebooks/01_eda.ipynb`): checked the target, missing values, trends over time, regions, and correlations.
2. **Cleaning** (`notebooks/02_cleaning_features.ipynb`): dropped `record_id`, `country`, and `ai_growth_yoy_change`; filled missing values with the median of the same year; one-hot encoded the three text columns.
3. **Modeling** (`notebooks/03_modeling.ipynb`): split by time (train 1996-2018, test 2019-2024), compared four models, ran a leakage test, and measured feature importance.
4. **Code in `src/`:** the working steps were moved into reusable files, and `python -m src.train` rebuilds the model.
5. **App** (`app/streamlit_app.py`): a Streamlit page where you enter key indicators and get a prediction.

The split is by **time** instead of random, because a random split would put neighboring years of the same country in both train and test and make the scores look better than they are.

## Results

**Test scores using all 71 columns:**

| Model                     | RMSE  | MAE   | R²    |
| ------------------------- | ----- | ----- | ----- |
| Linear Regression         | 5.741 | 4.446 | 0.804 |
| Random Forest             | 6.451 | 4.771 | 0.753 |
| XGBoost                   | 6.583 | 4.967 | 0.743 |
| Hybrid (Linear + XGBoost) | 4.843 | 3.631 | 0.861 |

**Test scores after removing 6 result-like columns (65 features):**

| Model                         | RMSE     | R²        |
| ----------------------------- | -------- | --------- |
| Linear Regression             | 14.35    | -0.221    |
| Random Forest                 | 8.33     | 0.588     |
| **XGBoost (used in the app)** | **7.53** | **0.664** |
| Hybrid (Linear + XGBoost)     | 13.24    | -0.04     |

### Key findings

- **Tree models cannot go beyond the values they saw in training.** The highest training value was 65.6, so Random Forest never predicted above 63.3, while real test values reached 84.8. Linear Regression can continue a trend, but it predicted values above 100 (up to 101.4).
- **A hybrid fixed this on the full data.** Linear Regression draws the overall trend and XGBoost learns only its leftover errors (R² 0.861).
- **Some columns are partly results of AI growth, not causes** (AI adoption in healthcare, manufacturing and agriculture, enterprise AI adoption, AI job postings, online AI course enrollment). Removing them lowered every score. Linear Regression fell below the "always guess the average" baseline (R² below 0), and the hybrid failed with it.
- **The honest model is XGBoost without those columns** (R² 0.664). It uses only information a user could know before the growth happens, so it is the one used in the app.

### Charts

![Average AI growth index by year](reports/figures/avg_ai_growth_by_year.png)

![Average AI growth index by region in 2024](reports/figures/ai_growth_by_region_2024.png)

![Top columns correlated with the target](reports/figures/top_correlations.png)

![Feature importance](reports/figures/feature_importance.png)

![Actual vs predicted](reports/figures/actual_vs_predicted.png)

The most used columns were `open_source_ai_contributions` (about 48% of importance) and `ai_engineers_per_100k` (about 26%), followed by cloud adoption and fiber coverage. In this simulated data, open-source contributions grow strongly over time, so the model partly uses them as a stand-in for the AI boom itself. They should not be read as a cause. Feature importance in general shows what the model used, not what causes growth.

## How to run

Developed with Python 3.15.2 on Windows.

```bash
# 1. get the project and open its folder
git clone https://github.com/YOUR-USERNAME/ai-growth-prediction.git
cd ai-growth-prediction

# 2. create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac/Linux

# 3. install the libraries
pip install -r requirements.txt

# 4. train the model (this creates models/best_model.joblib)
python -m src.train

# 5. start the web app
streamlit run app/streamlit_app.py
```

The trained model file is not stored in this repository, so step 4 is required before starting the app. To follow the analysis, open the notebooks in `notebooks/` in order (01, 02, 03).

## Project structure

```
ai-growth-prediction/
├── .vscode/
│   └── settings.json               # VS Code settings
├── app/
│   └── streamlit_app.py            # the web app
├── data/
│   ├── raw/                        # original dataset (never edited)
│   └── processed/                  # cleaned dataset
├── models/
│   └── feature_columns.json        # column list (best_model.joblib is created by src/train.py)
├── notebooks/
│   ├── 01_eda.ipynb                # exploration
│   ├── 02_cleaning_features.ipynb  # cleaning and encoding
│   └── 03_modeling.ipynb           # model comparison
├── reports/figures/                # charts used in this README
├── scripts/
│   └── make_ai_growth_dataset.py   # generates the synthetic dataset
├── src/
│   ├── __init__.py
│   ├── config.py                   # paths and settings
│   ├── data_loader.py              # loads the CSV files
│   ├── preprocessing.py            # cleaning and time-based split
│   ├── train.py                    # trains and saves the model
│   ├── evaluate.py                 # RMSE, MAE, R² and plots
│   └── predict.py                  # turns user input into a prediction
├── .gitignore
├── requirements.txt
└── README.md
```

## Limitations

- **Synthetic data.** The relationships were written into the data by design, so the model learns those rules, not real-world facts.
- **Scores may be slightly optimistic.** Modeling choices (such as the hybrid and the leakage test) were compared on the test years, without a separate validation set.
- **No forecasting beyond the data.** Tree models cannot predict values higher than those seen in training, so the app is not a reliable forecast for future years.
- **The app uses 5 inputs.** The other 60 columns are filled with typical values for the chosen year, so predictions are rough estimates.
- **The app's model is retrained on all years (1996-2024).** The scores above come from the same settings trained on 1996-2018 only, so the saved model's own accuracy cannot be measured.
- **Moderate accuracy.** The final model explains about 66% of the variation (R² 0.664) on unseen years.
- **Batch model, not real-time.** It predicts on request from typed inputs and does not use a live data stream.

## Possible next steps

- Add a separate validation split for choosing models
- Repeat the project with real data (for example World Bank indicators)
- Let the user enter more of the 65 indicators
- Deploy the app online (for example with Streamlit Community Cloud)
