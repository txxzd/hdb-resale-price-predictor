"""Evaluate the XGBoost model on 2026 sales, then refit it on all data and save it.

    python train.py

Writes metrics.json (test-set results only) and models/model.joblib (the refitted model).
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBRegressor

from features import edit_features
from mrt_distance import ROOT, SALES_CSV, add_mrt_distance

TEST_START = "2026-01"
METRICS_JSON = ROOT / "metrics.json"
MODEL_PATH = ROOT / "models/model.joblib"

NUM_COLS = ["floor_area_sqm", "remaining_lease_months", "storey_mid", "months_since_2017", "dist_mrt_m"]
CAT_COLS = ["town", "flat_type", "flat_model"]

# Bands of actual sale price in dollars; each includes its lower limit.
# No $ in the labels, because Jupyter renders text between two $ signs as maths.
PRICE_BANDS = {
    "Under 400k": 0,
    "400k to 600k": 400_000,
    "600k to 800k": 600_000,
    "800k to 1M": 800_000,
    "1M and over": 1_000_000,
}


def build_pipeline():
    pre = ColumnTransformer([
        ("num", "passthrough", NUM_COLS),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_COLS),
    ])
    return Pipeline([("pre", pre), ("model", XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=8))])


def add_errors(sales, predictions):
    """Add price band and prediction errors. A negative `error` means the model predicted too low."""
    error = predictions - sales["resale_price"]
    return sales.assign(
        price_band=pd.cut(sales["resale_price"], [*PRICE_BANDS.values(), np.inf], right=False, labels=list(PRICE_BANDS)),
        error=error,
        abs_error=error.abs(),
        abs_pct_error=error.abs() / sales["resale_price"] * 100,
    )


def error_table(results, by):
    """MAE, MAPE (%) and row count for each group in column `by`."""
    return results.groupby(by, observed=True).agg(
        mae=("abs_error", "mean"), mape=("abs_pct_error", "mean"), rows=("abs_error", "size"))


def main():
    df = add_mrt_distance(edit_features(pd.read_csv(SALES_CSV)))
    train = df[df["month"] < TEST_START]
    test = df[df["month"] >= TEST_START]

    model = build_pipeline().fit(train, train["resale_price"])
    predictions = model.predict(test)
    mae = mean_absolute_error(test["resale_price"], predictions)
    r2 = r2_score(test["resale_price"], predictions)
    print(f"MAE: ${mae:,.0f}, R2: {r2:.3f}")

    results = add_errors(test, predictions)
    metrics = {
        "mae": mae,
        "r2": r2,
        "abs_pct_error_p80": results["abs_pct_error"].quantile(0.8),
        **{f"by_{by}": error_table(results, by).to_dict("index") for by in ["town", "flat_type", "price_band"]},
    }
    METRICS_JSON.write_text(json.dumps(metrics, indent=2) + "\n")

    # The saved model has seen the test sales, so the metrics above do not come from it.
    final_model = build_pipeline().fit(df, df["resale_price"])
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)
    print(f"Saved {METRICS_JSON.name} and {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
