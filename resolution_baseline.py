
import duckdb
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

from mlflow_tracking import (
    log_model_run,
    RESOLUTION_EXPERIMENT,
)

DATA_PATH = "data/warehouse/clean_dockets.parquet"

con = duckdb.connect()

df = con.execute(
    """
    SELECT
        logged_ts,
        closed_ts,
        nature_clean,
        subdivision_clean,
        is_batch_closed,
        UPPER(TRIM(STATUS)) AS status
    FROM read_parquet(?)
    """,
    [DATA_PATH],
).fetchdf()

con.close()

# Keep valid, closed records in mapped subdivisions.
df = df[
    (df["status"] == "CLOSED")
    & (df["subdivision_clean"].notna())
    & (df["subdivision_clean"] != "Unallocated")
    & (df["logged_ts"].notna())
    & (df["closed_ts"].notna())
    & (df["closed_ts"] >= df["logged_ts"])
].copy()

# Calculate actual resolution time in hours.
df["resolution_hours"] = (
    df["closed_ts"] - df["logged_ts"]
).dt.total_seconds() / 3600

df = df[
    (df["resolution_hours"] >= 0)
    & (df["nature_clean"].notna())
].copy()

df = df.sort_values("logged_ts").reset_index(drop=True)

def run_baseline(data, run_label):
    split_index = int(len(data) * 0.8)

    train = data.iloc[:split_index].copy()
    test = data.iloc[split_index:].copy()

    # Historical median resolution time by complaint type.
    overall_median = train["resolution_hours"].median()

    category_medians = train.groupby(
        "nature_clean"
    )["resolution_hours"].median()

    predictions = (
        test["nature_clean"]
        .map(category_medians)
        .fillna(overall_median)
    )

    actual = test["resolution_hours"]

    mae = mean_absolute_error(actual, predictions)
    rmse = np.sqrt(mean_squared_error(actual, predictions))
    p90_error = np.percentile(
        np.abs(actual - predictions), 90
    )

    print(f"\n--- {run_label} ---")
    print(f"Training records: {len(train)}")
    print(f"Testing records: {len(test)}")
    print(f"MAE: {mae:.2f} hours")
    print(f"RMSE: {rmse:.2f} hours")
    print(f"P90 absolute error: {p90_error:.2f} hours")

    run_id = log_model_run(
        experiment_name=RESOLUTION_EXPERIMENT,
        run_name=run_label,
        model_type="Historical category median baseline",
        params={
            "split_method": "Chronological 80/20",
            "prediction_group": "Complaint nature",
            "batch_closures_included": run_label.endswith("including_batch"),
        },
        metrics={
            "MAE_hours": float(mae),
            "RMSE_hours": float(rmse),
            "P90_absolute_error_hours": float(p90_error),
            "test_records": float(len(test)),
            "train_records": float(len(train)),
        },
        data_version="clean_dockets_30475_phase1",
        extra_tags={
            "evaluation": "chronological_holdout",
            "sensitivity": run_label,
        },
    )

    print(f"MLflow run ID: {run_id}")


print(f"Valid mapped closed records: {len(df)}")

# Sensitivity run 1: include flagged batch closures.
run_baseline(df, "resolution_baseline_including_batch")

# Sensitivity run 2: exclude flagged batch closures.
without_batch = df[~df["is_batch_closed"].fillna(False)].copy()
run_baseline(without_batch, "resolution_baseline_excluding_batch")

print("\nBoth baseline runs completed.")
