"""Allocate food baskets using predicted need and humanitarian priority."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "imaginary_food_aid_data.csv"
MODEL_PATH = PROJECT_DIR / "models" / "food_need_model.joblib"
OUTPUT_PATH = PROJECT_DIR / "outputs" / "allocation_results.csv"

TOTAL_AVAILABLE_BASKETS = 35000


def min_max(series: pd.Series) -> pd.Series:
    if series.max() == series.min():
        return pd.Series(np.ones(len(series)), index=series.index)
    return (series - series.min()) / (series.max() - series.min())


def allocate_food(total_available_baskets: int = TOTAL_AVAILABLE_BASKETS) -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    features = artifact["features"]

    df["ml_predicted_need"] = model.predict(df[features]).round().astype(int)

    df["stock_shortage_score"] = 1 - min_max(df["current_food_stock"])
    df["logistics_score"] = 1 - min_max(df["distance_to_warehouse_km"])

    df["priority_score"] = (
        0.35 * min_max(df["ml_predicted_need"])
        + 0.20 * df["poverty_rate"]
        + 0.12 * df["children_rate"]
        + 0.10 * df["elderly_rate"]
        + 0.13 * df["recent_disaster_score"]
        + 0.07 * df["stock_shortage_score"]
        + 0.03 * df["logistics_score"]
    )

    weighted_need = df["ml_predicted_need"] * (1 + df["priority_score"])
    df["allocated_baskets"] = (
        weighted_need / weighted_need.sum() * total_available_baskets
    ).round().astype(int)

    df["coverage_rate"] = (
        df["allocated_baskets"] / df["ml_predicted_need"].replace(0, np.nan)
    ).fillna(0).round(3)

    df = df.sort_values("priority_score", ascending=False)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Allocation saved: {OUTPUT_PATH}")
    print(df[["district", "ml_predicted_need", "priority_score", "allocated_baskets", "coverage_rate"]].head(15))
    return df


if __name__ == "__main__":
    allocate_food()
