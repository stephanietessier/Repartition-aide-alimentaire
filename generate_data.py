"""Generate an imaginary dataset for food aid allocation.

The data is synthetic and intended only for education, GitHub portfolios, and Colab demos.
"""
from pathlib import Path
import numpy as np
import pandas as pd

RANDOM_SEED = 42
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_PATH = DATA_DIR / "imaginary_food_aid_data.csv"


def generate_food_aid_data(n_districts: int = 120, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    district_names = [f"Quartier_{i:03d}" for i in range(1, n_districts + 1)]
    population = rng.integers(800, 45000, n_districts)
    poverty_rate = rng.uniform(0.05, 0.75, n_districts)
    children_rate = rng.uniform(0.08, 0.42, n_districts)
    elderly_rate = rng.uniform(0.04, 0.30, n_districts)
    unemployment_rate = rng.uniform(0.03, 0.38, n_districts)
    recent_disaster_score = rng.uniform(0, 1, n_districts)
    current_food_stock = rng.integers(50, 9000, n_districts)
    distance_to_warehouse_km = rng.uniform(1, 180, n_districts)

    vulnerability = (
        0.35 * poverty_rate
        + 0.20 * children_rate
        + 0.15 * elderly_rate
        + 0.20 * unemployment_rate
        + 0.10 * recent_disaster_score
    )

    baseline_need = population * vulnerability * 0.32
    stock_penalty = np.maximum(0, 1200 - current_food_stock) * 0.18
    disaster_boost = population * recent_disaster_score * 0.04
    noise = rng.normal(0, 120, n_districts)

    predicted_need_baskets = np.maximum(
        0,
        baseline_need + stock_penalty + disaster_boost + noise,
    ).round().astype(int)

    data = pd.DataFrame(
        {
            "district": district_names,
            "population": population,
            "poverty_rate": poverty_rate.round(3),
            "children_rate": children_rate.round(3),
            "elderly_rate": elderly_rate.round(3),
            "unemployment_rate": unemployment_rate.round(3),
            "recent_disaster_score": recent_disaster_score.round(3),
            "current_food_stock": current_food_stock,
            "distance_to_warehouse_km": distance_to_warehouse_km.round(2),
            "predicted_need_baskets": predicted_need_baskets,
        }
    )

    return data


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_food_aid_data()
    df.to_csv(DATA_PATH, index=False)
    print(f"Dataset created: {DATA_PATH}")
    print(df.head())


if __name__ == "__main__":
    main()
