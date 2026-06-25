"""Train a simple ML model to predict food basket needs."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "imaginary_food_aid_data.csv"
MODEL_PATH = PROJECT_DIR / "models" / "food_need_model.joblib"

FEATURES = [
    "population",
    "poverty_rate",
    "children_rate",
    "elderly_rate",
    "unemployment_rate",
    "recent_disaster_score",
    "current_food_stock",
    "distance_to_warehouse_km",
]
TARGET = "predicted_need_baskets"


def train_model() -> None:
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=250,
        random_state=42,
        min_samples_leaf=2,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH)

    print(f"Model saved: {MODEL_PATH}")
    print(f"MAE: {mae:.2f} baskets")
    print(f"R²: {r2:.3f}")


if __name__ == "__main__":
    train_model()
