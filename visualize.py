"""Create simple charts for the food aid allocation project."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_PATH = PROJECT_DIR / "outputs" / "allocation_results.csv"
CHART_PATH = PROJECT_DIR / "outputs" / "priority_chart.png"


def create_priority_chart() -> None:
    df = pd.read_csv(RESULTS_PATH).head(15)

    plt.figure(figsize=(11, 6))
    plt.barh(df["district"], df["allocated_baskets"])
    plt.gca().invert_yaxis()
    plt.title("Top 15 quartiers prioritaires — paniers alloués")
    plt.xlabel("Paniers alimentaires alloués")
    plt.ylabel("Quartier")
    plt.tight_layout()

    CHART_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(CHART_PATH, dpi=160)
    print(f"Chart saved: {CHART_PATH}")


if __name__ == "__main__":
    create_priority_chart()
