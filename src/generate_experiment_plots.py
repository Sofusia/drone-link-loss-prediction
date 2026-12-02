
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


# ---------------------------------------------------------
# 1. Налаштування
# ---------------------------------------------------------

RESULTS_DIR = Path(
    "data/processed/future_prediction_results_v2"
)

FIGURES_DIR = Path("results/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

TEST_PATH = Path(
    "data/processed/test_prediction_v2.csv"
)

RAW_PATH = Path(
    "data/raw/telemetry_v2.csv"
)

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11
})


def save_figure(filename):
    path = FIGURES_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Збережено: {path}")


# ---------------------------------------------------------
# 2. Завантаження результатів
# ---------------------------------------------------------

comparison = pd.read_csv(
    RESULTS_DIR / "model_comparison.csv"
)

scenarios = pd.read_csv(
    RESULTS_DIR / "scenario_evaluation.csv"
)

early_summary = pd.read_csv(
    RESULTS_DIR / "early_warning_summary.csv"
)

early_flights = pd.read_csv(
    RESULTS_DIR / "early_warning_by_flight.csv"
)

predictions = pd.read_csv(
    RESULTS_DIR / "early_warning_predictions.csv"
)

test_data = pd.read_csv(TEST_PATH)
raw_data = pd.read_csv(RAW_PATH)


# ---------------------------------------------------------
# 3. Порівняння моделей
# ---------------------------------------------------------

def plot_model_comparison():

    model_names = {
        "logistic_regression": "Logistic Regression",
        "decision_tree": "Decision Tree",
        "random_forest": "Random Forest"
    }

    labels = [
        model_names.get(name, name)
        for name in comparison["model"]
    ]

    x = np.arange(len(labels))
    width = 0.24

    fig, ax = plt.subplots(figsize=(10, 5.5))

    metrics = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1_score", "F1-score")
    ]

    for i, (column, label) in enumerate(metrics):

        positions = x + (i - 1) * width

        bars = ax.bar(
            positions,
            comparison[column],
            width,
            label=label
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=3,
            fontsize=9
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Metric value")
    ax.set_title("Model Performance Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure("01_model_comparison.png")


# ---------------------------------------------------------
# 4. Матриця помилок Random Forest
# ---------------------------------------------------------

def plot_confusion_matrix():

    rf_predictions = predictions[
        predictions["model"] == "Random Forest V2"
    ]

    y_true = rf_predictions["link_loss_future"]
    y_pred = rf_predictions["predicted_class"]

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["No loss", "Future loss"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        values_format="d"
    )

    ax.set_title("Random Forest V2 - Confusion Matrix")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")

    save_figure("02_confusion_matrix.png")


# ---------------------------------------------------------
# 5. Хибні попередження за сценаріями
# ---------------------------------------------------------

def plot_scenario_false_positives():

    # Частка FP серед фактично негативних записів
    data = scenarios.copy()

    data["negative_records"] = (
        data["records"] - data["positive_records"]
    )

    data["false_positive_rate"] = (
        100
        * data["false_positives"]
        / data["negative_records"]
    )

    data = data.sort_values(
        "false_positive_rate"
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))

    bars = ax.barh(
        data["scenario"],
        data["false_positive_rate"]
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=4
    )

    ax.set_xlim(
        0,
        max(data["false_positive_rate"]) * 1.2
    )

    ax.set_xlabel("False positive rate (%)")
    ax.set_ylabel("Flight scenario")
    ax.set_title(
        "Random Forest V2 - False Positives by Scenario"
    )
    ax.grid(axis="x", alpha=0.2)

    save_figure("03_false_positives_by_scenario.png")


# ---------------------------------------------------------
# 6. Завчасність попереджень
# ---------------------------------------------------------

def plot_early_warning_comparison():

    data = early_summary.copy()

    labels = data["model"].tolist()

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5.5))

    bars = ax.bar(
        x,
        data["mean_warning_lead"],
        width=0.5
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=4
    )

    ax.axhline(
        y=10,
        linestyle="--",
        color="gray",
        label="Prediction horizon: 10 steps"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 12)
    ax.set_ylabel("Mean warning lead (steps)")
    ax.set_title(
        "Mean Early Warning Lead Time"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure("04_early_warning_lead.png")


# ---------------------------------------------------------
# 7. Приклад прогнозування протягом польоту
# ---------------------------------------------------------

def plot_flight_example():

    rf_predictions = predictions[
        predictions["model"] == "Random Forest V2"
    ].copy()

    # Беремо один тестовий політ із втратою
    loss_flights = early_flights[
        (early_flights["model"] == "Random Forest V2")
        & (early_flights["has_loss"] == True)
    ]

    if loss_flights.empty:
        print("Немає польотів із втратою.")
        return

    flight_id = loss_flights.iloc[0]["flight_id"]

    flight = rf_predictions[
        rf_predictions["flight_id"] == flight_id
    ].sort_values("step")

    raw_flight = raw_data[
        raw_data["flight_id"] == flight_id
    ].sort_values("step")

    loss_rows = raw_flight[
        raw_flight["connection_lost"]
        .astype(str)
        .str.lower() == "true"
    ]

    if loss_rows.empty:
        print("Не знайдено крок фактичної втрати.")
        return

    loss_step = int(loss_rows.iloc[0]["step"])

    fig, ax = plt.subplots(figsize=(11, 5.5))

    ax.plot(
        flight["step"],
        flight["risk_score"] * 100,
        linewidth=2,
        label="Random Forest V2 risk score"
    )

    ax.axhline(
        y=50,
        linestyle="--",
        color="orange",
        label="Warning threshold (50%)"
    )

    ax.axvline(
        x=loss_step,
        linestyle="-",
        color="red",
        label=f"Actual link loss (step {loss_step})"
    )

    ax.axvspan(
        loss_step - 10,
        loss_step,
        alpha=0.1,
        color="red",
        label="10-step prediction window"
    )

    ax.set_ylim(0, 105)
    ax.set_xlabel("Flight step")
    ax.set_ylabel("Model risk score (%)")
    ax.set_title(
        f"Link-Loss Prediction During Flight {flight_id}"
    )
    ax.legend(loc="best")
    ax.grid(alpha=0.2)

    save_figure("05_flight_risk_example.png")


# ---------------------------------------------------------
# 8. Запуск
# ---------------------------------------------------------

def main():

    print("=== ГЕНЕРАЦІЯ ГРАФІКІВ ===")

    plot_model_comparison()
    plot_confusion_matrix()
    plot_scenario_false_positives()
    plot_early_warning_comparison()
    plot_flight_example()

    print("\nУсі графіки сформовано.")


if __name__ == "__main__":
    main()
