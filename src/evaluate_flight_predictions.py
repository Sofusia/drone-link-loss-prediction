
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path


# ---------------------------------------------------------
# 1. Налаштування
# ---------------------------------------------------------

RAW_PATH = Path("data/raw/telemetry.csv")
TEST_PATH = Path("data/processed/test_prediction.csv")

MODELS_DIR = Path("models/future_prediction")

RESULTS_DIR = Path(
    "data/processed/future_prediction_results"
)

PLOTS_DIR = RESULTS_DIR / "flight_plots"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

PREDICTION_HORIZON = 10
RISK_THRESHOLD = 0.5

FEATURE_COLUMNS = [
    "rssi",
    "packet_loss",
    "latency",
    "distance",
    "altitude",
    "speed",
    "packet_rate",
    "rssi_trend"
]

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib"
}


# ---------------------------------------------------------
# 2. Завантаження даних
# ---------------------------------------------------------

raw_data = pd.read_csv(RAW_PATH)
test_data = pd.read_csv(TEST_PATH)

raw_data["timestamp"] = pd.to_datetime(
    raw_data["timestamp"]
)

raw_data = raw_data.sort_values(
    ["flight_id", "timestamp"]
).reset_index(drop=True)

test_flights = sorted(
    test_data["flight_id"].unique()
)

print("=== АНАЛІЗ ПРОГНОЗІВ ПРОТЯГОМ ПОЛЬОТУ ===")

print(
    f"Кількість тестових польотів: "
    f"{len(test_flights)}"
)

print(
    f"Прогнозний горизонт: "
    f"{PREDICTION_HORIZON} кроків"
)


# ---------------------------------------------------------
# 3. Аналіз моделей
# ---------------------------------------------------------

summary_results = []
all_predictions = []

for model_name, model_filename in MODEL_FILES.items():

    model = joblib.load(
        MODELS_DIR / model_filename
    )

    print("\n" + "=" * 60)
    print(f"Модель: {model_name}")
    print("=" * 60)

    for flight_id in test_flights:

        flight = raw_data[
            raw_data["flight_id"] == flight_id
        ].copy().reset_index(drop=True)

        loss_positions = flight.index[
            flight["scenario"] == "loss"
        ].tolist()

        has_loss = len(loss_positions) > 0

        if has_loss:
            loss_start = loss_positions[0]

            # Аналізуємо лише записи до втрати
            flight_before_loss = flight.iloc[
                :loss_start
            ].copy()

        else:
            loss_start = None
            flight_before_loss = flight.copy()

        if flight_before_loss.empty:
            continue

        # ---------------------------------------------
        # Прогнози для всього польоту
        # ---------------------------------------------

        X = flight_before_loss[FEATURE_COLUMNS]

        probabilities = model.predict_proba(X)

        risk_index = list(
            model.classes_
        ).index(1)

        risk_probabilities = probabilities[
            :, risk_index
        ]

        predictions = (
            risk_probabilities >= RISK_THRESHOLD
        ).astype(int)

        flight_before_loss["risk_probability"] = (
            risk_probabilities
        )

        flight_before_loss["predicted_class"] = (
            predictions
        )

        flight_before_loss["risk_percent"] = (
            risk_probabilities * 100
        )

        flight_before_loss["model"] = model_name

        flight_before_loss["step"] = range(
            len(flight_before_loss)
        )

        # ---------------------------------------------
        # Оцінювання прогнозів
        # ---------------------------------------------

        if has_loss:

            steps_to_loss = (
                loss_start
                - flight_before_loss["step"]
            )

            # Позитивна ціль:
            # loss настане протягом 10 кроків
            actual_target = (
                steps_to_loss <= PREDICTION_HORIZON
            ).astype(int)

        else:

            steps_to_loss = pd.Series(
                float("nan"),
                index=flight_before_loss.index
            )

            actual_target = pd.Series(
                0,
                index=flight_before_loss.index
            )

        flight_before_loss["steps_to_loss"] = (
            steps_to_loss
        )

        flight_before_loss["actual_target"] = (
            actual_target
        )

        tp = int(
            (
                (predictions == 1)
                & (actual_target == 1)
            ).sum()
        )

        fp = int(
            (
                (predictions == 1)
                & (actual_target == 0)
            ).sum()
        )

        fn = int(
            (
                (predictions == 0)
                & (actual_target == 1)
            ).sum()
        )

        tn = int(
            (
                (predictions == 0)
                & (actual_target == 0)
            ).sum()
        )

        # ---------------------------------------------
        # Перше попередження
        # ---------------------------------------------

        warning_positions = (
            flight_before_loss.index[
                flight_before_loss[
                    "predicted_class"
                ] == 1
            ].tolist()
        )

        if has_loss and warning_positions:

            first_warning = warning_positions[0]

            first_warning_lead = (
                loss_start - first_warning
            )

        else:

            first_warning_lead = None

        # Перше правильне попередження
        valid_warning_positions = (
            flight_before_loss.index[
                (
                    flight_before_loss[
                        "predicted_class"
                    ] == 1
                )
                & (
                    flight_before_loss[
                        "actual_target"
                    ] == 1
                )
            ].tolist()
        )

        if has_loss and valid_warning_positions:

            first_valid_warning = (
                valid_warning_positions[0]
            )

            valid_warning_lead = (
                loss_start - first_valid_warning
            )

            event_detected = 1

        else:

            valid_warning_lead = None
            event_detected = 0

        summary_results.append({
            "model": model_name,
            "flight_id": int(flight_id),
            "has_loss": int(has_loss),
            "loss_start_step": loss_start,
            "records_analyzed": len(
                flight_before_loss
            ),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "event_detected": event_detected,
            "first_warning_lead": first_warning_lead,
            "valid_warning_lead": valid_warning_lead
        })

        all_predictions.append(
            flight_before_loss
        )

        # ---------------------------------------------
        # Побудова графіка
        # ---------------------------------------------

        fig, ax = plt.subplots(
            figsize=(12, 5)
        )

        ax.plot(
            flight_before_loss["step"],
            flight_before_loss["risk_percent"],
            label="Predicted risk",
            linewidth=2
        )

        ax.axhline(
            y=RISK_THRESHOLD * 100,
            linestyle="--",
            label="Decision threshold (50%)"
        )

        if has_loss:

            ax.axvline(
                x=loss_start,
                linestyle="--",
                label="Actual loss"
            )

            warning_start = max(
                0,
                loss_start - PREDICTION_HORIZON
            )

            ax.axvspan(
                warning_start,
                loss_start,
                alpha=0.12,
                label="Prediction horizon"
            )

        ax.set_title(
            f"{model_name} - Flight {flight_id}"
        )

        ax.set_xlabel(
            "Telemetry step"
        )

        ax.set_ylabel(
            "Predicted risk (%)"
        )

        ax.set_ylim(0, 105)
        ax.grid(alpha=0.3)
        ax.legend()

        plt.tight_layout()

        safe_model_name = (
            model_name.lower().replace(" ", "_")
        )

        plot_path = PLOTS_DIR / (
            f"{safe_model_name}_flight_{flight_id}.png"
        )

        plt.savefig(
            plot_path,
            dpi=150
        )

        plt.close(fig)

        print(
            f"Політ {flight_id}: "
            f"TP={tp}, FP={fp}, FN={fn}, TN={tn}, "
            f"випередження={valid_warning_lead}"
        )


# ---------------------------------------------------------
# 4. Збереження результатів
# ---------------------------------------------------------

summary_df = pd.DataFrame(
    summary_results
)

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True
)

summary_path = (
    RESULTS_DIR / "flight_prediction_summary.csv"
)

predictions_path = (
    RESULTS_DIR / "flight_predictions.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)

predictions_df.to_csv(
    predictions_path,
    index=False
)


# ---------------------------------------------------------
# 5. Загальні підсумки
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("ЗАГАЛЬНІ РЕЗУЛЬТАТИ")
print("=" * 60)

for model_name, group in summary_df.groupby("model"):

    total_tp = int(group["tp"].sum())
    total_fp = int(group["fp"].sum())
    total_fn = int(group["fn"].sum())
    total_tn = int(group["tn"].sum())

    loss_flights = group[
        group["has_loss"] == 1
    ]

    detected_events = int(
        loss_flights["event_detected"].sum()
    )

    total_events = len(loss_flights)

    average_lead = (
        loss_flights[
            "valid_warning_lead"
        ].mean()
    )

    precision = (
        total_tp / (total_tp + total_fp)
        if (total_tp + total_fp) > 0
        else 0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if (total_tp + total_fn) > 0
        else 0
    )

    print(f"\n{model_name}")

    print(
        f"Виявлено подій: "
        f"{detected_events}/{total_events}"
    )

    print(
        f"Середнє випередження: "
        f"{average_lead:.2f} кроків"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall: {recall:.4f}"
    )

    print(
        f"Хибних попереджень: {total_fp}"
    )

    print(
        f"Пропущених ризикових записів: "
        f"{total_fn}"
    )


print("\nРезультати збережено:")
print(summary_path)
print(predictions_path)
print(PLOTS_DIR)
