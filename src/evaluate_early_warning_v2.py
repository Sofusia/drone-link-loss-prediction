
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ---------------------------------------------------------
# 1. Налаштування
# ---------------------------------------------------------

TEST_PATH = Path(
    "data/processed/test_prediction_v2.csv"
)

RAW_PATH = Path(
    "data/raw/telemetry_v2.csv"
)

RESULTS_DIR = Path(
    "data/processed/future_prediction_results_v2"
)

MODEL_PATHS = {
    "Logistic Regression V1": Path(
        "models/future_prediction/logistic_regression.joblib"
    ),
    "Random Forest V2": Path(
        "models/future_prediction_v2/random_forest.joblib"
    )
}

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

PREDICTION_HORIZON = 10
RISK_THRESHOLD = 0.5


# ---------------------------------------------------------
# 2. Завантаження даних
# ---------------------------------------------------------

test_data = pd.read_csv(TEST_PATH)
raw_data = pd.read_csv(RAW_PATH)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# Точний крок фактичної втрати для кожного польоту
loss_steps = (
    raw_data.loc[
        raw_data["connection_lost"].astype(str).str.lower()
        == "true"
    ]
    .groupby("flight_id")["step"]
    .min()
    .to_dict()
)

test_flight_ids = set(
    test_data["flight_id"].unique()
)

test_loss_flights = (
    test_flight_ids & set(loss_steps.keys())
)

test_no_loss_flights = (
    test_flight_ids - set(loss_steps.keys())
)

print("=== ОЦІНЮВАННЯ РАННІХ ПОПЕРЕДЖЕНЬ V2 ===")

print(
    f"Тестових польотів: {len(test_flight_ids)}"
)

print(
    f"Польотів із втратою: "
    f"{len(test_loss_flights)}"
)

print(
    f"Польотів без втрати: "
    f"{len(test_no_loss_flights)}"
)


# ---------------------------------------------------------
# 3. Оцінювання моделей
# ---------------------------------------------------------

summary_results = []
flight_results = []
prediction_results = []

for model_name, model_path in MODEL_PATHS.items():

    print(f"\nМодель: {model_name}")

    model = joblib.load(model_path)

    class_index = list(
        model.classes_
    ).index(1)

    model_data = test_data.copy()

    model_data["risk_score"] = (
        model.predict_proba(
            model_data[FEATURE_COLUMNS]
        )[:, class_index]
    )

    model_data["predicted_class"] = (
        model_data["risk_score"] >= RISK_THRESHOLD
    ).astype(int)

    model_data["model"] = model_name

    prediction_results.append(
        model_data[
            [
                "model",
                "flight_id",
                "step",
                "flight_scenario",
                "link_loss_future",
                "predicted_class",
                "risk_score"
            ]
        ].copy()
    )

    detected_events = 0
    missed_events = 0

    early_warning_flights = 0
    false_alarm_flights = 0

    warning_leads = []

    for flight_id, flight in model_data.groupby(
        "flight_id"
    ):

        flight = flight.sort_values("step")

        has_loss = flight_id in loss_steps

        warnings = flight.loc[
            flight["predicted_class"] == 1,
            "step"
        ].tolist()

        first_warning_step = (
            int(warnings[0])
            if warnings
            else None
        )

        loss_step = (
            int(loss_steps[flight_id])
            if has_loss
            else None
        )

        detected_in_window = False
        first_window_warning = None
        warning_lead = None
        early_warning_count = 0

        if has_loss:

            window_start = (
                loss_step - PREDICTION_HORIZON
            )

            # Попередження у правильному
            # 10-кроковому вікні
            window_warnings = [
                step
                for step in warnings
                if window_start <= step < loss_step
            ]

            # Попередження раніше ніж
            # за 10 кроків до втрати
            early_warnings = [
                step
                for step in warnings
                if step < window_start
            ]

            early_warning_count = len(
                early_warnings
            )

            if early_warnings:
                early_warning_flights += 1

            if window_warnings:

                detected_in_window = True
                detected_events += 1

                first_window_warning = int(
                    window_warnings[0]
                )

                warning_lead = (
                    loss_step - first_window_warning
                )

                warning_leads.append(
                    warning_lead
                )

            else:
                missed_events += 1

        else:

            # На польотах без втрати
            # будь-яке попередження є хибним
            if warnings:
                false_alarm_flights += 1

        flight_results.append({
            "model": model_name,
            "flight_id": flight_id,
            "flight_scenario": (
                flight["flight_scenario"].iloc[0]
            ),
            "has_loss": has_loss,
            "loss_step": loss_step,
            "first_warning_step": first_warning_step,
            "detected_in_window": detected_in_window,
            "first_window_warning": first_window_warning,
            "warning_lead_steps": warning_lead,
            "early_warning_count": early_warning_count,
            "total_warnings": len(warnings)
        })

    # ---------------------------------------------
    # Метрики на рівні записів
    # ---------------------------------------------

    y_true = model_data["link_loss_future"]
    y_pred = model_data["predicted_class"]

    false_positives = int(
        ((y_true == 0) & (y_pred == 1)).sum()
    )

    negative_records = int(
        (y_true == 0).sum()
    )

    false_positive_rate = (
        false_positives / negative_records
        if negative_records
        else 0
    )

    # ---------------------------------------------
    # Підсумок
    # ---------------------------------------------

    summary_results.append({
        "model": model_name,
        "loss_flights": len(test_loss_flights),
        "detected_events": detected_events,
        "missed_events": missed_events,
        "event_detection_rate": (
            detected_events / len(test_loss_flights)
            if test_loss_flights
            else 0
        ),
        "mean_warning_lead": (
            float(np.mean(warning_leads))
            if warning_leads
            else np.nan
        ),
        "median_warning_lead": (
            float(np.median(warning_leads))
            if warning_leads
            else np.nan
        ),
        "early_warning_flights": early_warning_flights,
        "false_alarm_flights": false_alarm_flights,
        "no_loss_flights": len(test_no_loss_flights),
        "false_alarm_flight_rate": (
            false_alarm_flights / len(test_no_loss_flights)
            if test_no_loss_flights
            else 0
        ),
        "false_positive_records": false_positives,
        "false_positive_rate": false_positive_rate
    })


# ---------------------------------------------------------
# 4. Збереження результатів
# ---------------------------------------------------------

summary_df = pd.DataFrame(summary_results)
flights_df = pd.DataFrame(flight_results)
predictions_df = pd.concat(
    prediction_results,
    ignore_index=True
)

summary_path = (
    RESULTS_DIR / "early_warning_summary.csv"
)

flights_path = (
    RESULTS_DIR / "early_warning_by_flight.csv"
)

predictions_path = (
    RESULTS_DIR / "early_warning_predictions.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)

flights_df.to_csv(
    flights_path,
    index=False
)

predictions_df.to_csv(
    predictions_path,
    index=False
)


# ---------------------------------------------------------
# 5. Виведення результатів
# ---------------------------------------------------------

print("\n=== ПІДСУМКОВЕ ПОРІВНЯННЯ ===")

display_columns = [
    "model",
    "loss_flights",
    "detected_events",
    "missed_events",
    "event_detection_rate",
    "mean_warning_lead",
    "median_warning_lead",
    "early_warning_flights",
    "false_alarm_flights",
    "false_alarm_flight_rate",
    "false_positive_records",
    "false_positive_rate"
]

print(
    summary_df[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\n=== ПОЯСНЕННЯ ПОКАЗНИКІВ ===")

print(
    "event_detection_rate — частка подій втрати, "
    "виявлених у межах останніх 10 кроків."
)

print(
    "mean_warning_lead — середня завчасність "
    "першого попередження в цьому вікні."
)

print(
    "early_warning_flights — кількість польотів "
    "із попередженнями раніше ніж за 10 кроків."
)

print(
    "false_alarm_flights — кількість польотів "
    "без втрати, де виникло хоча б одне попередження."
)

print("\nФайли результатів:")

print(summary_path)
print(flights_path)
print(predictions_path)
