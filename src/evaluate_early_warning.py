
import pandas as pd
import joblib
from pathlib import Path


# ---------------------------------------------------------
# 1. Шляхи
# ---------------------------------------------------------

raw_path = Path("data/raw/telemetry.csv")
test_path = Path("data/processed/test_prediction.csv")

models_dir = Path("models/future_prediction")
results_dir = Path("data/processed/future_prediction_results")
results_dir.mkdir(parents=True, exist_ok=True)

HORIZON = 10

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


# ---------------------------------------------------------
# 2. Завантаження даних
# ---------------------------------------------------------

raw_data = pd.read_csv(raw_path)
test_data = pd.read_csv(test_path)

raw_data["timestamp"] = pd.to_datetime(
    raw_data["timestamp"]
)

raw_data = raw_data.sort_values(
    ["flight_id", "timestamp"]
).reset_index(drop=True)

test_flights = sorted(
    test_data["flight_id"].unique()
)

print("=== ПЕРЕВІРКА РАННЬОГО ПОПЕРЕДЖЕННЯ ===")
print(f"Тестових польотів: {len(test_flights)}")
print(f"Прогнозний горизонт: {HORIZON} кроків")


# ---------------------------------------------------------
# 3. Моделі
# ---------------------------------------------------------

model_files = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib"
}

results = []


# ---------------------------------------------------------
# 4. Аналіз польотів
# ---------------------------------------------------------

for model_name, filename in model_files.items():

    model = joblib.load(models_dir / filename)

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

        # Польоти без втрати зв'язку
        if not loss_positions:

            print(
                f"Політ {flight_id}: "
                "фактичної втрати не було"
            )

            continue

        # Перший запис, де починається loss
        loss_start = loss_positions[0]

        # Аналізуємо лише 10 записів до втрати
        window_start = max(
            0,
            loss_start - HORIZON
        )

        before_loss = flight.iloc[
            window_start:loss_start
        ].copy()

        if before_loss.empty:
            print(
                f"Політ {flight_id}: "
                "немає записів перед втратою"
            )
            continue

        # Прогноз моделі для кожного запису
        predictions = model.predict(
            before_loss[FEATURE_COLUMNS]
        )

        before_loss["prediction"] = predictions

        warning_positions = before_loss.index[
            before_loss["prediction"] == 1
        ].tolist()

        if warning_positions:

            first_warning = warning_positions[0]

            lead_steps = (
                loss_start - first_warning
            )

            detected = 1

            print(
                f"Політ {flight_id}: "
                f"попередження за {lead_steps} "
                "кроків до втрати"
            )

        else:

            lead_steps = None
            detected = 0

            print(
                f"Політ {flight_id}: "
                "втрату не передбачено"
            )

        results.append({
            "model": model_name,
            "flight_id": int(flight_id),
            "loss_start_position": int(loss_start),
            "detected": detected,
            "lead_steps": lead_steps
        })


# ---------------------------------------------------------
# 5. Збереження результатів
# ---------------------------------------------------------

results_df = pd.DataFrame(results)

results_path = (
    results_dir / "early_warning_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)


# ---------------------------------------------------------
# 6. Підсумкова статистика
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("ПІДСУМКИ РАННЬОГО ПОПЕРЕДЖЕННЯ")
print("=" * 60)

if not results_df.empty:

    for model_name, group in results_df.groupby("model"):

        total = len(group)

        detected = int(
            group["detected"].sum()
        )

        missed = total - detected

        detected_leads = group.loc[
            group["detected"] == 1,
            "lead_steps"
        ]

        average_lead = (
            detected_leads.mean()
            if not detected_leads.empty
            else 0
        )

        print(f"\n{model_name}")

        print(
            f"Польотів із втратою: {total}"
        )

        print(
            f"Попереджено: {detected}"
        )

        print(
            f"Не попереджено: {missed}"
        )

        print(
            f"Середнє випередження: "
            f"{average_lead:.2f} кроків"
        )

else:
    print(
        "У тестових польотах немає "
        "випадків втрати зв'язку."
    )


print(
    f"\nРезультати збережено: {results_path}"
)
