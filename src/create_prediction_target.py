import pandas as pd
from pathlib import Path


DATA_PATH = Path("data/raw/telemetry.csv")

OUTPUT_PATH = Path(
    "data/processed/telemetry_prediction.csv"
)

PREDICTION_HORIZON = 10


data = pd.read_csv(DATA_PATH)

# Важливо зберегти правильний порядок
# телеметричних записів усередині кожного польоту
data = data.sort_values(
    ["flight_id", "timestamp"]
).reset_index(drop=True)


def create_target_for_flight(flight_data):
    """
    Формує ціль прогнозування для одного польоту.

    target = 1, якщо протягом наступних
    PREDICTION_HORIZON телеметричних кроків
    почнеться стан loss.
    """

    flight_data = flight_data.copy()

    loss_now = (
        flight_data["scenario"] == "loss"
    )

    future_loss = pd.Series(
        False,
        index=flight_data.index
    )

    for step in range(1, PREDICTION_HORIZON + 1):

        future_loss = (
            future_loss
            | loss_now.shift(-step, fill_value=False)
        )

    flight_data["link_loss_future"] = (
        future_loss.astype(int)
    )

    return flight_data


flight_results = []

for flight_id, flight_data in data.groupby(
    "flight_id",
    sort=False
):

    result = create_target_for_flight(
        flight_data
    )

    result["flight_id"] = flight_id

    flight_results.append(result)


data = pd.concat(
    flight_results,
    ignore_index=True
)


# Для навчання залишаємо тільки моменти,
# коли фактична втрата зв'язку ще не настала.
prediction_data = data[
    data["scenario"] != "loss"
].copy()


OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

prediction_data.to_csv(
    OUTPUT_PATH,
    index=False
)


print("=== ФОРМУВАННЯ ЦІЛІ ПРОГНОЗУВАННЯ ===")

print(
    f"Прогнозний горизонт: "
    f"{PREDICTION_HORIZON} кроків"
)

print(
    f"Кількість записів: "
    f"{len(prediction_data)}"
)

print("\nРозподіл цільової змінної:")

print(
    prediction_data[
        "link_loss_future"
    ].value_counts()
)

print("\nРозподіл у відсотках:")

print(
    prediction_data[
        "link_loss_future"
    ].value_counts(
        normalize=True
    ) * 100
)