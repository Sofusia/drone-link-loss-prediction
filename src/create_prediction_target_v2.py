
import pandas as pd
from pathlib import Path


# ---------------------------------------------------------
# 1. Налаштування
# ---------------------------------------------------------

PREDICTION_HORIZON = 10

INPUT_PATH = Path(
    "data/raw/telemetry_v2.csv"
)

OUTPUT_PATH = Path(
    "data/processed/telemetry_prediction_v2.csv"
)


# ---------------------------------------------------------
# 2. Формування цільової змінної для польоту
# ---------------------------------------------------------


def create_target_for_flight(flight_data):

    flight_data = flight_data.sort_values(
        "step"
    ).copy()

    # Фактична втрата зв'язку
    loss_now = (
        flight_data["connection_lost"]
        .astype(bool)
    )

    # Чи відбулася втрата протягом польоту
    has_loss = loss_now.any()

    # Чи буде втрата протягом наступних 10 кроків
    future_loss = pd.Series(
        False,
        index=flight_data.index
    )

    for step in range(
        1,
        PREDICTION_HORIZON + 1
    ):

        future_loss = (
            future_loss
            | loss_now.shift(
                -step,
                fill_value=False
            )
        )

    flight_data["link_loss_future"] = (
        future_loss.astype(int)
    )

    # Видаляємо записи, де зв'язок уже втрачено
    flight_data = flight_data[
        ~loss_now
    ].copy()

    # Якщо політ завершився без втрати,
    # останні 10 записів не мають повного
    # горизонту спостереження.
    if not has_loss:

        flight_data = flight_data.iloc[
            :-PREDICTION_HORIZON
        ].copy()

    return flight_data



# ---------------------------------------------------------
# 3. Основна функція
# ---------------------------------------------------------

def main():

    data = pd.read_csv(
        INPUT_PATH
    )

    # Важливо: кожен політ обробляємо окремо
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

    prediction_data = pd.concat(
        flight_results,
        ignore_index=True
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    prediction_data.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(
        "=== ФОРМУВАННЯ ЦІЛЬОВОЇ ЗМІННОЇ V2 ==="
    )

    print(
        f"Кількість записів: "
        f"{len(prediction_data)}"
    )

    print(
        f"Кількість польотів: "
        f"{prediction_data['flight_id'].nunique()}"
    )

    print(
        "\nРозподіл link_loss_future:"
    )

    print(
        prediction_data[
            "link_loss_future"
        ].value_counts()
    )

    print(
        "\nРозподіл цільової змінної "
        "за типами польотів:"
    )

    print(
        pd.crosstab(
            prediction_data["flight_scenario"],
            prediction_data["link_loss_future"]
        )
    )

    print(
        f"\nФайл збережено: {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
