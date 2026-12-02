
import random
from pathlib import Path

import numpy as np
import pandas as pd

from src.flight_simulator import (
    create_initial_state,
    simulate_step
)


# ---------------------------------------------------------
# 1. Налаштування
# ---------------------------------------------------------

N_FLIGHTS_PER_SCENARIO = 100

SCENARIOS = [
    "stable",
    "link_loss",
    "weak_stable",
    "recovery",
    "delayed_loss"
]

OUTPUT_PATH = Path(
    "data/raw/telemetry_v2.csv"
)


# ---------------------------------------------------------
# 2. Генерація одного польоту
# ---------------------------------------------------------

def generate_flight(flight_id, scenario, rng):

    state = create_initial_state()

    records = []

    # Тривалості етапів випадкові, щоб польоти
    # не були повністю однаковими.

    first_worsen = int(rng.integers(12, 29))
    neutral_duration = int(rng.integers(20, 61))
    recovery_duration = int(rng.integers(10, 26))

    if scenario == "stable":

        controls = ["neutral"] * int(
            rng.integers(100, 181)
        )

    elif scenario == "link_loss":

        controls = ["worsen"] * 100

    elif scenario == "weak_stable":

        controls = (
            ["worsen"] * first_worsen
            + ["neutral"] * neutral_duration
        )

    elif scenario == "recovery":

        controls = (
            ["worsen"] * first_worsen
            + ["improve"] * recovery_duration
            + ["neutral"] * neutral_duration
        )

    elif scenario == "delayed_loss":

        controls = (
            ["worsen"] * first_worsen
            + ["neutral"] * neutral_duration
            + ["worsen"] * 100
        )

    else:
        raise ValueError(
            f"Невідомий сценарій: {scenario}"
        )

    for control in controls:

        state = simulate_step(
            state,
            control=control
        )

        record = {
            "flight_id": flight_id,
            "step": state["step"],
            "rssi": state["rssi"],
            "packet_loss": state["packet_loss"],
            "latency": state["latency"],
            "distance": state["distance"],
            "altitude": state["altitude"],
            "speed": state["speed"],
            "packet_rate": state["packet_rate"],
            "rssi_trend": state["rssi_trend"],
            "control": control,
            "flight_scenario": scenario,
            "connection_lost": state["connection_lost"]
        }

        records.append(record)

        if state["connection_lost"]:
            break

    return records


# ---------------------------------------------------------
# 3. Генерація датасету
# ---------------------------------------------------------

def generate_dataset(
    n_flights_per_scenario=N_FLIGHTS_PER_SCENARIO,
    random_state=42
):

    rng = np.random.default_rng(random_state)
    random.seed(random_state)

    records = []

    flight_id = 1

    for scenario in SCENARIOS:

        for _ in range(n_flights_per_scenario):

            flight_records = generate_flight(
                flight_id,
                scenario,
                rng
            )

            records.extend(flight_records)

            flight_id += 1

    data = pd.DataFrame(records)

    # Часова шкала: один запис на секунду.
    data["timestamp"] = pd.date_range(
        start="2026-01-01 12:00:00",
        periods=len(data),
        freq="s"
    )

    # Для сумісності з попереднім форматом:
    # loss — тільки фактична втрата зв'язку.
    # degrading — погіршення без втрати.
    # stable — нейтральний або покращення.

    data["scenario"] = np.where(
        data["connection_lost"],
        "loss",
        np.where(
            data["control"] == "worsen",
            "degrading",
            "stable"
        )
    )

    data["connection_status"] = np.where(
        data["scenario"] == "stable",
        0,
        1
    )

    columns = [
        "timestamp",
        "flight_id",
        "step",
        "rssi",
        "packet_loss",
        "latency",
        "distance",
        "altitude",
        "speed",
        "packet_rate",
        "rssi_trend",
        "connection_status",
        "scenario",
        "flight_scenario",
        "control",
        "connection_lost"
    ]

    return data[columns]


# ---------------------------------------------------------
# 4. Збереження
# ---------------------------------------------------------

if __name__ == "__main__":

    data = generate_dataset()

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    data.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("=== ГЕНЕРАЦІЯ ТЕЛЕМЕТРІЇ V2 ===")

    print(
        f"Кількість записів: {len(data)}"
    )

    print(
        f"Кількість польотів: "
        f"{data['flight_id'].nunique()}"
    )

    print(
        f"Файл збережено: {OUTPUT_PATH}"
    )

    print("\nРозподіл типів польотів:")

    print(
        data.groupby("flight_scenario")[
            "flight_id"
        ].nunique()
    )

    print("\nКількість польотів із втратою:")

    print(
        data.groupby("flight_id")[
            "connection_lost"
        ].max().sum()
    )

    print("\nРозподіл станів:")

    print(
        data["scenario"].value_counts()
    )
