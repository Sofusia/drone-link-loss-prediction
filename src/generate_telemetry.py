import numpy as np
import pandas as pd
from pathlib import Path


def generate_telemetry(n_samples=5000, random_state=42):
    rng = np.random.default_rng(random_state)

    # ---------------------------------------------------------
    # 1. Час вимірювань
    # ---------------------------------------------------------

    timestamp = pd.date_range(
        start="2026-01-01 12:00:00",
        periods=n_samples,
        freq="s"
    )

    flight_ids = []
    scenarios = []

    rssi_values = []
    packet_loss_values = []
    latency_values = []
    distance_values = []
    altitude_values = []
    speed_values = []
    packet_rate_values = []

    generated = 0
    current_flight_id = 1

    # ---------------------------------------------------------
    # 2. Генерація окремих польотів
    # ---------------------------------------------------------

    while generated < n_samples:

        episode_length = int(
            rng.integers(120, 241)
        )

        if generated + episode_length > n_samples:
            episode_length = n_samples - generated

        # Частина польотів має ризик втрати зв'язку,
        # інші залишаються стабільними.
        risky_flight = rng.random() < 0.65

        # -----------------------------------------------------
        # 3. Формування часових сценаріїв польоту
        # -----------------------------------------------------

        if risky_flight and episode_length >= 80:

            stable_fraction = rng.uniform(
                0.50,
                0.65
            )

            degrading_fraction = rng.uniform(
                0.25,
                0.35
            )

            stable_length = int(
                episode_length * stable_fraction
            )

            degrading_length = int(
                episode_length * degrading_fraction
            )

            loss_length = (
                episode_length
                - stable_length
                - degrading_length
            )

            # Гарантуємо наявність loss
            if loss_length < 10:
                difference = 10 - loss_length
                degrading_length -= difference
                loss_length = 10

            episode_scenarios = (
                ["stable"] * stable_length
                + ["degrading"] * degrading_length
                + ["loss"] * loss_length
            )

        else:
            episode_scenarios = [
                "stable"
            ] * episode_length

        # -----------------------------------------------------
        # 4. Початкові параметри конкретного польоту
        # -----------------------------------------------------

        start_distance = rng.uniform(
            100,
            350
        )

        distance_step = rng.uniform(
            1.5,
            5.0
        )

        base_altitude = rng.uniform(
            70,
            210
        )

        base_speed = rng.uniform(
            8,
            20
        )

        # Початковий RSSI різниться між польотами
        current_rssi = rng.uniform(
            -58,
            -47
        )

        # Невелика індивідуальна характеристика каналу
        channel_quality = rng.normal(
            0,
            2.0
        )

        # -----------------------------------------------------
        # 5. Генерація телеметрії всередині польоту
        # -----------------------------------------------------

        for i, current_scenario in enumerate(
            episode_scenarios
        ):

            # -------------------------------------------------
            # Параметри руху
            # -------------------------------------------------

            current_distance = (
                start_distance
                + i * distance_step
                + rng.normal(0, 15)
            )

            current_distance = np.clip(
                current_distance,
                50,
                2000
            )

            current_altitude = (
                base_altitude
                + 15 * np.sin(i / 30)
                + rng.normal(0, 5)
            )

            current_altitude = np.clip(
                current_altitude,
                30,
                300
            )

            current_speed = (
                base_speed
                + rng.normal(0, 2)
            )

            current_speed = np.clip(
                current_speed,
                3,
                30
            )

            # -------------------------------------------------
            # STABLE
            # -------------------------------------------------

            if current_scenario == "stable":

                # У стабільному режимі RSSI змінюється
                # навколо нормального рівня сигналу.
                base_rssi = (
                    -52
                    - 5 * (current_distance / 2000)
                    + channel_quality
                )

                current_rssi = rng.normal(
                    base_rssi,
                    3.0
                )

                current_packet_loss = rng.uniform(
                    0,
                    3.5
                )

                current_latency = rng.normal(
                    48,
                    10
                )

                current_packet_rate = rng.normal(
                    14.5,
                    2
                )

                # Короткочасна перешкода.
                # Вона впливає лише на поточний вимір.
                temporary_interference = (
                    rng.random() < 0.07
                )

                if temporary_interference:

                    current_rssi -= rng.uniform(
                        5,
                        15
                    )

                    current_packet_loss += rng.uniform(
                        2,
                        7
                    )

                    current_latency += rng.uniform(
                        10,
                        35
                    )

                    current_packet_rate -= rng.uniform(
                        0.5,
                        3
                    )

            # -------------------------------------------------
            # DEGRADING
            # -------------------------------------------------

            elif current_scenario == "degrading":

                degrading_start = (
                    episode_scenarios.index(
                        "degrading"
                    )
                )

                degrading_position = (
                    i - degrading_start
                )

                degrading_progress = (
                    degrading_position
                    / max(degrading_length - 1, 1)
                )

                # RSSI поступово знижується.
                # Початок degrading частково перекривається
                # зі стабільним режимом.
                target_rssi = (
                    -58
                    - 25 * degrading_progress
                    - 4 * (current_distance / 2000)
                    + channel_quality
                )

                current_rssi = rng.normal(
                    target_rssi,
                    3.5
                )

                severity = np.clip(
                    degrading_progress
                    + rng.normal(0, 0.12),
                    0,
                    1
                )

                current_packet_loss = (
                    1.5
                    + 9 * severity
                    + rng.normal(0, 2)
                )

                current_latency = (
                    50
                    + 50 * severity
                    + rng.normal(0, 12)
                )

                current_packet_rate = (
                    14
                    - 4 * severity
                    + rng.normal(0, 1.8)
                )

            # -------------------------------------------------
            # LOSS
            # -------------------------------------------------

            else:

                loss_start = (
                    episode_scenarios.index(
                        "loss"
                    )
                )

                loss_position = (
                    i - loss_start
                )

                loss_progress = (
                    loss_position
                    / max(loss_length - 1, 1)
                )

                # Початок loss перекривається з кінцем
                # degrading, після чого сигнал слабшає.
                target_rssi = (
                    -80
                    - 15 * loss_progress
                    - 3 * (current_distance / 2000)
                    + channel_quality
                )

                current_rssi = rng.normal(
                    target_rssi,
                    3.0
                )

                severity = np.clip(
                    0.45
                    + 0.55 * loss_progress
                    + rng.normal(0, 0.10),
                    0,
                    1
                )

                current_packet_loss = (
                    8
                    + 32 * severity
                    + rng.normal(0, 4)
                )

                current_latency = (
                    85
                    + 100 * severity
                    + rng.normal(0, 15)
                )

                current_packet_rate = (
                    10
                    - 4 * severity
                    + rng.normal(0, 1.3)
                )



            # -------------------------------------------------
            # 6. Вплив відстані
            # -------------------------------------------------
            # Відстань має невеликий вплив на параметри
            # зв'язку, але не визначає їх повністю.

            distance_factor = (
                current_distance / 2000
            )


            current_latency += (
                8 * distance_factor
            )

            # -------------------------------------------------
            # 7. Додатковий шум вимірювань
            # -------------------------------------------------

            current_rssi += rng.normal(
                0,
                0.5
            )

            current_packet_loss += rng.normal(
                0,
                0.7
            )

            current_latency += rng.normal(
                0,
                3
            )

            current_packet_rate += rng.normal(
                0,
                0.5
            )

            # -------------------------------------------------
            # 8. Фізичні обмеження
            # -------------------------------------------------

            current_rssi = np.clip(
                current_rssi,
                -100,
                -35
            )

            current_packet_loss = np.clip(
                current_packet_loss,
                0,
                100
            )

            current_latency = np.clip(
                current_latency,
                10,
                300
            )

            current_packet_rate = np.clip(
                current_packet_rate,
                1,
                20
            )

            # -------------------------------------------------
            # 9. Збереження запису
            # -------------------------------------------------

            flight_ids.append(
                current_flight_id
            )

            scenarios.append(
                current_scenario
            )

            rssi_values.append(
                current_rssi
            )

            packet_loss_values.append(
                current_packet_loss
            )

            latency_values.append(
                current_latency
            )

            distance_values.append(
                current_distance
            )

            altitude_values.append(
                current_altitude
            )

            speed_values.append(
                current_speed
            )

            packet_rate_values.append(
                current_packet_rate
            )

        generated += episode_length
        current_flight_id += 1

    # ---------------------------------------------------------
    # 10. Формування DataFrame
    # ---------------------------------------------------------

    data = pd.DataFrame({
        "timestamp": timestamp,
        "flight_id": flight_ids,
        "rssi": rssi_values,
        "packet_loss": packet_loss_values,
        "latency": latency_values,
        "distance": distance_values,
        "altitude": altitude_values,
        "speed": speed_values,
        "packet_rate": packet_rate_values,
        "scenario": scenarios
    })

    # ---------------------------------------------------------
    # 11. RSSI Trend
    # ---------------------------------------------------------
    # Тренд обчислюється окремо в межах кожного польоту.

    data["rssi_trend"] = (
        data
        .groupby("flight_id")["rssi"]
        .transform(
            lambda x: (
                x.diff()
                .rolling(
                    window=5,
                    min_periods=1
                )
                .mean()
                .fillna(0)
            )
        )
    )

    # ---------------------------------------------------------
    # 12. Цільова змінна
    # ---------------------------------------------------------
    # 0 — стабільний стан
    # 1 — ризик втрати зв'язку
    #
    # Фаза degrading вже вважається ризиком,
    # оскільки метою системи є раннє попередження.

    data["connection_status"] = np.where(
        data["scenario"] == "stable",
        0,
        1
    )

    # ---------------------------------------------------------
    # 13. Порядок стовпців
    # ---------------------------------------------------------

    data = data[
        [
            "timestamp",
            "flight_id",
            "rssi",
            "packet_loss",
            "latency",
            "distance",
            "altitude",
            "speed",
            "packet_rate",
            "rssi_trend",
            "connection_status",
            "scenario"
        ]
    ]

    return data


if __name__ == "__main__":

    data = generate_telemetry()

    output_path = Path(
        "data/raw/telemetry.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    data.to_csv(
        output_path,
        index=False
    )

    print(
        "Синтетичну телеметрію успішно створено!"
    )

    print(
        f"Кількість записів: {len(data)}"
    )

    print(
        f"Кількість польотів: "
        f"{data['flight_id'].nunique()}"
    )

    print(
        f"Файл збережено: {output_path}"
    )

    print("\nРозподіл сценаріїв:")

    print(
        data["scenario"].value_counts()
    )

    print("\nРозподіл цільової змінної:")

    print(
        data["connection_status"]
        .value_counts()
    )

    print(
        "\nСередні значення параметрів "
        "за сценаріями:"
    )

    print(
        data.groupby("scenario")[
            [
                "rssi",
                "packet_loss",
                "latency",
                "distance",
                "packet_rate",
                "rssi_trend"
            ]
        ]
        .mean()
        .round(2)
    )

    print(
        "\nМінімальні та максимальні "
        "значення RSSI Trend:"
    )

    print(
        data.groupby("scenario")[
            "rssi_trend"
        ]
        .agg(["min", "max"])
        .round(2)
    )