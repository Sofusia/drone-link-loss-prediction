
import random


# ---------------------------------------------------------
# 1. Налаштування симуляції
# ---------------------------------------------------------

INITIAL_STATE = {
    "step": 0,
    "rssi": -52.0,
    "packet_loss": 1.5,
    "latency": 48.0,
    "distance": 350.0,
    "altitude": 120.0,
    "speed": 14.0,
    "packet_rate": 15.0,
    "recent_rssi_changes": [],
    "rssi_trend": 0.0,
    "signal_quality": 100.0,
    "connection_lost": False,
    "critical_steps": 0
}

# Кількість послідовних критичних кроків,
# після яких зв'язок вважається втраченим.
CRITICAL_STEPS_LIMIT = 3


# ---------------------------------------------------------
# 2. Допоміжна функція
# ---------------------------------------------------------

def clamp(value, minimum, maximum):
    return max(minimum, min(maximum, value))


# ---------------------------------------------------------
# 3. Початковий стан
# ---------------------------------------------------------

def create_initial_state():
    """
    Повертає новий початковий стан польоту.
    """
    return INITIAL_STATE.copy()


# ---------------------------------------------------------
# 4. Генерація наступного кроку
# ---------------------------------------------------------

def simulate_step(state, control="neutral"):
    """
    Генерує наступний телеметричний запис.

    control:
    - improve: покращення зв'язку
    - neutral: без активного впливу
    - worsen: погіршення зв'язку
    """

    if control not in ("improve", "neutral", "worsen"):
        raise ValueError(
            f"Невідомий режим керування: {control}"
        )

    # Якщо зв'язок уже втрачено,
    # симуляція більше не змінюється.
    if state["connection_lost"]:
        return state.copy()

    new_state = state.copy()
    new_state["step"] += 1

    # ---------------------------------------------
    # Вплив керування
    # ---------------------------------------------

    if control == "improve":
        rssi_change = random.uniform(0.8, 1.8)
        distance_change = random.uniform(-15, -5)

    elif control == "worsen":
        rssi_change = random.uniform(-1.8, -0.8)
        distance_change = random.uniform(5, 15)

    else:
        rssi_change = random.uniform(-0.3, 0.3)
        distance_change = random.uniform(-2, 2)

    # ---------------------------------------------
    # RSSI та відстань
    # ---------------------------------------------

    previous_rssi = state["rssi"]

    new_state["rssi"] = round(
        clamp(
            state["rssi"] + rssi_change,
            -100.0,
            -40.0
        ),
        2
    )

    new_state["distance"] = round(
        clamp(
            state["distance"] + distance_change,
            0.0,
            2000.0
        ),
        2
    )

    # ---------------------------------------------
    # Втрата пакетів
    # ---------------------------------------------

    signal_degradation = max(
        0.0,
        -new_state["rssi"] - 60.0
    )

    new_state["packet_loss"] = round(
        clamp(
            1.5
            + signal_degradation * 0.65
            + random.uniform(-1.0, 1.0),
            0.0,
            100.0
        ),
        2
    )

    # ---------------------------------------------
    # Затримка
    # ---------------------------------------------

    new_state["latency"] = round(
        clamp(
            48.0
            + signal_degradation * 2.2
            + random.uniform(-5.0, 5.0),
            0.0,
            300.0
        ),
        2
    )

    # ---------------------------------------------
    # Частота пакетів
    # ---------------------------------------------

    new_state["packet_rate"] = round(
        clamp(
            15.0
            - signal_degradation * 0.15
            + random.uniform(-0.5, 0.5),
            0.0,
            30.0
        ),
        2
    )

    # ---------------------------------------------
    # Висота та швидкість
    # ---------------------------------------------

    new_state["altitude"] = round(
        clamp(
            state["altitude"]
            + random.uniform(-1.0, 1.0),
            0.0,
            500.0
        ),
        2
    )

    new_state["speed"] = round(
        clamp(
            state["speed"]
            + random.uniform(-0.3, 0.3),
            0.0,
            50.0
        ),
        2
    )

    # ---------------------------------------------
    # Тренд RSSI
    # ---------------------------------------------

    # Зберігаємо останні зміни RSSI
    recent_changes = state.get(
        "recent_rssi_changes", []
    ).copy()

    recent_changes.append(
        new_state["rssi"] - previous_rssi
    )

    recent_changes = recent_changes[-5:]

    new_state["recent_rssi_changes"] = recent_changes

    # Середня зміна RSSI за останні 5 кроків
    new_state["rssi_trend"] = round(
        sum(recent_changes) / len(recent_changes),
        3
    )

    # ---------------------------------------------
    # Умовний індикатор якості сигналу
    # ---------------------------------------------

    new_state["signal_quality"] = round(
        clamp(
            (new_state["rssi"] + 100.0)
            / 60.0 * 100.0,
            0.0,
            100.0
        ),
        1
    )

    # ---------------------------------------------
    # Фактична втрата зв'язку
    # ---------------------------------------------

    # Критичний стан визначається
    # незалежно від прогнозу моделі.
    critical_condition = (
        new_state["rssi"] <= -92.0
        and new_state["packet_loss"] >= 20.0
    )

    if critical_condition:
        new_state["critical_steps"] += 1
    else:
        new_state["critical_steps"] = 0

    if (
        new_state["critical_steps"]
        >= CRITICAL_STEPS_LIMIT
    ):
        new_state["connection_lost"] = True

    return new_state


# ---------------------------------------------------------
# 5. Тестовий запуск
# ---------------------------------------------------------

if __name__ == "__main__":

    state = create_initial_state()

    print("=== ТЕСТ СИМУЛЯТОРА ПОЛЬОТУ ===")

    print(
        "Початковий RSSI:",
        state["rssi"]
    )

    # Імітуємо постійне погіршення зв'язку.
    for _ in range(100):

        state = simulate_step(
            state,
            control="worsen"
        )

        print(
            f"Крок {state['step']:3d} | "
            f"RSSI: {state['rssi']:7.2f} dBm | "
            f"Втрата пакетів: "
            f"{state['packet_loss']:5.2f}% | "
            f"Затримка: "
            f"{state['latency']:6.2f} мс | "
            f"Зв'язок втрачено: "
            f"{state['connection_lost']}"
        )

        if state["connection_lost"]:

            print(
                "\nЗВ'ЯЗОК ВТРАЧЕНО!"
            )

            print(
                f"Подія відбулася на "
                f"{state['step']}-му кроці."
            )

            break
