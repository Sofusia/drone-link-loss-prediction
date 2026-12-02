
import joblib
import pandas as pd

from pathlib import Path
from functools import lru_cache


# ---------------------------------------------------------
# 1. Налаштування прогнозування
# ---------------------------------------------------------

MODEL_PATHS = {
    "logistic_regression_v1": Path(
        "models/future_prediction/logistic_regression.joblib"
    ),
    "random_forest_v2": Path(
        "models/future_prediction_v2/random_forest.joblib"
    )
}

DEFAULT_MODEL = "random_forest_v2"

PREDICTION_HORIZON = 10
RISK_THRESHOLD = 0.5


# ---------------------------------------------------------
# 2. Ознаки моделі
# ---------------------------------------------------------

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
# 3. Завантаження моделі
# ---------------------------------------------------------

@lru_cache(maxsize=4)
def load_model(model_name):

    if model_name not in MODEL_PATHS:
        raise ValueError(
            f"Невідома модель: {model_name}"
        )

    model_path = MODEL_PATHS[model_name]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Файл моделі не знайдено: {model_path}"
        )

    return joblib.load(model_path)


# ---------------------------------------------------------
# 4. Прогнозування одного запису
# ---------------------------------------------------------

def predict_connection_risk(
    rssi,
    packet_loss,
    latency,
    distance,
    altitude,
    speed,
    packet_rate,
    rssi_trend,
    model_name=DEFAULT_MODEL
):
    """
    Прогнозує втрату зв'язку протягом
    наступних 10 телеметричних кроків.

    model_name:
    - logistic_regression_v1
    - random_forest_v2

    Повертає:
    - predicted_class
    - risk_probability
    """

    input_data = pd.DataFrame(
        [{
            "rssi": rssi,
            "packet_loss": packet_loss,
            "latency": latency,
            "distance": distance,
            "altitude": altitude,
            "speed": speed,
            "packet_rate": packet_rate,
            "rssi_trend": rssi_trend
        }],
        columns=FEATURE_COLUMNS
    )

    model = load_model(model_name)

    risk_class_index = list(
        model.classes_
    ).index(1)

    probabilities = model.predict_proba(
        input_data
    )[0]

    risk_probability = float(
        probabilities[risk_class_index]
    )

    predicted_class = int(
        risk_probability >= RISK_THRESHOLD
    )

    return predicted_class, risk_probability


# ---------------------------------------------------------
# 5. Пакетне прогнозування
# ---------------------------------------------------------

def predict_batch(
    data,
    model_name=DEFAULT_MODEL
):
    """
    Прогнозує ризик для набору записів.

    Додає стовпці:
    - predicted_class
    - risk_probability
    """

    missing_columns = [
        column
        for column in FEATURE_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Відсутні необхідні стовпці: "
            + ", ".join(missing_columns)
        )

    input_data = data[
        FEATURE_COLUMNS
    ].copy()

    model = load_model(model_name)

    risk_class_index = list(
        model.classes_
    ).index(1)

    probabilities = model.predict_proba(
        input_data
    )

    risk_probabilities = (
        probabilities[:, risk_class_index]
    )

    predictions = (
        risk_probabilities >= RISK_THRESHOLD
    ).astype(int)

    result = data.copy()

    result["predicted_class"] = predictions

    result["risk_probability"] = (
        risk_probabilities
    )

    return result


# ---------------------------------------------------------
# 6. Тестовий запуск
# ---------------------------------------------------------

if __name__ == "__main__":

    print("=== ПОРІВНЯННЯ МОДЕЛЕЙ ===")

    test_data = {
        "rssi": -78,
        "packet_loss": 13.2,
        "latency": 88,
        "distance": 550,
        "altitude": 120,
        "speed": 14,
        "packet_rate": 10.8,
        "rssi_trend": 0.0
    }

    for model_name in MODEL_PATHS:

        predicted_class, risk_probability = (
            predict_connection_risk(
                **test_data,
                model_name=model_name
            )
        )

        print(f"\nМодель: {model_name}")

        print(
            f"Прогнозований клас: "
            f"{predicted_class}"
        )

        print(
            f"Оцінка ризику: "
            f"{risk_probability:.2%}"
        )
