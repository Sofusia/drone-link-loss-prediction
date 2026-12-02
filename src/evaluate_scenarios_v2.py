
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)


# ---------------------------------------------------------
# 1. Налаштування
# ---------------------------------------------------------

TEST_PATH = Path(
    "data/processed/test_prediction_v2.csv"
)

MODEL_PATH = Path(
    "models/future_prediction_v2/random_forest.joblib"
)

OUTPUT_PATH = Path(
    "data/processed/future_prediction_results_v2/"
    "scenario_evaluation.csv"
)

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
# 2. Завантаження моделі та даних
# ---------------------------------------------------------

data = pd.read_csv(TEST_PATH)

model = joblib.load(MODEL_PATH)

data["predicted_class"] = model.predict(
    data[FEATURE_COLUMNS]
)

data["risk_score"] = model.predict_proba(
    data[FEATURE_COLUMNS]
)[:, 1]


# ---------------------------------------------------------
# 3. Оцінювання за типами польотів
# ---------------------------------------------------------

results = []

for scenario, subset in data.groupby(
    "flight_scenario"
):

    y_true = subset["link_loss_future"]
    y_pred = subset["predicted_class"]

    false_positives = (
        (y_true == 0) & (y_pred == 1)
    ).sum()

    false_negatives = (
        (y_true == 1) & (y_pred == 0)
    ).sum()

    results.append({
        "scenario": scenario,
        "flights": subset["flight_id"].nunique(),
        "records": len(subset),
        "positive_records": int(y_true.sum()),
        "false_positives": int(false_positives),
        "false_negatives": int(false_negatives),
        "predicted_risk_percent": round(
            100 * y_pred.mean(), 2
        ),
        "mean_risk_score_percent": round(
            100 * subset["risk_score"].mean(), 2
        )
    })


# ---------------------------------------------------------
# 4. Збереження результатів
# ---------------------------------------------------------

results_df = pd.DataFrame(results)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print(
    "=== ОЦІНЮВАННЯ RANDOM FOREST "
    "ЗА СЦЕНАРІЯМИ V2 ==="
)

print(
    results_df.to_string(index=False)
)

print(
    f"\nРезультати збережено: {OUTPUT_PATH}"
)


# ---------------------------------------------------------
# 5. Окрема перевірка слабкого стабільного
#    зв'язку
# ---------------------------------------------------------

weak_stable = data[
    data["flight_scenario"] == "weak_stable"
]

print(
    "\n=== WEAK STABLE ==="
)

print(
    "Кількість записів:",
    len(weak_stable)
)

print(
    "Хибні попередження:",
    int(weak_stable["predicted_class"].sum())
)

print(
    "Частка хибних попереджень:",
    f"{100 * weak_stable['predicted_class'].mean():.2f}%"
)

print(
    "Середня оцінка ризику:",
    f"{100 * weak_stable['risk_score'].mean():.2f}%"
)
