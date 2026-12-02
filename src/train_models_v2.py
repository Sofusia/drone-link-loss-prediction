
from pathlib import Path

import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# ---------------------------------------------------------
# 1. Налаштування
# ---------------------------------------------------------

TRAIN_PATH = Path(
    "data/processed/train_prediction_v2.csv"
)

TEST_PATH = Path(
    "data/processed/test_prediction_v2.csv"
)

MODEL_DIR = Path(
    "models/future_prediction_v2"
)

RESULTS_DIR = Path(
    "data/processed/future_prediction_results_v2"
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

TARGET_COLUMN = "link_loss_future"


# ---------------------------------------------------------
# 2. Завантаження даних
# ---------------------------------------------------------

train_data = pd.read_csv(TRAIN_PATH)
test_data = pd.read_csv(TEST_PATH)

X_train = train_data[FEATURE_COLUMNS]
y_train = train_data[TARGET_COLUMN]

X_test = test_data[FEATURE_COLUMNS]
y_test = test_data[TARGET_COLUMN]


# ---------------------------------------------------------
# 3. Моделі
# ---------------------------------------------------------

models = {
    "logistic_regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        ))
    ]),

    "decision_tree": DecisionTreeClassifier(
        max_depth=8,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42
    ),

    "random_forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}


# ---------------------------------------------------------
# 4. Навчання та оцінювання
# ---------------------------------------------------------

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

results = []

print("=== НАВЧАННЯ МОДЕЛЕЙ V2 ===")

for model_name, model in models.items():

    print(f"\nМодель: {model_name}")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    y_proba = model.predict_proba(
        X_test
    )[:, 1]

    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(
            y_test, y_pred
        ),
        "precision": precision_score(
            y_test, y_pred,
            zero_division=0
        ),
        "recall": recall_score(
            y_test, y_pred,
            zero_division=0
        ),
        "f1_score": f1_score(
            y_test, y_pred,
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_test, y_proba
        )
    }

    results.append(metrics)

    model_path = (
        MODEL_DIR / f"{model_name}.joblib"
    )

    joblib.dump(
        model,
        model_path
    )

    print(
        f"Accuracy:  "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"Precision: "
        f"{metrics['precision']:.4f}"
    )

    print(
        f"Recall:    "
        f"{metrics['recall']:.4f}"
    )

    print(
        f"F1-score:  "
        f"{metrics['f1_score']:.4f}"
    )

    print(
        f"ROC-AUC:   "
        f"{metrics['roc_auc']:.4f}"
    )

    print("Confusion Matrix:")

    print(
        confusion_matrix(
            y_test, y_pred
        )
    )

    print(
        f"Модель збережено: "
        f"{model_path}"
    )


# ---------------------------------------------------------
# 5. Порівняння
# ---------------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="f1_score",
    ascending=False
)

results_path = (
    RESULTS_DIR / "model_comparison.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

print("\n=== ПОРІВНЯННЯ МОДЕЛЕЙ V2 ===")

print(
    results_df.round(4).to_string(
        index=False
    )
)

print(
    f"\nРезультати збережено: "
    f"{results_path}"
)

print(
    "\nНайкраща модель за F1-score: "
    f"{results_df.iloc[0]['model']}"
)
