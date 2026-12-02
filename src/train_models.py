import pandas as pd
import joblib
from pathlib import Path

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
    confusion_matrix
)


# ---------------------------------------------------------
# 1. Шляхи
# ---------------------------------------------------------

train_path = Path("data/processed/train_prediction.csv")
test_path = Path("data/processed/test_prediction.csv")

models_dir = Path("models/future_prediction")
models_dir.mkdir(parents=True, exist_ok=True)

results_dir = Path(
    "data/processed/future_prediction_results"
)
results_dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# 2. Завантаження даних
# ---------------------------------------------------------

train_data = pd.read_csv(train_path)
test_data = pd.read_csv(test_path)

print("Дані завантажено.")
print(f"Train: {len(train_data)} записів")
print(f"Test: {len(test_data)} записів")


# ---------------------------------------------------------
# 3. Ознаки та цільова змінна
# ---------------------------------------------------------

feature_columns = [
    "rssi",
    "packet_loss",
    "latency",
    "distance",
    "altitude",
    "speed",
    "packet_rate",
    "rssi_trend"
]

target_column = "link_loss_future"

X_train = train_data[feature_columns]
y_train = train_data[target_column]

X_test = test_data[feature_columns]
y_test = test_data[target_column]


# ---------------------------------------------------------
# 4. Створення моделей
# ---------------------------------------------------------

# Для Logistic Regression використовуємо Pipeline:
# StandardScaler навчається тільки на train,
# після чого масштабовані дані передаються моделі.

logistic_regression = Pipeline([
    (
        "scaler",
        StandardScaler()
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )
    )
])

decision_tree = DecisionTreeClassifier(
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42
)

random_forest = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

models = {
    "Logistic Regression": logistic_regression,
    "Decision Tree": decision_tree,
    "Random Forest": random_forest
}


# ---------------------------------------------------------
# 5. Навчання та оцінювання моделей
# ---------------------------------------------------------

results = []

for model_name, model in models.items():

    print("\n" + "=" * 60)
    print(f"Модель: {model_name}")
    print("=" * 60)

    # Навчання
    model.fit(X_train, y_train)

    # Прогнозування
    y_pred = model.predict(X_test)

    # Метрики
    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    # Збереження результатів
    results.append({
        "model": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positive": int(tp),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_negative": int(tn)
    })

    # Виведення результатів
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nДеталізація прогнозів:")

    print(
        f"Правильно виявлено ризик: {tp}"
    )

    print(
        f"Пропущено майбутніх втрат: {fn}"
    )

    print(
        f"Хибних попереджень: {fp}"
    )

    print(
        f"Правильно визначено відсутність ризику: {tn}"
    )

    # Збереження моделі
    model_filename = (
        model_name
        .lower()
        .replace(" ", "_")
        + ".joblib"
    )

    model_path = models_dir / model_filename

    joblib.dump(
        model,
        model_path
    )

    print(f"\nМодель збережено: {model_path}")


# ---------------------------------------------------------
# 6. Таблиця порівняння
# ---------------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="f1",
    ascending=False
).reset_index(drop=True)

print("\n")
print("=" * 60)
print("ПОРІВНЯННЯ МОДЕЛЕЙ")
print("=" * 60)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ---------------------------------------------------------
# 7. Збереження результатів
# ---------------------------------------------------------

results_path = (
    results_dir
    / "model_comparison.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

print(
    f"\nРезультати збережено: "
    f"{results_path}"
)


# ---------------------------------------------------------
# 8. Визначення найкращої моделі
# ---------------------------------------------------------

best_model_name = results_df.iloc[0]["model"]
best_f1 = results_df.iloc[0]["f1"]

print("\nНайкраща модель за F1-score:")
print(
    f"{best_model_name} "
    f"(F1 = {best_f1:.4f})"
)