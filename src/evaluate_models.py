import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path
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

test_path = Path("data/processed/test_data.csv")

models_dir = Path("models")

output_dir = Path(
    "data/processed/model_results"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)


# ---------------------------------------------------------
# 2. Ознаки та цільова змінна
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

target_column = "connection_status"


# ---------------------------------------------------------
# 3. Завантаження тестових даних
# ---------------------------------------------------------

test_data = pd.read_csv(test_path)

X_test = test_data[feature_columns]
y_test = test_data[target_column]

print("Тестові дані завантажено.")
print(f"Кількість записів: {len(test_data)}")


# ---------------------------------------------------------
# 4. Завантаження моделей
# ---------------------------------------------------------

models = {
    "Logistic Regression": joblib.load(
        models_dir / "logistic_regression.joblib"
    ),

    "Decision Tree": joblib.load(
        models_dir / "decision_tree.joblib"
    ),

    "Random Forest": joblib.load(
        models_dir / "random_forest.joblib"
    )
}


# ---------------------------------------------------------
# 5. Оцінювання моделей
# ---------------------------------------------------------

results = []

confusion_matrices = {}

for model_name, model in models.items():

    y_pred = model.predict(X_test)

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

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    })

    confusion_matrices[model_name] = (
        confusion_matrix(
            y_test,
            y_pred
        )
    )


results_df = pd.DataFrame(results)


# ---------------------------------------------------------
# 6. Графік порівняння метрик
# ---------------------------------------------------------

metrics_long = results_df.melt(
    id_vars="Model",
    var_name="Metric",
    value_name="Value"
)

plt.figure(
    figsize=(11, 6)
)

sns.barplot(
    data=metrics_long,
    x="Model",
    y="Value",
    hue="Metric"
)

plt.title(
    "Порівняння якості моделей"
)

plt.xlabel(
    "Модель"
)

plt.ylabel(
    "Значення метрики"
)

plt.ylim(
    0,
    1
)

plt.legend(
    title="Метрика"
)

plt.tight_layout()

metrics_plot_path = (
    output_dir
    / "model_metrics_comparison.png"
)

plt.savefig(
    metrics_plot_path,
    dpi=300
)

plt.close()


# ---------------------------------------------------------
# 7. Матриці помилок
# ---------------------------------------------------------

for model_name, cm in confusion_matrices.items():

    plt.figure(
        figsize=(6, 5)
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=[
            "Стабільний",
            "Ризик втрати"
        ],
        yticklabels=[
            "Стабільний",
            "Ризик втрати"
        ]
    )

    plt.title(
        f"Матриця помилок: {model_name}"
    )

    plt.xlabel(
        "Прогнозований клас"
    )

    plt.ylabel(
        "Фактичний клас"
    )

    plt.tight_layout()

    filename = (
        model_name
        .lower()
        .replace(" ", "_")
        + "_confusion_matrix.png"
    )

    plt.savefig(
        output_dir / filename,
        dpi=300
    )

    plt.close()


# ---------------------------------------------------------
# 8. Важливість ознак Random Forest
# ---------------------------------------------------------

random_forest = models[
    "Random Forest"
]

feature_importance = pd.DataFrame({
    "Feature": feature_columns,
    "Importance":
        random_forest.feature_importances_
})

feature_importance = (
    feature_importance
    .sort_values(
        by="Importance",
        ascending=False
    )
    .reset_index(drop=True)
)

print("\n=== ВАЖЛИВІСТЬ ОЗНАК RANDOM FOREST ===")

print(
    feature_importance.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ---------------------------------------------------------
# 9. Графік важливості ознак
# ---------------------------------------------------------

plt.figure(
    figsize=(10, 6)
)

sns.barplot(
    data=feature_importance,
    x="Importance",
    y="Feature"
)

plt.title(
    "Важливість ознак моделі Random Forest"
)

plt.xlabel(
    "Важливість"
)

plt.ylabel(
    "Ознака"
)

plt.tight_layout()

importance_plot_path = (
    output_dir
    / "random_forest_feature_importance.png"
)

plt.savefig(
    importance_plot_path,
    dpi=300
)

plt.close()


# ---------------------------------------------------------
# 10. Збереження таблиці важливості
# ---------------------------------------------------------

importance_csv_path = (
    output_dir
    / "random_forest_feature_importance.csv"
)

feature_importance.to_csv(
    importance_csv_path,
    index=False
)


# ---------------------------------------------------------
# 11. Виведення таблиці результатів
# ---------------------------------------------------------

print("\n=== РЕЗУЛЬТАТИ МОДЕЛЕЙ ===")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


print("\nАналіз моделей завершено!")

print(
    f"Результати збережено у: "
    f"{output_dir}"
)