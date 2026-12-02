import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit


# ---------------------------------------------------------
# 1. Шляхи до даних
# ---------------------------------------------------------

input_path = Path("data/processed/telemetry_prediction.csv")

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

train_path = output_dir / "train_prediction.csv"
test_path = output_dir / "test_prediction.csv"


# ---------------------------------------------------------
# 2. Завантаження набору даних
# ---------------------------------------------------------

data = pd.read_csv(input_path)

print("Набір даних завантажено.")
print(f"Кількість записів: {len(data)}")
print(f"Кількість польотів: {data['flight_id'].nunique()}")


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


# ---------------------------------------------------------
# 4. Розділення за flight_id
# ---------------------------------------------------------
# Приблизно 80% польотів -> train
# Приблизно 20% польотів -> test
#
# GroupShuffleSplit гарантує, що один flight_id
# не потрапить одночасно в обидві вибірки.

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(
        data,
        groups=data["flight_id"]
    )
)

train_data = data.iloc[train_indices].copy()
test_data = data.iloc[test_indices].copy()


# ---------------------------------------------------------
# 5. Перевірка польотів
# ---------------------------------------------------------

train_flights = set(
    train_data["flight_id"].unique()
)

test_flights = set(
    test_data["flight_id"].unique()
)

common_flights = train_flights.intersection(
    test_flights
)


# ---------------------------------------------------------
# 6. Формування X та y
# ---------------------------------------------------------

X_train = train_data[feature_columns]
y_train = train_data[target_column]

X_test = test_data[feature_columns]
y_test = test_data[target_column]


# ---------------------------------------------------------
# 7. Збереження train і test
# ---------------------------------------------------------

train_data.to_csv(
    train_path,
    index=False
)

test_data.to_csv(
    test_path,
    index=False
)


# ---------------------------------------------------------
# 8. Виведення результатів
# ---------------------------------------------------------

print("\n=== РОЗДІЛЕННЯ ЗА ПОЛЬОТАМИ ===")

print(
    f"Кількість польотів у train: "
    f"{len(train_flights)}"
)

print(
    f"Кількість польотів у test: "
    f"{len(test_flights)}"
)

print(
    f"Спільних flight_id: "
    f"{len(common_flights)}"
)

print("\nFlight ID у train:")
print(sorted(train_flights))

print("\nFlight ID у test:")
print(sorted(test_flights))


print("\n=== РОЗМІР ВИБІРОК ===")

print(
    f"Train: {len(train_data)} записів"
)

print(
    f"Test: {len(test_data)} записів"
)


print("\n=== РОЗПОДІЛ КЛАСІВ У TRAIN ===")

print(
    y_train.value_counts()
)

print("\nЧастка класів у train:")

print(
    y_train.value_counts(normalize=True)
    .round(3)
)


print("\n=== РОЗПОДІЛ КЛАСІВ У TEST ===")

print(
    y_test.value_counts()
)

print("\nЧастка класів у test:")

print(
    y_test.value_counts(normalize=True)
    .round(3)
)


print("\n=== ОЗНАКИ МОДЕЛІ ===")

for feature in feature_columns:
    print(f"- {feature}")


print("\n=== ПЕРЕВІРКА ===")

if len(common_flights) == 0:
    print(
        "OK: польоти train і test не перетинаються."
    )
else:
    print(
        "ПОМИЛКА: деякі польоти присутні "
        "одночасно у train і test."
    )


print("\nДані успішно підготовлено!")
print(f"Train збережено: {train_path}")
print(f"Test збережено: {test_path}")

print("\n=== ПЕРЕВІРКА ПРОГНОЗУВАННЯ ===")

train_positive = int(
    (y_train == 1).sum()
)

test_positive = int(
    (y_test == 1).sum()
)

print(
    f"Позитивних прикладів у train: "
    f"{train_positive}"
)

print(
    f"Позитивних прикладів у test: "
    f"{test_positive}"
)

if train_positive == 0:
    print(
        "УВАГА: у train немає прикладів "
        "майбутньої втрати зв'язку!"
    )

if test_positive == 0:
    print(
        "УВАГА: у test немає прикладів "
        "майбутньої втрати зв'язку!"
    )