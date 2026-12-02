
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit


# ---------------------------------------------------------
# 1. Шляхи
# ---------------------------------------------------------

input_path = Path(
    "data/processed/telemetry_prediction_v2.csv"
)

train_path = Path(
    "data/processed/train_prediction_v2.csv"
)

test_path = Path(
    "data/processed/test_prediction_v2.csv"
)


# ---------------------------------------------------------
# 2. Завантаження
# ---------------------------------------------------------

data = pd.read_csv(input_path)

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
# 3. Поділ за польотами
# ---------------------------------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(
        data[feature_columns],
        data[target_column],
        groups=data["flight_id"]
    )
)

train_data = data.iloc[train_idx].copy()
test_data = data.iloc[test_idx].copy()


# ---------------------------------------------------------
# 4. Збереження
# ---------------------------------------------------------

train_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

train_data.to_csv(
    train_path,
    index=False
)

test_data.to_csv(
    test_path,
    index=False
)


# ---------------------------------------------------------
# 5. Перевірка
# ---------------------------------------------------------

train_flights = set(train_data["flight_id"])
test_flights = set(test_data["flight_id"])

common_flights = train_flights & test_flights

print("=== ПІДГОТОВКА ДАНИХ V2 ===")

print(f"Усього польотів: {data['flight_id'].nunique()}")
print(f"Навчальних польотів: {len(train_flights)}")
print(f"Тестових польотів: {len(test_flights)}")

print(f"\nTrain: {len(train_data)} записів")
print(f"Test: {len(test_data)} записів")

print(
    f"\nСпільних польотів між train і test: "
    f"{len(common_flights)}"
)

print("\nРозподіл класів у train:")
print(train_data[target_column].value_counts())

print("\nРозподіл класів у test:")
print(test_data[target_column].value_counts())

print("\nКількість подій втрати за вибірками:")

for name, subset in [
    ("Train", train_data),
    ("Test", test_data)
]:
    loss_flights = (
        subset.loc[
            subset[target_column] == 1,
            "flight_id"
        ].nunique()
    )

    print(f"{name}: {loss_flights}")

print(f"\nTrain збережено: {train_path}")
print(f"Test збережено: {test_path}")
