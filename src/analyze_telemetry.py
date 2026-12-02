import pandas as pd
from pathlib import Path


# Шлях до набору даних
data_path = Path("data/raw/telemetry.csv")

# Завантаження даних
data = pd.read_csv(data_path)

print("=== РОЗМІР НАБОРУ ДАНИХ ===")
print(f"Кількість рядків: {data.shape[0]}")
print(f"Кількість стовпців: {data.shape[1]}")

print("\n=== НАЗВИ СТОВПЦІВ ===")
print(data.columns.tolist())

print("\n=== ТИПИ ДАНИХ ===")
print(data.dtypes)

print("\n=== ПРОПУЩЕНІ ЗНАЧЕННЯ ===")
print(data.isnull().sum())

print("\n=== СТАТИСТИЧНІ ХАРАКТЕРИСТИКИ ===")
print(data.describe())

print("\n=== РОЗПОДІЛ ЦІЛЬОВОЇ ЗМІННОЇ ===")
print(data["connection_status"].value_counts())

print("\n=== РОЗПОДІЛ СЦЕНАРІЇВ ===")
print(data["scenario"].value_counts())
