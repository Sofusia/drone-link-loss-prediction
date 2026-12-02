import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


# ---------------------------------------------------------
# 1. Завантаження даних
# ---------------------------------------------------------

data_path = Path("data/raw/telemetry.csv")

data = pd.read_csv(data_path)

# Папка для збереження графіків
output_dir = Path("data/processed/visualizations")
output_dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# 2. Налаштування стилю графіків
# ---------------------------------------------------------

sns.set_theme(style="whitegrid")


# ---------------------------------------------------------
# 3. RSSI залежно від сценарію
# ---------------------------------------------------------

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=data,
    x="scenario",
    y="rssi"
)

plt.title("Розподіл RSSI за сценаріями")
plt.xlabel("Сценарій")
plt.ylabel("RSSI, dBm")

plt.tight_layout()

plt.savefig(
    output_dir / "rssi_by_scenario.png",
    dpi=300
)

plt.show()
plt.close()


# ---------------------------------------------------------
# 4. Packet Loss залежно від сценарію
# ---------------------------------------------------------

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=data,
    x="scenario",
    y="packet_loss"
)

plt.title("Розподіл втрати пакетів за сценаріями")
plt.xlabel("Сценарій")
plt.ylabel("Packet Loss, %")

plt.tight_layout()

plt.savefig(
    output_dir / "packet_loss_by_scenario.png",
    dpi=300
)

plt.show()
plt.close()


# ---------------------------------------------------------
# 5. Latency залежно від сценарію
# ---------------------------------------------------------

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=data,
    x="scenario",
    y="latency"
)

plt.title("Розподіл затримки за сценаріями")
plt.xlabel("Сценарій")
plt.ylabel("Latency, ms")

plt.tight_layout()

plt.savefig(
    output_dir / "latency_by_scenario.png",
    dpi=300
)

plt.show()
plt.close()


# ---------------------------------------------------------
# 6. Розподіл цільової змінної
# ---------------------------------------------------------

plt.figure(figsize=(8, 6))

status_counts = data["connection_status"].value_counts().sort_index()

sns.barplot(
    x=status_counts.index,
    y=status_counts.values
)

plt.title("Розподіл станів зв'язку")
plt.xlabel("Стан зв'язку")
plt.ylabel("Кількість записів")

plt.xticks(
    [0, 1],
    ["Стабільний", "Ризик втрати"]
)

plt.tight_layout()

plt.savefig(
    output_dir / "connection_status_distribution.png",
    dpi=300
)

plt.show()
plt.close()


# ---------------------------------------------------------
# 7. RSSI Trend залежно від сценарію
# ---------------------------------------------------------

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=data,
    x="scenario",
    y="rssi_trend"
)

plt.title("Розподіл тренду RSSI за сценаріями")
plt.xlabel("Сценарій")
plt.ylabel("RSSI Trend")

plt.tight_layout()

plt.savefig(
    output_dir / "rssi_trend_by_scenario.png",
    dpi=300
)

plt.show()
plt.close()


print("Візуальний аналіз завершено!")
print(f"Графіки збережено у: {output_dir}")
