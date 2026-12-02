
import sys

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# 1. Налаштування сторінки
# ---------------------------------------------------------

st.set_page_config(
    page_title="Прогнозування втрати зв'язку дрона",
    page_icon="📡",
    layout="wide"
)


# ---------------------------------------------------------
# 2. Шлях до проєкту та імпорт
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import (
    predict_connection_risk,
    predict_batch,
    PREDICTION_HORIZON,
    RISK_THRESHOLD
)


# ---------------------------------------------------------
# 3. Стан застосунку
# ---------------------------------------------------------

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

if "prediction_data" not in st.session_state:
    st.session_state.prediction_data = None

if "uploaded_file_id" not in st.session_state:
    st.session_state.uploaded_file_id = None


# ---------------------------------------------------------
# 4. Заголовок
# ---------------------------------------------------------

st.title(
    "Система прогнозування втрати зв'язку "
    "автономного дрона"
)

st.write(
    "Система аналізує телеметричні параметри "
    "та прогнозує можливу втрату каналу зв'язку "
    f"протягом наступних {PREDICTION_HORIZON} "
    "телеметричних кроків."
)

st.info(
    "Прогноз формується моделлю Random Forest, "
    "навченою на синтетичних телеметричних даних. "
    "Оцінка ризику є виходом моделі, а не "
    "гарантованою ймовірністю втрати зв'язку."
)


# ---------------------------------------------------------
# 5. Введення телеметричних параметрів
# ---------------------------------------------------------

st.subheader("Телеметричні параметри")

col1, col2 = st.columns(2)

with col1:

    rssi = st.number_input(
        "RSSI, dBm",
        min_value=-100.0,
        max_value=-40.0,
        value=-55.0,
        step=1.0
    )

    packet_loss = st.number_input(
        "Втрата пакетів, %",
        min_value=0.0,
        max_value=100.0,
        value=2.0,
        step=0.5
    )

    latency = st.number_input(
        "Затримка, мс",
        min_value=0.0,
        max_value=300.0,
        value=50.0,
        step=1.0
    )

    distance = st.number_input(
        "Відстань до дрона, м",
        min_value=0.0,
        max_value=2000.0,
        value=400.0,
        step=10.0
    )

with col2:

    altitude = st.number_input(
        "Висота, м",
        min_value=0.0,
        max_value=500.0,
        value=120.0,
        step=5.0
    )

    speed = st.number_input(
        "Швидкість, м/с",
        min_value=0.0,
        max_value=50.0,
        value=14.0,
        step=1.0
    )

    packet_rate = st.number_input(
        "Частота пакетів, пакетів/с",
        min_value=0.0,
        max_value=30.0,
        value=15.0,
        step=1.0
    )

    rssi_trend = st.number_input(
        "Тренд RSSI",
        min_value=-15.0,
        max_value=15.0,
        value=0.0,
        step=0.1
    )


# ---------------------------------------------------------
# 6. Ручне прогнозування
# ---------------------------------------------------------

st.divider()

if st.button(
    "Прогнозувати втрату зв'язку",
    type="primary",
    use_container_width=True
):

    predicted_class, risk_probability = (
        predict_connection_risk(
            rssi=rssi,
            packet_loss=packet_loss,
            latency=latency,
            distance=distance,
            altitude=altitude,
            speed=speed,
            packet_rate=packet_rate,
            rssi_trend=rssi_trend
        )
    )

    risk_percent = risk_probability * 100

    if predicted_class == 0:
        status_text = "Втрату не прогнозовано"
    else:
        status_text = "Прогнозується втрата"

    # Зберігаємо останній прогноз
    st.session_state.last_prediction = {
        "predicted_class": predicted_class,
        "risk_probability": risk_probability
    }

    # Додаємо прогноз до історії
    prediction_record = {
        "Час": datetime.now().strftime("%H:%M:%S"),
        "RSSI": rssi,
        "Packet Loss, %": packet_loss,
        "Latency, ms": latency,
        "Distance, m": distance,
        "Altitude, m": altitude,
        "Speed, m/s": speed,
        "Packet Rate": packet_rate,
        "RSSI Trend": rssi_trend,
        "Прогноз": status_text,
        "Оцінка ризику, %": round(risk_percent, 2)
    }

    st.session_state.prediction_history.append(
        prediction_record
    )


# ---------------------------------------------------------
# 7. Відображення останнього прогнозу
# ---------------------------------------------------------

if st.session_state.last_prediction is not None:

    last_prediction = st.session_state.last_prediction

    predicted_class = last_prediction[
        "predicted_class"
    ]

    risk_probability = last_prediction[
        "risk_probability"
    ]

    risk_percent = risk_probability * 100

    st.subheader("Результат прогнозування")

    result_col1, result_col2 = st.columns(2)

    with result_col1:

        if predicted_class == 0:

            st.success(
                "Втрата зв'язку протягом наступних "
                f"{PREDICTION_HORIZON} кроків "
                "не прогнозується."
            )

        else:

            st.error(
                "Попередження: прогнозується "
                "втрата зв'язку протягом наступних "
                f"{PREDICTION_HORIZON} кроків."
            )

    with result_col2:

        st.metric(
            "Оцінка ризику втрати зв'язку",
            f"{risk_percent:.2f}%"
        )

    st.progress(
        min(100, max(0, int(round(risk_percent))))
    )

    st.caption(
        f"Поріг класифікації: "
        f"{RISK_THRESHOLD:.0%}. "
        "Показник ризику не є відкаліброваною "
        "ймовірністю реальної події."
    )

    if predicted_class == 1:

        st.warning(
            "Модель виявила ознаки можливої "
            "втрати зв'язку в межах заданого "
            "горизонту прогнозування."
        )

    else:

        st.info(
            "За поточними телеметричними "
            "параметрами модель не прогнозує "
            "втрату зв'язку в заданому горизонті."
        )


# ---------------------------------------------------------
# 8. Історія прогнозів
# ---------------------------------------------------------

st.divider()

st.subheader("Історія прогнозів")

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    history_df = history_df.iloc[::-1]

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    if st.button("Очистити історію"):

        st.session_state.prediction_history = []
        st.rerun()

else:

    st.info(
        "Історія поки порожня. "
        "Виконайте прогноз для її формування."
    )


# ---------------------------------------------------------
# 9. Завантаження CSV
# ---------------------------------------------------------

st.divider()

st.subheader("Аналіз телеметрії польоту")

st.write(
    "Завантажте CSV-файл із телеметричними "
    "записами. Для кожного запису система "
    "оцінить ризик втрати зв'язку протягом "
    f"наступних {PREDICTION_HORIZON} кроків."
)

uploaded_file = st.file_uploader(
    "Оберіть CSV-файл",
    type=["csv"]
)

if uploaded_file is not None:

    try:

        # Ідентифікуємо вміст завантаженого файлу
        import hashlib

        file_bytes = uploaded_file.getvalue()

        current_file_id = hashlib.sha256(
            file_bytes
        ).hexdigest()

        if (
            st.session_state.uploaded_file_id
            != current_file_id
        ):

            st.session_state.uploaded_file_id = (
                current_file_id
            )

            st.session_state.prediction_data = None

        telemetry_data = pd.read_csv(
            uploaded_file
        )

        st.write(
            f"Завантажено записів: "
            f"{len(telemetry_data)}"
        )

        st.write("Попередній перегляд даних:")

        st.dataframe(
            telemetry_data.head(10),
            use_container_width=True,
            hide_index=True
        )

        if st.button(
            "Проаналізувати телеметрію",
            use_container_width=True
        ):

            prediction_data = predict_batch(
                telemetry_data
            )

            prediction_data["risk_percent"] = (
                prediction_data["risk_probability"] * 100
            )

            st.session_state.prediction_data = (
                prediction_data
            )

        # ---------------------------------------------
        # Результати пакетного прогнозування
        # ---------------------------------------------

        if st.session_state.prediction_data is not None:

            prediction_data = (
                st.session_state.prediction_data
            )

            st.success(
                "Аналіз телеметрії завершено."
            )

            st.subheader(
                "Результати прогнозування"
            )

            st.dataframe(
                prediction_data,
                use_container_width=True,
                hide_index=True
            )

            # -----------------------------------------
            # Загальна статистика
            # -----------------------------------------

            total_records = len(prediction_data)

            risk_records = int(
                (
                    prediction_data["predicted_class"] == 1
                ).sum()
            )

            average_risk = (
                prediction_data["risk_percent"].mean()
            )

            metric1, metric2, metric3 = st.columns(3)

            metric1.metric(
                "Усього записів",
                total_records
            )

            metric2.metric(
                "Записів із прогнозованою втратою",
                risk_records
            )

            metric3.metric(
                "Середня оцінка ризику",
                f"{average_risk:.2f}%"
            )

            st.caption(
                "Кількість записів із ризиком не "
                "дорівнює кількості окремих подій "
                "втрати зв'язку."
            )

            # -----------------------------------------
            # Аналіз окремого польоту
            # -----------------------------------------

            if "flight_id" in prediction_data.columns:

                st.divider()

                st.subheader(
                    "Аналіз окремого польоту"
                )

                flight_ids = sorted(
                    prediction_data["flight_id"].unique()
                )

                selected_flight = st.selectbox(
                    "Оберіть номер польоту",
                    flight_ids
                )

                flight_data = prediction_data[
                    prediction_data["flight_id"]
                    == selected_flight
                ].copy()

                if "timestamp" in flight_data.columns:

                    flight_data = flight_data.sort_values(
                        "timestamp"
                    )

                # Зберігаємо повний політ для визначення
                # моменту фактичної втрати зв'язку

                flight_data = flight_data.reset_index(
                    drop=True
                )

                # Дані для статистики та графіка RSSI
                # до фактичної втрати зв'язку

                flight_active_data = flight_data.copy()

                if "scenario" in flight_data.columns:

                    loss_positions = flight_data.index[
                        flight_data["scenario"] == "loss"
                    ].tolist()

                    if loss_positions:

                        first_loss = loss_positions[0]

                        flight_active_data = flight_data.iloc[
                            :first_loss
                        ].copy()

                st.write(
                    "Кількість записів до втрати зв'язку: "
                    f"{len(flight_data)}"
                )

                flight_risk_records = int(
                    (
                        flight_data["predicted_class"] == 1
                    ).sum()
                )

                flight_average_risk = (
                    flight_active_data["risk_percent"].mean()
                )

                flight_max_risk = (
                    flight_active_data["risk_percent"].max()
                )

                flight_col1, flight_col2, flight_col3 = (
                    st.columns(3)
                )

                flight_col1.metric(
                    "Записів із прогнозованою втратою",
                    flight_risk_records
                )

                flight_col2.metric(
                    "Середня оцінка ризику",
                    f"{flight_average_risk:.2f}%"
                )

                flight_col3.metric(
                    "Максимальна оцінка ризику",
                    f"{flight_max_risk:.2f}%"
                )

                # -------------------------------------
                # Графік RSSI
                # -------------------------------------

                st.write("RSSI протягом польоту")

                rssi_chart = flight_active_data[
                    ["rssi"]
                ].reset_index(drop=True)

                st.line_chart(
                    rssi_chart,
                    y="rssi"
                )

                # -------------------------------------
                # Графік ризику
                # -------------------------------------

                
                # -------------------------------------
                # Графік прогнозування втрати зв'язку
                # -------------------------------------

                st.write(
                    "Прогнозований ризик втрати "
                    "зв'язку протягом польоту"
                )

                # Упорядковуємо записи та створюємо
                # послідовні номери телеметричних кроків

                flight_chart_data = flight_data.reset_index(
                    drop=True
                ).copy()

                # Знаходимо початок фактичної втрати зв'язку
                loss_start = None

                if "scenario" in flight_chart_data.columns:

                    loss_positions = flight_chart_data.index[
                        flight_chart_data["scenario"] == "loss"
                    ].tolist()

                    if loss_positions:
                        loss_start = loss_positions[0]

                # Прибираємо прогнози після початку втрати,
                # але зберігаємо позицію самої події
                if loss_start is not None:

                    flight_chart_data = flight_chart_data.iloc[
                        :loss_start
                    ].copy()

                flight_chart_data["step"] = range(
                    len(flight_chart_data)
                )

                fig, ax = plt.subplots(figsize=(12, 5))

                # Графік оцінки ризику
                ax.plot(
                    flight_chart_data["step"],
                    flight_chart_data["risk_percent"],
                    color="royalblue",
                    linewidth=2,
                    label="Оцінка ризику"
                )

                # Поріг класифікації
                ax.axhline(
                    y=RISK_THRESHOLD * 100,
                    color="orange",
                    linestyle="--",
                    linewidth=1.5,
                    label="Поріг прогнозування (50%)"
                )

                # -------------------------------------
                # Фактична втрата зв'язку
                # -------------------------------------

                if loss_start is not None:

                    # Початок прогнозного вікна
                    warning_start = max(
                        0,
                        loss_start - PREDICTION_HORIZON
                    )

                    # Виділяємо 10 кроків перед втратою
                    ax.axvspan(
                        warning_start,
                        loss_start,
                        color="green",
                        alpha=0.12,
                        label="Горизонт прогнозування"
                    )

                    # Позначаємо фактичну втрату
                    ax.axvline(
                        x=loss_start,
                        color="red",
                        linestyle="--",
                        linewidth=2,
                        label="Фактична втрата зв'язку"
                    )
                # -------------------------------------
                # Оформлення графіка
                # -------------------------------------

                ax.set_title(
                    f"Прогнозування втрати зв'язку — "
                    f"політ {selected_flight}"
                )

                ax.set_xlabel("Телеметричний крок")
                ax.set_ylabel("Оцінка ризику, %")

                ax.set_ylim(0, 105)

                ax.grid(
                    alpha=0.3
                )

                ax.legend(
                    loc="best"
                )

                plt.tight_layout()

                st.pyplot(fig)

                plt.close(fig)

                st.caption(
                    "Синя лінія показує оцінку ризику "
                    "для кожного телеметричного запису. "
                    f"Горизонт прогнозування — "
                    f"{PREDICTION_HORIZON} наступних кроків."
                )

                if "scenario" not in flight_chart_data.columns:

                    st.info(
                        "У завантаженому CSV немає стовпця "
                        "'scenario', тому фактичний момент "
                        "втрати зв'язку не позначено."
                    )


    except ValueError as error:

        st.error(
            f"Помилка структури CSV-файлу: {error}"
        )

    except Exception as error:

        st.error(
            f"Не вдалося обробити файл: {error}"
        )

else:

    # При відсутності завантаженого файлу
    # не показуємо старі результати
    st.session_state.prediction_data = None
    st.session_state.uploaded_file_id = None
