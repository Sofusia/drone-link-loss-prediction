
import sys
from pathlib import Path

import pandas as pd
import streamlit as st


# ---------------------------------------------------------
# 1. Налаштування сторінки
# ---------------------------------------------------------

st.set_page_config(
    page_title="Симуляція польоту",
    page_icon="🚁",
    layout="wide"
)


# ---------------------------------------------------------
# 2. Імпорт симулятора та прогнозування
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.flight_simulator import (
    create_initial_state,
    simulate_step
)

from src.predict import (
    predict_connection_risk,
    PREDICTION_HORIZON,
    RISK_THRESHOLD
)


# ---------------------------------------------------------
# 3. Налаштування моделей
# ---------------------------------------------------------

MODELS = {
    "logistic_regression_v1": "Logistic Regression V1",
    "random_forest_v2": "Random Forest V2"
}


# ---------------------------------------------------------
# 4. Початковий стан
# ---------------------------------------------------------

if "sim_state" not in st.session_state:
    st.session_state.sim_state = create_initial_state()

if "sim_control" not in st.session_state:
    st.session_state.sim_control = "neutral"

if "sim_running" not in st.session_state:
    st.session_state.sim_running = False

if "sim_history" not in st.session_state:
    st.session_state.sim_history = [
        create_initial_state()
    ]

if "sim_predictions" not in st.session_state:
    st.session_state.sim_predictions = []


# ---------------------------------------------------------
# 5. Заголовок
# ---------------------------------------------------------

st.title("🚁 Симуляція польоту дрона")

st.write(
    "Інтерактивна симуляція телеметрії автономного "
    "дрона з порівнянням двох моделей прогнозування "
    "втрати зв'язку."
)

st.info(
    "Симулятор генерує новий телеметричний запис "
    "приблизно раз на секунду. Обидві моделі "
    "отримують однакові дані на кожному кроці."
)


# ---------------------------------------------------------
# 6. Керування польотом
# ---------------------------------------------------------

st.subheader("Керування симуляцією")

col1, col2, col3, col4 = st.columns(4)

with col1:
    if st.button(
        "▶️ Почати / Продовжити",
        use_container_width=True
    ):
        if not st.session_state.sim_state["connection_lost"]:
            st.session_state.sim_running = True

with col2:
    if st.button(
        "⏸️ Пауза",
        use_container_width=True
    ):
        st.session_state.sim_running = False

with col3:
    if st.button(
        "🔄 Новий політ",
        use_container_width=True
    ):
        st.session_state.sim_state = create_initial_state()
        st.session_state.sim_control = "neutral"
        st.session_state.sim_running = False
        st.session_state.sim_history = [
            create_initial_state()
        ]
        st.session_state.sim_predictions = []
        st.rerun()

with col4:
    state = st.session_state.sim_state

    if state["connection_lost"]:
        st.error("Зв'язок втрачено")
    elif st.session_state.sim_running:
        st.success("Політ триває")
    else:
        st.info("На паузі")


# ---------------------------------------------------------
# 7. Вплив на якість зв'язку
# ---------------------------------------------------------

st.subheader("Вплив на якість зв'язку")

control1, control2, control3 = st.columns(3)

with control1:
    if st.button(
        "⬆️ Покращити зв'язок",
        use_container_width=True
    ):
        st.session_state.sim_control = "improve"

with control2:
    if st.button(
        "⏺️ Нейтрально",
        use_container_width=True
    ):
        st.session_state.sim_control = "neutral"

with control3:
    if st.button(
        "⬇️ Погіршити зв'язок",
        use_container_width=True
    ):
        st.session_state.sim_control = "worsen"


control_labels = {
    "improve": "Покращення",
    "neutral": "Нейтральний",
    "worsen": "Погіршення"
}

st.write(
    "Поточний режим керування: "
    f"**{control_labels[st.session_state.sim_control]}**"
)


# ---------------------------------------------------------
# 8. Оновлення симуляції
# ---------------------------------------------------------

@st.fragment(run_every="1s")
def simulation_panel():

    # Один новий крок за оновлення
    if (
        st.session_state.sim_running
        and not st.session_state.sim_state["connection_lost"]
    ):

        new_state = simulate_step(
            st.session_state.sim_state,
            control=st.session_state.sim_control
        )

        st.session_state.sim_state = new_state

        st.session_state.sim_history.append(
            new_state.copy()
        )

        # Прогнозуємо лише до фактичної втрати
        if not new_state["connection_lost"]:

            prediction_record = {
                "step": new_state["step"]
            }

            for model_name in MODELS:

                predicted_class, risk_probability = (
                    predict_connection_risk(
                        rssi=new_state["rssi"],
                        packet_loss=new_state["packet_loss"],
                        latency=new_state["latency"],
                        distance=new_state["distance"],
                        altitude=new_state["altitude"],
                        speed=new_state["speed"],
                        packet_rate=new_state["packet_rate"],
                        rssi_trend=new_state["rssi_trend"],
                        model_name=model_name
                    )
                )

                prediction_record[
                    f"{model_name}_class"
                ] = predicted_class

                prediction_record[
                    f"{model_name}_risk"
                ] = risk_probability * 100

            st.session_state.sim_predictions.append(
                prediction_record
            )

        else:
            st.session_state.sim_running = False

    state = st.session_state.sim_state

    # ---------------------------------------------
    # Статус польоту
    # ---------------------------------------------

    st.divider()

    if state["connection_lost"]:
        st.error(
            "🔴 ЗВ'ЯЗОК ВТРАЧЕНО! "
            "Натисніть «Новий політ», "
            "щоб почати симуляцію заново."
        )

    elif st.session_state.sim_running:
        st.success("🟢 Зв'язок активний")

    else:
        st.info("⏸️ Симуляція призупинена")

    # ---------------------------------------------
    # Телеметричні показники
    # ---------------------------------------------

    st.subheader("Поточна телеметрія")

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "RSSI",
        f"{state['rssi']:.2f} dBm"
    )

    m2.metric(
        "Втрата пакетів",
        f"{state['packet_loss']:.2f}%"
    )

    m3.metric(
        "Затримка",
        f"{state['latency']:.2f} мс"
    )

    m4.metric(
        "Відстань",
        f"{state['distance']:.0f} м"
    )

    m5, m6, m7, m8 = st.columns(4)

    m5.metric(
        "Висота",
        f"{state['altitude']:.1f} м"
    )

    m6.metric(
        "Швидкість",
        f"{state['speed']:.1f} м/с"
    )

    m7.metric(
        "Частота пакетів",
        f"{state['packet_rate']:.1f} пак./с"
    )

    m8.metric(
        "Крок симуляції",
        state["step"]
    )

    # ---------------------------------------------
    # Порівняння прогнозів
    # ---------------------------------------------

    st.divider()

    st.subheader("Прогноз втрати зв'язку")

    st.write(
        f"Горизонт прогнозування: "
        f"**{PREDICTION_HORIZON} наступних кроків**"
    )

    if state["connection_lost"]:

        st.error(
            "🔴 Зв'язок втрачено. "
            "Прогнозування обох моделей зупинено."
        )

    elif st.session_state.sim_predictions:

        latest_prediction = (
            st.session_state.sim_predictions[-1]
        )

        model_columns = st.columns(2)

        for column, (model_name, model_label) in zip(
            model_columns,
            MODELS.items()
        ):

            with column:

                risk_percent = latest_prediction[
                    f"{model_name}_risk"
                ]

                predicted_class = latest_prediction[
                    f"{model_name}_class"
                ]

                st.markdown(f"**{model_label}**")

                st.metric(
                    "Оцінка ризику",
                    f"{risk_percent:.2f}%"
                )

                st.progress(
                    min(
                        100,
                        max(0, int(round(risk_percent)))
                    )
                )

                if predicted_class == 1:

                    st.warning(
                        "⚠️ Прогнозується можлива "
                        "втрата зв'язку."
                    )

                else:

                    st.success(
                        "Втрата зв'язку не прогнозується."
                    )

        st.caption(
            f"Поріг класифікації: "
            f"{RISK_THRESHOLD:.0%}. "
            "Оцінки моделей не є відкаліброваними "
            "ймовірностями реальної втрати зв'язку."
        )

    else:

        st.info(
            "Запустіть симуляцію, щоб отримати "
            "перші прогнози."
        )

    # ---------------------------------------------
    # Графіки телеметрії
    # ---------------------------------------------

    st.subheader("Телеметрія в реальному часі")

    history_df = pd.DataFrame(
        st.session_state.sim_history
    )

    chart1, chart2 = st.columns(2)

    with chart1:

        st.write("RSSI протягом польоту")

        st.line_chart(
            history_df.set_index("step")[["rssi"]]
        )

    with chart2:

        st.write("Втрата пакетів протягом польоту")

        st.line_chart(
            history_df.set_index("step")[["packet_loss"]]
        )

    st.caption(
        "Кожне оновлення відповідає одному "
        "телеметричному кроку. "
        "Частота оновлення — приблизно "
        "один раз на секунду."
    )

    # ---------------------------------------------
    # Спільний графік прогнозів
    # ---------------------------------------------

    st.subheader("Порівняння динаміки ризику")

    if st.session_state.sim_predictions:

        predictions_df = pd.DataFrame(
            st.session_state.sim_predictions
        )

        risk_columns = {
            "logistic_regression_v1_risk":
                "Logistic Regression V1",
            "random_forest_v2_risk":
                "Random Forest V2"
        }

        chart_data = (
            predictions_df
            .set_index("step")[
                list(risk_columns.keys())
            ]
            .rename(columns=risk_columns)
        )

        st.line_chart(
            chart_data,
            y=list(risk_columns.values()),
            y_label="Оцінка ризику (%)",
            x_label="Крок симуляції"
        )

        st.caption(
            "Обидві лінії побудовані на основі "
            "однакової телеметрії. "
            "Після фактичної втрати зв'язку "
            "прогнозування припиняється."
        )

    else:

        st.info(
            "Графік порівняння з'явиться "
            "після першого кроку."
        )


simulation_panel()
