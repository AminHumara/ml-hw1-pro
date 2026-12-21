import pickle

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Цена автомобиля", page_icon="🚙", layout="wide")


@st.cache_resource
def load_model():
    with open("model.pickle", "rb") as file:
        return pickle.load(file)


@st.cache_data
def load_data():
    return pd.read_csv("data/cars.csv")


model = load_model()
cars = load_data()

st.title("Сколько стоит автомобиль?")
st.caption("Оценка на момент сбора данных")
forecast, analysis, weights = st.tabs(["Оценка цены", "Данные", "Коэффициенты"])

with forecast:
    left, right = st.columns([3, 2], gap="large")
    with left:
        names = sorted(cars.name.unique())
        name = st.selectbox("Модель и комплектация", names, index=names.index("Maruti Swift Dzire VDI"))
        row = cars[cars.name == name].iloc[0]
        a, b = st.columns(2)
        year = a.number_input("Год выпуска", int(cars.year.min()), 2020, int(row.year), key=f"year-{name}")
        km = b.number_input("Пробег, км", min_value=0, value=int(row.km_driven), step=1000, key=f"km-{name}")
        owners = list(cars.owner.unique())
        sellers = list(cars.seller_type.unique())
        owner = a.selectbox("Владелец", owners, index=owners.index(row.owner), key=f"owner-{name}")
        seller = b.selectbox("Продавец", sellers, index=sellers.index(row.seller_type), key=f"seller-{name}")
        st.caption("Технические характеристики взяты из первого объявления выбранной комплектации.")
        with st.expander("Характеристики"):
            st.write(f"{row.fuel} · {row.transmission} · {row.engine} см³ · {row.max_power:g} л. с. · {row.seats} мест")
            st.write(f"Крутящий момент {row.torque:g} Н·м при {row.max_torque_rpm:g} об/мин")
            st.write(f"Экономичность {row.mileage:g} км на литр или кг топлива")

    x = row.drop("selling_price").to_dict()
    x.update(year=year, km_driven=km, owner=owner, seller_type=seller)
    x["model"] = " ".join(name.split()[:2])
    x["name"] = name.split()[0]
    x["age_squared"] = (2020 - year)**2
    x["power_age"] = row.max_power * (2020 - year)
    price = model.predict(pd.DataFrame([x]))[0]

    with right:
        st.metric("Прогноз модели", f"{price:,.0f}".replace(",", " "), border=True)
        st.write("**Как меняется оценка с пробегом**")
        curve = pd.DataFrame([x] * 21)
        curve["km_driven"] = range(0, 210000, 10000)
        curve["Цена"] = model.predict(curve)
        st.line_chart(curve, x="km_driven", y="Цена", x_label="Пробег, км", height=230, color="#087E72")

with analysis:
    a, b = st.columns(2)
    a.subheader("Медианная цена по году выпуска")
    years = cars.groupby("year").selling_price.agg(["median", "size"])
    a.line_chart(years[years["size"] >= 20]["median"], color="#087E72", x_label="Год выпуска", y_label="Цена")
    a.caption("Показаны годы с 20 и более объявлениями.")
    b.subheader("Распределение цен")
    bins = (cars.selling_price // 100000 * 100000).clip(upper=2000000)
    b.bar_chart(bins.value_counts().sort_index(), color="#365CA5", x_label="Цена от", y_label="Машин")
    b.caption("Шаг 100 тысяч. Последняя группа включает все цены от 2 млн.")

with weights:
    prep, ridge = model.regressor_.steps
    coef = pd.Series(ridge[1].coef_, index=prep[1].get_feature_names_out())
    st.subheader("Веса Ridge для логарифма цены")
    st.caption("Числовые признаки стандартизованы. Для каждой категории коэффициент показывает отличие от базовой группы.")
    count = st.slider("Сколько показать по модулю", 5, len(coef), 15)
    top = coef.abs().nlargest(count).index
    st.bar_chart(coef[top].sort_values(), horizontal=True, height=max(350, count * 24), color="#087E72")
