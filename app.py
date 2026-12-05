import pickle

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.ticker import FuncFormatter


st.set_page_config(
    page_title="Car Price Prediction",
    layout="wide"
)

st.markdown("""
<style>
    .block-container {
        max-width: 1100px;
    }
</style>
""", unsafe_allow_html=True)

with open('model.pickle', 'rb') as f:
    data = pickle.load(f)

model = data['model']
scaler = data['scaler']
features = data['features']

st.title('Прогноз стоимости подержанного автомобиля')
st.caption('Линейная регрессия. Цены в индийских рупиях (INR).')

with st.form('car'):
    left, right = st.columns(2)

    with left:
        year = st.number_input('Год выпуска', min_value=1980, max_value=2026, value=2023)
        km_driven = st.number_input('Пробег, км', min_value=0, value=65000)
        mileage = st.number_input('Экономичность, км/л', min_value=0.0, value=18.0)

    with right:
        engine = st.number_input('Объём двигателя, см^3', min_value=0, value=2000)
        max_power = st.number_input('Мощность, bhp', min_value=0.0, value=190.0)
        seats = st.number_input('Количество мест', min_value=1, value=5)

    submitted = st.form_submit_button('Предсказать цену')

if submitted:
    car = pd.DataFrame([{
        'km_driven': km_driven,
        'year': year,
        'mileage': mileage,
        'engine': engine,
        'max_power': max_power,
        'seats': seats,
    }])

    car_scaled = scaler.transform(car[features])
    price = model.predict(car_scaled).ravel()[0]
    st.metric('Прогноз цены', f'INR {price:,.0f}')

st.subheader('Прогноз по файлу')
uploaded = st.file_uploader('CSV с характеристиками автомобилей', type='csv')

if uploaded is not None:
    batch = pd.read_csv(uploaded)
    missing = [col for col in features if col not in batch.columns]

    if missing:
        st.error(f'Не найдены столбцы: {", ".join(missing)}')
    else:
        batch_scaled = scaler.transform(batch[features])
        batch['predicted_price'] = model.predict(batch_scaled).ravel()
        st.dataframe(batch, hide_index=True)
        st.download_button(
            'Скачать прогнозы',
            data=batch.to_csv(index=False).encode('utf-8'),
            file_name='predictions.csv',
            mime='text/csv',
        )

st.subheader('Распределения признаков')

def format_price(x, pos):
    formatted = f'{x:,.0f}'
    result = formatted.replace(',', ' ')
    return result

df = pd.read_csv('eda_sample.csv')

cols = ['year', 'km_driven', 'mileage',
        'engine', 'max_power', 'seats', 'selling_price']

fig, axes = plt.subplots(3, 3, figsize=(16, 10))
for ax, col in zip(axes.flat, cols):
    ax.hist(df[col], bins=30)
    ax.set_title(col)

axes.flat[-1].axis('off')
plt.tight_layout()
st.pyplot(fig) 

st.subheader('Мощность и цена')
fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(df['max_power'], df['selling_price'], alpha=0.2)
ax.set_xlabel('Мощность, bhp')
ax.set_ylabel('Цена, INR')
ax.yaxis.set_major_formatter(FuncFormatter(format_price))

st.pyplot(fig)

st.subheader('Коэффициенты линейной регрессии')
coefs = pd.Series(model.coef_.ravel(), index=features)
st.bar_chart(coefs.sort_values(), horizontal=True)
st.caption('Коэффициенты рассчитаны для стандартизированных признаков.')
