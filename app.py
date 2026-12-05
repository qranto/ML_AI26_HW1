import pickle

import matplotlib.pyplot as plt
import seaborn as sns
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
        max-width: 1300px;
    }
</style>
""", unsafe_allow_html=True)

with open('model_ridge.pickle', 'rb') as f:
    data = pickle.load(f)

model = data['model']
scaler = data['scaler']
encoder = data['encoder']
cat_cols = data['cat_cols']
num_cols = data['num_cols']
encoded_columns = data['encoded_columns']


def prepare_features(cars):
    cars = cars.copy()
    cars['seats'] = cars['seats'].astype(int)

    onehot = encoder.transform(cars[cat_cols].astype(str))
    onehot_df = pd.DataFrame(onehot, columns=encoder.get_feature_names_out(cat_cols))

    encoded = pd.concat([
        cars[num_cols].reset_index(drop=True),
        onehot_df
    ], axis=1)
    return scaler.transform(encoded[encoded_columns])


st.title('Прогноз стоимости подержанного автомобиля')
st.caption('Ridge-регрессия с OneHot-кодированием. Цены в индийских рупиях (INR).')

with st.form('car'):
    left, right = st.columns(2)

    with left:
        year = st.number_input('Год выпуска', min_value=1980, max_value=2026, value=2023, step=1)
        km_driven = st.number_input('Пробег, км', min_value=0, value=65000, step=1)
        mileage = st.number_input('Экономичность, км/л', min_value=0.0, value=18.0)
        fuel = st.selectbox('Топливо', encoder.categories_[cat_cols.index('fuel')], index=list(encoder.categories_[cat_cols.index('fuel')]).index('Petrol'))
        transmission = st.selectbox('Коробка передач', encoder.categories_[cat_cols.index('transmission')])

    with right:
        engine = st.number_input('Объём двигателя, см^3', min_value=0, value=2000, step=1)
        max_power = st.number_input('Мощность, bhp', min_value=0.0, value=190.0)
        seats = st.number_input('Количество мест', min_value=1, value=5, step=1)
        seller_type = st.selectbox('Тип продавца', encoder.categories_[cat_cols.index('seller_type')])
        owner = st.selectbox('Количество предыдущих владельцев', encoder.categories_[cat_cols.index('owner')])

    submitted = st.form_submit_button('Предсказать цену')

if submitted:
    car = pd.DataFrame([{
        'km_driven': km_driven,
        'year': year,
        'mileage': mileage,
        'engine': engine,
        'max_power': max_power,
        'seats': seats,
        'fuel': fuel,
        'seller_type': seller_type,
        'transmission': transmission,
        'owner': owner,
    }])

    price = model.predict(prepare_features(car)).ravel()[0]
    st.metric('Прогноз цены', f'INR {price:,.0f}')

st.subheader('Прогноз по файлу')
uploaded = st.file_uploader('CSV с характеристиками автомобилей', type='csv')

if uploaded is not None:
    batch = pd.read_csv(uploaded)
    required_cols = num_cols + cat_cols
    missing = [col for col in required_cols if col not in batch.columns]

    if missing:
        st.error(f'Не найдены столбцы: {", ".join(missing)}')
    else:
        batch_scaled = prepare_features(batch)
        batch['predicted_price'] = model.predict(batch_scaled).ravel()
        st.dataframe(batch, hide_index=True)
        st.download_button(
            'Скачать прогнозы',
            data=batch.to_csv(index=False).encode('utf-8'),
            file_name='predictions.csv',
            mime='text/csv',
        )

st.subheader('Распределение признаков')

def format_price(x, pos):
    formatted = f'{x:,.0f}'
    result = formatted.replace(',', ' ')
    return result

df = pd.read_csv('eda_sample.csv')

cols = ['year', 'km_driven', 'mileage',
        'engine', 'max_power', 'seats', 'selling_price']

fig, axes = plt.subplots(3, 3, figsize=(16, 12))

for ax, col in zip(axes.flat, cols):
    ax.hist(df[col], bins=30)
    ax.set_title(col)

for ax in axes.flat[len(cols):]:
    fig.delaxes(ax)

plt.tight_layout()
st.pyplot(fig)

st.subheader('Зависимость цены от характеристик автомобиля')

cols = ['year', 'km_driven', 'mileage', 'engine', 'max_power']
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, col in zip(axes.flat, cols):
    sns.regplot(
        data=df,
        x=col,
        y='selling_price',
        lowess=True,
        scatter_kws={'alpha': 0.15},
        line_kws={'color': 'red'},
        ci=None,
        ax=ax
    )
    ax.set_title(f'{col} vs selling_price')
    ax.yaxis.set_major_formatter(FuncFormatter(format_price))

axes.flat[-1].axis('off')
plt.tight_layout()
st.pyplot(fig)

st.subheader('Коэффициенты Ridge-регрессии')
coefs = pd.Series(model.coef_.ravel(), index=encoded_columns)
st.bar_chart(coefs.sort_values(), horizontal=True)
st.caption('Коэффициенты рассчитаны для стандартизированных числовых и OneHot-признаков.')
