import pickle
import numpy as np
import pandas as pd


def filter_data(df):
    df = df.copy()
    columns_to_drop = [
        'id', 'url', 'region', 'region_url', 'price',
        'manufacturer', 'image_url', 'description',
        'posting_date', 'lat', 'long'
    ]
    return df.drop(columns=columns_to_drop, errors='ignore')


def clean_year(df):
    df = df.copy()
    q25 = df['year'].quantile(0.25)
    q75 = df['year'].quantile(0.75)
    iqr = q75 - q25
    lower = q25 - 1.5 * iqr
    upper = q75 + 1.5 * iqr
    df.loc[df['year'] < lower, 'year'] = round(lower)
    df.loc[df['year'] > upper, 'year'] = round(upper)
    return df


def create_features(df):
    df = df.copy()

    def short_model(x):
        if not pd.isna(x):
            return x.lower().split(' ')[0]
        else:
            return x

    df['short_model'] = df['model'].apply(short_model)
    df['age_category'] = df['year'].apply(
        lambda x: 'new' if x > 2013 else ('old' if x < 2006 else 'average')
    )
    df = df.drop(columns=['year', 'model'], errors='ignore')
    return df


with open('best_model.pkl', 'rb') as f:
    model = pickle.load(f)

print("Модель успешно загружена!")
print("Тип модели:", type(model))