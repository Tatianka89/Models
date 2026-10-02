import pandas as pd
import numpy as np
import pickle
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score


def filter_data(df):
    """Удаление ненужных колонок."""
    df = df.copy()
    columns_to_drop = [
        'id', 'url', 'region', 'region_url', 'price',
        'manufacturer', 'image_url', 'description',
        'posting_date', 'lat', 'long'
    ]
    return df.drop(columns=columns_to_drop, errors='ignore')


def clean_year(df):
    """Удаление выбросов в year через IQR."""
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
    """Создание short_model и age_category."""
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
    # Удаляем исходные колонки
    df = df.drop(columns=['year', 'model'], errors='ignore')
    return df


# Пайплайн для числовых признаков
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Пайплайн для категориальных признаков
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# Объединяем преобразования
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, make_column_selector(dtype_include=['int64', 'float64'])),
        ('cat', categorical_transformer, make_column_selector(dtype_include=object))
    ]
)

# Полный пайплайн предобработки
full_pipeline = Pipeline(steps=[
    ('filter', FunctionTransformer(filter_data)),
    ('clean_year', FunctionTransformer(clean_year)),
    ('create_features', FunctionTransformer(create_features)),
    ('preprocessor', preprocessor)
])

df = pd.read_csv('homework.csv')
y = df['price_category']
X = df.drop(columns=['price_category'])

# Три модели
models = {
    'LogisticRegression': LogisticRegression(solver='liblinear', random_state=42),
    'RandomForest': RandomForestClassifier(random_state=42),
    'SVC': SVC(random_state=42)
}

best_score = -1
best_model_name = None
best_pipeline = None

for name, model in models.items():
    pipeline = Pipeline(steps=[
        ('preprocessor', full_pipeline),
        ('classifier', model)
    ])
    # cv=4
    scores = cross_val_score(pipeline, X, y, cv=4, scoring='accuracy', n_jobs=-1)
    mean_score = scores.mean()
    print(f"{name}: accuracy = {mean_score:.4f} (+/- {scores.std():.4f})")
    if mean_score > best_score:
        best_score = mean_score
        best_model_name = name
        best_pipeline = pipeline

print(f"\nЛучшая модель: {best_model_name} с accuracy = {best_score:.4f}")

# Обучаем лучшую модель на всех данных
best_pipeline.fit(X, y)

with open('best_model.pkl', 'wb') as f:
    pickle.dump(best_pipeline, f)

print("Пайплайн сохранён в best_model.pkl")