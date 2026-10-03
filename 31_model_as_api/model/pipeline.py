import dill
import pandas as pd
from datetime import datetime

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier


def main():
    print('Loan Prediction Pipeline')

    df = pd.read_csv('model/data/loan_train.csv').drop('Loan_ID', axis=1)

    X = df.drop('Loan_Status', axis=1)
    y = df['Loan_Status'].apply(lambda x: 1.0 if x == 'Y' else 0.0)

    numerical_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()

    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('numerical', numerical_transformer, numerical_features),
        ('categorical', categorical_transformer, categorical_features)
    ])

    models = (
        LogisticRegression(solver='liblinear', max_iter=1000),
        RandomForestClassifier(random_state=42),
        MLPClassifier(activation='logistic',
                      hidden_layer_sizes=(256, 128, 64),
                      max_iter=500, random_state=42)
    )

    best_score = 0.0
    best_pipe = None
    best_model_name = ''

    for model in models:
        pipe = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])
        score = cross_val_score(pipe, X, y, cv=4, scoring='accuracy')
        print(f'model: {type(model).__name__}, '
              f'acc_mean: {score.mean():.4f}, acc_std: {score.std():.4f}')

        if score.mean() > best_score:
            best_score = score.mean()
            best_pipe = pipe
            best_model_name = type(model).__name__

    print(f'best model: {best_model_name}, accuracy: {best_score:.4f}')

    best_pipe.fit(X, y)

    metadata = {
        "name": "Loan approval prediction model",
        "author": "Skillbox Student",
        "version": 1,
        "date": datetime.now().isoformat(),
        "type": best_model_name,
        "accuracy": round(best_score, 4)
    }

    with open('model/loan_pipe.pkl', 'wb') as file:
        dill.dump({'model': best_pipe, 'metadata': metadata}, file)

    print('Pipeline saved to loan_pipe.pkl')


if __name__ == '__main__':
    main()
