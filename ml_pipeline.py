"""Синтетические данные и модель оттока клиентов."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


CATEGORICAL = ['contract_type', 'payment_method']
NUMERIC = ['age', 'tenure', 'monthly_charges', 'total_charges', 'paperless_billing',
           'dependents', 'partner', 'online_security', 'tech_support', 'monthly_usage_gb',
           'customer_service_calls']
FEATURES = NUMERIC + CATEGORICAL


class MLPipeline:
    def __init__(self):
        self.model = None
        self.feature_columns = FEATURES.copy()
        self.target_column = 'churn'
        self.metrics = {}

    def generate_sample_data(self, num_samples=1000, seed=42):
        if num_samples < 1:
            raise ValueError('Число записей должно быть положительным')
        rng = np.random.default_rng(seed)
        data = pd.DataFrame({
            'customer_id': [f'CUST_{i:06d}' for i in range(num_samples)],
            'age': rng.integers(18, 70, num_samples),
            'tenure': rng.integers(1, 60, num_samples),
            'monthly_charges': rng.uniform(20, 100, num_samples).round(2),
            'total_charges': rng.uniform(50, 5000, num_samples).round(2),
            'contract_type': rng.choice(['Monthly', 'Yearly', 'Two-Year'], num_samples, p=[.4, .4, .2]),
            'payment_method': rng.choice(['Credit Card', 'Bank Transfer', 'Electronic Check'], num_samples),
            'paperless_billing': rng.integers(0, 2, num_samples),
            'dependents': rng.integers(0, 2, num_samples),
            'partner': rng.integers(0, 2, num_samples),
            'online_security': rng.integers(0, 2, num_samples),
            'tech_support': rng.integers(0, 2, num_samples),
            'monthly_usage_gb': rng.integers(50, 500, num_samples),
            'customer_service_calls': rng.integers(0, 10, num_samples),
        })
        score = (data.monthly_charges / 100 * .3 + data.customer_service_calls / 10 * .3
                 + (data.contract_type == 'Monthly') * .2 + (data.online_security == 0) * .1
                 + (data.tech_support == 0) * .1 + rng.normal(0, .1, num_samples))
        data['churn'] = (score > .5).astype(int)
        return data

    def preprocess_data(self, data):
        if self.target_column not in data:
            raise ValueError('Отсутствует целевой столбец churn')
        return self._validate_features(data), data[self.target_column].copy()

    def _validate_features(self, data):
        missing = [col for col in FEATURES if col not in data.columns]
        if missing or data.empty:
            raise ValueError(f'Нет данных или отсутствуют признаки: {missing}')
        X = data[FEATURES].copy()
        if X.isna().any().any():
            raise ValueError('Признаки содержат пропуски')
        for col in NUMERIC:
            X[col] = pd.to_numeric(X[col], errors='raise')
            if not np.isfinite(X[col]).all():
                raise ValueError(f'Некорректное значение {col}')
        if any(not isinstance(value, str) or not value.strip() for col in CATEGORICAL for value in X[col]):
            raise ValueError('Категории должны быть непустыми строками')
        return X

    def train_model(self, X, y, test_size=0.2):
        X = self._validate_features(X)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size,
                                                             random_state=42, stratify=y)
        encoder = ColumnTransformer([('categories', OneHotEncoder(handle_unknown='ignore'), CATEGORICAL)],
                                    remainder='passthrough')
        self.model = Pipeline([('preprocess', encoder), ('classifier', RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=42, n_jobs=1))])
        self.model.fit(X_train, y_train)
        predictions = self.model.predict(X_test)
        self.metrics = {'train_accuracy': float(self.model.score(X_train, y_train)),
                        'test_accuracy': float(accuracy_score(y_test, predictions))}
        return X_test, y_test, predictions

    def save_model(self, path='model'):
        if self.model is None:
            raise RuntimeError('Модель не обучена')
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump({'model': self.model, 'features': self.feature_columns,
                     'target': self.target_column, 'metrics': self.metrics}, directory / 'model.joblib')

    def load_model(self, path='model'):
        file = Path(path) / 'model.joblib'
        if not file.exists():
            return False
        artifact = joblib.load(file)
        self.model = artifact['model']
        self.feature_columns = artifact['features']
        self.target_column = artifact['target']
        self.metrics = artifact['metrics']
        return True

    def predict(self, input_data):
        if self.model is None:
            raise RuntimeError('Модель не загружена')
        if isinstance(input_data, dict):
            records = [input_data]
        elif isinstance(input_data, list) and input_data and all(isinstance(item, dict) for item in input_data):
            records = input_data
        else:
            raise ValueError('Ожидается объект клиента или непустой список объектов')
        data = pd.DataFrame(records)
        X = self._validate_features(data)
        predictions = self.model.predict(X)
        classifier = self.model.named_steps['classifier']
        if 1 not in classifier.classes_:
            raise ValueError('В модели отсутствует класс 1')
        probabilities = self.model.predict_proba(X)[:, list(classifier.classes_).index(1)]
        return [{'customer_id': str(row.get('customer_id', f'cust_{i}')),
                 'prediction': int(predictions[i]), 'probability': float(probabilities[i])}
                for i, row in enumerate(records)]


if __name__ == '__main__':
    pipeline = MLPipeline()
    X, y = pipeline.preprocess_data(pipeline.generate_sample_data())
    pipeline.train_model(X, y)
    pipeline.save_model()
    print('Модель сохранена; accuracy:', pipeline.metrics)
