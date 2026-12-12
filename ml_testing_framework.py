"""Проверки качества данных, модели и локального API с JSON-отчётом."""
from datetime import datetime, timezone
import json

import requests
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from ml_pipeline import FEATURES, MLPipeline


class MLTestingFramework:
    def __init__(self, pipeline=None, api_url='http://127.0.0.1:5000'):
        self.pipeline = pipeline or MLPipeline()
        self.api_url = api_url.rstrip('/')
        self.test_results = []

    def log_test(self, name, description, success, details=None):
        self.test_results.append(dict(test_name=name, description=description, success=bool(success),
                                      details=details, timestamp=datetime.now(timezone.utc).isoformat()))

    def test_data_quality(self, data):
        required = FEATURES + ['churn']
        missing = [col for col in required if col not in data]
        self.log_test('DATA_COMPLETENESS', 'Обязательные столбцы', not missing, str(missing))
        self.log_test('MISSING_VALUES', 'Пропущенные значения', not data.isna().any().any())
        self.log_test('DUPLICATES', 'Дубликаты идентификаторов',
                      'customer_id' in data and not data.customer_id.duplicated().any())
        valid = not missing and not data.empty and data['churn'].isin([0, 1]).all()
        self.log_test('TARGET', 'Бинарная целевая переменная', valid)

    def test_model_performance(self, X_test, y_test):
        predicted = self.pipeline.model.predict(X_test)
        metrics = {'accuracy': accuracy_score(y_test, predicted),
                   'precision': precision_score(y_test, predicted, zero_division=0),
                   'recall': recall_score(y_test, predicted, zero_division=0),
                   'f1': f1_score(y_test, predicted, zero_division=0)}
        self.log_test('MODEL_PERFORMANCE', 'Accuracy на отложенной выборке >= 0.7',
                      metrics['accuracy'] >= .7, {k: float(v) for k, v in metrics.items()})
        return metrics

    def test_api(self, customer):
        try:
            health = requests.get(f'{self.api_url}/health', timeout=5)
            self.log_test('API_HEALTH', 'Доступность модели', health.status_code == 200,
                          f'HTTP {health.status_code}')
            response = requests.post(f'{self.api_url}/predict', json=customer, timeout=5)
            payload = response.json()
            ok = response.status_code == 200 and len(payload.get('predictions', [])) == 1
            self.log_test('API_PREDICT', 'Предсказание API', ok, f'HTTP {response.status_code}')
        except (requests.RequestException, ValueError) as exc:
            self.log_test('API_CONNECTION', 'Доступность API', False, str(exc))

    def generate_report(self, path='ml_testing_report.json'):
        total = len(self.test_results)
        passed = sum(item['success'] for item in self.test_results)
        report = {'timestamp': datetime.now(timezone.utc).isoformat(), 'total_tests': total,
                  'successful_tests': passed, 'success_rate': 100 * passed / total if total else 0,
                  'test_results': self.test_results}
        with open(path, 'w', encoding='utf-8') as file:
            json.dump(report, file, ensure_ascii=False, indent=2)
        return report

    def run_complete_test_suite(self):
        data = self.pipeline.generate_sample_data(1000)
        self.test_data_quality(data)
        X, y = self.pipeline.preprocess_data(data)
        X_test, y_test, _ = self.pipeline.train_model(X, y)
        self.test_model_performance(X_test, y_test)
        self.test_api(data.iloc[0].drop('churn').to_dict())
        return self.generate_report()


if __name__ == '__main__':
    print(MLTestingFramework().run_complete_test_suite())
