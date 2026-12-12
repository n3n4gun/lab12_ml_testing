"""Обучение, проверки и мониторинг без фонового веб-сервера."""
from ml_api import create_app
from ml_monitoring import MLMonitoring
from ml_pipeline import MLPipeline
from ml_testing_framework import MLTestingFramework


def run_ml_system():
    pipeline = MLPipeline()
    data = pipeline.generate_sample_data(1500)
    X, y = pipeline.preprocess_data(data)
    X_test, y_test, _ = pipeline.train_model(X, y)
    pipeline.save_model()
    tester = MLTestingFramework(pipeline)
    tester.test_data_quality(data)
    tester.test_model_performance(X_test, y_test)
    client = create_app(pipeline).test_client()
    customer = data.iloc[0].drop('churn').to_dict()
    health = client.get('/health')
    prediction = client.post('/predict', json=customer)
    tester.log_test('API_HEALTH', 'Проверка API через Flask test client', health.status_code == 200)
    tester.log_test('API_PREDICT', 'Предсказание через Flask test client', prediction.status_code == 200)
    test_report = tester.generate_report()
    monitor = MLMonitoring(pipeline, reference_data=data)
    monitor.collect_monitoring_data(days=2, interval_hours=3)
    monitor.create_monitoring_dashboard()
    monitoring_report = monitor.generate_monitoring_report()
    monitor.create_evidently_report(pipeline.generate_sample_data(200, seed=2024))
    print('Проверки:', test_report['success_rate'], '%')
    print('Стабильность:', monitoring_report['stability_score'])


if __name__ == '__main__':
    run_ml_system()
