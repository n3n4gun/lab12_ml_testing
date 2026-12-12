import json

import pytest

from ml_api import create_app
from ml_monitoring import MLMonitoring
from ml_pipeline import MLPipeline
from ml_testing_framework import MLTestingFramework


@pytest.fixture(scope='module')
def trained():
    pipeline = MLPipeline()
    data = pipeline.generate_sample_data(500)
    X, y = pipeline.preprocess_data(data)
    X_test, y_test, predictions = pipeline.train_model(X, y)
    return pipeline, data, X_test, y_test, predictions


def customer(data):
    return data.iloc[0].drop('churn').to_dict()


def test_data_generation_is_reproducible_and_varied(trained):
    pipeline, data, *_ = trained
    assert data.equals(pipeline.generate_sample_data(500))
    assert not data.equals(pipeline.generate_sample_data(500, seed=43))
    assert set(data.churn.unique()) == {0, 1}
    assert not data.isna().any().any()


def test_model_performance_and_probabilities(trained):
    pipeline, data, X_test, y_test, predictions = trained
    tester = MLTestingFramework(pipeline)
    metrics = tester.test_model_performance(X_test, y_test)
    assert len(predictions) == len(y_test)
    assert metrics['accuracy'] > .5
    result = pipeline.predict(customer(data))[0]
    assert result['prediction'] in (0, 1)
    assert 0 <= result['probability'] <= 1


def test_save_load_preserves_predictions(trained, tmp_path):
    pipeline, data, *_ = trained
    pipeline.save_model(tmp_path)
    loaded = MLPipeline()
    assert loaded.load_model(tmp_path)
    assert loaded.predict(customer(data)) == pipeline.predict(customer(data))


def test_unknown_category_and_missing_fields(trained):
    pipeline, data, *_ = trained
    item = customer(data)
    item['contract_type'] = 'Unknown'
    assert len(pipeline.predict(item)) == 1
    del item['age']
    with pytest.raises(ValueError):
        pipeline.predict(item)


def test_api_health_predictions_and_invalid_input(trained):
    pipeline, data, *_ = trained
    client = create_app(pipeline).test_client()
    assert client.get('/health').status_code == 200
    assert client.get('/model_info').get_json()['model_type'] == 'RandomForestClassifier'
    item = customer(data)
    response = client.post('/predict', json=item)
    assert response.status_code == 200
    assert len(response.get_json()['predictions']) == 1
    response = client.post('/batch_predict', json={'customers': [item, item]})
    assert response.status_code == 200
    assert response.get_json()['total_customers'] == 2
    assert client.post('/batch_predict', json={'customers': []}).status_code == 400
    assert client.post('/predict', json={'age': 20}).status_code == 400
    assert client.post('/predict', data='{', content_type='application/json').status_code == 400
    assert create_app(MLPipeline()).test_client().get('/health').status_code == 503
    assert create_app(MLPipeline()).test_client().post('/predict', json=item).status_code == 503


def test_quality_checks_detect_missing_values(trained):
    pipeline, data, *_ = trained
    tester = MLTestingFramework(pipeline)
    bad = data.copy()
    bad.loc[0, 'age'] = None
    tester.test_data_quality(bad)
    assert not next(item for item in tester.test_results if item['test_name'] == 'MISSING_VALUES')['success']


def test_drift_increases_with_distribution_shift(trained):
    pipeline, data, *_ = trained
    monitor = MLMonitoring(pipeline, data)
    current = pipeline.generate_sample_data(500, seed=999)
    baseline = monitor.calculate_feature_drift(current)
    current['age'] += 100
    current['tenure'] += 100
    current['monthly_charges'] += 1000
    assert monitor.calculate_feature_drift(current) > baseline


def test_monitoring_reports(trained, tmp_path):
    pipeline, data, *_ = trained
    monitor = MLMonitoring(pipeline, data)
    monitor.collect_monitoring_data(days=1, interval_hours=12)
    monitor.create_monitoring_dashboard(tmp_path / 'dashboard.png')
    report_path = tmp_path / 'report.json'
    report = monitor.generate_monitoring_report(report_path)
    assert report['monitoring_period'] == 3
    assert json.loads(report_path.read_text(encoding='utf-8'))['total_alerts'] >= 0
    assert (tmp_path / 'dashboard.png').exists()
