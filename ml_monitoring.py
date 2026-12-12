from datetime import datetime, timedelta, timezone
import json

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score

from ml_pipeline import FEATURES, MLPipeline


class MLMonitoring:
    def __init__(self, pipeline=None, reference_data=None):
        self.pipeline = pipeline or MLPipeline()
        self.reference_data = reference_data
        self.monitoring_data = []
        self.alert_threshold = .7
        self.drift_threshold = .1

    def calculate_feature_drift(self, current_data, reference_data=None):
        reference = reference_data if reference_data is not None else self.reference_data
        if reference is None or reference.empty or current_data.empty:
            raise ValueError('Нужны непустые эталонная и текущая выборки')
        columns = ['age', 'monthly_charges', 'tenure']
        return float(sum(ks_2samp(reference[col], current_data[col]).statistic for col in columns) / len(columns))

    def collect_monitoring_data(self, days=3, interval_hours=4):
        if days <= 0 or interval_hours <= 0:
            raise ValueError('Интервал и период должны быть положительными')
        if self.pipeline.model is None or self.reference_data is None:
            raise ValueError('Требуются обученная модель и эталонные данные')
        now = datetime.now(timezone.utc)
        current = now - timedelta(days=days)
        iteration = 0
        while current <= now:
            data = self.pipeline.generate_sample_data(200, seed=1000 + iteration)
            X, y = self.pipeline.preprocess_data(data)
            accuracy = float(accuracy_score(y, self.pipeline.model.predict(X)))
            drift = self.calculate_feature_drift(data)
            alerts = []
            if accuracy < self.alert_threshold:
                alerts.append('Низкая точность')
            if drift > self.drift_threshold:
                alerts.append('Высокий дрифт')
            self.monitoring_data.append(dict(timestamp=current.isoformat(), data_size=len(data),
                accuracy=accuracy, churn_rate=float(data.churn.mean()), feature_drift=drift, alerts=alerts))
            current += timedelta(hours=interval_hours)
            iteration += 1
        return self.monitoring_data

    def create_evidently_report(self, current_data, path='evidently_drift_report.html'):
        if self.reference_data is None:
            raise ValueError('Нужны эталонные данные')
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=self.reference_data[FEATURES], current_data=current_data[FEATURES])
        report.save_html(str(path))

    def create_monitoring_dashboard(self, path='ml_monitoring_dashboard.png'):
        if not self.monitoring_data:
            raise ValueError('Нет данных мониторинга')
        df = pd.DataFrame(self.monitoring_data)
        dates = pd.to_datetime(df.timestamp)
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes[0, 0].plot(dates, df.accuracy, marker='o')
        axes[0, 0].axhline(self.alert_threshold, color='red', linestyle='--')
        axes[0, 0].set_title('Accuracy')
        axes[0, 1].plot(dates, df.feature_drift, marker='o')
        axes[0, 1].axhline(self.drift_threshold, color='red', linestyle='--')
        axes[0, 1].set_title('Средняя статистика KS')
        axes[1, 0].plot(dates, df.churn_rate, marker='o')
        axes[1, 0].set_title('Доля оттока')
        axes[1, 1].bar(dates, df.alerts.map(len), width=.1)
        axes[1, 1].set_title('Число алертов')
        for ax in axes.flat:
            ax.tick_params(axis='x', labelrotation=25)
            ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)

    def generate_monitoring_report(self, path='ml_monitoring_report.json'):
        if not self.monitoring_data:
            raise ValueError('Нет данных мониторинга')
        df = pd.DataFrame(self.monitoring_data)
        avg = float(df.accuracy.mean())
        drift = float(df.feature_drift.max())
        alert_fraction = float(df.alerts.map(bool).mean())
        report = {'timestamp': datetime.now(timezone.utc).isoformat(), 'monitoring_period': len(df),
                  'average_accuracy': avg, 'max_feature_drift': drift,
                  'total_alerts': int(df.alerts.map(len).sum()),
                  'stability_score': max(0.0, avg-min(drift*2, .3)-min(alert_fraction, .3)),
                  'monitoring_data': self.monitoring_data}
        with open(path, 'w', encoding='utf-8') as file:
            json.dump(report, file, ensure_ascii=False, indent=2)
        return report


if __name__ == '__main__':
    pipeline = MLPipeline()
    if not pipeline.load_model():
        raise SystemExit('Сначала обучите модель: python ml_pipeline.py')
    reference = pipeline.generate_sample_data(500, seed=42)
    monitor = MLMonitoring(pipeline, reference)
    monitor.collect_monitoring_data()
    monitor.create_monitoring_dashboard()
    monitor.generate_monitoring_report()
    monitor.create_evidently_report(pipeline.generate_sample_data(200, seed=2024))
