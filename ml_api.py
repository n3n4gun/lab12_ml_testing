from datetime import datetime, timezone

from flask import Flask, jsonify, request
from werkzeug.exceptions import BadRequest

from ml_pipeline import MLPipeline


def create_app(pipeline=None, model_path='model'):
    app = Flask(__name__)
    if pipeline is None:
        pipeline = MLPipeline()
        pipeline.load_model(model_path)
    app.config['ML_PIPELINE'] = pipeline

    @app.get('/health')
    def health():
        ready = pipeline.model is not None
        return jsonify(status='healthy' if ready else 'unavailable', model_loaded=ready,
                       timestamp=datetime.now(timezone.utc).isoformat()), 200 if ready else 503

    def infer(batch=False):
        if pipeline.model is None:
            return jsonify(error='Model not loaded'), 503
        try:
            data = request.get_json()
        except BadRequest:
            return jsonify(error='Invalid JSON'), 400
        if batch:
            if not isinstance(data, dict) or not isinstance(data.get('customers'), list) or not data['customers']:
                return jsonify(error='customers must be a non-empty list'), 400
            data = data['customers']
        elif not isinstance(data, dict) or not data:
            return jsonify(error='Expected a customer object'), 400
        try:
            predictions = pipeline.predict(data)
        except (ValueError, TypeError) as exc:
            return jsonify(error=str(exc)), 400
        return jsonify(predictions=predictions, total_customers=len(predictions),
                       timestamp=datetime.now(timezone.utc).isoformat(), model_version='1.0')

    app.add_url_rule('/predict', 'predict', lambda: infer(), methods=['POST'])
    app.add_url_rule('/batch_predict', 'batch_predict', lambda: infer(True), methods=['POST'])

    @app.get('/model_info')
    def model_info():
        if pipeline.model is None:
            return jsonify(error='Model not loaded'), 503
        return jsonify(feature_columns=pipeline.feature_columns, target_column=pipeline.target_column,
                       model_type=type(pipeline.model.named_steps['classifier']).__name__, metrics=pipeline.metrics)

    return app


if __name__ == '__main__':
    create_app().run(host='127.0.0.1', port=5000, debug=False)
