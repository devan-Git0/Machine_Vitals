"""
Flask API Backend for Predictive Maintenance System
Provides REST endpoints for predictions, alerts, and maintenance data
"""

from flask import Flask, request, jsonify
from datetime import datetime, timedelta
import pandas as pd
import logging
from config import API_HOST, API_PORT, DEBUG_MODE, LOG_PATH
from database import MaintenanceDatabase
from ml_model import MaintenancePredictor
from rag_engine import MaintenanceCopilot
import os

# Setup logging
os.makedirs(os.path.dirname(LOG_PATH) if os.path.dirname(LOG_PATH) else ".", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Initialize components
app = Flask(__name__)
db = MaintenanceDatabase()
predictor = MaintenancePredictor()
copilot = MaintenanceCopilot()


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'model_trained': predictor.trained,
        'database': 'connected'
    })


@app.route('/api/machines', methods=['GET'])
def get_machines():
    """Get list of all machines"""
    try:
        machines = db.get_all_machines()
        return jsonify({
            'status': 'success',
            'machines': machines,
            'count': len(machines)
        })
    except Exception as e:
        logger.error(f"Error fetching machines: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/machine/<machine_id>/latest', methods=['GET'])
def get_machine_latest(machine_id):
    """Get latest sensor data for a machine"""
    try:
        hours = request.args.get('hours', 24, type=int)
        data = db.get_latest_sensor_data(machine_id, hours=hours)
        
        if data.empty:
            return jsonify({'status': 'error', 'message': 'No data found'}), 404
        
        return jsonify({
            'status': 'success',
            'machine_id': machine_id,
            'data': data.tail(1).to_dict('records')[0],
            'records_count': len(data)
        })
    except Exception as e:
        logger.error(f"Error fetching machine data: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/machine/<machine_id>/predict', methods=['GET'])
def predict_machine(machine_id):
    """Get prediction for a machine"""
    try:
        # Get latest sensor data
        data = db.get_latest_sensor_data(machine_id, hours=1)
        
        if data.empty:
            return jsonify({'status': 'error', 'message': 'No recent data'}), 404
        
        if not predictor.trained:
            return jsonify({'status': 'error', 'message': 'Model not trained'}), 400
        
        # Make prediction
        predictions = predictor.predict(data)
        latest_pred = predictions.iloc[-1]
        
        # Store prediction in database
        db.insert_prediction(
            machine_id=machine_id,
            failure_prob=float(latest_pred['failure_probability']),
            ttf_hours=int(latest_pred['time_to_failure_hours']),
            confidence=float(latest_pred['confidence'])
        )
        
        # Check if alert needed
        if latest_pred['failure_probability'] > 0.4:
            db.insert_alert(
                machine_id=machine_id,
                alert_type='FAILURE_PREDICTION',
                message=f"Failure probability: {latest_pred['failure_probability']:.1%}",
                severity='CRITICAL' if latest_pred['failure_probability'] > 0.7 else 'WARNING'
            )
        
        return jsonify({
            'status': 'success',
            'machine_id': machine_id,
            'failure_probability': float(latest_pred['failure_probability']),
            'time_to_failure_hours': int(latest_pred['time_to_failure_hours']),
            'confidence': float(latest_pred['confidence']),
            'is_anomaly': bool(latest_pred['is_anomaly']),
            'timestamp': str(latest_pred['timestamp'])
        })
    except Exception as e:
        logger.error(f"Error making prediction: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/machine/<machine_id>/statistics', methods=['GET'])
def get_machine_stats(machine_id):
    """Get machine statistics"""
    try:
        hours = request.args.get('hours', 168, type=int)
        stats = db.get_machine_statistics(machine_id, hours=hours)
        
        return jsonify({
            'status': 'success',
            'machine_id': machine_id,
            'period_hours': hours,
            'statistics': stats
        })
    except Exception as e:
        logger.error(f"Error fetching statistics: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/machine/<machine_id>/copilot', methods=['POST'])
def get_copilot_recommendation(machine_id):
    """Get AI copilot recommendation"""
    try:
        data = request.get_json()
        failure_prob = data.get('failure_probability', 0.5)
        sensor_data = data.get('sensor_data')
        anomalies = data.get('anomalies', [])
        
        recommendation = copilot.get_recommendation(
            machine_id=machine_id,
            failure_probability=failure_prob,
            sensor_data=sensor_data,
            anomalies=anomalies
        )
        
        return jsonify({
            'status': 'success',
            'recommendation': recommendation
        })
    except Exception as e:
        logger.error(f"Error getting copilot recommendation: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/alerts', methods=['GET'])
def get_alerts():
    """Get open alerts"""
    try:
        alerts = db.get_open_alerts()
        
        return jsonify({
            'status': 'success',
            'alerts': alerts.to_dict('records'),
            'count': len(alerts)
        })
    except Exception as e:
        logger.error(f"Error fetching alerts: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/alerts/<alert_id>/resolve', methods=['POST'])
def resolve_alert(alert_id):
    """Mark alert as resolved"""
    try:
        db.close_alert(int(alert_id))
        return jsonify({'status': 'success', 'message': 'Alert resolved'})
    except Exception as e:
        logger.error(f"Error resolving alert: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/troubleshoot', methods=['POST'])
def troubleshoot():
    """Get troubleshooting advice"""
    try:
        data = request.get_json()
        issue = data.get('issue', '')
        
        guidance = copilot.get_troubleshooting(issue)
        
        return jsonify({
            'status': 'success',
            'troubleshooting': guidance
        })
    except Exception as e:
        logger.error(f"Error getting troubleshooting advice: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/model/status', methods=['GET'])
def model_status():
    """Get model status and training info"""
    try:
        importance = predictor.get_feature_importance()
        
        return jsonify({
            'status': 'success',
            'model_trained': predictor.trained,
            'model_path': predictor.model_path,
            'feature_importance': importance[:5],
            'features': predictor.feature_names
        })
    except Exception as e:
        logger.error(f"Error fetching model status: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/sensor-data', methods=['POST'])
def insert_sensor_data():
    """Insert new sensor data"""
    try:
        data = request.get_json()
        
        # Convert to DataFrame
        if isinstance(data, list):
            df = pd.DataFrame(data)
        else:
            df = pd.DataFrame([data])
        
        # Insert into database
        db.insert_sensor_data(df)
        
        return jsonify({
            'status': 'success',
            'message': f'Inserted {len(df)} records',
            'records': len(df)
        })
    except Exception as e:
        logger.error(f"Error inserting sensor data: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/predictions/<machine_id>', methods=['GET'])
def get_predictions(machine_id):
    """Get recent predictions for a machine"""
    try:
        limit = request.args.get('limit', 10, type=int)
        predictions = db.get_recent_predictions(machine_id, limit=limit)
        
        return jsonify({
            'status': 'success',
            'machine_id': machine_id,
            'predictions': predictions.to_dict('records'),
            'count': len(predictions)
        })
    except Exception as e:
        logger.error(f"Error fetching predictions: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({'status': 'error', 'message': 'Endpoint not found'}), 404


@app.errorhandler(500)
def server_error(error):
    """Handle 500 errors"""
    return jsonify({'status': 'error', 'message': 'Internal server error'}), 500


if __name__ == '__main__':
    logger.info(f"🚀 Starting API server on {API_HOST}:{API_PORT}")
    logger.info(f"📊 Model trained: {predictor.trained}")
    logger.info(f"📡 Database: {db.db_path}")
    
    app.run(host=API_HOST, port=API_PORT, debug=DEBUG_MODE)
