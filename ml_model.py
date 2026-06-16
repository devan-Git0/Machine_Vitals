"""
ML Model Module for Predictive Maintenance
Handles model training, prediction, and anomaly detection
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import os
from datetime import datetime, timedelta
from config import (
    MODEL_PATH, SENSOR_FEATURES, RF_N_ESTIMATORS, 
    RF_MAX_DEPTH, RANDOM_STATE, ANOMALY_DETECTION_THRESHOLD
)

class MaintenancePredictor:
    """ML model for predicting equipment failures"""
    
    def __init__(self, model_path=MODEL_PATH):
        self.model_path = model_path
        self.model = None
        self.scaler = StandardScaler()
        self.anomaly_detector = IsolationForest(
            contamination=0.05,
            random_state=RANDOM_STATE
        )
        self.feature_names = SENSOR_FEATURES
        self.trained = False
        
        # Try to load existing model
        if os.path.exists(model_path):
            self.load_model()
    
    def engineer_features(self, df):
        """Create additional features from raw sensor data"""
        df = df.copy()
        
        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        
        # Sort by machine and timestamp
        df = df.sort_values(['machine_id', 'timestamp']).reset_index(drop=True)
        
        # Simple rolling statistics
        for col in ['temperature_c', 'vibration_hz', 'pressure_psi']:
            if col in df.columns:
                df[f'{col}_diff'] = df.groupby('machine_id')[col].diff().fillna(0)
        
        # Fill NaN values
        df = df.fillna(0)
        
        return df
    
    def prepare_data(self, df):
        """Prepare data for training/prediction"""
        df = self.engineer_features(df)
        
        # Select features
        feature_cols = [col for col in self.feature_names if col in df.columns]
        
        # Handle missing columns
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = 0
        
        X = df[self.feature_names].values
        return X, df
    
    def train(self, df, test_size=0.2):
        """Train the ML model"""
        print("🤖 Training model...")
        
        if 'failure_probability' not in df.columns:
            print("⚠️  No failure labels found. Creating synthetic labels...")
            df['failure_probability'] = np.random.uniform(0.01, 0.99, len(df))
        
        X, df_prepared = self.prepare_data(df)
        y = df_prepared['failure_probability'].values
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=RANDOM_STATE
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Random Forest model
        self.model = RandomForestRegressor(
            n_estimators=RF_N_ESTIMATORS,
            max_depth=RF_MAX_DEPTH,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"✓ Model trained successfully")
        print(f"  - MSE: {mse:.4f}")
        print(f"  - MAE: {mae:.4f}")
        print(f"  - R² Score: {r2:.4f}")
        
        # Train anomaly detector
        self.anomaly_detector.fit(X_train_scaled)
        
        self.trained = True
        self.save_model()
        
        return {
            'mse': mse,
            'mae': mae,
            'r2': r2,
            'samples': len(X_train)
        }
    
    def predict(self, df):
        """Make predictions on new data"""
        if not self.trained:
            raise ValueError("Model not trained. Train model first.")
        
        X, df_prepared = self.prepare_data(df)
        X_scaled = self.scaler.transform(X)
        
        # Predict failure probability
        failure_prob = self.model.predict(X_scaled)
        
        # Detect anomalies
        anomaly_scores = self.anomaly_detector.decision_function(X_scaled)
        anomaly_predictions = self.anomaly_detector.predict(X_scaled)  # -1 for anomalies
        
        # Estimate time to failure
        ttf_hours = []
        for prob in failure_prob:
            if prob < 0.3:
                ttf = 7 * 24  # 7 days
            elif prob < 0.6:
                ttf = 3 * 24  # 3 days
            elif prob < 0.8:
                ttf = 24  # 1 day
            else:
                ttf = 6  # 6 hours
            ttf_hours.append(ttf)
        
        results = pd.DataFrame({
            'timestamp': df_prepared['timestamp'],
            'machine_id': df_prepared['machine_id'],
            'failure_probability': failure_prob,
            'time_to_failure_hours': ttf_hours,
            'anomaly_score': anomaly_scores,
            'is_anomaly': anomaly_predictions == -1,
            'confidence': np.abs(anomaly_scores)  # Higher confidence for stronger anomalies
        })
        
        return results
    
    def predict_single(self, sensor_reading):
        """Predict for a single sensor reading"""
        df = pd.DataFrame([sensor_reading])
        results = self.predict(df)
        return results.iloc[0].to_dict()
    
    def get_feature_importance(self):
        """Get feature importance scores"""
        if not self.trained or self.model is None:
            return {}
        
        importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance.to_dict('records')
    
    def save_model(self):
        """Save trained model to disk"""
        os.makedirs(os.path.dirname(self.model_path) if os.path.dirname(self.model_path) else ".", exist_ok=True)
        
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'anomaly_detector': self.anomaly_detector,
            'feature_names': self.feature_names,
            'trained_at': datetime.now()
        }, self.model_path)
        
        print(f"✓ Model saved to {self.model_path}")
    
    def load_model(self):
        """Load trained model from disk"""
        if not os.path.exists(self.model_path):
            print("⚠️  Model file not found")
            return False
        
        checkpoint = joblib.load(self.model_path)
        self.model = checkpoint['model']
        self.scaler = checkpoint['scaler']
        self.anomaly_detector = checkpoint['anomaly_detector']
        self.feature_names = checkpoint['feature_names']
        self.trained = True
        
        print(f"✓ Model loaded from {self.model_path}")
        return True


class AnomalyDetector:
    """Standalone anomaly detection using statistical methods"""
    
    @staticmethod
    def detect_anomalies(df, features=SENSOR_FEATURES, threshold=3):
        """
        Detect anomalies using Z-score method
        threshold: Z-score threshold (default 3 sigma)
        """
        from scipy import stats
        
        anomalies = pd.DataFrame()
        
        for feature in features:
            if feature in df.columns:
                z_scores = np.abs(stats.zscore(df[feature].dropna()))
                anomaly_mask = z_scores > threshold
                
                if anomaly_mask.any():
                    anomalies[f"{feature}_anomaly"] = anomaly_mask.values
        
        # Row is anomaly if ANY feature is anomalous
        if len(anomalies) > 0:
            df['is_anomaly'] = anomalies.any(axis=1)
        else:
            df['is_anomaly'] = False
        
        return df


def main():
    """Test model training and prediction"""
    from data_generator import SyntheticDataGenerator
    
    # Generate test data
    print("📊 Generating test data...")
    generator = SyntheticDataGenerator(n_samples=5000, n_machines=3)
    df = generator.generate_data()
    
    # Train model
    predictor = MaintenancePredictor()
    predictor.train(df, test_size=0.2)
    
    # Make predictions
    print("\n🔮 Making predictions...")
    recent_data = df.tail(100)
    predictions = predictor.predict(recent_data)
    
    print("\n📈 Prediction Results:")
    print(predictions[['machine_id', 'failure_probability', 'time_to_failure_hours', 'is_anomaly']].head(10))
    
    print("\n⭐ Feature Importance:")
    importance = predictor.get_feature_importance()
    for item in importance[:5]:
        print(f"  - {item['feature']}: {item['importance']:.4f}")


if __name__ == "__main__":
    main()
