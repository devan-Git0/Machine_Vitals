"""
Configuration settings for Predictive Maintenance System
"""
import os
from datetime import timedelta

# Database
DATABASE_PATH = "data/maintenance.db"
DATA_DIR = "data"

# ML Model Settings
MODEL_PATH = "models/trained_model.pkl"
MODEL_UPDATE_FREQUENCY = 30  # days
PREDICTION_THRESHOLD = 0.6  # confidence threshold for predictions

# Feature Engineering
SENSOR_FEATURES = [
    'temperature_c',
    'vibration_hz',
    'pressure_psi',
    'operating_hours',
    'humidity_percent'
]

FEATURE_WINDOW = 24  # hours for rolling features

# Alert Settings
FAILURE_PROBABILITY_WARNING = 0.4  # 40%
FAILURE_PROBABILITY_CRITICAL = 0.7  # 70%
ANOMALY_DETECTION_THRESHOLD = 0.95  # percentile for anomalies

# RAG Settings
RAG_KNOWLEDGE_BASE_PATH = "docs/maintenance_guidelines.txt"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Small, fast embedding model
VECTOR_DB_PATH = "models/embeddings/faiss_index"
TOP_K_DOCUMENTS = 3  # Number of docs to retrieve

# API Settings
API_HOST = "0.0.0.0"
API_PORT = 5000
DEBUG_MODE = True

# Streamlit Settings
STREAMLIT_THEME = "dark"
DASHBOARD_REFRESH_RATE = 5  # seconds
MAX_HISTORICAL_DAYS = 30

# Data Settings
SYNTHETIC_DATA_ROWS = 5000
BATCH_SIZE = 32
ANOMALY_DETECTION_METHOD = "isolation_forest"  # or "zscore"

# Logging
LOG_PATH = "logs/app.log"
LOG_LEVEL = "INFO"

# Local LLM Settings (Optional)
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "mistral"  # or "neural-chat", "orca-mini"
USE_LOCAL_LLM = False  # Set to True if running Ollama locally

# ML Hyperparameters
RF_N_ESTIMATORS = 100
RF_MAX_DEPTH = 15
RF_MIN_SAMPLES_SPLIT = 5
RANDOM_STATE = 42

# File Paths
SAMPLE_DATA_PATH = "data/sample_sensor_data.csv"
PROCESSED_DATA_PATH = "data/processed_sensor_data.csv"

print("✓ Configuration loaded successfully")
