# 🏭 AI-Powered Predictive Maintenance & Maintenance Copilot

A complete machine learning system for predicting equipment failures using industrial sensor data, with a real-time dashboard and AI-powered maintenance assistant.

**Key Features:**
- ✅ ML-based failure prediction (Random Forest)
- ✅ Real-time sensor data processing
- ✅ Interactive web dashboard (Streamlit)
- ✅ RESTful API backend (Flask)
- ✅ RAG-based AI copilot for maintenance recommendations
- ✅ Anomaly detection using Isolation Forest
- ✅ Alert system with severity levels
- ✅ Completely free and open-source

---

## 📋 Table of Contents

1. [Quick Start](#quick-start)
2. [Installation](#installation)
3. [Project Structure](#project-structure)
4. [Usage Guide](#usage-guide)
5. [API Documentation](#api-documentation)
6. [System Architecture](#system-architecture)
7. [Troubleshooting](#troubleshooting)

---

## 🚀 Quick Start (5 minutes)

### Option 1: Streamlit Dashboard (Recommended for solo developers)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the dashboard
streamlit run dashboard.py

# 3. Open browser to http://localhost:8501
```

The dashboard will guide you through:
1. Generating sample data
2. Training the ML model
3. Viewing predictions
4. Monitoring alerts

### Option 2: Flask API + Dashboard

```bash
# Terminal 1: Start API server
python api.py

# Terminal 2: Start Streamlit dashboard
streamlit run dashboard.py
```

---

## 💻 Installation

### Prerequisites
- Python 3.8+
- 4GB RAM minimum (8GB recommended)
- 5GB disk space for models and data

### Step 1: Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 2: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

If you encounter issues with FAISS:
```bash
# CPU version (recommended for first installation)
pip install faiss-cpu

# GPU version (if you have CUDA)
pip install faiss-gpu
```

### Step 3: Verify Installation

```bash
python -c "import pandas, sklearn, streamlit, flask, sentence_transformers; print('✓ All packages installed!')"
```

---

## 📁 Project Structure

```
predictive-maintenance/
├── dashboard.py              # Streamlit UI
├── api.py                    # Flask REST API
├── config.py                 # Configuration settings
├── database.py               # SQLite database operations
├── ml_model.py               # ML prediction engine
├── rag_engine.py             # AI copilot (RAG)
├── data_generator.py         # Synthetic data generator
├── requirements.txt          # Python dependencies
├── data/
│   ├── maintenance.db        # SQLite database
│   ├── sample_sensor_data.csv
│   └── processed_data.csv
├── models/
│   ├── trained_model.pkl     # Saved ML model
│   └── embeddings/           # Vector embeddings for RAG
├── logs/
│   └── app.log
└── docs/
    └── maintenance_guidelines.txt
```

---

## 📖 Usage Guide

### 1️⃣ Generate Sample Data

```bash
python data_generator.py
```

Creates 5,000 sensor readings across 5 machines with realistic failure patterns.

**Output:** `data/sample_sensor_data.csv`

### 2️⃣ Train ML Model

```bash
python ml_model.py
```

Trains a Random Forest model on historical data.

**Metrics Displayed:**
- Mean Squared Error (MSE)
- Mean Absolute Error (MAE)
- R² Score

### 3️⃣ Run Dashboard

```bash
streamlit run dashboard.py
```

**Dashboard Pages:**
- 📊 **Dashboard** - System overview, machine health cards, trends
- 🔮 **Predictions** - Failure probability predictions, history
- ⚠️ **Alerts** - Open alerts with severity levels
- 🤖 **Copilot** - AI recommendations and troubleshooting
- 📈 **Analytics** - Machine statistics and comparisons

### 4️⃣ Use API (Optional)

Start API server:
```bash
python api.py
```

API runs on `http://localhost:5000`

---

## 📡 API Documentation

### Endpoints

#### Health Check
```bash
GET /health
```

#### Get All Machines
```bash
GET /api/machines
```

#### Get Machine Latest Data
```bash
GET /api/machine/<machine_id>/latest?hours=24
```

#### Get Prediction
```bash
GET /api/machine/<machine_id>/predict
```

Returns:
```json
{
  "failure_probability": 0.35,
  "time_to_failure_hours": 72,
  "is_anomaly": false,
  "confidence": 0.89
}
```

#### Get AI Recommendation
```bash
POST /api/machine/<machine_id>/copilot
Content-Type: application/json

{
  "failure_probability": 0.55,
  "sensor_data": {
    "temperature": "75°C",
    "vibration": "3.2 Hz",
    "pressure": "50 PSI"
  }
}
```

#### Get Alerts
```bash
GET /api/alerts
```

#### Troubleshooting
```bash
POST /api/troubleshoot
Content-Type: application/json

{
  "issue": "High temperature and unusual vibration"
}
```

#### Insert Sensor Data
```bash
POST /api/sensor-data
Content-Type: application/json

{
  "timestamp": "2024-01-15T10:30:00",
  "machine_id": "PUMP_001",
  "temperature_c": 65.2,
  "vibration_hz": 2.5,
  "pressure_psi": 45.8,
  "operating_hours": 1000,
  "humidity_percent": 50
}
```

---

## 🏗️ System Architecture

```
┌─────────────────┐
│  Sensor Input   │ (IoT devices / CSV)
└────────┬────────┘
         │
         ▼
┌──────────────────────┐
│  Data Generator      │ (Synthetic data for testing)
└────────┬─────────────┘
         │
         ▼
┌──────────────────────┐
│  SQLite Database     │ (Persistent storage)
└────────┬─────────────┘
         │
    ┌────┴────┬──────────┬────────────┐
    │          │          │            │
    ▼          ▼          ▼            ▼
┌──────┐  ┌──────┐  ┌──────┐  ┌──────┐
│ ML   │  │Flask │  │Copilot  │Alerts
│Model │  │ API  │  │(RAG)    │
└──┬───┘  └──┬───┘  └──┬────┘  └──┬───┘
   │         │          │          │
   └─────────┴──────────┴──────────┘
             │
             ▼
         ┌──────────────┐
         │ Streamlit    │
         │  Dashboard   │
         └──────────────┘
```

---

## 🔧 Configuration

Edit `config.py` to customize:

```python
# ML Settings
MODEL_PATH = "models/trained_model.pkl"
PREDICTION_THRESHOLD = 0.6

# Alert Settings
FAILURE_PROBABILITY_WARNING = 0.4   # 40%
FAILURE_PROBABILITY_CRITICAL = 0.7  # 70%

# RAG Settings
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Small & fast
TOP_K_DOCUMENTS = 3

# API Settings
API_HOST = "0.0.0.0"
API_PORT = 5000
```

---

## 📊 Data Format

### Sensor Data CSV

```csv
timestamp,machine_id,temperature_c,vibration_hz,pressure_psi,operating_hours,humidity_percent
2024-01-01 08:00:00,PUMP_001,65.2,2.3,45.5,1000.0,50.0
2024-01-01 08:05:00,PUMP_001,65.5,2.4,45.8,1005.0,50.1
```

### Required Columns
- `timestamp`: ISO format datetime
- `machine_id`: Equipment identifier
- `temperature_c`: Temperature in Celsius
- `vibration_hz`: Vibration frequency in Hz
- `pressure_psi`: Pressure in PSI
- `operating_hours`: Total operating hours
- `humidity_percent`: Humidity percentage

---

## 🚀 Deployment Options

### Local Development
```bash
streamlit run dashboard.py
```

### Docker
```bash
docker build -t predictive-maintenance .
docker run -p 8501:8501 predictive-maintenance
```

### Cloud (Free Tier)
- **Streamlit Cloud** - Free hosting for dashboards
- **Railway/Render** - Free tier for API
- **GitHub Pages** - For documentation

---

## 🎯 Example Workflows

### Workflow 1: Monitor Machine Health
1. Dashboard → Select machine
2. View current sensor readings
3. Check failure probability
4. Review AI recommendations if warning

### Workflow 2: Investigate Anomaly
1. Go to "Copilot" → "Troubleshooting"
2. Describe the issue
3. Get relevant maintenance guidelines
4. Follow recommended actions

### Workflow 3: Schedule Maintenance
1. View "Predictions" page
2. Check time-to-failure estimates
3. Use "Copilot" for recommendations
4. Follow maintenance guidelines

---

## ⚠️ Troubleshooting

### Issue: FAISS installation fails
```bash
# Use CPU version
pip install faiss-cpu

# Or use alternative: skip FAISS tests
pip install --no-deps faiss-cpu
```

### Issue: Streamlit connection error
```bash
# Clear Streamlit cache
streamlit cache clear

# Run with specific settings
streamlit run dashboard.py --logger.level=debug
```

### Issue: Model not training
```bash
# Generate sample data first
python data_generator.py

# Then train
python ml_model.py
```

### Issue: Database is locked
```bash
# Close all processes accessing the database
# Or delete the database file and regenerate
rm data/maintenance.db
python data_generator.py
```

### Issue: Low memory
- Close other applications
- Reduce batch size in `config.py`
- Use CPU version of FAISS
- Clear Streamlit cache: `streamlit cache clear`

---

## 📈 Performance Tips

### For Low-Resource Machines (4GB RAM)
```python
# In config.py
RF_N_ESTIMATORS = 50        # Reduce from 100
BATCH_SIZE = 16             # Reduce from 32
FEATURE_WINDOW = 12         # Reduce from 24
```

### For Faster Inference
```python
# Use model quantization
from joblib import load
model = load("models/trained_model.pkl")
# Predictions will be faster on subsequent calls
```

### For Better Accuracy
```python
# More training data
generator = SyntheticDataGenerator(n_samples=10000, n_machines=10)

# More trees in Random Forest
RF_N_ESTIMATORS = 200
```

---

## 🔐 Security Considerations

For production deployment:

1. **API Authentication**
   ```python
   from flask_httpauth import HTTPBasicAuth
   ```

2. **Database Encryption**
   ```python
   # Use SQLAlchemy with encrypted columns
   ```

3. **Input Validation**
   ```python
   from marshmallow import Schema
   ```

4. **HTTPS/TLS**
   - Use reverse proxy (Nginx)
   - Enable SSL certificates

---

## 📚 Learning Resources

- **Streamlit Docs**: https://docs.streamlit.io
- **Scikit-learn Docs**: https://scikit-learn.org
- **Sentence Transformers**: https://www.sbert.net
- **FAISS**: https://github.com/facebookresearch/faiss

---

## 🤝 Contributing

Feel free to:
- Report bugs
- Suggest features
- Improve documentation
- Add new sensors support

---

## 📄 License

MIT License - Free for personal and commercial use

---

## 💬 Support

For issues or questions:
1. Check [Troubleshooting](#troubleshooting) section
2. Review [API Documentation](#api-documentation)
3. Check logs: `cat logs/app.log`

---

## 🎓 Next Steps

1. **Customize for your equipment**
   - Add specific sensors in `config.py`
   - Update maintenance guidelines in `docs/`

2. **Integrate real data**
   - Replace sample data generator
   - Modify `data_generator.py`

3. **Deploy to cloud**
   - Use Streamlit Cloud for free hosting
   - Use Railway/Render for API

4. **Enhance AI capabilities**
   - Add local LLM (Ollama)
   - Fine-tune embeddings

---

**Happy maintaining! 🏭✨**
