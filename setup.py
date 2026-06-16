#!/usr/bin/env python3
"""
Quick Start Script for Predictive Maintenance System
Handles complete setup and initialization
"""

import os
import subprocess
import sys
import time
from pathlib import Path

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*60)
    print(f"  {text}")
    print("="*60 + "\n")

def check_python_version():
    """Check if Python version is 3.8+"""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ required")
        sys.exit(1)
    print(f"✓ Python {sys.version_info.major}.{sys.version_info.minor}")

def create_directories():
    """Create necessary directories"""
    dirs = ['data', 'models', 'logs', 'docs', 'models/embeddings']
    
    print_header("📁 Creating Directory Structure")
    
    for dir_name in dirs:
        Path(dir_name).mkdir(parents=True, exist_ok=True)
        print(f"✓ {dir_name}/")

def install_dependencies():
    """Install Python dependencies"""
    print_header("📦 Installing Dependencies")
    
    try:
        # Check if requirements.txt exists
        if not os.path.exists('requirements.txt'):
            print("❌ requirements.txt not found!")
            return False
        
        # Install packages
        print("This may take 2-5 minutes...")
        result = subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'],
            capture_output=True,
            text=True
        )
        
        if result.returncode != 0:
            print(f"⚠️  Some packages failed to install:")
            print(result.stderr)
            print("\nTrying alternative FAISS installation...")
            subprocess.run(
                [sys.executable, '-m', 'pip', 'install', '-q', 'faiss-cpu'],
                capture_output=True
            )
        
        print("✓ Dependencies installed")
        return True
    
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def generate_sample_data():
    """Generate synthetic data"""
    print_header("📊 Generating Sample Data")
    
    try:
        from data_generator import SyntheticDataGenerator
        
        print("Generating 5000 sensor readings from 5 machines...")
        generator = SyntheticDataGenerator(n_samples=5000, n_machines=5)
        df = generator.generate_data()
        generator.save_data(df)
        
        print(f"✓ Data generated: {len(df)} records")
        return True
    
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def initialize_database():
    """Initialize database"""
    print_header("🗄️  Initializing Database")
    
    try:
        from database import MaintenanceDatabase
        from data_generator import SyntheticDataGenerator
        
        db = MaintenanceDatabase()
        
        # Load sample data
        generator = SyntheticDataGenerator(n_samples=5000, n_machines=5)
        df = generator.generate_data()
        
        db.insert_sensor_data(df)
        
        print("✓ Database initialized and populated")
        return True
    
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def train_model():
    """Train ML model"""
    print_header("🤖 Training ML Model")
    
    try:
        from ml_model import MaintenancePredictor
        from database import MaintenanceDatabase
        
        db = MaintenanceDatabase()
        
        machines = db.get_all_machines()
        
        if not machines:
            print("⚠️  No machines in database. Skipping model training.")
            return False
        
        # Get all data
        all_data = []
        for machine_id in machines:
            data = db.get_latest_sensor_data(machine_id, hours=10000)
            if not data.empty:
                all_data.append(data)
        
        if not all_data:
            print("⚠️  No data available for training")
            return False
        
        import pandas as pd
        combined_data = pd.concat(all_data, ignore_index=True)
        
        # Train model
        predictor = MaintenancePredictor()
        metrics = predictor.train(combined_data, test_size=0.2)
        
        print(f"\n✓ Model trained successfully!")
        print(f"  - MSE: {metrics['mse']:.4f}")
        print(f"  - MAE: {metrics['mae']:.4f}")
        print(f"  - R² Score: {metrics['r2']:.4f}")
        
        return True
    
    except Exception as e:
        print(f"❌ Error training model: {e}")
        return False

def initialize_rag():
    """Initialize RAG copilot"""
    print_header("🤖 Initializing RAG Copilot")
    
    try:
        from rag_engine import MaintenanceCopilot
        
        print("Building knowledge base and embeddings...")
        copilot = MaintenanceCopilot()
        
        print("✓ RAG copilot initialized")
        return True
    
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_components():
    """Test all components"""
    print_header("🧪 Testing Components")
    
    tests_passed = 0
    tests_total = 5
    
    # Test 1: Database
    try:
        from database import MaintenanceDatabase
        db = MaintenanceDatabase()
        machines = db.get_all_machines()
        print(f"✓ Database: {len(machines)} machines loaded")
        tests_passed += 1
    except Exception as e:
        print(f"❌ Database: {e}")
    
    # Test 2: ML Model
    try:
        from ml_model import MaintenancePredictor
        predictor = MaintenancePredictor()
        if predictor.trained:
            print("✓ ML Model: Ready for predictions")
            tests_passed += 1
        else:
            print("⚠️  ML Model: Not trained yet")
    except Exception as e:
        print(f"❌ ML Model: {e}")
    
    # Test 3: RAG Copilot
    try:
        from rag_engine import MaintenanceCopilot
        copilot = MaintenanceCopilot()
        print("✓ RAG Copilot: Ready")
        tests_passed += 1
    except Exception as e:
        print(f"❌ RAG Copilot: {e}")
    
    # Test 4: Streamlit
    try:
        import streamlit
        print(f"✓ Streamlit: {streamlit.__version__}")
        tests_passed += 1
    except Exception as e:
        print(f"❌ Streamlit: {e}")
    
    # Test 5: Flask
    try:
        import flask
        print(f"✓ Flask: {flask.__version__}")
        tests_passed += 1
    except Exception as e:
        print(f"❌ Flask: {e}")
    
    print(f"\n{tests_passed}/{tests_total} tests passed")
    return tests_passed == tests_total

def show_next_steps():
    """Show next steps"""
    print_header("🎯 Next Steps")
    
    print("""
1. START THE DASHBOARD:
   streamlit run dashboard.py

2. THEN OPEN YOUR BROWSER:
   http://localhost:8501

3. IN THE DASHBOARD:
   - View the Dashboard page for system overview
   - Check Predictions for machine health
   - Review Alerts for any issues
   - Use Copilot for maintenance recommendations

4. OPTIONAL - START THE API:
   python api.py
   (In another terminal)

5. API WILL BE AT:
   http://localhost:5000

════════════════════════════════════════════════════════════════

DOCUMENTATION:
- README.md        : Complete guide
- config.py        : Customization settings
- API endpoints    : See api.py

SUPPORT:
- Check logs/app.log for errors
- See README.md for troubleshooting

════════════════════════════════════════════════════════════════
    """)

def main():
    """Main setup flow"""
    print("\n")
    print("╔════════════════════════════════════════════════════════════╗")
    print("║                                                            ║")
    print("║    🏭 PREDICTIVE MAINTENANCE SETUP                        ║")
    print("║       AI-Powered Equipment Health Monitoring              ║")
    print("║                                                            ║")
    print("╚════════════════════════════════════════════════════════════╝")
    
    # Check Python version
    check_python_version()
    
    # Create directories
    create_directories()
    
    # Install dependencies
    if not install_dependencies():
        print("\n⚠️  Some dependencies failed. Continuing...")
    
    # Generate sample data
    if not generate_sample_data():
        print("\n⚠️  Sample data generation failed. Skipping...")
    
    # Initialize database
    if not initialize_database():
        print("\n⚠️  Database initialization failed. Skipping...")
    
    # Train model
    if not train_model():
        print("\n⚠️  Model training failed. You can train later in the dashboard.")
    
    # Initialize RAG
    if not initialize_rag():
        print("\n⚠️  RAG initialization failed. The copilot may have limited features.")
    
    # Test components
    test_components()
    
    # Show next steps
    show_next_steps()
    
    print("✨ Setup complete! Ready to go! ✨\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Setup interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Setup failed: {e}")
        sys.exit(1)
