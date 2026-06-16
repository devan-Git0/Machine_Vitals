"""
Synthetic Data Generator for Predictive Maintenance System
Generates realistic sensor data patterns for training and testing
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
from config import SAMPLE_DATA_PATH, DATA_DIR

class SyntheticDataGenerator:
    """Generate realistic industrial sensor data with failure patterns"""
    
    def __init__(self, n_samples=5000, n_machines=5):
        self.n_samples = n_samples
        self.n_machines = n_machines
        self.machines = [f"PUMP_{i+1:03d}" for i in range(n_machines)]
        self.random_state = 42
        np.random.seed(self.random_state)
        
    def generate_data(self):
        """Generate complete synthetic dataset"""
        print(f"🔧 Generating {self.n_samples} sensor readings for {self.n_machines} machines...")
        
        data = []
        base_time = datetime(2024, 1, 1)
        
        for machine_id in self.machines:
            failure_point = np.random.randint(
                self.n_samples // self.n_machines - 500,
                self.n_samples // self.n_machines
            )
            
            for i in range(self.n_samples // self.n_machines):
                timestamp = base_time + timedelta(minutes=5*i)
                
                if i < failure_point:
                    temp = np.random.normal(65, 3)
                    vibration = np.random.normal(2.5, 0.3)
                    pressure = np.random.normal(45, 2)
                    humidity = np.random.normal(50, 5)
                    failure_prob = 0.05 + 0.001 * i
                
                elif i < failure_point + 200:
                    degradation_factor = (i - failure_point) / 200
                    temp = np.random.normal(75 + 15*degradation_factor, 4)
                    vibration = np.random.normal(3.5 + 1.5*degradation_factor, 0.5)
                    pressure = np.random.normal(50 + 10*degradation_factor, 3)
                    humidity = np.random.normal(60 + 20*degradation_factor, 8)
                    failure_prob = 0.3 + 0.5*degradation_factor
                
                else:
                    temp = np.random.normal(95, 8)
                    vibration = np.random.normal(6, 1)
                    pressure = np.random.normal(65, 5)
                    humidity = np.random.normal(85, 10)
                    failure_prob = 0.95
                
                temp = np.clip(temp, 20, 120)
                vibration = np.clip(vibration, 0.5, 10)
                pressure = np.clip(pressure, 20, 80)
                humidity = np.clip(humidity, 20, 95)
                failure_prob = np.clip(failure_prob, 0.01, 0.99)
                
                data.append({
                    'timestamp': timestamp,
                    'machine_id': machine_id,
                    'temperature_c': round(temp, 2),
                    'vibration_hz': round(vibration, 2),
                    'pressure_psi': round(pressure, 2),
                    'operating_hours': i * 5 / 60,
                    'humidity_percent': round(humidity, 2),
                    'failure_probability': round(failure_prob, 3)
                })
        
        df = pd.DataFrame(data)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        return df.sort_values('timestamp').reset_index(drop=True)
    
    def save_data(self, df, filepath=SAMPLE_DATA_PATH):
        """Save generated data to CSV"""
        os.makedirs(DATA_DIR, exist_ok=True)
        
        df_copy = df.copy()
        df_copy['timestamp'] = df_copy['timestamp'].astype(str)
        
        df_copy.to_csv(filepath, index=False)
        print(f"✓ Data saved to {filepath}")
        print(f"  - Total rows: {len(df_copy)}")
        print(f"  - Machines: {df_copy['machine_id'].nunique()}")
        return filepath


def main():
    """Generate and save sample data"""
    generator = SyntheticDataGenerator(n_samples=5000, n_machines=5)
    df = generator.generate_data()
    
    df['timestamp'] = df['timestamp'].astype(str)
    
    generator.save_data(df)
    
    print("\n📊 Sample Data (first 10 rows):")
    print(df.head(10).to_string(index=False))
    print("\n📊 Data Statistics:")
    print(df.describe().round(2))
    
    return df


if __name__ == "__main__":
    main()