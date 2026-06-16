"""
Database Module for Predictive Maintenance System
Handles all SQLite database operations
"""

import sqlite3
import pandas as pd
from datetime import datetime, timedelta
import os
from config import DATABASE_PATH, DATA_DIR

class MaintenanceDatabase:
    """SQLite database manager for maintenance system"""
    
    def __init__(self, db_path=DATABASE_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else ".", exist_ok=True)
        self.init_database()
    
    def get_connection(self):
        """Get database connection"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def init_database(self):
        """Initialize database tables"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Sensor data table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS sensor_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME NOT NULL,
                machine_id TEXT NOT NULL,
                temperature_c REAL,
                vibration_hz REAL,
                pressure_psi REAL,
                operating_hours REAL,
                humidity_percent REAL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Predictions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME NOT NULL,
                machine_id TEXT NOT NULL,
                failure_probability REAL,
                time_to_failure_hours INTEGER,
                confidence REAL,
                status TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Alerts table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME NOT NULL,
                machine_id TEXT NOT NULL,
                alert_type TEXT,
                severity TEXT,
                message TEXT,
                status TEXT DEFAULT 'OPEN',
                resolved_at DATETIME,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Maintenance history table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS maintenance_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                machine_id TEXT NOT NULL,
                maintenance_type TEXT,
                description TEXT,
                performed_date DATETIME NOT NULL,
                next_scheduled_date DATETIME,
                technician TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create indexes for faster queries
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_sensor_timestamp ON sensor_data(timestamp)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_sensor_machine ON sensor_data(machine_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_pred_machine ON predictions(machine_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_alert_machine ON alerts(machine_id)')
        
        conn.commit()
        conn.close()
        print("✓ Database initialized successfully")
    
    def insert_sensor_data(self, data_df):
        """Insert sensor data from DataFrame"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        for _, row in data_df.iterrows():
            cursor.execute('''
                INSERT INTO sensor_data 
                (timestamp, machine_id, temperature_c, vibration_hz, pressure_psi, 
                 operating_hours, humidity_percent)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                row['timestamp'],
                row['machine_id'],
                row['temperature_c'],
                row['vibration_hz'],
                row['pressure_psi'],
                row['operating_hours'],
                row['humidity_percent']
            ))
        
        conn.commit()
        conn.close()
        print(f"✓ Inserted {len(data_df)} sensor records")
    
    def insert_prediction(self, machine_id, failure_prob, ttf_hours, confidence):
        """Insert prediction record"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        status = 'CRITICAL' if failure_prob > 0.7 else 'WARNING' if failure_prob > 0.4 else 'NORMAL'
        
        cursor.execute('''
            INSERT INTO predictions 
            (timestamp, machine_id, failure_probability, time_to_failure_hours, confidence, status)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            datetime.now(),
            machine_id,
            failure_prob,
            ttf_hours,
            confidence,
            status
        ))
        
        conn.commit()
        conn.close()
    
    def insert_alert(self, machine_id, alert_type, message, severity='WARNING'):
        """Insert alert record"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO alerts 
            (timestamp, machine_id, alert_type, severity, message, status)
            VALUES (?, ?, ?, ?, ?, 'OPEN')
        ''', (
            datetime.now(),
            machine_id,
            alert_type,
            severity,
            message
        ))
        
        conn.commit()
        conn.close()
    
    def get_latest_sensor_data(self, machine_id, hours=24):
        """Get latest sensor data for a machine"""
        conn = self.get_connection()
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        df = pd.read_sql_query('''
            SELECT * FROM sensor_data 
            WHERE machine_id = ? AND timestamp > ?
            ORDER BY timestamp DESC
            LIMIT 1000
        ''', conn, params=(machine_id, cutoff_time))
        
        conn.close()
        return df
    
    def get_all_machines(self):
        """Get list of all machines"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT DISTINCT machine_id FROM sensor_data ORDER BY machine_id')
        machines = [row[0] for row in cursor.fetchall()]
        
        conn.close()
        return machines
    
    def get_recent_predictions(self, machine_id, limit=10):
        """Get recent predictions for a machine"""
        conn = self.get_connection()
        
        df = pd.read_sql_query('''
            SELECT * FROM predictions 
            WHERE machine_id = ?
            ORDER BY timestamp DESC
            LIMIT ?
        ''', conn, params=(machine_id, limit))
        
        conn.close()
        return df
    
    def get_open_alerts(self):
        """Get all open alerts"""
        conn = self.get_connection()
        
        df = pd.read_sql_query('''
            SELECT * FROM alerts 
            WHERE status = 'OPEN'
            ORDER BY timestamp DESC
        ''', conn)
        
        conn.close()
        return df
    
    def close_alert(self, alert_id):
        """Mark alert as resolved"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE alerts 
            SET status = 'RESOLVED', resolved_at = ?
            WHERE id = ?
        ''', (datetime.now(), alert_id))
        
        conn.commit()
        conn.close()
    
    def get_machine_statistics(self, machine_id, hours=168):
        """Get statistics for a machine"""
        conn = self.get_connection()
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        stats = pd.read_sql_query('''
            SELECT 
                COUNT(*) as total_readings,
                AVG(temperature_c) as avg_temp,
                MAX(temperature_c) as max_temp,
                AVG(vibration_hz) as avg_vibration,
                MAX(vibration_hz) as max_vibration,
                AVG(pressure_psi) as avg_pressure,
                MAX(pressure_psi) as max_pressure
            FROM sensor_data 
            WHERE machine_id = ? AND timestamp > ?
        ''', conn, params=(machine_id, cutoff_time))
        
        conn.close()
        return stats.to_dict('records')[0]
    
    def clear_old_data(self, days=90):
        """Delete sensor data older than specified days"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cutoff_time = datetime.now() - timedelta(days=days)
        cursor.execute('DELETE FROM sensor_data WHERE timestamp < ?', (cutoff_time,))
        
        deleted = cursor.rowcount
        conn.commit()
        conn.close()
        
        print(f"✓ Deleted {deleted} old sensor records")


def main():
    """Initialize and test database"""
    db = MaintenanceDatabase()
    
    # Test data
    test_data = pd.DataFrame({
        'timestamp': [datetime.now() - timedelta(minutes=i) for i in range(5)],
        'machine_id': ['PUMP_001'] * 5,
        'temperature_c': [65.0, 65.2, 65.1, 65.3, 65.2],
        'vibration_hz': [2.5, 2.6, 2.5, 2.7, 2.5],
        'pressure_psi': [45.0, 45.2, 45.1, 45.3, 45.2],
        'operating_hours': [1000.0, 1000.1, 1000.2, 1000.3, 1000.4],
        'humidity_percent': [50.0, 50.1, 50.2, 50.1, 50.0]
    })
    
    # Convert timestamp to string format for SQLite
    test_data['timestamp'] = test_data['timestamp'].astype(str)
    
    db.insert_sensor_data(test_data)
    print("\n✓ Database test successful!")

if __name__ == "__main__":
    main()
