"""
Streamlit Dashboard for Predictive Maintenance System
Real-time machine monitoring and AI-powered recommendations
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import sys
import os
import traceback

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from database import MaintenanceDatabase
from ml_model import MaintenancePredictor
from rag_engine import MaintenanceCopilot
from data_generator import SyntheticDataGenerator

# Configuration
st.set_page_config(
    page_title="Predictive Maintenance",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .metric-card { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }
    .alert-critical { background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); }
    .alert-warning { background: linear-gradient(135deg, #fa709a 0%, #fee140 100%); }
    .alert-normal { background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); }
</style>
""", unsafe_allow_html=True)

# Initialize components
@st.cache_resource
def load_components():
    db = MaintenanceDatabase()
    predictor = MaintenancePredictor()
    copilot = MaintenanceCopilot()
    return db, predictor, copilot

db, predictor, copilot = load_components()


def main():
    # Header
    col1, col2 = st.columns([3, 1])
    with col1:
        st.title("🏭 Predictive Maintenance & Copilot")
        st.markdown("*AI-Powered Equipment Health Monitoring & Maintenance System*")
    
    with col2:
        st.metric("System Status", "🟢 Active", "Connected")
    
    st.divider()
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        page = st.radio(
            "Select Page",
            ["📊 Dashboard", "🔮 Predictions", "⚠️ Alerts", "🤖 Copilot", "📈 Analytics"]
        )
        
        st.divider()
        st.subheader("Data Management")
        
        if st.button("🔄 Generate Sample Data"):
            with st.spinner("Generating synthetic data..."):
                try:
                    st.info("Step 1: Generating synthetic data...")
                    generator = SyntheticDataGenerator(n_samples=5000, n_machines=5)
                    df = generator.generate_data()
                    st.success(f"✓ Generated {len(df)} sensor readings")
                    
                    st.info("Step 2: Converting timestamps to strings...")
                    df['timestamp'] = df['timestamp'].astype(str)
                    st.success("✓ Timestamps converted")
                    
                    st.info("Step 3: Saving to CSV...")
                    generator.save_data(df)
                    st.success("✓ Saved to CSV")
                    
                    st.info("Step 4: Inserting into database...")
                    db.insert_sensor_data(df)
                    st.success("✓ Inserted into database")
                    
                    st.info("Step 5: Verifying data...")
                    machines = db.get_all_machines()
                    st.success(f"✓ Success! {len(machines)} machines with {len(df)} total readings loaded")
                    st.balloons()
                    
                except Exception as e:
                    st.error(f"Error: {str(e)}")
                    st.error(traceback.format_exc())
        
        if st.button("🎯 Train ML Model"):
            with st.spinner("Training model..."):
                try:
                    csv_path = "data/sample_sensor_data.csv"
                    
                    if not os.path.exists(csv_path):
                        st.error("❌ Data file not found!")
                        st.info("Click 'Generate Sample Data' button first")
                    else:
                        st.info("📂 Loading data from CSV...")
                        df = pd.read_csv(csv_path)
                        st.success(f"✓ Loaded {len(df)} sensor readings")
                        
                        st.info("⏱️ Converting timestamps...")
                        df['timestamp'] = pd.to_datetime(df['timestamp'])
                        st.success("✓ Timestamps converted")
                        
                        st.info("🤖 Training Random Forest model...")
                        metrics = predictor.train(df)
                        
                        st.success("✓ Model trained successfully!")
                        st.write("**Training Metrics:**")
                        st.json(metrics)
                        st.balloons()
                        
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    st.error(traceback.format_exc())
        
        st.divider()
        st.info(
            "💡 **Quick Start:**\n"
            "1. Generate sample data\n"
            "2. Train ML model\n"
            "3. View predictions\n"
            "4. Monitor alerts"
        )
    
    # Page routing
    if page == "📊 Dashboard":
        show_dashboard()
    elif page == "🔮 Predictions":
        show_predictions()
    elif page == "⚠️ Alerts":
        show_alerts()
    elif page == "🤖 Copilot":
        show_copilot()
    elif page == "📈 Analytics":
        show_analytics()


def show_dashboard():
    """Main dashboard view"""
    st.header("📊 System Dashboard")
    
    machines = db.get_all_machines()
    
    if not machines:
        st.warning("No machines found. Generate sample data first.")
        return
    
    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Machines", len(machines), "▲ 2")
    
    with col2:
        alerts = db.get_open_alerts()
        st.metric("Open Alerts", len(alerts), "📢")
    
    with col3:
        st.metric("Model Status", "✓ Trained" if predictor.trained else "✗ Not Trained")
    
    with col4:
        st.metric("Last Update", datetime.now().strftime("%H:%M:%S"))
    
    st.divider()
    
    # Machine overview
    st.subheader("🔧 Machine Overview")
    
    csv_path = "data/sample_sensor_data.csv"
    if os.path.exists(csv_path):
        all_data = pd.read_csv(csv_path)
        all_data['timestamp'] = pd.to_datetime(all_data['timestamp'])
        
        # Create machine cards
        cols = st.columns(min(3, len(machines)))
        
        for idx, machine_id in enumerate(machines[:9]):
            with cols[idx % 3]:
                # Get latest data for this machine
                machine_data = all_data[all_data['machine_id'] == machine_id].tail(1)
                
                if not machine_data.empty:
                    latest = machine_data.iloc[-1]
                    
                    # Predict
                    if predictor.trained:
                        predictions = predictor.predict(machine_data)
                        failure_prob = predictions.iloc[0]['failure_probability']
                        
                        # Color based on status
                        if failure_prob > 0.7:
                            status_color = "🔴"
                            status = "CRITICAL"
                        elif failure_prob > 0.4:
                            status_color = "🟡"
                            status = "WARNING"
                        else:
                            status_color = "🟢"
                            status = "NORMAL"
                    else:
                        failure_prob = 0.0
                        status = "N/A"
                        status_color = "⚪"
                    
                    with st.container(border=True):
                        st.markdown(f"### {status_color} {machine_id}")
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Temp", f"{latest['temperature_c']:.1f}°C")
                            st.metric("Vibration", f"{latest['vibration_hz']:.1f} Hz")
                        
                        with col2:
                            st.metric("Pressure", f"{latest['pressure_psi']:.1f} PSI")
                            st.metric("Risk", f"{failure_prob:.0%}")
                        
                        st.caption(f"Status: {status}")
    else:
        st.info("Generate sample data first")
    
    st.divider()
    
    # Trends chart
    st.subheader("📈 System Trends")
    
    if os.path.exists(csv_path):
        all_data = pd.read_csv(csv_path)
        all_data['timestamp'] = pd.to_datetime(all_data['timestamp'])
        
        if not all_data.empty:
            col1, col2 = st.columns(2)
            
            with col1:
                # Temperature trend
                fig_temp = px.line(
                    all_data,
                    x='timestamp',
                    y='temperature_c',
                    color='machine_id',
                    title='Temperature Trend',
                    markers=True
                )
                st.plotly_chart(fig_temp, use_container_width=True)
            
            with col2:
                # Vibration trend
                fig_vib = px.line(
                    all_data,
                    x='timestamp',
                    y='vibration_hz',
                    color='machine_id',
                    title='Vibration Trend',
                    markers=True
                )
                st.plotly_chart(fig_vib, use_container_width=True)


def show_predictions():
    """Predictions view"""
    st.header("🔮 Machine Predictions")
    
    machines = db.get_all_machines()
    
    if not machines:
        st.warning("No machines found.")
        return
    
    if not predictor.trained:
        st.error("Model not trained. Train the model first.")
        return
    
    selected_machine = st.selectbox("Select Machine", machines)
    
    # Load from CSV
    csv_path = "data/sample_sensor_data.csv"
    
    if not os.path.exists(csv_path):
        st.warning("No data file found")
        return
    
    all_data = pd.read_csv(csv_path)
    all_data['timestamp'] = pd.to_datetime(all_data['timestamp'])
    
    # Get machine data
    data = all_data[all_data['machine_id'] == selected_machine]
    
    if data.empty:
        st.warning(f"No data for {selected_machine}")
        return
    
    # Make predictions
    predictions = predictor.predict(data.tail(10))
    latest_pred = predictions.iloc[-1]
    
    # Display prediction
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Failure Probability",
            f"{latest_pred['failure_probability']:.1%}",
            delta=None
        )
    
    with col2:
        st.metric(
            "Time to Failure",
            f"{latest_pred['time_to_failure_hours']:.0f} hours",
            f"{latest_pred['time_to_failure_hours']/24:.1f} days"
        )
    
    with col3:
        st.metric(
            "Confidence",
            f"{latest_pred['confidence']:.2f}"
        )
    
    with col4:
        status = "⚠️ ANOMALY" if latest_pred['is_anomaly'] else "✓ Normal"
        st.metric("Anomaly Detection", status)
    
    st.divider()
    
    # Prediction visualization
    st.subheader("Machine Health Metrics")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        fig = px.line(data, x='timestamp', y='temperature_c', title=f'{selected_machine} - Temperature')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.line(data, x='timestamp', y='vibration_hz', title=f'{selected_machine} - Vibration')
        st.plotly_chart(fig, use_container_width=True)
    
    with col3:
        fig = px.line(data, x='timestamp', y='pressure_psi', title=f'{selected_machine} - Pressure')
        st.plotly_chart(fig, use_container_width=True)


def show_alerts():
    """Alerts view"""
    st.header("⚠️ Alerts & Notifications")
    
    alerts = db.get_open_alerts()
    
    if alerts.empty:
        st.success("✓ No active alerts!")
    else:
        # Filter by severity
        severity_filter = st.selectbox("Filter by Severity", ["All", "CRITICAL", "WARNING"])
        
        if severity_filter != "All":
            alerts = alerts[alerts['severity'] == severity_filter]
        
        for _, alert in alerts.iterrows():
            # Alert card with color coding
            if alert['severity'] == 'CRITICAL':
                color = "🔴"
            else:
                color = "🟡"
            
            with st.container(border=True):
                col1, col2 = st.columns([4, 1])
                
                with col1:
                    st.markdown(f"### {color} {alert['machine_id']}")
                    st.caption(f"Type: {alert['alert_type']}")
                    st.write(alert['message'])
                    st.caption(f"Triggered: {alert['timestamp']}")
                
                with col2:
                    if st.button("✓ Resolve", key=f"alert_{alert['id']}"):
                        db.close_alert(alert['id'])
                        st.success("Alert resolved!")
                        st.rerun()


def show_copilot():
    """AI Copilot view"""
    st.header("🤖 Maintenance Copilot")
    
    tab1, tab2 = st.tabs(["Recommendations", "Troubleshooting"])
    
    with tab1:
        st.subheader("Get Maintenance Recommendations")
        
        machines = db.get_all_machines()
        
        if not machines:
            st.warning("No machines found. Generate sample data first.")
            return
        
        col1, col2 = st.columns(2)
        
        with col1:
            machine_id = st.selectbox("Machine", machines)
        
        with col2:
            failure_prob = st.slider("Failure Probability", 0.0, 1.0, 0.5)
        
        # Optional sensor data
        with st.expander("📊 Add Sensor Data"):
            temp = st.number_input("Temperature (°C)", value=65.0)
            vibration = st.number_input("Vibration (Hz)", value=2.5)
            pressure = st.number_input("Pressure (PSI)", value=45.0)
            
            sensor_data = {
                'temperature': f"{temp}°C",
                'vibration': f"{vibration} Hz",
                'pressure': f"{pressure} PSI"
            }
        
        if st.button("🎯 Get Recommendation"):
            with st.spinner("Generating recommendation..."):
                try:
                    recommendation = copilot.get_recommendation(
                        machine_id=machine_id,
                        failure_probability=failure_prob,
                        sensor_data=sensor_data
                    )
                    
                    # Handle different response structures
                    if isinstance(recommendation, dict):
                        # Display recommendation based on what's available
                        st.subheader("📋 Maintenance Recommendation")
                        
                        # Status or message
                        if 'status' in recommendation:
                            st.write(f"**Status:** {recommendation['status']}")
                        elif 'message' in recommendation:
                            st.write(f"**Message:** {recommendation['message']}")
                        
                        # Actions
                        if 'actions' in recommendation:
                            st.write("### 📋 Actions to Take:")
                            actions = recommendation['actions']
                            if isinstance(actions, list):
                                for action in actions:
                                    st.write(f"• {action}")
                            else:
                                st.write(f"• {actions}")
                        
                        # Guidance/Guidelines
                        if 'guidance' in recommendation:
                            st.write("### 📚 Relevant Guidelines:")
                            guidance = recommendation['guidance']
                            if isinstance(guidance, list):
                                for i, guideline in enumerate(guidance, 1):
                                    st.write(f"{i}. {guideline}")
                            else:
                                st.write(f"• {guidance}")
                        
                        # Next review
                        if 'next_review' in recommendation:
                            st.write(f"### 🔄 Next Review: {recommendation['next_review']}")
                        
                        # Show full response
                        with st.expander("📄 Full Response"):
                            st.json(recommendation)
                    else:
                        st.write(recommendation)
                        
                except Exception as e:
                    st.error(f"Error getting recommendation: {e}")
                    st.error(traceback.format_exc())
    
    with tab2:
        st.subheader("Troubleshooting Assistant")
        
        issue = st.text_area(
            "Describe the issue with your equipment:",
            placeholder="e.g., High temperature, unusual vibration, pressure fluctuations"
        )
        
        if st.button("🔍 Get Troubleshooting Help"):
            if issue:
                with st.spinner("Searching knowledge base..."):
                    try:
                        guidance = copilot.get_troubleshooting(issue)
                        
                        # Handle different response structures
                        if isinstance(guidance, dict):
                            st.subheader("📚 Troubleshooting Guide")
                            
                            # Confidence
                            if 'confidence' in guidance:
                                st.write(f"**Confidence:** {guidance['confidence']:.0%}")
                            
                            # Guidelines
                            if 'relevant_guidelines' in guidance:
                                st.write("### 📚 Relevant Guidelines:")
                                guidelines = guidance['relevant_guidelines']
                                if isinstance(guidelines, list):
                                    for i, guideline in enumerate(guidelines, 1):
                                        st.write(f"**{i}.** {guideline}")
                                else:
                                    st.write(guidelines)
                            
                            # Show full response
                            with st.expander("📄 Full Response"):
                                st.json(guidance)
                        else:
                            st.write(guidance)
                            
                    except Exception as e:
                        st.error(f"Error getting troubleshooting help: {e}")
                        st.error(traceback.format_exc())
            else:
                st.warning("Please describe the issue first.")


def show_analytics():
    """Analytics view"""
    st.header("📈 System Analytics")
    
    machines = db.get_all_machines()
    
    if not machines:
        st.warning("No machines found. Generate sample data first.")
        return
    
    # Machine selection
    selected_machines = st.multiselect(
        "Select Machines",
        machines,
        default=machines[:min(3, len(machines))]
    )
    
    if not selected_machines:
        st.warning("Select at least one machine.")
        return
    
    st.divider()
    
    # Load data from CSV
    csv_path = "data/sample_sensor_data.csv"
    
    if os.path.exists(csv_path):
        all_data = pd.read_csv(csv_path)
        all_data['timestamp'] = pd.to_datetime(all_data['timestamp'])
        
        # Statistics
        cols = st.columns(len(selected_machines))
        
        for idx, machine_id in enumerate(selected_machines):
            with cols[idx]:
                machine_data = all_data[all_data['machine_id'] == machine_id]
                
                with st.container(border=True):
                    st.markdown(f"### {machine_id}")
                    
                    if not machine_data.empty:
                        avg_temp = machine_data['temperature_c'].mean()
                        max_temp = machine_data['temperature_c'].max()
                        avg_vib = machine_data['vibration_hz'].mean()
                        total = len(machine_data)
                        
                        st.metric("Avg Temp", f"{avg_temp:.1f}°C" if avg_temp else "N/A")
                        st.metric("Max Temp", f"{max_temp:.1f}°C" if max_temp else "N/A")
                        st.metric("Avg Vibration", f"{avg_vib:.1f} Hz" if avg_vib else "N/A")
                        st.metric("Readings", total)
                    else:
                        st.warning("No data")
        
        st.divider()
        
        # Combined analysis
        if not all_data.empty:
            # Create comparison charts
            fig = go.Figure()
            
            for machine_id in selected_machines:
                machine_data = all_data[all_data['machine_id'] == machine_id]
                fig.add_trace(go.Scatter(
                    x=machine_data['timestamp'],
                    y=machine_data['temperature_c'],
                    name=machine_id,
                    mode='lines'
                ))
            
            fig.update_layout(
                title="Temperature Comparison",
                xaxis_title="Time",
                yaxis_title="Temperature (°C)",
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Data file not found. Generate sample data first.")


if __name__ == "__main__":
    main()