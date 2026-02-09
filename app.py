"""
Employee Attrition Prediction - Streamlit Web Application
=========================================================
Interactive web interface for predicting employee attrition risk using
a trained Random Forest model.

Author: Senior ML Engineer
Date: February 2026
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
import os
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="👔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better aesthetics
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    /* Make metric values black */
    .stMetric .metric-value, 
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] > div,
    [data-testid="stMetricValue"] p {
        color: #000000 !important;
    }
    /* Make metric labels black */
    .stMetric label,
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] > div,
    [data-testid="stMetricLabel"] p {
        color: #000000 !important;
    }
    .risk-high {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a6f 100%);
        color: white;
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
        margin: 20px 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.2);
    }
    .risk-medium {
        background: linear-gradient(135deg, #ffa726 0%, #fb8c00 100%);
        color: white;
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
        margin: 20px 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.2);
    }
    .risk-low {
        background: linear-gradient(135deg, #66bb6a 0%, #43a047 100%);
        color: white;
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
        margin: 20px 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.2);
    }
    h1 {
        color: #1e3a8a;
        font-weight: 700;
    }
    h2 {
        color: #2563eb;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

# Load model and preprocessing artifacts
@st.cache_resource
def load_model_artifacts():
    """Load the trained model and preprocessing artifacts."""
    try:
        model = joblib.load('models/attrition_model.pkl')
        preprocessing = joblib.load('models/preprocessing.pkl')
        feature_names = joblib.load('models/feature_names.pkl')
        
        return {
            'model': model,
            'label_encoders': preprocessing['label_encoders'],
            'scaler': preprocessing['scaler'],
            'categorical_cols': preprocessing['categorical_cols'],
            'numerical_cols': preprocessing['numerical_cols'],
            'feature_names': feature_names
        }
    except FileNotFoundError:
        st.error("⚠️ Model files not found! Please run 'python train_model.py' first.")
        st.stop()
    except Exception as e:
        st.error(f"⚠️ Error loading model: {e}")
        st.stop()

def get_risk_status(probability):
    """Determine risk status based on attrition probability."""
    if probability >= 0.6:
        return "HIGH RISK", "risk-high", "🔴"
    elif probability >= 0.3:
        return "MEDIUM RISK", "risk-medium", "🟡"
    else:
        return "LOW RISK", "risk-low", "🟢"

def create_feature_importance_chart(model, feature_names, input_data):
    """Create a bar chart showing top 5 feature importances for the current prediction."""
    # Get feature importances from the model
    importances = model.feature_importances_
    
    # Create DataFrame
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False).head(5)
    
    # Create Plotly bar chart
    fig = go.Figure(data=[
        go.Bar(
            x=importance_df['Importance'],
            y=importance_df['Feature'],
            orientation='h',
            marker=dict(
                color=importance_df['Importance'],
                colorscale='Blues',
                showscale=False
            ),
            text=importance_df['Importance'].round(3),
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title="Top 5 Features Driving This Prediction",
        xaxis_title="Importance Score",
        yaxis_title="",
        height=400,
        margin=dict(l=20, r=20, t=40, b=20),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(size=12),
        yaxis=dict(autorange="reversed")
    )
    
    return fig

def main():
    """Main application function."""
    
    # Load model artifacts
    artifacts = load_model_artifacts()
    model = artifacts['model']
    label_encoders = artifacts['label_encoders']
    scaler = artifacts['scaler']
    feature_names = artifacts['feature_names']
    categorical_cols = artifacts['categorical_cols']
    numerical_cols = artifacts['numerical_cols']
    
    # Header
    st.title("👔 Employee Attrition Prediction System")
    st.markdown("### Predict employee turnover risk using Machine Learning")
    st.markdown("---")
    
    # Sidebar for inputs
    st.sidebar.header("📋 Employee Information")
    st.sidebar.markdown("Fill in the employee details below:")
    
    # Create input dictionary
    input_data = {}
    
    # Demographic Information
    st.sidebar.subheader("👤 Demographics")
    input_data['Age'] = st.sidebar.slider("Age", 18, 65, 30)
    input_data['Gender'] = st.sidebar.selectbox("Gender", ['Male', 'Female'])
    input_data['MaritalStatus'] = st.sidebar.selectbox("Marital Status", 
                                                        ['Single', 'Married', 'Divorced'])
    input_data['DistanceFromHome'] = st.sidebar.slider("Distance from Home (km)", 1, 30, 10)
    
    # Job Information
    st.sidebar.subheader("💼 Job Details")
    input_data['Department'] = st.sidebar.selectbox("Department", 
                                                     ['Sales', 'Research & Development', 'Human Resources',
                                                      'Technology', 'Engineering', 'Data Science',
                                                      'Product Management', 'IT Operations'])
    input_data['JobRole'] = st.sidebar.selectbox("Job Role", 
                                                  ['Sales Executive', 'Research Scientist', 'Laboratory Technician',
                                                   'Manufacturing Director', 'Healthcare Representative', 
                                                   'Manager', 'Sales Representative', 'Research Director',
                                                   'Human Resources',
                                                   # Tech Roles
                                                   'Software Engineer', 'Senior Software Engineer', 'Lead Software Engineer',
                                                   'Frontend Developer', 'Backend Developer', 'Full Stack Developer',
                                                   'Mobile Developer', 'DevOps Engineer', 'Site Reliability Engineer',
                                                   'Data Scientist', 'Senior Data Scientist', 'ML Engineer',
                                                   'Data Engineer', 'Data Analyst', 'Business Intelligence Analyst',
                                                   'Product Manager', 'Senior Product Manager', 'Technical Product Manager',
                                                   'QA Engineer', 'Test Automation Engineer', 'Security Engineer',
                                                   'Cloud Architect', 'Solutions Architect', 'System Administrator',
                                                   'Database Administrator', 'Network Engineer', 'IT Support Specialist',
                                                   'UX Designer', 'UI Designer', 'UX Researcher',
                                                   'Engineering Manager', 'Technical Lead', 'CTO', 'VP Engineering'])
    input_data['JobLevel'] = st.sidebar.slider("Job Level", 1, 5, 2)
    input_data['JobInvolvement'] = st.sidebar.slider("Job Involvement (1-4)", 1, 4, 3)
    input_data['JobSatisfaction'] = st.sidebar.slider("Job Satisfaction (1-4)", 1, 4, 3)
    
    # Compensation
    st.sidebar.subheader("💰 Compensation")
    input_data['MonthlyIncome'] = st.sidebar.slider("Monthly Income ($)", 1000, 20000, 5000, step=500)
    input_data['PercentSalaryHike'] = st.sidebar.slider("Last Salary Hike (%)", 11, 25, 15)
    input_data['StockOptionLevel'] = st.sidebar.slider("Stock Option Level", 0, 3, 1)
    
    # Work Experience
    st.sidebar.subheader("📅 Experience")
    input_data['TotalWorkingYears'] = st.sidebar.slider("Total Working Years", 0, 40, 10)
    input_data['YearsAtCompany'] = st.sidebar.slider("Years at Company", 0, 40, 5)
    input_data['YearsInCurrentRole'] = st.sidebar.slider("Years in Current Role", 0, 18, 3)
    input_data['YearsSinceLastPromotion'] = st.sidebar.slider("Years Since Last Promotion", 0, 15, 1)
    input_data['YearsWithCurrManager'] = st.sidebar.slider("Years with Current Manager", 0, 17, 2)
    input_data['NumCompaniesWorked'] = st.sidebar.slider("Number of Companies Worked", 0, 9, 2)
    
    # Work-Life Balance
    st.sidebar.subheader("⚖️ Work-Life Balance")
    input_data['OverTime'] = st.sidebar.selectbox("Works Overtime?", ['No', 'Yes'])
    input_data['WorkLifeBalance'] = st.sidebar.slider("Work-Life Balance (1-4)", 1, 4, 3)
    input_data['BusinessTravel'] = st.sidebar.selectbox("Business Travel", 
                                                         ['Non-Travel', 'Travel_Rarely', 'Travel_Frequently'])
    
    # Performance & Environment
    st.sidebar.subheader("📊 Performance & Environment")
    input_data['PerformanceRating'] = st.sidebar.slider("Performance Rating (1-4)", 1, 4, 3)
    input_data['EnvironmentSatisfaction'] = st.sidebar.slider("Environment Satisfaction (1-4)", 1, 4, 3)
    input_data['RelationshipSatisfaction'] = st.sidebar.slider("Relationship Satisfaction (1-4)", 1, 4, 3)
    
    # Training & Education
    st.sidebar.subheader("🎓 Education & Training")
    input_data['Education'] = st.sidebar.slider("Education Level (1-5)", 1, 5, 3,
                                                help="1=Below College, 2=College, 3=Bachelor, 4=Master, 5=Doctor")
    input_data['EducationField'] = st.sidebar.selectbox("Education Field", 
                                                         ['Life Sciences', 'Medical', 'Marketing', 
                                                          'Technical Degree', 'Other', 'Human Resources'])
    input_data['TrainingTimesLastYear'] = st.sidebar.slider("Training Times Last Year", 0, 6, 2)
    
    # Prediction button
    if st.sidebar.button("🔮 Predict Attrition Risk", type="primary", use_container_width=True):
        
        # Prepare input DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Encode categorical variables
        for col in categorical_cols:
            if col in input_df.columns:
                le = label_encoders[col]
                try:
                    input_df[col] = le.transform(input_df[col].astype(str))
                except ValueError:
                    # Handle unseen categories
                    input_df[col] = 0
        
        # Ensure all features are present and in correct order
        for feature in feature_names:
            if feature not in input_df.columns:
                input_df[feature] = 0
        
        input_df = input_df[feature_names]
        
        # Scale numerical features
        input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])
        
        # Make prediction
        prediction_proba = model.predict_proba(input_df)[0]
        attrition_probability = prediction_proba[1]
        
        # Get risk status
        risk_status, risk_class, risk_icon = get_risk_status(attrition_probability)
        
        # Display results
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("## 📊 Prediction Results")
            
            # Probability gauge
            st.metric(
                label="Attrition Probability",
                value=f"{attrition_probability*100:.1f}%",
                delta=None
            )
            
            # Risk status
            st.markdown(f'<div class="{risk_class}">{risk_icon} {risk_status}</div>', 
                       unsafe_allow_html=True)
            
            # Interpretation
            st.markdown("### 💡 Interpretation")
            if attrition_probability >= 0.6:
                st.warning("""
                **High Risk Alert!** This employee has a high likelihood of leaving the organization.
                
                **Recommended Actions:**
                - Schedule immediate one-on-one meeting
                - Review compensation and benefits
                - Discuss career development opportunities
                - Address work-life balance concerns
                """)
            elif attrition_probability >= 0.3:
                st.info("""
                **Moderate Risk.** This employee shows some signs of potential attrition.
                
                **Recommended Actions:**
                - Regular check-ins on job satisfaction
                - Provide growth opportunities
                - Monitor workload and overtime
                """)
            else:
                st.success("""
                **Low Risk.** This employee appears satisfied and likely to stay.
                
                **Recommended Actions:**
                - Continue current engagement practices
                - Recognize and reward performance
                - Maintain open communication
                """)
        
        with col2:
            st.markdown("## 📈 Feature Importance Analysis")
            
            # Feature importance chart
            fig = create_feature_importance_chart(model, feature_names, input_df)
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("""
            **What does this mean?**
            
            The chart above shows the top 5 factors that most influence employee attrition 
            predictions in our model. These features have the highest impact on determining 
            whether an employee is likely to leave the organization.
            """)
        
        # Additional insights
        st.markdown("---")
        st.markdown("## 🎯 Key Employee Metrics")
        
        # Create metrics in a more explicit way to ensure visibility
        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
        
        metric_col1.metric(
            label="Monthly Income",
            value=f"${input_data['MonthlyIncome']:,}"
        )
        metric_col2.metric(
            label="Years at Company",
            value=f"{input_data['YearsAtCompany']} years"
        )
        metric_col3.metric(
            label="Job Satisfaction",
            value=f"{input_data['JobSatisfaction']}/4"
        )
        metric_col4.metric(
            label="Overtime",
            value=input_data['OverTime']
        )

    else:
        # Welcome message
        st.info("👈 Please fill in the employee information in the sidebar and click **Predict Attrition Risk** to see results.")
        
        # Display model info
        st.markdown("## 🤖 About This Model")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            **Model Type**
            
            Random Forest Classifier
            """)
        
        with col2:
            st.markdown("""
            **Training Data**
            
            IBM HR Analytics Dataset
            """)
        
        with col3:
            st.markdown("""
            **Features**
            
            30+ employee attributes
            """)
        
        st.markdown("---")
        st.markdown("""
        ### 📚 How It Works
        
        This application uses a **Random Forest Classifier** trained on historical HR data to predict 
        the likelihood of employee attrition. The model analyzes various factors including:
        
        - **Demographics**: Age, gender, marital status
        - **Job Characteristics**: Role, department, level, satisfaction
        - **Compensation**: Income, stock options, salary hikes
        - **Work Experience**: Tenure, promotions, companies worked
        - **Work-Life Balance**: Overtime, travel, satisfaction scores
        
        The prediction is based on patterns learned from thousands of employee records, helping HR 
        teams proactively identify at-risk employees and take preventive action.
        """)

if __name__ == "__main__":
    main()
