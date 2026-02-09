"""
Employee Attrition Prediction - Model Training Script
=====================================================
This script trains a Random Forest Classifier on the IBM HR Analytics Attrition Dataset
and saves the trained model along with preprocessing artifacts.

Author: Senior ML Engineer
Date: February 2026
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Configuration
DATA_PATH = 'data/WA_Fn-UseC_-HR-Employee-Attrition.csv'
MODEL_DIR = 'models'
RANDOM_STATE = 42

def download_dataset():
    """Download the IBM HR Analytics Attrition Dataset if not present."""
    if not os.path.exists(DATA_PATH):
        print("📥 Downloading IBM HR Analytics Attrition Dataset...")
        url = "https://raw.githubusercontent.com/IBM/employee-attrition-aif360/master/data/emp_attrition.csv"
        try:
            df = pd.read_csv(url)
            os.makedirs('data', exist_ok=True)
            df.to_csv(DATA_PATH, index=False)
            print("✅ Dataset downloaded successfully!")
        except Exception as e:
            print(f"⚠️  Could not download dataset: {e}")
            print("Please download manually from Kaggle: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset")
            return None
    else:
        print("✅ Dataset found locally!")
    
    return pd.read_csv(DATA_PATH)

def preprocess_data(df):
    """
    Preprocess the HR dataset:
    - Handle categorical variables
    - Encode target variable
    - Scale numerical features
    """
    print("\n🔧 Preprocessing data...")
    
    # Create a copy to avoid modifying original
    data = df.copy()
    
    # Drop unnecessary columns
    columns_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
    data = data.drop([col for col in columns_to_drop if col in data.columns], axis=1)
    
    # Separate features and target
    X = data.drop('Attrition', axis=1)
    y = data['Attrition'].map({'Yes': 1, 'No': 0})
    
    # Identify categorical and numerical columns
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    print(f"   📊 Categorical features: {len(categorical_cols)}")
    print(f"   📊 Numerical features: {len(numerical_cols)}")
    
    # Encode categorical variables
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le
    
    # Store feature names for later use
    feature_names = X.columns.tolist()
    
    # Scale numerical features
    scaler = StandardScaler()
    X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
    
    print(f"   ✅ Preprocessing complete! Shape: {X.shape}")
    
    return X, y, label_encoders, scaler, feature_names, categorical_cols, numerical_cols

def train_model(X, y):
    """
    Train a Random Forest Classifier with optimized hyperparameters.
    """
    print("\n🤖 Training Random Forest Classifier...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    
    print(f"   📊 Training set: {X_train.shape[0]} samples")
    print(f"   📊 Test set: {X_test.shape[0]} samples")
    print(f"   📊 Attrition rate: {y.mean()*100:.2f}%")
    
    # Train Random Forest with class weight balancing
    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=4,
        max_features='sqrt',
        class_weight='balanced',  # Handle imbalanced data
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=0
    )
    
    rf_model.fit(X_train, y_train)
    
    # Evaluate model
    y_pred = rf_model.predict(X_test)
    y_pred_proba = rf_model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n📈 Model Performance:")
    print(f"   🎯 Accuracy: {accuracy*100:.2f}%")
    print("\n   Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Attrition', 'Attrition']))
    
    print("\n   Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"   True Negatives: {cm[0][0]} | False Positives: {cm[0][1]}")
    print(f"   False Negatives: {cm[1][0]} | True Positives: {cm[1][1]}")
    
    return rf_model, X_test, y_test

def save_artifacts(model, label_encoders, scaler, feature_names, categorical_cols, numerical_cols):
    """
    Save all model artifacts for deployment.
    """
    print(f"\n💾 Saving model artifacts to '{MODEL_DIR}/'...")
    
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Save model
    joblib.dump(model, f'{MODEL_DIR}/attrition_model.pkl')
    print("   ✅ Model saved: attrition_model.pkl")
    
    # Save encoders and scaler
    preprocessing_artifacts = {
        'label_encoders': label_encoders,
        'scaler': scaler,
        'categorical_cols': categorical_cols,
        'numerical_cols': numerical_cols
    }
    joblib.dump(preprocessing_artifacts, f'{MODEL_DIR}/preprocessing.pkl')
    print("   ✅ Preprocessing artifacts saved: preprocessing.pkl")
    
    # Save feature names and importance
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    joblib.dump(feature_names, f'{MODEL_DIR}/feature_names.pkl')
    print("   ✅ Feature names saved: feature_names.pkl")
    
    print("\n🌟 Top 10 Most Important Features:")
    for idx, row in feature_importance.head(10).iterrows():
        print(f"   {row['feature']:25s}: {row['importance']:.4f}")
    
    return feature_importance

def main():
    """Main training pipeline."""
    print("=" * 70)
    print("  EMPLOYEE ATTRITION PREDICTION - MODEL TRAINING")
    print("=" * 70)
    
    # Step 1: Load data
    df = download_dataset()
    if df is None:
        return
    
    print(f"\n📊 Dataset loaded: {df.shape[0]} employees, {df.shape[1]} features")
    
    # Step 2: Preprocess
    X, y, label_encoders, scaler, feature_names, categorical_cols, numerical_cols = preprocess_data(df)
    
    # Step 3: Train model
    model, X_test, y_test = train_model(X, y)
    
    # Step 4: Save artifacts
    feature_importance = save_artifacts(
        model, label_encoders, scaler, feature_names, categorical_cols, numerical_cols
    )
    
    print("\n" + "=" * 70)
    print("  ✅ TRAINING COMPLETE! Model ready for deployment.")
    print("  🚀 Run 'streamlit run app.py' to launch the web application.")
    print("=" * 70)

if __name__ == "__main__":
    main()
