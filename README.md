# Employee Attrition Prediction Web Application

Complete ML-powered web application for predicting employee turnover risk.

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone or navigate to the project directory:**

   ```bash
   cd c:\Users\mysel\OneDrive\Desktop\cap
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

#### Step 1: Train the Model

First, train the Random Forest model on the IBM HR Analytics dataset:

```bash
python train_model.py
```

**What this does:**

- Downloads the IBM HR Analytics Attrition Dataset (if not present)
- Preprocesses the data (encoding, scaling)
- Trains a Random Forest Classifier with 200 trees
- Evaluates model performance
- Saves model artifacts to `models/` directory

**Expected Output:**

- Model accuracy: ~85-87%
- Files created: `attrition_model.pkl`, `preprocessing.pkl`, `feature_names.pkl`

#### Step 2: Launch the Web Application

Once the model is trained, start the Streamlit web interface:

```bash
streamlit run app.py
```

The application will open automatically in your default browser at `http://localhost:8501`

## 📊 Using the Application

### Input Features

The sidebar contains input widgets for 30+ employee attributes grouped into categories:

1. **Demographics**: Age, Gender, Marital Status, Distance from Home
2. **Job Details**: Department, Role, Level, Involvement, Satisfaction
3. **Compensation**: Monthly Income, Salary Hike %, Stock Options
4. **Experience**: Total Years, Years at Company, Years in Role, etc.
5. **Work-Life Balance**: Overtime, Work-Life Balance Score, Business Travel
6. **Performance**: Performance Rating, Environment Satisfaction
7. **Education**: Education Level, Field, Training Times

### Prediction Results

After clicking **Predict Attrition Risk**, you'll see:

1. **Attrition Probability**: 0-100% likelihood of employee leaving
2. **Risk Status**:
   - 🟢 **LOW RISK** (0-30%): Employee likely to stay
   - 🟡 **MEDIUM RISK** (30-60%): Some attrition indicators
   - 🔴 **HIGH RISK** (60-100%): High likelihood of leaving
3. **Top 5 Feature Importance**: Bar chart showing which factors drive the prediction
4. **Recommended Actions**: Tailored suggestions based on risk level

## 🎯 Model Details

### Algorithm

**Random Forest Classifier** with the following configuration:

- 200 decision trees
- Max depth: 15
- Class weight balancing (handles imbalanced data)
- Feature importance extraction

### Dataset

**IBM HR Analytics Attrition Dataset**

- Source: IBM Watson Analytics
- Size: ~1,470 employee records
- Features: 30+ attributes
- Target: Binary classification (Attrition: Yes/No)

### Performance Metrics

- **Accuracy**: ~85-87%
- **Precision**: High for identifying at-risk employees
- **Recall**: Balanced to minimize false negatives
- **F1-Score**: Optimized for business use case

### Key Features (Most Important)

Based on feature importance analysis:

1. Monthly Income
2. Overtime
3. Years at Company
4. Age
5. Distance from Home
6. Total Working Years
7. Job Level
8. Stock Option Level

## 📁 Project Structure

```
cap/
├── data/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv  # Training dataset
├── models/
│   ├── attrition_model.pkl                    # Trained Random Forest model
│   ├── preprocessing.pkl                      # Label encoders & scaler
│   └── feature_names.pkl                      # Feature list
├── train_model.py                             # Model training script
├── app.py                                     # Streamlit web application
├── requirements.txt                           # Python dependencies
└── README.md                                  # This file
```

## 🔧 Troubleshooting

### Issue: "Model files not found"

**Solution**: Run `python train_model.py` first to train and save the model.

### Issue: "Dataset download failed"

**Solution**: Manually download from [Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) and place in `data/` folder.

### Issue: "Module not found"

**Solution**: Ensure all dependencies are installed: `pip install -r requirements.txt`

### Issue: Port already in use

**Solution**: Specify a different port: `streamlit run app.py --server.port 8502`

## 🚀 Deployment Options

### Option 1: Streamlit Cloud (Recommended)

1. Push code to GitHub repository
2. Connect to [Streamlit Cloud](https://streamlit.io/cloud)
3. Deploy with one click
4. **Note**: Train model locally first and commit the `models/` directory

### Option 2: Docker

```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
RUN python train_model.py
EXPOSE 8501
CMD ["streamlit", "run", "app.py"]
```

### Option 3: Heroku

1. Add `Procfile`: `web: streamlit run app.py --server.port=$PORT`
2. Add `setup.sh` for Streamlit configuration
3. Deploy using Heroku CLI

### Option 4: AWS EC2

1. Launch EC2 instance (Ubuntu)
2. Install Python and dependencies
3. Run training script
4. Start Streamlit with `--server.address=0.0.0.0`
5. Configure security groups for port 8501

## 📈 Future Enhancements

Potential improvements for production deployment:

1. **Model Improvements**:
   - Hyperparameter tuning with GridSearchCV
   - Ensemble methods (XGBoost, LightGBM)
   - SHAP values for explainability

2. **Application Features**:
   - Batch prediction upload (CSV)
   - Historical prediction tracking
   - A/B testing different models
   - Email alerts for high-risk employees

3. **Data Pipeline**:
   - Integration with HRIS systems
   - Automated retraining pipeline
   - Real-time data updates

4. **Security**:
   - User authentication
   - Role-based access control
   - Data encryption

## 📝 License

This project uses the IBM HR Analytics Attrition Dataset, which is publicly available for educational and research purposes.

## 👨‍💻 Author

**Senior Machine Learning Engineer**  
Date: February 2026

## 🙏 Acknowledgments

- IBM Watson Analytics for the HR dataset
- Streamlit for the amazing web framework
- Scikit-learn for ML tools

---

**Ready to predict attrition? Run `python train_model.py` followed by `streamlit run app.py`!** 🚀
