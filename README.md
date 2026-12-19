# AI-Based Student Burnout Risk Prediction

## Project Overview
AI-Based Student Burnout Risk Prediction is a machine learning project designed to identify students who may be at risk of academic burnout based on relevant academic, study-behaviour, and AI-usage factors.

The system analyzes student-related data and predicts their burnout risk category using machine learning techniques.

## Problem Statement
Students may experience academic stress and burnout due to study pressure, excessive use of AI tools, and changes in learning behaviour. Identifying potential burnout risks can help students and educators understand these patterns earlier.

## Objectives
- Analyze student academic and study-related data.
- Identify factors associated with student burnout.
- Apply machine learning techniques for risk prediction.
- Develop an interactive application to display predictions.

## Key Features
- Student data preprocessing
- Exploratory Data Analysis (EDA)
- Machine Learning-based prediction
- Interactive Streamlit application
- Burnout risk classification

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit

## Project Structure
```text
student-burnout-risk-prediction/
│
├── app.py
├── preprocessing.py
├── eda.py
├── train_test_split.py
├── model_comparison.py
├── burnout_prediction_model.pkl
├── requirements.txt
├── README.md
└── dataset.csv
```

## How to Run the Project

### 1. Clone the Repository
```bash
git clone https://github.com/vilashini05/student-burnout-risk-prediction.git
```

### 2. Navigate to the Project Folder
```bash
cd student-burnout-risk-prediction
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Application
```bash
streamlit run app.py
```

## Project Limitations
This project is an educational machine learning prototype. Its predictions are not a medical diagnosis or a substitute for professional support.

## Future Enhancements
- Improve prediction performance through model evaluation.
- Add more relevant student behaviour features.
- Improve dashboard visualizations.
- Explore advanced machine learning techniques.

## Author
Vilashini

B.Tech Artificial Intelligence and Data Science
