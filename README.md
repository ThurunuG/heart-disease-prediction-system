# Heart Disease Prediction Model

This project aims to build and evaluate a machine learning model that predicts whether a patient is likely to have heart disease based on medical attributes such as age, cholesterol, blood pressure, and lifestyle indicators.

## Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Model Development](#model-development)
- [Evaluation](#evaluation)
- [Results](#results)
- [Future Improvements](#future-improvements)
- [License](#license)

## Overview
Heart disease is one of the leading causes of death worldwide. Early prediction can help in diagnosis, risk assessment, and preventive healthcare. This repository contains a machine learning pipeline that uses patient data to classify whether a person is at risk of heart disease.

The project includes:
- Data preprocessing
- Exploratory data analysis
- Feature selection and model training
- Evaluation using classification metrics
- Prediction script for new input data

## Dataset
This project is typically trained on a heart disease dataset containing features such as:
- Age
- Sex
- Chest pain type
- Resting blood pressure
- Serum cholesterol
- Fasting blood sugar
- Resting electrocardiographic results
- Maximum heart rate achieved
- Exercise-induced angina
- Oldpeak
- ST slope
- Number of major vessels colored by fluoroscopy

You can use a public dataset such as the UCI Heart Disease dataset or a similar CSV dataset compatible with the training pipeline.

## Project Structure
```text
Heart-Disease-Prodiction-Model-main/
├── data/
│   └── heart.csv
├── src/
│   ├── preprocess.py
│   ├── train_model.py
│   ├── predict.py
│   └── evaluate.py
├── notebooks/
│   └── EDA.ipynb
├── requirements.txt
├── README.md
└── model.pkl
```

## Installation
1. Clone the repository:
```bash
git clone https://github.com/your-username/Heart-Disease-Prodiction-Model.git
cd Heart-Disease-Prodiction-Model
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate   # Linux/macOS
venv\Scripts\activate      # Windows
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage
Train the model:
```bash
python src/train_model.py
```

Evaluate the model:
```bash
python src/evaluate.py
```

Make predictions on new patient data:
```bash
python src/predict.py
```

Example input format for prediction:
```python
{
    "age": 52,
    "sex": 1,
    "cp": 0,
    "trestbps": 125,
    "chol": 212,
    "fbs": 0,
    "restecg": 1,
    "thalach": 168,
    "exang": 0,
    "oldpeak": 1.0,
    "slope": 2,
    "ca": 2,
    "thal": 3
}
```

## Model Development
A typical pipeline for this project includes:
- Loading the dataset
- Handling missing values
- Encoding categorical variables if needed
- Splitting data into training and testing sets
- Standardizing numerical features
- Training a classifier such as:
  - Logistic Regression
  - Random Forest
  - XGBoost
  - Support Vector Machine
  - Gradient Boosting
- Saving the trained model

## Evaluation
The model can be assessed using metrics such as:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix

These metrics help determine how reliably the model detects positive heart disease cases while reducing false positives.

## Results
The expected outcome is a model that performs well in predicting heart disease risk based on patient health data. Model performance varies with the selected algorithm and dataset quality.

Example evaluation summary:
- Accuracy: ~85%
- Precision: ~82%
- Recall: ~88%
- F1-score: ~85%

## Future Improvements
- Experiment with more advanced classifiers
- Tune hyperparameters using GridSearchCV or RandomizedSearchCV
- Add feature importance visualization
- Build a web app with Streamlit or Flask
- Deploy the model using Docker or cloud hosting
- Improve data quality and validation handling

## License
This project is open source and available under the MIT License.

## Acknowledgements
- UCI Heart Disease Dataset
- Scikit-learn
- Pandas
- NumPy
- Matplotlib / Seaborn
