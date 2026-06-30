# ❤️ Disease Prediction from Medical Data using Machine Learning

## 📌 Project Overview

This project predicts the likelihood of **Heart Disease** using Machine Learning techniques based on patient medical data. Multiple classification algorithms are trained and compared to identify the best-performing model. An interactive **Streamlit web application** allows users to enter patient information and receive real-time predictions along with the probability of heart disease.

---

## 🎯 Objective

- Predict the possibility of heart disease using patient medical records.
- Compare multiple Machine Learning classification algorithms.
- Build an interactive web application for real-time prediction.
- Save the trained model for future use.

---

## 📂 Dataset

- **Dataset:** UCI Heart Disease Dataset
- **Target Variable:** Heart Disease (0 = No Disease, 1 = Disease)

### Features

- Age
- Sex
- Chest Pain Type
- Resting Blood Pressure
- Cholesterol
- Fasting Blood Sugar
- Resting ECG
- Maximum Heart Rate
- Exercise-Induced Angina
- Oldpeak
- Slope
- Number of Major Vessels
- Thal

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Streamlit

---

## 🤖 Machine Learning Models

- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest Classifier
- XGBoost Classifier

---

## 📊 Model Evaluation

The models were evaluated using:

- Accuracy Score
- Classification Report
- Confusion Matrix
- Feature Importance
- Accuracy Comparison Graph

---

## ✨ Features

- Interactive Streamlit Web Application
- Real-Time Heart Disease Prediction
- Heart Disease Probability (%)
- Patient Details Summary
- Download Prediction Report (CSV)
- Accuracy Comparison of Multiple Models
- Feature Importance Visualization
- Confusion Matrix Visualization
- Trained Model & Scaler Saved using Joblib

---

# 🖼️ Project Screenshots

## 🏠 Home Page

![Home Page](images/home_page.png)

---

## ❤️ Prediction Result

![Prediction Result](images/prediction_result.png)

---

## 📊 Accuracy Comparison

![Accuracy Comparison](images/model_comparison.png)

---

## 📉 Confusion Matrix

![Confusion Matrix](images/confusion_matrix.png)

---

## 📈 Feature Importance

![Feature Importance](images/feature_importance.png)

---

## 📁 Project Structure

```text
Disease_Prediction_From_Medical_Data/
│
├── data/
│   └── heart.csv
│
├── images/
│   ├── home_page.png
│   ├── prediction_result.png
│   ├── model_comparison.png
│   ├── confusion_matrix.png
│   └── feature_importance.png
│
├── app.py
├── train_model.py
├── predict.py
├── heart_disease_model.pkl
├── scaler.pkl
├── requirements.txt
└── README.md
```

---

## ▶️ Installation

```bash
git clone https://github.com/your-username/Disease_Prediction_From_Medical_Data.git

cd Disease_Prediction_From_Medical_Data

pip install -r requirements.txt
```

---

## ▶️ Run the Project

### Train the Model

```bash
python train_model.py
```

### Run Streamlit App

```bash
streamlit run app.py
```

---

## 📈 Results

- Successfully trained and compared four Machine Learning models.
- Random Forest achieved the best performance.
- Built a user-friendly Streamlit application.
- Displays prediction probability and allows report download.
- Saves trained model and scaler for future predictions.

---

## 🚀 Future Improvements

- Multiple Disease Prediction
- Hyperparameter Tuning
- Cloud Deployment
- User Authentication
- Patient History Database
- Dashboard with Advanced Visualizations

---

## 👩‍💻 Author

**Vanshika Varshney**

Machine Learning | Python | Data Science
