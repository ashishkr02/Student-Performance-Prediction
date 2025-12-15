# 🎓 Student Performance Prediction using Machine Learning

This project predicts whether a student will **Pass or Fail** based on academic
and behavioral features using Machine Learning classification algorithms.

---

## 🚀 Project Overview
The objective of this project is to apply predictive analytics techniques on
student data and identify the best-performing classification model.

Multiple supervised machine learning algorithms were trained and evaluated,
and the **Decision Tree classifier** achieved the highest accuracy.

---

## 📊 Dataset Information
- Dataset Name: Student_Performance.csv
- Domain: Education
- Type: Classification
- Records: 1000+ (approx.)
- Target Variable: Result (Pass / Fail)

---

## 🧠 Algorithms Implemented
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Naive Bayes
- Support Vector Machine (SVM)
- Decision Tree ✅ (Best Model)

---

## 📈 Model Evaluation
- Accuracy Score
- Confusion Matrix
- Model comparison using bar graph

---

## 🛠 Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib & Seaborn
- Streamlit

---

## 🌐 Streamlit Web Application
An interactive web application was developed using Streamlit where users can
input student details and get real-time prediction results using the trained
Decision Tree model.

---

## ▶️ How to Run the Project

```bash
pip install -r requirements.txt
streamlit run web.py
