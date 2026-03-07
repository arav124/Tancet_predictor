# 🎓 TANCET College Predictor

A machine learning based web application that predicts the most likely colleges for MCA admission through TANCET based on historical allotment data.

The system uses an XGBoost classification model trained on previous TANCET counselling data to estimate the probability of admission to different colleges.

---

## 🚀 Features

- Predicts **Top K colleges** based on:
  - TANCET Mark
  - Rank
  - Community
  - Year
- Displays **probability for each predicted college**
- Interactive **Streamlit web interface**
- Uses **historical allotment data (2022–2025)**

---

## 🧠 Machine Learning Model

Model Used:
- **XGBoost Classifier**

Input Features:
- TANCET Mark
- Rank
- Community
- Year

Output:
- Probability distribution across colleges
- Top K predicted colleges

---

## 🛠 Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- XGBoost

---

## 📂 Project Structure

```
Tancet_predictor
│
├── app
│   └── streamlit_app.py
│
├── data
│   ├── raw
│   └── processed
│
├── models
│   ├── xgb_model.pkl
│   ├── le_college.pkl
│   └── le_community.pkl
│
├── src
│
├── reports
│
├── requirements.txt
├── college_mapping.csv
└── README.md
```

## ▶️ How to Run the Project

### 1 Install dependencies


pip install -r requirements.txt


### 2 Run the Streamlit app


streamlit run app/streamlit_app.py


---

## 📊 Data Source

TANCET MCA counselling allotment lists from multiple years were used to build the dataset.

---

## ⚠️ Disclaimer

This tool provides **predictions based on historical data** and should be used only for guidance.  
Actual admission depends on official counselling results.

---

## 👨‍💻 Author

Aravind Murugesan  
Machine Learning / Data Analytics Enthusiast