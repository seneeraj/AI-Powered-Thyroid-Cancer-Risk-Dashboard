# 🧬 AI-Powered Thyroid Cancer Risk Analysis System

An end-to-end **Machine Learning + Streamlit application** designed to analyze clinical and demographic data to predict thyroid cancer risk and assist in early detection.

---

## 🚀 Project Overview

This project explores thyroid cancer risk using real-world clinical data and builds an **AI-powered clinical decision support system**.

It identifies limitations in traditional risk scoring systems and improves detection using **machine learning + explainable AI**.

---

## 🎯 Key Objectives

- Analyze distribution of malignancy across clinical features  
- Identify flaws in existing thyroid risk scoring systems  
- Handle missing values and outliers in medical data  
- Build a predictive ML model (XGBoost)  
- Improve recall for malignant cases (reduce false negatives)  
- Provide explainable predictions using SHAP  

---

## 📊 Key Insights

- ⚠️ **27,000+ malignant patients were misclassified** as low/medium risk  
- 🧬 Radiation exposure & nodule size are strong predictors  
- 🤖 ML model improved detection significantly  
- 📉 False negatives reduced by ~50%  

---

## 🧠 Machine Learning Model

- Algorithm: **XGBoost Classifier**
- Features Used:
  - Age, Gender  
  - TSH, T3, T4 Levels  
  - Nodule Size  
  - Radiation Exposure  
  - Family History  
  - Smoking, Obesity, Diabetes  
  - Iodine Deficiency  

---

## 📈 Model Performance

| Metric | Value |
|------|------|
| Accuracy | ~60% |
| Recall (Malignant) | ~65% |
| Focus | High Recall (Medical Priority) |

---

## 🖥️ Streamlit Application Features

- 🧾 Patient clinical data input (interactive sidebar)
- 🔍 Real-time cancer risk prediction  
- 📊 Risk probability visualization  
- 🧠 Explainable AI (SHAP / Feature Importance)  
- ⚡ Fast and lightweight interface  

---

## 🧩 Project Structure

```

thyroid-cancer-ai/
│
├── app.py                 # Streamlit application
├── requirements.txt       # Dependencies
│
├── data/
│   └── thyroid.csv        # Dataset
│
├── models/
│   └── model.pkl          # Trained ML model
│
├── src/
│   ├── preprocess.py      # Data preprocessing
│   ├── train.py           # Model training
│   ├── predict.py         # Prediction logic
│   └── explain.py         # SHAP explainability
│
└── README.md

````

---

## ⚙️ Installation & Setup

### 1. Clone Repository
```bash
git clone https://github.com/your-username/thyroid-cancer-ai.git
cd thyroid-cancer-ai
````

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🧠 Train Model

```bash
python src/train.py
```

This will generate:

```
models/model.pkl
```

---

## 🚀 Run Application Locally

```bash
streamlit run app.py
```

Open in browser:

```
http://localhost:8501
```

---

## ☁️ Deployment (Streamlit Cloud)

1. Push project to GitHub
2. Go to **Streamlit Cloud**
3. Select repository
4. Choose `app.py`
5. Click **Deploy**

---

## 📦 Requirements

* Python 3.9+ (Cloud uses latest)
* pandas
* numpy
* scikit-learn
* xgboost
* streamlit
* plotly
* matplotlib
* shap (optional)
* imblearn

---

## 🧠 Explainability

* SHAP (if supported)
* Feature Importance fallback (always available)

---

## ⚠️ Limitations

* Model trained on structured dataset only
* Performance depends on data quality
* Not a substitute for medical diagnosis

---

## 🚀 Future Enhancements

* 📄 PDF medical report upload & auto extraction
* 🧾 Auto-generated patient report (PDF)
* 📊 Multi-patient dashboard
* 🤖 Integration with AI Health Coach system
* 🌍 Multilingual support

---

## 💡 Real-World Applications

* Hospital triage systems
* Clinical decision support tools
* Rural healthcare screening
* Preventive health platforms

---

## 📚 References

* American Cancer Society
* SEER Cancer Database
* Kaggle Thyroid Cancer Dataset
* Research papers (2024–2025)

---

## ⚡ Author

**Neeraj Bhatia**
AI & Data Science Enthusiast

---

## ⭐ Support

If you found this project useful:

* ⭐ Star the repo
* 🍴 Fork it
* 🚀 Share it

---

## ⚠️ Disclaimer

This project is for **educational and research purposes only**.
Always consult a qualified medical professional for diagnosis.

```