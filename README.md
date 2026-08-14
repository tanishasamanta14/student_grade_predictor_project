<div align="center">

# 🎓 Student Grade Prediction System

### *Predicting Academic Success with Machine Learning*

![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.3-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.3-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.10-11557C?style=for-the-badge)
![Seaborn](https://img.shields.io/badge/Seaborn-0.13-444876?style=for-the-badge)

<br>

> **An end-to-end Machine Learning pipeline that predicts student final grades and identifies at-risk students using real-world academic data from Portuguese secondary schools.**

<br>
</div>

---

## 📋 Table of Contents

1. [Executive Summary & Problem Statement](#-problem-statement)
2. [End-to-End System Architecture & Workflow](#-architecture)
3. [Project Folder & File Map](#-project-structure)
4. [Installation & Setup Guide](#-quick-start)
5. [Complete Feature Breakdown & Dataset Overview](#-dataset-overview)
6. [Exploratory Data Analysis & Visualizations](#-exploratory-data-analysis)
7. [Model Training & Evaluation Modules](#-model-training--evaluation)
8. [Results & Feature Verification Matrix](#-results--model-performance)
9. [Feature Importance Analysis](#-feature-importance-analysis)
10. [At-Risk Student Identification](#️-at-risk-student-identification)
11. [Key Insights & Recommendations](#-key-insights--recommendations)
12. [Deployment Strategy](#-deployment-guide)
13. [Tech Stack & Architecture Components](#️-tech-stack)

---

## 📌 Problem Statement

Early identification of students who may struggle academically is critical for effective educational intervention. This project builds a **predictive system** that:

- 🎯 **Predicts final grades (G3)** on a 0–20 scale using demographic, social, and academic features
- ⚠️ **Identifies at-risk students** who may need immediate support
- 📈 **Compares 6 regression models** to find the best predictor
- 🔬 **Analyzes key factors** that influence student performance

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                   Student Grade Prediction Pipeline             │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   📥 Data Loading          ──►  student-mat.csv (395 records)   │
│          │                                                      │
│          ▼                                                      │
│   🔄 Preprocessing         ──►  LabelEncoder + StandardScaler   │
│          │                                                      │
│          ▼                                                      │
│   ✂️  Train/Test Split      ──►  80% Train / 20% Test           │
│          │                                                      │
│          ▼                                                      │
│   🤖 Model Training        ──►  6 Regression Models             │
│          │                       ├── Linear Regression          │
│          │                       ├── Ridge Regression           │
│          │                       ├── Lasso Regression           │
│          │                       ├── Random Forest ⭐           │
│          │                       ├── Gradient Boosting          │
│          │                       └── SVR (RBF Kernel)           │
│          ▼                                                      │
│   📊 Evaluation             ──►  RMSE, MAE, R² Score            │
│          │                                                      │
│          ▼                                                      │
│   🎯 Risk Assessment        ──►  HIGH / MODERATE / LOW          │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 🔄 Workflow & Use Case Diagram

```mermaid
graph TD
    %% Users / Actors
    Student([👨‍🎓 Student])
    Teacher([👨‍🏫 Educator / Admin])
    
    %% Main System
    subgraph "Student Grade Prediction System"
        UI[🖥️ Dashboard / Web UI]
        API[⚡ REST API]
        
        subgraph "Machine Learning Engine"
            Data[📊 Data Processor]
            Model[🧠 Random Forest Model]
            Risk[🎯 Risk Analyzer]
        end
    end
    
    %% User Interactions
    Teacher -->|Inputs student data| UI
    Student -->|Views prediction & insights| UI
    
    %% System Flow
    UI <-->|JSON Requests| API
    API -->|Raw Student Features| Data
    Data -->|Encoded & Scaled Features| Model
    Model -->|Predicted Final Grade| Risk
    Risk -->|Risk Level Classification| API
```

---

## 📁 Project Structure

```
student-prediction-project/
│
├── 📄 student_grade_prediction.py   # Main ML pipeline (415 lines)
├── 📊 student-mat.csv               # Math course dataset (395 students)
├── 📊 student-por.csv               # Portuguese course dataset (649 students)
├── 📝 student.txt                   # Feature documentation & descriptions
├── 📜 student-merge.R               # R script for merging datasets
├── 📋 requirements.txt              # Python dependencies
├── 📖 README.md                     # Project documentation (this file)
│
├── 🖼️ data_exploration.png          # Generated: EDA visualizations
├── 🖼️ model_performance.png         # Generated: Model comparison plots
├── 🖼️ feature_importance.png        # Generated: Feature importance chart
│
└── 🗂️ venv/                         # Python virtual environment
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- pip package manager

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/tanishasamanta14/student_grade_predictor_project.git
cd student_grade_predictor_project

# 2. Create virtual environment
python -m venv venv

# 3. Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt
```

### Run the Prediction System

```bash
python student_grade_prediction.py
```

> **Note:** On Windows, if you encounter Unicode errors, run with:
> ```bash
> set PYTHONIOENCODING=utf-8
> python student_grade_prediction.py
> ```

---

## 📊 Dataset Overview

The dataset contains **395 student records** from two Portuguese secondary schools, with **33 attributes** covering:

| Category | Features | Examples |
|----------|----------|---------|
| 🏫 **School** | 2 | School name, address type |
| 👤 **Demographics** | 4 | Age, sex, family size, parent status |
| 👨‍👩‍👧 **Family** | 5 | Parent education, parent jobs, guardian |
| 📚 **Academic** | 6 | Study time, failures, school support, paid classes |
| 🎯 **Lifestyle** | 7 | Activities, internet, romantic, going out, alcohol |
| ❤️ **Health** | 2 | Health status, absences |
| 📝 **Grades** | 3 | G1 (period 1), G2 (period 2), **G3 (final - TARGET)** |

<details>
<summary><b>📋 Click to view all 33 features</b></summary>

| # | Feature | Description | Type |
|---|---------|-------------|------|
| 1 | `school` | Student's school (GP or MS) | Binary |
| 2 | `sex` | Student's sex (F or M) | Binary |
| 3 | `age` | Student's age (15–22) | Numeric |
| 4 | `address` | Home address type (Urban/Rural) | Binary |
| 5 | `famsize` | Family size (≤3 or >3) | Binary |
| 6 | `Pstatus` | Parent's cohabitation status | Binary |
| 7 | `Medu` | Mother's education (0–4) | Numeric |
| 8 | `Fedu` | Father's education (0–4) | Numeric |
| 9 | `Mjob` | Mother's job | Nominal |
| 10 | `Fjob` | Father's job | Nominal |
| 11 | `reason` | Reason to choose school | Nominal |
| 12 | `guardian` | Student's guardian | Nominal |
| 13 | `traveltime` | Home to school travel time (1–4) | Numeric |
| 14 | `studytime` | Weekly study time (1–4) | Numeric |
| 15 | `failures` | Number of past class failures | Numeric |
| 16 | `schoolsup` | Extra educational support | Binary |
| 17 | `famsup` | Family educational support | Binary |
| 18 | `paid` | Extra paid classes | Binary |
| 19 | `activities` | Extra-curricular activities | Binary |
| 20 | `nursery` | Attended nursery school | Binary |
| 21 | `higher` | Wants higher education | Binary |
| 22 | `internet` | Internet access at home | Binary |
| 23 | `romantic` | In a romantic relationship | Binary |
| 24 | `famrel` | Family relationship quality (1–5) | Numeric |
| 25 | `freetime` | Free time after school (1–5) | Numeric |
| 26 | `goout` | Going out with friends (1–5) | Numeric |
| 27 | `Dalc` | Workday alcohol consumption (1–5) | Numeric |
| 28 | `Walc` | Weekend alcohol consumption (1–5) | Numeric |
| 29 | `health` | Current health status (1–5) | Numeric |
| 30 | `absences` | Number of school absences (0–93) | Numeric |
| 31 | `G1` | First period grade (0–20) | Numeric |
| 32 | `G2` | Second period grade (0–20) | Numeric |
| 33 | `G3` | **Final grade (0–20) — TARGET** | Numeric |

</details>

> **⚡ Note:** `G1` and `G2` are excluded from features during training to prevent data leakage and ensure the model is useful for **early intervention** (before intermediate grades are available).

---

## 🔍 Exploratory Data Analysis

<div align="center">

![Data Exploration](data_exploration.png)

</div>

### Key Findings from EDA

| Insight | Details |
|---------|---------|
| 📊 **Grade Distribution** | Mean grade = **10.42/20** (just above passing), with a spike at **0** suggesting dropouts |
| ⏰ **Study Time Impact** | Students studying **5–10 hours/week** achieve the highest average grades |
| ❌ **Failure Impact** | Students with **0 past failures** average **11.1**, vs **5.9** for those with 3 failures |
| 📈 **No Missing Data** | Dataset is clean with **zero missing values** across all 33 features |

---

## 🤖 Model Training & Evaluation

### Models Compared

Six regression models were trained and evaluated using **5-fold cross-validation**:

| Model | Configuration |
|-------|--------------|
| Linear Regression | Standard OLS |
| Ridge Regression | L2 regularization, α = 1.0 |
| Lasso Regression | L1 regularization, α = 0.1 |
| **Random Forest** ⭐ | 100 trees, max_depth = 10 |
| Gradient Boosting | 100 estimators, max_depth = 5 |
| SVR | RBF kernel, C = 10 |

---

## 📈 Results & Model Performance

<div align="center">

![Model Performance](model_performance.png)

</div>

### Performance Comparison

<div align="center">

| Rank | Model | RMSE ↓ | MAE ↓ | R² Score ↑ | CV RMSE |
|:----:|-------|:------:|:-----:|:---------:|:-------:|
| 🥇 | **Gradient Boosting** | **3.68** | **2.86** | **0.3398** | 4.10 |
| 🥈 | **Random Forest** ⭐ | **3.70** | **3.00** | **0.3319** | **3.85** |
| 🥉 | SVR | 4.17 | 3.35 | 0.1516 | 4.26 |
| 4 | Lasso Regression | 4.25 | 3.44 | 0.1182 | 4.40 |
| 5 | Ridge Regression | 4.30 | 3.49 | 0.0965 | 4.51 |
| 6 | Linear Regression | 4.31 | 3.49 | 0.0957 | 4.51 |

</div>

> ⭐ **Random Forest** was selected as the best model based on the **lowest cross-validation RMSE (3.85)**, indicating the most consistent performance across different data splits.

### Metric Definitions

| Metric | What It Measures | Ideal Value |
|--------|-----------------|-------------|
| **RMSE** | Root Mean Squared Error — average prediction error magnitude | Lower is better |
| **MAE** | Mean Absolute Error — average absolute deviation from actual grade | Lower is better |
| **R² Score** | Proportion of variance explained by the model | Closer to 1.0 |
| **CV RMSE** | Cross-validated RMSE — robustness across data splits | Lower is better |

---

## 🎯 Feature Importance Analysis

<div align="center">

![Feature Importance](feature_importance.png)

</div>

### Top 10 Most Influential Features

<div align="center">

| Rank | Feature | Importance | Description | Impact |
|:----:|---------|:----------:|-------------|--------|
| 🥇 | **absences** | **20.0%** | School absences | 📉 More absences → Lower grades |
| 🥈 | **failures** | **15.0%** | Past class failures | 📉 More failures → Lower grades |
| 3 | health | 5.3% | Health status | 📈 Better health → Better grades |
| 4 | goout | 5.1% | Going out frequency | 📉 More going out → Lower grades |
| 5 | age | 4.3% | Student age | 📉 Older students → Lower grades |
| 6 | Mjob | 3.5% | Mother's job | Varies by occupation |
| 7 | Fjob | 3.3% | Father's job | Varies by occupation |
| 8 | studytime | 3.3% | Weekly study time | 📈 More study → Better grades |
| 9 | freetime | 3.1% | Free time | Moderate impact |
| 10 | Fedu | 2.8% | Father's education | 📈 Higher education → Better grades |

</div>

> **💡 Key Insight:** `absences` (20%) and `failures` (15%) together account for **35% of predictive power** — far outweighing all other features combined. This suggests **attendance** and **early academic support** are the most critical factors for student success.

---

## ⚠️ At-Risk Student Identification

The system classifies students into three risk categories based on predicted final grades:

<div align="center">

| Risk Level | Criteria | Students | Percentage | Action Required |
|:----------:|----------|:--------:|:----------:|----------------|
| 🔴 **HIGH RISK** | Predicted grade < 10 | **21** | **26.6%** | 🚨 Immediate intervention needed |
| 🟡 **MODERATE RISK** | Predicted grade 10–12 | **34** | **43.0%** | ⚡ Extra support recommended |
| 🟢 **LOW RISK** | Predicted grade > 12 | **24** | **30.4%** | ✅ On track |

</div>

```
Risk Distribution (Test Set: 79 Students)
═══════════════════════════════════════════

🔴 HIGH RISK     ████████████████░░░░░░░░░░░░░░░░░░░░░░░░  26.6%  (21 students)
🟡 MODERATE RISK ██████████████████████████░░░░░░░░░░░░░░░░  43.0%  (34 students)
🟢 LOW RISK      ██████████████████░░░░░░░░░░░░░░░░░░░░░░░░  30.4%  (24 students)
```

---

## 💡 Key Insights & Recommendations

<table>
<tr>
<td width="50%">

### 📊 For Educators
- **Attendance is critical** — absences are the #1 predictor
- **Early failures compound** — students with past failures need immediate support
- **Study time matters** — 5–10 hours/week is the sweet spot
- **Social factors play a role** — going out frequency correlates with lower grades

</td>
<td width="50%">

### 🔬 For Data Scientists
- R² of **0.33** without G1/G2 shows demographics alone have moderate predictive power
- **Ensemble methods** (Random Forest, Gradient Boosting) significantly outperform linear models
- Including **G1/G2** would boost R² dramatically but defeats the purpose of early prediction
- Feature importance shows a **long tail** — many small factors contribute together

</td>
</tr>
</table>

---

## 🚀 Deployment Guide

Want to make this project accessible to others? Here are **4 ways to deploy** — from easiest to most production-ready:

---

### 🟢 Option 1: Streamlit App (Easiest — Recommended for Beginners)

Deploy an interactive web dashboard in **under 5 minutes**.

<details>
<summary><b>📋 Click for full Streamlit setup</b></summary>

**1. Install Streamlit:**
```bash
pip install streamlit
```

**2. Create `app.py`:**
```python
import streamlit as st
import pandas as pd
import numpy as np
from student_grade_prediction import StudentGradePredictor

st.set_page_config(page_title="🎓 Student Grade Predictor", layout="wide")
st.title("🎓 Student Grade Prediction System")
st.markdown("Predict student performance using Machine Learning")

# Sidebar for student input
st.sidebar.header("📝 Enter Student Details")
age = st.sidebar.slider("Age", 15, 22, 17)
studytime = st.sidebar.selectbox("Weekly Study Time", [1, 2, 3, 4],
    format_func=lambda x: {1: "<2 hrs", 2: "2-5 hrs", 3: "5-10 hrs", 4: ">10 hrs"}[x])
failures = st.sidebar.selectbox("Past Failures", [0, 1, 2, 3])
absences = st.sidebar.slider("Number of Absences", 0, 93, 5)

# Train model & show results
predictor = StudentGradePredictor()
df = predictor.load_data('student-mat.csv')

if df is not None:
    col1, col2 = st.columns(2)
    with col1:
        st.image("data_exploration.png", caption="Data Exploration")
    with col2:
        st.image("model_performance.png", caption="Model Performance")
    st.image("feature_importance.png", caption="Feature Importance Analysis")
```

**3. Run locally:**
```bash
streamlit run app.py
```

**4. Deploy to Streamlit Cloud (free):**
- Push your code to GitHub
- Go to [share.streamlit.io](https://share.streamlit.io)
- Connect your GitHub repo → Select `app.py` → Click **Deploy**

🔗 Your app will be live at: `https://your-app-name.streamlit.app`

</details>

---

### 🔵 Option 2: Flask REST API

Expose the model as a **REST API** for integration with other apps.

<details>
<summary><b>📋 Click for full Flask API setup</b></summary>

**1. Install Flask:**
```bash
pip install flask flask-cors
```

**2. Create `api.py`:**
```python
from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from student_grade_prediction import StudentGradePredictor

app = Flask(__name__)
CORS(app)

# Train model on startup
predictor = StudentGradePredictor()
df = predictor.load_data('student-mat.csv')
df_processed = predictor.preprocess_data(df, is_training=True)
X, y = predictor.prepare_features(df_processed)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
predictor.scaler.fit(X_train)
X_train_scaled = predictor.scaler.transform(X_train)
predictor.train_models(X_train_scaled, y_train)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    # Process input and return prediction
    prediction = float(predictor.best_model.predict([list(data.values())])[0])
    risk = "HIGH RISK" if prediction < 10 else "MODERATE RISK" if prediction < 12 else "LOW RISK"
    return jsonify({
        'predicted_grade': round(prediction, 2),
        'risk_level': risk,
        'model_used': predictor.best_model_name
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'model': predictor.best_model_name})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
```

**3. Run the API:**
```bash
python api.py
```

**4. Test the API:**
```bash
curl http://localhost:5000/health
```

</details>

---

### 🟣 Option 3: Docker Container

Package everything into a **portable Docker container**.

<details>
<summary><b>📋 Click for full Docker setup</b></summary>

**1. Create `Dockerfile`:**
```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONIOENCODING=utf-8
ENV MPLBACKEND=Agg

EXPOSE 8501

CMD ["python", "student_grade_prediction.py"]
```

**2. Build & Run:**
```bash
# Build the image
docker build -t student-grade-predictor .

# Run the container
docker run -p 8501:8501 student-grade-predictor
```

**3. For Streamlit deployment with Docker:**
```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt streamlit

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

</details>

---

### 🟠 Option 4: Cloud Platforms (Render / Heroku / Railway)

Deploy to the cloud for **public access**.

<details>
<summary><b>📋 Click for cloud deployment steps</b></summary>

#### Deploy to Render (Free Tier Available)

**1. Create `render.yaml`:**
```yaml
services:
  - type: web
    name: student-grade-predictor
    runtime: python
    buildCommand: pip install -r requirements.txt && pip install streamlit
    startCommand: streamlit run app.py --server.port $PORT --server.address 0.0.0.0
    envVars:
      - key: PYTHONIOENCODING
        value: utf-8
```

**2. Steps:**
- Push code to GitHub
- Go to [render.com](https://render.com) → **New Web Service**
- Connect your GitHub repo
- Render auto-detects `render.yaml` → Click **Deploy**

#### Deploy to Heroku

**1. Create `Procfile`:**
```
web: streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

**2. Create `setup.sh`:**
```bash
mkdir -p ~/.streamlit/
echo "[server]
headless = true
port = $PORT
enableCORS = false
" > ~/.streamlit/config.toml
```

**3. Deploy:**
```bash
heroku login
heroku create student-grade-predictor
git push heroku main
```

#### Deploy to Railway

- Go to [railway.app](https://railway.app)
- Click **New Project** → **Deploy from GitHub**
- Select your repo → Railway auto-deploys! 🚀

</details>

---

### 📊 Deployment Comparison

<div align="center">

| Platform | Difficulty | Free Tier | Best For |
|:--------:|:----------:|:---------:|----------|
| 🟢 **Streamlit Cloud** | ⭐ Easy | ✅ Yes | Interactive dashboards, quick demos |
| 🔵 **Flask API** | ⭐⭐ Medium | — | Backend integration, microservices |
| 🟣 **Docker** | ⭐⭐ Medium | — | Consistent environments, team sharing |
| 🟠 **Render** | ⭐ Easy | ✅ Yes | Production web apps, auto-deploy |
| 🟠 **Heroku** | ⭐⭐ Medium | ⚠️ Limited | Production apps, add-ons ecosystem |
| 🟠 **Railway** | ⭐ Easy | ✅ Yes | Fast prototyping, instant deploy |

</div>

> 💡 **Recommendation:** Start with **Streamlit Cloud** for the fastest deployment. Move to **Docker + Render** when you need production-grade hosting.

---

## 🛠️ Tech Stack

<div align="center">

| Technology | Version | Purpose |
|:----------:|:-------:|---------|
| ![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) | 3.14 | Core programming language |
| ![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white) | 2.3 | Data manipulation & analysis |
| ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white) | 2.3 | Numerical computing |
| ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white) | 1.7 | Machine learning models |
| ![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square) | 3.10 | Data visualization |
| ![Seaborn](https://img.shields.io/badge/Seaborn-444876?style=flat-square) | 0.13 | Statistical visualization |

</div>

---

## 📚 Dataset Source

This project uses the **Student Performance Dataset** from the UCI Machine Learning Repository:

> **P. Cortez and A. Silva.** *"Using Data Mining to Predict Secondary School Student Performance."*  
> In A. Brito and J. Teixeira (Eds.), Proceedings of 5th FUture BUsiness TEChnology Conference (FUBUTEC 2008), pp. 5-12, Porto, Portugal, April 2008.

🔗 [UCI ML Repository — Student Performance Dataset](https://archive.ics.uci.edu/ml/datasets/Student+Performance)

---

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. 🍴 **Fork** the repository
2. 🌿 **Create** a feature branch (`git checkout -b feature/AmazingFeature`)
3. 💾 **Commit** your changes (`git commit -m 'Add AmazingFeature'`)
4. 📤 **Push** to the branch (`git push origin feature/AmazingFeature`)
5. 📬 **Open** a Pull Request

---

## 📄 License

This project is open source and available for educational purposes.

---

<div align="center">

**⭐ If you found this project helpful, please give it a star! ⭐**

<br>

Made with ❤️ for Education & Machine Learning

</div>
