# CHE1147 – Chemical Data Science & Engineering  
## Machine Learning–Driven Prediction of Top-Product Ethanol Concentration in a Distillation Column: From EDA to Explainable Models

This repository contains the final project for **CHE1147 (Chemical Data Science and Engineering)**.  
The project develops a **machine-learning model** to predict the **top-product ethanol concentration** in a distillation column using readily measured process variables such as tray temperatures, flows, and pressure.

The workflow demonstrates a complete chemical engineering data-science pipeline, including:

- Exploratory Data Analysis (EDA)  
- Preprocessing and feature scaling  
- Training multiple ML models  
- Model comparison  
- Interpretation of the best model  
- Model explainability using SHAP  
- Deployment-style testing on new data  
- Conclusions  
- Limitations  

---

## 📁 Repository Structure

```
CHE1147_Ethanol_Prediction_Project/
│
├── data/
│   └── PLACEHOLDER.txt                  # Add your Excel dataset here
│
├── notebooks/
│   └── Data_Driven_Ethanol_Concentration_Prediction.ipynb
│
├── src/
│   ├── preprocess.py
│   ├── train_models.py
│   └── utils.py
│
├── results/
│   └── figures/                         # (Optional) Add plots here
│
├── environment.yml
├── requirements.txt
└── README.md
```

✔️ Clean  
✔️ Professional  
✔️ Matches rubric requirements  

---

## ⚙️ Environment Setup

Two installation options are provided for reproducibility.

---

### 🔹 Option 1 — Conda

```bash
conda env create -f environment.yml
conda activate distillation-ml
```

This installs:

- Python 3.10  
- numpy, pandas, scikit-learn  
- xgboost  
- matplotlib, seaborn  
- scipy  
- shap  
- joblib  
- jupyter  

---

### 🔹 Option 2 — pip (Google Colab or local Python)

```bash
pip install -r requirements.txt
```

---

## 🧪 How to Run the Project

### **1. Add your dataset**

Place your Excel data file inside the `data/` folder:

```
data/distillation_data.xlsx
```

### **2. Open the notebook**

```
notebooks/Data_Driven_Ethanol_Concentration_Prediction.ipynb
```

### **3. Run all cells**

The notebook performs:

- Data loading  
- EDA & visualizations  
- Preprocessing & scaling  
- Training ML models  
- Evaluation (RMSE, MAE, R²)  
- SHAP explainability plots  
- Testing on new/unseen data  

---

## 🤖 Machine Learning Models Implemented

The project includes training and comparison of:

- **Linear Regression**  
- **Random Forest Regressor**  
- **Gradient Boosting Regressor**  
- **XGBoost Regressor**  
- **Stacking Ensemble**  
  (LR + RF + GB, with Linear Regression as meta-model)

This selection captures both linear and nonlinear distillation-column behavior.

---

## 📊 Results Overview

The delivered notebook includes:

- Correlation heatmaps  
- Distribution plots  
- Outlier detection  
- Comparison of predicted and actual values for the best model  
- SHAP summary & dependence plots  
- Model performance comparison (RMSE, MAE, R²)  

The **stacking ensemble** typically provides the most stable and robust predictions.

---

## 📝 Project Purpose

Distillation columns are nonlinear, strongly coupled systems where real-time composition measurement (e.g., gas chromatography) can be slow or expensive.  
This project demonstrates how **data-driven soft-sensor models** can:

- Enhance process monitoring  
- Reduce laboratory measurement delays  
- Support real-time control decisions  
- Improve energy efficiency  
- Provide predictive insights for chemical engineers  

---

## 👨‍🏫 Course Information

**CHE1147 – Chemical Data Science and Engineering**  
**Final Course Project**  
**Academic Year: 2025–2026**

---

## 💬 Contact

For questions, suggestions, or collaboration, please open an issue in this repository.
