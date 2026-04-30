# 💧 Water Quality Prediction using Machine Learning

## 📌 Project Overview
This project is a predictive machine learning pipeline designed to automatically classify municipal water safety using high-frequency environmental sensor data. Built as part of an MCA (Master of Computer Applications) program, the system shifts water quality assessment from manual laboratory testing to automated, algorithmic prediction. 

The model processes the **Brisbane Water Quality Dataset**, handles raw sensor noise, and utilizes a **Random Forest Classifier** to identify complex correlations between chemical properties and overall water safety.

## ✨ Key Features
* **Automated Data Sanitization:** Programmatically identifies and drops hardware error flags and handles missing `NaN` values via statistical median imputation.
* **Algorithmic Feature Engineering:** Synthesizes a binary `Is_Safe` target variable based on established environmental thresholds (pH, Turbidity, and Dissolved Oxygen).
* **High-Accuracy Classification:** Utilizes an ensemble learning approach (Random Forest) to map non-linear relationships, achieving 1.00 Precision, Recall, and F1-Scores on the test data.
* **Visual Analytics:** Automatically generates Seaborn correlation heatmaps to visualize the thermodynamic and chemical interactions within the water system.

## 🛠️ Tech Stack
* **Language:** Python 3.10+
* **Data Manipulation:** `pandas`, `numpy`
* **Machine Learning:** `scikit-learn`
* **Data Visualization:** `matplotlib`, `seaborn`
* **Environment:** Google Colab / Jupyter Notebooks

## 📊 Dataset
This project utilizes the **Brisbane Water Quality** `.csv` dataset, which contains over 30,000 historical rows of continuous variables, including:
* Chlorophyll (µg/L)
* Temperature (°C)
* Dissolved Oxygen (mg/L)
* pH
* Salinity (PSU)
* Specific Conductance (µS/cm)
* Turbidity (NTU)

## 🚀 Installation and Usage

**1. Clone the repository:**
```bash
git clone https://github.com/yourusername/water-quality-prediction.git
cd water-quality-prediction
