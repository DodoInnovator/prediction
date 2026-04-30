"""
=============================================================================
Project Title: Predictive Modeling of Water Quality Using Machine Learning
Target: MCA Project Submission - Chandigarh University
Tech Stack: Python, Pandas, Scikit-Learn, Seaborn, Matplotlib
=============================================================================
"""

# ---------------------------------------------------------------------------
# 1. Import Required Libraries[cite: 1, 2]
# ---------------------------------------------------------------------------
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

def main():
    # -----------------------------------------------------------------------
    # 2. Data Ingestion[cite: 1, 2]
    # -----------------------------------------------------------------------
    # Load the specific Brisbane dataset referenced in the project
    file_path = 'brisbane_water_quality.csv'
    df = pd.read_csv(file_path)
    print(f"Dataset Loaded Successfully. Total records: {len(df)}")

    # -----------------------------------------------------------------------
    # 3. Preprocessing & Data Cleaning[cite: 1, 2]
    # -----------------------------------------------------------------------
    # Remove sensor quality flags and non-predictive metadata[cite: 2]
    cols_to_drop = [col for col in df.columns if '[quality]' in col]
    cols_to_drop.extend(['Timestamp', 'Record number', 'Average Water Speed', 'Average Water Direction'])
    df_clean = df.drop(columns=cols_to_drop)

    # Impute missing values using the statistical median to preserve distribution[cite: 2]
    df_clean = df_clean.fillna(df_clean.median())
    print("Data Cleaning Complete: Irrelevant columns removed and missing values imputed.")

    # -----------------------------------------------------------------------
    # 4. Feature Engineering: Define Water Safety[cite: 1, 2]
    # -----------------------------------------------------------------------
    # Creating a synthetic target 'Is_Safe' based on environmental standards:
    # pH (6.5-8.5), Turbidity (<= 5.0), and Dissolved Oxygen (>= 6.5)[cite: 1]
    df_clean['Is_Safe'] = (
        (df_clean['pH'] >= 6.5) & (df_clean['pH'] <= 8.5) &
        (df_clean['Turbidity'] <= 5.0) &
        (df_clean['Dissolved Oxygen'] >= 6.5)
    ).astype(int)

    # -----------------------------------------------------------------------
    # 5. Model Training (Random Forest)[cite: 1, 2]
    # -----------------------------------------------------------------------
    # Split data into features (X) and target (y)
    X = df_clean.drop('Is_Safe', axis=1)
    y = df_clean['Is_Safe']

    # 80/20 Train-Test Split[cite: 2]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Build and fit the Random Forest Classifier[cite: 1, 2]
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    print("Machine Learning Model Training Complete.")

    # -----------------------------------------------------------------------
    # 6. Evaluation & Results[cite: 1, 2]
    # -----------------------------------------------------------------------
    predictions = model.predict(X_test)

    print("\n--- Model Performance Report ---")
    print(f"Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%")
    print("\nClassification Matrix:")
    print(classification_report(y_test, predictions))

    # -----------------------------------------------------------------------
    # 7. Visualization[cite: 1, 2]
    # -----------------------------------------------------------------------
    plt.figure(figsize=(12, 10))
    sns.heatmap(df_clean.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Correlation Matrix of Brisbane Water Quality Factors")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
