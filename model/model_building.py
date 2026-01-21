import pandas as pd
import numpy as np
import pickle

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def main():
    # 1. Load dataset
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["diagnosis"] = data.target

    # 2. Select ONLY allowed features (choose 5)
    selected_features = [
        "mean radius",
        "mean texture",
        "mean perimeter",
        "mean area",
        "mean smoothness"
    ]

    X = df[selected_features]
    y = df["diagnosis"]

    # 3. Check for missing values
    if X.isnull().sum().any():
        X = X.fillna(X.mean())

    # 4. Encode target variable
    y = y.map({0: "Malignant", 1: "Benign"})
    encoder = LabelEncoder()
    y = encoder.fit_transform(y)

    # 5. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 6. Feature scaling (MANDATORY)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 7. Train model (Logistic Regression)
    model = LogisticRegression()
    model.fit(X_train_scaled, y_train)

    # 8. Evaluate model
    y_pred = model.predict(X_test_scaled)

    print("Model Evaluation Metrics")
    print("-------------------------")
    print("Accuracy :", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall   :", recall_score(y_test, y_pred))
    print("F1-score :", f1_score(y_test, y_pred))

    # 9. Save model
    with open("breast_cancer_model.pkl", "wb") as file:
        pickle.dump((model, scaler), file)

    print("\nModel saved as breast_cancer_model.pkl")

    # 10. Reload model and test prediction
    with open("breast_cancer_model.pkl", "rb") as file:
        loaded_model, loaded_scaler = pickle.load(file)

    sample = X_test.iloc[0].values.reshape(1, -1)
    sample_scaled = loaded_scaler.transform(sample)
    prediction = loaded_model.predict(sample_scaled)

    result = "Benign" if prediction[0] == 1 else "Malignant"
    print("Reloaded model prediction (sample test):", result)


if __name__ == "__main__":
    main()
