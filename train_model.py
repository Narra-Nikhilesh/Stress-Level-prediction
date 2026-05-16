import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Load dataset
# Replace filename with your actual dataset name
# Example: dataset_stress.csv

df = pd.read_csv("dataset_stress.csv")

# Features and target
X = df.drop("stress_level", axis=1)
y = df["stress_level"]

# If dataset has categorical columns
X = pd.get_dummies(X, drop_first=True)

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

# Logistic Regression Model
model = LogisticRegression(max_iter=500)
model.fit(X_train, y_train)

# Save model
with open("stress_model.pkl", "wb") as file:
    pickle.dump(model, file)

# Save scaler
with open("scaler.pkl", "wb") as file:
    pickle.dump(scaler, file)

# Save feature names
with open("features.pkl", "wb") as file:
    pickle.dump(X.columns.tolist(), file)

print("Model and scaler saved successfully")

