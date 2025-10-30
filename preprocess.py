# preprocess.py
import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_coimbra_dataset():
    df = pd.read_csv("data/coimbra_data.csv")
    df.columns = df.columns.str.strip()
    X = df.drop("Classification", axis=1)
    y = df["Classification"].map({1: 0, 2: 1})
    return X, y

def load_symptom_dataset():
    df = pd.read_csv("data/symptom_data.csv")
    X = df.drop("Cancer", axis=1)
    y = df["Cancer"]
    return X, y

def preprocess_features(X):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler
