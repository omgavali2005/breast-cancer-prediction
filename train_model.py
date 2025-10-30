# train_model.py
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from preprocess import load_coimbra_dataset, load_symptom_dataset, preprocess_features

print("📘 Training Models...")

# ---- Coimbra Dataset ----
X_c, y_c = load_coimbra_dataset()
X_c_scaled, scaler_c = preprocess_features(X_c)
X_train, X_test, y_train, y_test = train_test_split(X_c_scaled, y_c, test_size=0.2, random_state=42)

model_c = RandomForestClassifier(random_state=42)
model_c.fit(X_train, y_train)
acc_c = accuracy_score(y_test, model_c.predict(X_test))
print(f"✅ Coimbra Model Accuracy: {acc_c:.2f}")

# ---- Symptom Dataset ----
X_s, y_s = load_symptom_dataset()
X_s_scaled, scaler_s = preprocess_features(X_s)
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_s_scaled, y_s, test_size=0.2, random_state=42)

model_s = RandomForestClassifier(random_state=42)
model_s.fit(X_train_s, y_train_s)
acc_s = accuracy_score(y_test_s, model_s.predict(X_test_s))
print(f"✅ Symptom Model Accuracy: {acc_s:.2f}")

# ---- Save Models ----
joblib.dump(model_c, "models/coimbra_model.pkl")
joblib.dump(scaler_c, "models/coimbra_scaler.pkl")
joblib.dump(model_s, "models/symptom_model.pkl")
joblib.dump(scaler_s, "models/symptom_scaler.pkl")

print("💾 All models saved in /models/")
