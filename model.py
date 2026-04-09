# =========================================================
# FAKE PROFILE DETECTION MODEL
# Author: john pal (Zero124)
# Dataset Columns:
# profile pic, nums/length username, fullname words, nums/length fullname,
# name==username, description length, external URL, private,
# #posts, #followers, #follows, fake
# =========================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib


print("📥 Loading dataset...")
df = pd.read_csv("linkedin_train.csv")

print("\n✅ Data Loaded Successfully!")
print("\nSample Rows:\n", df.head())


print("\n⚙️ Preprocessing data...")


def binary_encode(val):
    if str(val).lower() in ['yes', 'true', '1']:
        return 1
    else:
        return 0

# Apply binary encoding
df['profile pic'] = df['profile pic'].apply(binary_encode)
df['external URL'] = df['external URL'].apply(binary_encode)
df['private'] = df['private'].apply(binary_encode)
df['name==username'] = df['name==username'].apply(binary_encode)


df.rename(columns={
    '#posts': 'posts',
    '#followers': 'followers',
    '#follows': 'follows'
}, inplace=True)


df.fillna(df.mean(numeric_only=True), inplace=True)


if 'fake' not in df.columns:
    raise ValueError("❌ 'fake' column not found. Please ensure your dataset has it as the target column!")

X = df.drop('fake', axis=1)
y = df['fake']

print("\nFeature Columns:", list(X.columns))
print("Target Column: fake")


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


print("\n🌲 Training Random Forest Model...")
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train_scaled, y_train)


y_pred = model.predict(X_test_scaled)

print("\n✅ Model Evaluation:")
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


joblib.dump(model, "fake_profile_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("\n💾 Model and Scaler saved successfully!")


print("\n🧮 Testing with sample input...")


sample_profile = [[
    1, 5, 2, 0.4, 0, 150, 1, 0, 30, 250, 180
]]

sample_df = pd.DataFrame(sample_profile, columns=X.columns)
sample_scaled = scaler.transform(sample_df)
pred = model.predict(sample_scaled)

print("Prediction:", "FAKE PROFILE" if pred[0] == 1 else "REAL PROFILE")

print("\n🎯 Model Ready for Use!")
