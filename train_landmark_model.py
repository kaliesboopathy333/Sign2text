import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

DATA_DIR = "landmark_data"
letters = [chr(i) for i in range(65, 91)]  # A-Z

X, y = [], []

for letter in letters:
    file_path = os.path.join(DATA_DIR, f"{letter}.csv")
    if not os.path.exists(file_path):
        print(f"⚠️ File not found: {file_path}")
        continue
    if os.path.getsize(file_path) == 0:
        print(f"⚠️ File is empty: {file_path}")
        continue

    data = pd.read_csv(file_path, header=None)
    for row in data.values:
        X.append(row)  # assuming CSV contains only landmarks, not labels
        y.append(letter)  # label is the file's letter

X = np.array(X)
y = np.array(y)

if len(X) == 0:
    raise ValueError("❌ No data found! Make sure your CSV files contain landmarks.")

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X, y)
print("✅ Model trained successfully!")

with open("landmark_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("💾 Model saved as landmark_model.pkl")
