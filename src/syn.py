import os
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, top_k_accuracy_score
import xgboost as xgb

DATA_PATH = "D:/Projects/Tancet/Tancet_predictor/data/processed/features.csv"
OUT_DIR = "D:/Projects/Tancet/Tancet_predictor/models"
os.makedirs(OUT_DIR, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# Keep required columns
df = df[["tancet_mark", "rank", "community", "year", "college_code"]].copy()

# Clean
df["community"] = df["community"].astype(str).str.upper().str.strip()
df["college_code"] = df["college_code"].astype(str).str.strip()

# Drop missing rows
df = df.dropna().reset_index(drop=True)

# Split by year – train on 2022-2024, test on 2025
train_df = df[df["year"].isin([2022, 2023, 2024])]
test_df = df[df["year"] == 2025]

# Encode community
le_comm = LabelEncoder()
train_df["community_enc"] = le_comm.fit_transform(train_df["community"])
test_df["community_enc"] = le_comm.transform(test_df["community"])

# Encode college_code
le_college = LabelEncoder()
train_df["college_label"] = le_college.fit_transform(train_df["college_code"])
test_df["college_label"] = le_college.transform(test_df["college_code"])

# Features
FEATURES = ["tancet_mark", "rank", "community_enc", "year"]
TARGET = "college_label"

X_train = train_df[FEATURES].values
y_train = train_df[TARGET].values

X_test = test_df[FEATURES].values
y_test = test_df[TARGET].values

# Train model
model = xgb.XGBClassifier(
    objective="multi:softprob",
    n_estimators=400,
    max_depth=6,
    learning_rate=0.1,
    tree_method="hist",
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)

top1 = accuracy_score(y_test, y_pred)
top5 = top_k_accuracy_score(y_test, y_prob, k=5)

print("Top-1 Accuracy:", top1)
print("Top-5 Accuracy:", top5)

# Save model + encoders
pickle.dump(model, open(f"{OUT_DIR}/xgb_model.pkl", "wb"))
pickle.dump(le_comm, open(f"{OUT_DIR}/le_community.pkl", "wb"))
pickle.dump(le_college, open(f"{OUT_DIR}/le_college.pkl", "wb"))
