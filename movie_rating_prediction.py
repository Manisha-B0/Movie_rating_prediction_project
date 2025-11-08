import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# === Step 1: Create results folder if not exists ===
os.makedirs("results", exist_ok=True)

# === Step 2: Load dataset safely ===
file_name = "IMDb Movies India.csv"
try:
    data = pd.read_csv(file_name, encoding='latin1')
    print("✅ Dataset loaded successfully!")
except Exception as e:
    print("❌ Error loading dataset:", e)
    exit()

# === Step 3: Data preprocessing ===
# Keep only necessary columns
cols_to_use = ["Genre", "Director", "Actor 1", "Actor 2", "Actor 3", "Rating"]
data = data[cols_to_use]

# Drop rows with missing ratings
data = data.dropna(subset=["Rating"])
data = data.fillna("Unknown")

# === Step 4: Encode categorical features ===
for col in ["Genre", "Director", "Actor 1", "Actor 2", "Actor 3"]:
    data[col] = data[col].astype("category").cat.codes

# === Step 5: Split data ===
X = data.drop("Rating", axis=1)
y = data["Rating"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# === Step 6: Train model ===
model = LinearRegression()
model.fit(X_train, y_train)

# === Step 7: Evaluate ===
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# === Step 8: Save evaluation report ===
report = f"""
Movie Rating Prediction Report
------------------------------
Mean Absolute Error: {mae:.2f}
Mean Squared Error: {mse:.2f}
R² Score: {r2:.2f}

Model trained on {len(X_train)} samples and tested on {len(X_test)} samples.
"""

with open("results/evaluation_report.txt", "w", encoding="utf-8") as f:
    f.write(report)

print(report)
print("✅ Evaluation report saved in 'results/evaluation_report.txt'")

# === Step 9: Save model ===
joblib.dump(model, "results/movie_rating_model.pkl")
print("✅ Model saved in 'results/movie_rating_model.pkl'")

# === Step 10: Generate and save graphs ===
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, alpha=0.6)
plt.xlabel("Actual Ratings")
plt.ylabel("Predicted Ratings")
plt.title("Actual vs Predicted Movie Ratings")
plt.grid(True)
plt.savefig("results/actual_vs_predicted.png")
plt.close()

# Genre vs Rating plot (optional)
plt.figure(figsize=(10, 5))
genre_avg = data.groupby("Genre")["Rating"].mean()
genre_avg.plot(kind="bar", color="skyblue")
plt.title("Average Rating by Genre")
plt.xlabel("Genre Code")
plt.ylabel("Average Rating")
plt.tight_layout()
plt.savefig("results/genre_vs_rating.png")
plt.close()

print("✅ Graphs saved in 'results/' folder")
print("\n🎉 All tasks completed successfully!")
