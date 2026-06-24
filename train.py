import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score

# Load Kaggle dataset
df = pd.read_csv("data/Electric_Vehicle_Population_Data.csv")

print("Original dataset shape:", df.shape)

# Keep useful columns
df = df[[
    "Make",
    "Model",
    "Model Year",
    "Electric Vehicle Type",
    "Electric Range"
]]

# Remove missing values
df = df.dropna()

# Remove invalid ranges
df = df[df["Electric Range"] > 0]

# Take a manageable sample
df = df.sample(min(len(df), 10000), random_state=42)

np.random.seed(42)

# Generate simulated driving features
df["speed"] = np.random.randint(20, 121, len(df))
df["acceleration"] = np.random.uniform(0.5, 4.0, len(df))
df["terrain"] = np.random.choice(
    ["Flat", "Uphill", "Downhill"],
    len(df),
    p=[0.5, 0.3, 0.2]
)

df["braking"] = np.random.randint(0, 25, len(df))
df["distance"] = np.random.uniform(5, 100, len(df))

# Calculate energy consumption
df["energy_consumption"] = (
    df["distance"] * 0.15
    + df["speed"] * 0.02
    + df["acceleration"] * 1.5
    + df["braking"] * 0.10
    + (500 - df["Electric Range"]) * 0.01
)

df.loc[df["terrain"] == "Uphill", "energy_consumption"] += 5
df.loc[df["terrain"] == "Downhill", "energy_consumption"] -= 2

df["energy_consumption"] += np.random.normal(
    0,
    1.5,
    len(df)
)

# Encode terrain
encoder = LabelEncoder()
df["terrain_encoded"] = encoder.fit_transform(df["terrain"])

features = [
    "speed",
    "acceleration",
    "terrain_encoded",
    "braking",
    "distance",
    "Electric Range"
]

X = df[features]
y = df["energy_consumption"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nModel Performance")
print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
print("R² Score:", round(r2_score(y_test, predictions), 2))

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/efficiency_model.pkl")
joblib.dump(encoder, "models/terrain_encoder.pkl")

df.to_csv("data/driving_data.csv", index=False)

print("\nFiles saved:")
print("- models/efficiency_model.pkl")
print("- models/terrain_encoder.pkl")
print("- data/driving_data.csv")