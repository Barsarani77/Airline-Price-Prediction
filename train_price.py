import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import pickle

# Load dataset
df = pd.read_excel("data/Airlines data.xlsx")

# Drop rows with missing price
df = df.dropna(subset=["Price"])

# Convert Journey Date to Day and Month
df["Journey_Date"] = pd.to_datetime(df["Date_of_Journey"], format='%d/%m/%Y')
df["Journey_Day"] = df["Journey_Date"].dt.day
df["Journey_Month"] = df["Journey_Date"].dt.month

# Select required columns only
df_model = df[["Airline", "Source", "Destination", "Journey_Day", "Journey_Month", "Price"]]

# Label Encode categorical columns
le_airline = LabelEncoder()
le_source = LabelEncoder()
le_dest = LabelEncoder()

df_model["Airline"] = le_airline.fit_transform(df_model["Airline"])
df_model["Source"] = le_source.fit_transform(df_model["Source"])
df_model["Destination"] = le_dest.fit_transform(df_model["Destination"])

# Features and target
X = df_model.drop("Price", axis=1)
y = df_model["Price"]

# Train the model
model = RandomForestRegressor()
model.fit(X, y)

# Save model and label encoders
with open("models/price_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("models/le_price.pkl", "wb") as f:
    pickle.dump({
        "airline": le_airline,
        "source": le_source,
        "dest": le_dest
    }, f)

print("✅ Price model trained and saved.")
