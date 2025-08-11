from flask import Flask, render_template, request
import pickle
import numpy as np
from datetime import datetime

app = Flask(__name__)

# Load the price prediction model
model = pickle.load(open("models/price_model.pkl", "rb"))
encoders = pickle.load(open("models/le_price.pkl", "rb"))

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/predict-price', methods=["GET", "POST"])
def predict_price():
    prediction = None
    if request.method == "POST":
        try:
            airline = request.form["airline"]
            source = request.form["source"]
            destination = request.form["destination"]
            date = request.form["journey_date"]

            dt = datetime.strptime(date, "%Y-%m-%d")
            journey_day = dt.day
            journey_month = dt.month

            airline_enc = encoders["airline"].transform([airline])[0]
            source_enc = encoders["source"].transform([source])[0]
            dest_enc = encoders["dest"].transform([destination])[0]

            input_data = np.array([[airline_enc, source_enc, dest_enc, journey_day, journey_month]])
            prediction = int(model.predict(input_data)[0])

        except Exception as e:
            print("Prediction Error:", e)
            prediction = "Something went wrong 😢"

    return render_template("price.html", prediction=prediction)

@app.route('/predict-duration', methods=["GET", "POST"])
def predict_duration():
    duration_result = None
    if request.method == "POST":
        try:
            date = request.form["journey_date"]
            start_time = request.form["start_time"]
            end_time = request.form["end_time"]

            # Combine date and time for proper datetime objects
            start_dt = datetime.strptime(f"{date} {start_time}", "%Y-%m-%d %H:%M")
            end_dt = datetime.strptime(f"{date} {end_time}", "%Y-%m-%d %H:%M")

            # If end time is earlier (flight next day), add 1 day
            if end_dt < start_dt:
                end_dt = end_dt.replace(day=end_dt.day + 1)

            duration = end_dt - start_dt
            hours, remainder = divmod(duration.seconds, 3600)
            minutes = remainder // 60
            duration_result = f"{hours} hours {minutes} minutes"

        except Exception as e:
            print("Duration Calculation Error:", e)
            duration_result = "Could not calculate duration 😓"

    return render_template("time.html", duration_result=duration_result)

if __name__ == "__main__":
    app.run(debug=True)
