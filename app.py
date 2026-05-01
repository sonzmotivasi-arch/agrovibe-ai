import os
from flask import Flask, render_template, request
import numpy as np
from tensorflow.keras.models import load_model
import pickle

app = Flask(__name__)

# load model dan scaler
model = load_model("model.h5")

with open("scaler_X.pkl", "rb") as f:
    scaler_X = pickle.load(f)

with open("scaler_y.pkl", "rb") as f:
    scaler_y = pickle.load(f)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # ambil data sesuai nama input
        data = [
            float(request.form["N"]),
            float(request.form["P"]),
            float(request.form["K"]),
            float(request.form["Soil_pH"]),
            float(request.form["Soil_Moisture"]),
            float(request.form["Organic_Carbon"]),
            float(request.form["Temperature"]),
            float(request.form["Humidity"]),
            float(request.form["Rainfall"]),
            float(request.form["Sunlight_Hours"]),
            float(request.form["Wind_Speed"]),
            float(request.form["Altitude"]),
            float(request.form["Fertilizer_Used"]),
            float(request.form["Pesticide_Used"])
        ]

        data = np.array([data])

        # scaling
        data_scaled = scaler_X.transform(data)

        # prediksi
        pred_scaled = model.predict(data_scaled)

        # balik ke nilai asli
        pred = scaler_y.inverse_transform(pred_scaled)

        hasil = round(pred[0][0], 2)

        return render_template("index.html", prediction=hasil)

    except Exception as e:
        return render_template("index.html", prediction=f"Error: {e}")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
