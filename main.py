import pickle
import numpy as np
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd

# STEP 1: load data
df = pd.read_csv("crop-yield.csv")

print("Data awal:")
print(df.head())

# STEP 2: pilih fitur (X)
X = df[['N', 'P', 'K',
        'Soil_pH', 'Soil_Moisture', 'Organic_Carbon',
        'Temperature', 'Humidity', 'Rainfall',
        'Sunlight_Hours', 'Wind_Speed', 'Altitude',
        'Fertilizer_Used', 'Pesticide_Used']]

# STEP 2: target (y)
y = df[['Crop_Yield_ton_per_hectare']]

print("\nFitur (X):")
print(X.head())

print("\nTarget (y):")
print(y.head())


# normalisasi
scaler_X = StandardScaler()
X_scaled = scaler_X.fit_transform(X)

scaler_y = StandardScaler()
y_scaled = scaler_y.fit_transform(y)

# split data
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_scaled, test_size=0.2, random_state=42
)

print("\nJumlah data training:", X_train.shape)
print("Jumlah data testing:", X_test.shape)


# model neural network
model = Sequential([
    Dense(16, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(12, activation='relu'),
    Dense(8, activation='relu'),
    Dense(1, activation='linear')
])

# compile
model.compile(optimizer='adam', loss='mean_squared_error')

# training
history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# evaluasi
loss = model.evaluate(X_test, y_test)
print("Loss:", loss)


new_data = np.array([[100, 50, 60,
                      6.5, 30, 2.5,
                      25, 80, 200,
                      7, 5, 500,
                      150, 10]])

new_data_scaled = scaler_X.transform(new_data)

predicted_scaled = model.predict(new_data_scaled)

predicted = scaler_y.inverse_transform(predicted_scaled)

print("Prediksi hasil panen:", predicted[0][0])


model.save("model.h5")

with open("scaler_X.pkl", "wb") as f:
    pickle.dump(scaler_X, f)

with open("scaler_y.pkl", "wb") as f:
    pickle.dump(scaler_y, f)


# simpan model
model.save("model.h5")

# simpan scaler
with open("scaler_X.pkl", "wb") as f:
    pickle.dump(scaler_X, f)

with open("scaler_y.pkl", "wb") as f:
    pickle.dump(scaler_y, f)

print("Model dan scaler berhasil disimpan!")
