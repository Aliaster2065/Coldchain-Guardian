
import joblib
import pandas as pd

# 1. Load the previously trained model
model = joblib.load("models/fault_detector.joblib")

# 2. Provide a new refrigerator reading
new_reading = pd.DataFrame([{
    "inside_temp": 12.5,
    "humidity": 65,
    "outside_temp": 28,
    "temp_change": 2.1,
    "temp_change_3": 3.0
}])

# 3. Ask the model to make a prediction
prediction = model.predict(new_reading)

# 4. Display the result
if prediction[0] == 1:
    print("Prediction: Refrigerator Fault Detected")
else:
    print("Prediction: Normal")
