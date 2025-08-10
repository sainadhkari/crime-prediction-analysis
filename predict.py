# predict.py
import joblib
import pandas as pd

MODEL_PATH = "crime_model.pkl"
SCALER_PATH = "scaler.pkl"
ENCODERS_PATH = "encoders.pkl"

def predict_crime(input_data):
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    encoders = joblib.load(ENCODERS_PATH)

    df = pd.DataFrame([input_data])

    for col, encoder in encoders.items():
        if col in df.columns:
            df[col] = encoder.transform(df[col])

    scaled_data = scaler.transform(df)

    prediction = model.predict(scaled_data)
    return prediction[0]

if __name__ == "__main__":
    input_example = {
        "Location": "Downtown",
        "Day": "Friday",
        "Hour": 21,
        "Month": "October"
    }
    result = predict_crime(input_example)
    print("Predicted Crime Type:", result)
