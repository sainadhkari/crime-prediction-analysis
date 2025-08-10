# train_model.py
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from preprocess import load_and_clean_data, split_and_scale

DATA_PATH = "data/crime_dataset.csv"
MODEL_PATH = "crime_model.pkl"
SCALER_PATH = "scaler.pkl"
ENCODERS_PATH = "encoders.pkl"

if __name__ == "__main__":
    df, encoders = load_and_clean_data(DATA_PATH)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(df, target_column="Crime_Type")

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(encoders, ENCODERS_PATH)

    print(f"Model saved to {MODEL_PATH}")
