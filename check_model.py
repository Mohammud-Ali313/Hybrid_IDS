
import joblib

model_data = joblib.load("models/ids_model.pkl")

print("Model data type:", type(model_data))

if isinstance(model_data, dict):
    print("\nAvailable keys:")
    print(model_data.keys())
else:
    print("\nThis file contains a direct ML model.")
    print(model_data)
