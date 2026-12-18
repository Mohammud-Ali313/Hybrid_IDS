
import joblib

from detection.hybrid_detection import hybrid_detection

# Load saved feature information
model_data = joblib.load("models/ids_model.pkl")

feature_columns = model_data["features"]
fill_values = model_data["fill_values"]

# Create sample features
features = {}

for column in feature_columns:
    features[column] = fill_values.get(column, 0)

# Run hybrid detection
result = hybrid_detection(
    src_ip="192.168.1.100",
    dst_port=80,
    packet_flags="S",
    features=features
)

print("\n========== HYBRID IDS RESULT ==========")

for key, value in result.items():
    print(key, ":", value)
