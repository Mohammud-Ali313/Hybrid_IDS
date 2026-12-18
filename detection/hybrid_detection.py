
import joblib
import numpy as np
import pandas as pd

from detection.rule_based import check_rules

# Load trained model
model_data = joblib.load("models/ids_model.pkl")

model = model_data["model"]
feature_columns = model_data["features"]
fill_values = model_data["fill_values"]


def hybrid_detection(src_ip, dst_port, packet_flags, features):

    # Step 1: Rule-based detection
    rule_alerts = check_rules(
        src_ip,
        dst_port,
        packet_flags
    )

    # Step 2: Prepare ML input
    input_data = []

    for column in feature_columns:
        value = features.get(column, fill_values.get(column, 0))
        input_data.append(value)

input_data = pd.DataFrame(
    [input_data],
    columns=feature_columns
)

prediction = model.predict(input_data)

    if prediction[0] == -1:
        ml_result = "Attack"
    else:
        ml_result = "Normal"

    # Step 4: Hybrid decision
    if rule_alerts or ml_result == "Attack":
        final_result = "Suspicious"
    else:
        final_result = "Normal"

    return {
        "Source IP": src_ip,
        "Rule Alerts": rule_alerts,
        "ML Result": ml_result,
        "Final Result": final_result
    }
