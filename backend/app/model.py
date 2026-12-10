from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


# Do not reorder: this is the exact order used by vehicle_model_smote_v2.py.
FEATURE_COLUMNS = [
    "vehicle_type",
    "priority",
    "pos_x",
    "pos_y",
    "weather",
    "speed",
    "brake",
    "acc",
    "delay",
    "msg_rate",
    "duplicate",
]

# sklearn LabelEncoder sorts these values alphabetically during training.
VEHICLE_ENCODING = {"Ambulance": 0, "Bike": 1, "Car": 2, "Truck": 3}
WEATHER_ENCODING = {"Clear": 0, "Fog": 1, "Rain": 2}


class VehicleIDS:
    """Inference adapter for the original RF + StandardScaler artifacts."""

    def __init__(self, project_root: Path):
        self.scaler = joblib.load(project_root / "vehicle_scaler_v2.pkl")
        self.model = joblib.load(project_root / "vehicle_rf_smote_model_v2.pkl")
        scaler_features = list(getattr(self.scaler, "feature_names_in_", []))
        if scaler_features != FEATURE_COLUMNS:
            raise ValueError("Saved scaler feature order does not match training")
        if self.model.n_features_in_ != len(FEATURE_COLUMNS):
            raise ValueError("Saved classifier expects an unexpected feature count")

    def encode_row(self, row: dict[str, Any]) -> dict[str, float]:
        vehicle_type = str(row["vehicle_type"]).strip()
        weather = str(row["weather"]).strip()
        if vehicle_type not in VEHICLE_ENCODING or weather not in WEATHER_ENCODING:
            raise ValueError("Unknown vehicle type or weather category")

        encoded = dict(row)
        encoded["vehicle_type"] = VEHICLE_ENCODING[vehicle_type]
        encoded["weather"] = WEATHER_ENCODING[weather]
        return {name: float(encoded[name]) for name in FEATURE_COLUMNS}

    def feature_frame(self, row: dict[str, Any]) -> pd.DataFrame:
        encoded = self.encode_row(row)
        return pd.DataFrame([[encoded[name] for name in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)

    def transform_dataset(self, frame: pd.DataFrame) -> np.ndarray:
        encoded = frame.copy()
        encoded["vehicle_type"] = encoded["vehicle_type"].astype(str).str.strip().map(VEHICLE_ENCODING)
        encoded["weather"] = encoded["weather"].astype(str).str.strip().map(WEATHER_ENCODING)
        if encoded[FEATURE_COLUMNS].isna().any().any():
            raise ValueError("Dataset contains an unknown category or missing feature")
        return self.scaler.transform(encoded[FEATURE_COLUMNS])

    def predict(self, row: dict[str, Any]) -> dict[str, Any]:
        features = self.feature_frame(row)
        scaled = self.scaler.transform(features)
        prediction = int(self.model.predict(scaled)[0])
        probabilities = self.model.predict_proba(scaled)[0]
        attack_index = list(self.model.classes_).index(1)
        attack_score = float(probabilities[attack_index])

        indicators: list[str] = []
        if float(row["speed"]) > 150:
            indicators.append("Speed is above the 150 km/h spoofing indicator")
        if float(row["delay"]) > 2:
            indicators.append("Delay is above the 2 second DoS indicator")
        if int(row["duplicate"]) >= 3:
            indicators.append("Duplicate count is elevated")
        if not indicators:
            indicators.append("No single threshold explains the result; use the full feature vector")

        return {
            "prediction": "ATTACK" if prediction == 1 else "NORMAL",
            "attack_score": round(attack_score, 4),
            "model": "vehicle_rf_smote_model_v2.pkl",
            "preprocessing": "Original LabelEncoder mapping + saved StandardScaler; 11 training features in original order",
            "indicators": indicators,
            "note": "The score is a Random Forest vote probability, not a calibrated certainty.",
        }
