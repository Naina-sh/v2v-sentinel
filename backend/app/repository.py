from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .model import VehicleIDS
from .schemas import Alert


class AlertRepository:
    """Stable demo alert queue and labelled historical-event search."""

    def __init__(self, project_root: Path, ids: VehicleIDS):
        self.df = pd.read_csv(project_root / "final_merged_v2v_fixed.csv").dropna().reset_index(drop=True)
        self.df["vehicle_type"] = self.df["vehicle_type"].astype(str).str.strip()
        self.df["weather"] = self.df["weather"].astype(str).str.strip()
        self.scaled_events = ids.transform_dataset(self.df)
        self._row_for_alert: dict[str, int] = {}
        self._alerts: list[Alert] = []
        self._build_alert_queue()

    def _build_alert_queue(self) -> None:
        suspicious = (self.df["speed"] > 150) | (self.df["delay"] > 2) | (self.df["duplicate"] >= 3)
        attack_samples = self.df[suspicious & (self.df["attack"] == 1)].sample(n=4, random_state=42)
        suspicious_normal = self.df[suspicious & (self.df["attack"] == 0)].sample(n=2, random_state=7)
        routine_normal = self.df[~suspicious & (self.df["attack"] == 0)].sample(n=2, random_state=11)
        selected = pd.concat([attack_samples, suspicious_normal, routine_normal]).sample(
            frac=1, random_state=19
        )

        for number, (row_index, row) in enumerate(selected.iterrows(), start=1):
            alert_id = f"ALT-{number:04d}"
            reasons: list[str] = []
            if row["speed"] > 150:
                reasons.append("abnormal speed")
            if row["delay"] > 2:
                reasons.append("high delay")
            if row["duplicate"] >= 3:
                reasons.append("repeated messages")
            reason = ", ".join(reasons) if reasons else "routine ML review"

            alert = Alert(
                alert_id=alert_id,
                event_ref=f"EVT-{int(row_index):06d}",
                vehicle_type=str(row["vehicle_type"]),
                priority=int(row["priority"]),
                pos_x=float(row["pos_x"]),
                pos_y=float(row["pos_y"]),
                weather=str(row["weather"]),
                speed=float(row["speed"]),
                brake=int(row["brake"]),
                acc=float(row["acc"]),
                delay=float(row["delay"]),
                msg_rate=float(row["msg_rate"]),
                duplicate=int(row["duplicate"]),
                queue_reason=reason,
            )
            self._alerts.append(alert)
            self._row_for_alert[alert_id] = int(row_index)

    def list_alerts(self) -> list[Alert]:
        return self._alerts

    def get_alert(self, alert_id: str) -> dict[str, Any]:
        alert = next((item for item in self._alerts if item.alert_id == alert_id), None)
        if alert is None:
            raise KeyError(f"Unknown alert: {alert_id}")
        # The current row's ground-truth label is deliberately never returned.
        return alert.model_dump()

    def search_similar(
        self,
        alert_id: str,
        limit: int = 5,
        same_weather: bool = True,
    ) -> dict[str, Any]:
        current = self.get_alert(alert_id)
        current_index = self._row_for_alert[alert_id]
        mask = (self.df["vehicle_type"] == current["vehicle_type"]) & (self.df.index != current_index)
        if same_weather:
            mask &= self.df["weather"] == current["weather"]
        candidate_indices = np.flatnonzero(mask.to_numpy())
        if not candidate_indices.size:
            return {"alert_id": alert_id, "events": [], "historical_attack_rate": None, "note": "No matching events"}

        current_vector = self.scaled_events[current_index]
        distances = np.linalg.norm(self.scaled_events[candidate_indices] - current_vector, axis=1)
        nearest_positions = np.argsort(distances)[:limit]
        nearest_indices = candidate_indices[nearest_positions]

        events: list[dict[str, Any]] = []
        for index, distance in zip(nearest_indices, distances[nearest_positions], strict=True):
            row = self.df.iloc[index]
            events.append(
                {
                    "event_ref": f"EVT-{int(index):06d}",
                    "distance": round(float(distance), 4),
                    "historical_label": "ATTACK" if int(row["attack"]) == 1 else "NORMAL",
                    "vehicle_type": str(row["vehicle_type"]),
                    "weather": str(row["weather"]),
                    "speed": float(row["speed"]),
                    "delay": float(row["delay"]),
                    "msg_rate": float(row["msg_rate"]),
                    "duplicate": int(row["duplicate"]),
                }
            )

        attack_rate = float(np.mean([event["historical_label"] == "ATTACK" for event in events]))
        return {
            "alert_id": alert_id,
            "events": events,
            "historical_attack_rate": round(attack_rate, 4),
            "filters": {
                "same_vehicle_type": True,
                "same_weather": same_weather,
            },
            "note": "Nearest neighbours in the original scaled 11-feature space. These are similar labelled dataset events, not a vehicle-specific timeline.",
        }
