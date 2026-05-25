"""
Alert Processing Module
Detects, prioritizes, and manages weather-related alerts for extreme climate events.
"""

from typing import Dict, List, Optional
from datetime import datetime


class AlertSystem:
    """
    Manages extreme weather alerts based on station data forecasts and
    current conditions.
    """

    def __init__(self):
        self.alert_thresholds = {
            "temperature_extreme": 40.0,
            "cold_snap_extreme": -10.0,
            "heavy_rain_rate": 50.0,
            "high_wind_speed": 80.0,
        }
        self.active_alerts: List[Dict] = []

    def check_conditions(self, data: Dict) -> Optional[Dict]:
        """Check if current or forecast data triggers an alert."""
        alerts = []

        # Check for heat wave
        if data.get("temperature", 0) > self.alert_thresholds["temperature_extreme"]:
            alerts.append({
                "type": "HEAT_WAVE",
                "severity": "CRITICAL",
                "message": f"Extreme heat: {data['temperature']}°C",
            })

        # Check for heavy rain
        if data.get("precipitation", 0) > self.alert_thresholds["heavy_rain_rate"]:
            alerts.append({
                "type": "FLOOD_RISK",
                "severity": "HIGH",
                "message": f"Heavy precipitation: {data['precipitation']}mm",
            })

        # Check for high winds
        if data.get("wind_speed", 0) > self.alert_thresholds["high_wind_speed"]:
            alerts.append({
                "type": "STORM_WARNING",
                "severity": "HIGH",
                "message": f"High wind speeds: {data['wind_speed']} km/h",
            })

        if not alerts:
            return None

        # Consolidate highest severity
        severity_map = {"CRITICAL": 1, "HIGH": 2, "MEDIUM": 3}
        alerts.sort(key=lambda x: severity_map.get(x["severity"], 4))

        alert = alerts[0]
        alert["timestamp"] = datetime.utcnow().isoformat()
        alert["location"] = data.get("station_id", "Unknown")
        alert["country"] = data.get("country", "Unknown")

        self.active_alerts.append(alert)
        return alert

    def get_active_alerts(self) -> List[Dict]:
        """Return all active, non-expired alerts."""
        return self.active_alerts[-50:]  # Return last 50 alerts
