"""
MiMo Climate Model API Server
Real-time weather forecasting, satellite analysis, and extreme event detection
for 8 countries, protecting 50M+ people.
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
from apscheduler.schedulers.background import BackgroundScheduler
import numpy as np
from datetime import datetime
import threading

from data.noaa_client import NOAADataClient
from models.forecast import WeatherForecaster
from models.satellite import SatelliteAnalyzer
from models.alert import AlertSystem

app = Flask(__name__)
CORS(app)

# Initialize services
noaa_client = NOAADataClient()
forecaster = WeatherForecaster()
satellite = SatelliteAnalyzer()
alert_system = AlertSystem()

# Background training state
train_lock = threading.Lock()
train_status = {"progress": 0, "total": 0, "running": False, "results": []}


def background_train():
    """Train all country models in background."""
    global train_status
    with train_lock:
        train_status = {"progress": 0, "total": 8, "running": True, "results": []}

    for country in NOAADataClient.STATION_CONFIGS:
        with train_lock:
            train_status["progress"] += 1

        df = noaa_client.get_station_data(country, days=365)
        result = forecaster.train(df, country)
        train_status["results"].append(result)

    with train_lock:
        train_status["running"] = False


# Start training on app load
scheduler = BackgroundScheduler()
train_thread = threading.Thread(target=background_train, daemon=True)
train_thread.start()


@app.route("/", methods=["GET"])
def root():
    return jsonify({
        "service": "MiMo Climate Model API",
        "version": "1.0.0",
        "status": "running",
        "countries_supported": len(NOAADataClient.STATION_CONFIGS),
        "population_protected": "50M+",
        "endpoints": {
            "/api/status": "GET - Model training status",
            "/api/forecast/<country>": "GET - Weather forecast",
            "/api/alerts/<country>": "GET - Active weather alerts",
            "/api/satellite/<country>": "GET - Satellite analysis",
            "/api/countries": "GET - Country summaries",
        },
    })


@app.route("/api/status", methods=["GET"])
def api_status():
    """Get model training status and overall system health."""
    return jsonify({
        "train_status": train_status,
        "models_ready": list(forecaster.models.keys()),
        "timestamp": datetime.utcnow().isoformat(),
    })


@app.route("/api/countries", methods=["GET"])
def get_countries():
    """Get weather summaries for all supported countries."""
    days = request.args.get("days", 30, type=int)
    summaries = noaa_client.get_multi_country_summary(days)
    return jsonify({"summaries": summaries, "count": len(summaries)})


@app.route("/api/forecast/<country>", methods=["GET"])
def get_forecast(country):
    """Get weather forecast for a specific country."""
    days_ahead = request.args.get("days", 7, type=int)

    if country not in NOAADataClient.STATION_CONFIGS:
        return jsonify({"error": f"Country not supported: {country}"}), 404

    df = noaa_client.get_station_data(country, days=90)

    if country not in forecaster.models:
        forecaster.train(df, country)

    predictions = forecaster.predict(df, country, days_ahead=days_ahead)
    accuracy = forecaster.get_forecast_accuracy(country)

    # Check forecasts for alerts
    alerts_triggered = []
    for pred in predictions:
        alert = alert_system.check_conditions({
            "temperature": pred["predicted_temperature"],
            "precipitation": pred["predicted_precipitation"],
            "wind_speed": pred["predicted_wind_speed"],
            "station_id": pred["station_id"],
            "country": country,
        })
        if alert:
            alerts_triggered.append(alert)

    return jsonify({
        "country": country,
        "forecast": predictions,
        "accuracy": accuracy,
        "alerts_triggered": alerts_triggered,
        "generated_at": datetime.utcnow().isoformat(),
    })


@app.route("/api/alerts/<country>", methods=["GET"])
def get_alerts(country):
    """Get active weather alerts for a country."""
    all_alerts = alert_system.get_active_alerts()
    country_alerts = [a for a in all_alerts if a.get("country") == country]
    return jsonify({
        "country": country,
        "alerts": country_alerts,
        "total_active": len(country_alerts),
    })


@app.route("/api/satellite/<country>", methods=["GET"])
def get_satellite(country):
    """Get satellite analysis for a country."""
    config = NOAADataClient.STATION_CONFIGS.get(country)
    if not config:
        return jsonify({"error": f"Country not supported: {country}"}), 404

    grid_data = satellite.generate_satellite_grid(
        country=country,
        lat_range=config["lat_range"],
        lon_range=config["lon_range"],
        resolution_km=10.0,
        days=10,
    )

    ndvi_trends = satellite.analyze_ndvi_trends(grid_data["observations"])
    heat_islands = satellite.detect_heat_islands(grid_data["observations"])
    cloud_stats = satellite.get_cloud_coverage_stats(grid_data["observations"])

    return jsonify({
        "country": country,
        "grid_size": grid_data["grid_size"],
        "ndvi_trends": ndvi_trends,
        "heat_islands": heat_islands,
        "cloud_coverage": cloud_stats,
    })


@app.route("/api/predict/extreme", methods=["POST"])
def predict_extreme():
    """Predict extreme events for multiple countries."""
    data = request.json or {}
    countries = data.get("countries", list(NOAADataClient.STATION_CONFIGS.keys()))
    results = {}

    for country in countries:
        df = noaa_client.get_station_data(country, days=60)
        summary = noaa_client.get_country_summary(country, days=7)
        extreme_pct = (df["is_extreme"].sum() / len(df)) * 100

        results[country] = {
            "recent_extreme_pct": round(extreme_pct, 2),
            "risk_level": (
                "HIGH" if extreme_pct > 8
                else "MEDIUM" if extreme_pct > 4
                else "LOW"
            ),
            "summary": summary,
        }

    return jsonify({"extreme_analysis": results, "timestamp": datetime.utcnow().isoformat()})


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "service": "climate-model"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
