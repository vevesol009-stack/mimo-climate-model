"""
Satellite Imagery Analysis Module
Processes simulated satellite data for vegetation index, land surface
temperature, and cloud cover analysis for climate monitoring.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta


class SatelliteAnalyzer:
    """
    Analyzes satellite-derived indices for climate monitoring.
    Processes NDVI, LST, and cloud cover data to detect environmental changes.
    """

    def __init__(self):
        self.supported_indices = ["NDVI", "LST", "cloud_cover", "soil_moisture"]

    def generate_satellite_grid(
        self,
        country: str,
        lat_range: Tuple[float, float],
        lon_range: Tuple[float, float],
        resolution_km: float = 5.0,
        days: int = 30,
    ) -> Dict:
        """
        Generate simulated satellite observation grid for a region.
        Returns multi-band data with NDVI, LST, cloud cover, soil moisture.
        """
        np.random.seed(hash(country) % (2**31))

        n_lat = max(2, int((lat_range[1] - lat_range[0]) * 111 / resolution_km))
        n_lon = max(2, int((lon_range[1] - lon_range[0]) * 111 / resolution_km))

        lats = np.linspace(lat_range[0], lat_range[1], n_lat)
        lons = np.linspace(lon_range[0], lon_range[1], n_lon)

        dates = pd.date_range(
            end=datetime.utcnow(), periods=days, freq="D"
        )

        lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")

        observations = []

        for day_idx, date in enumerate(dates):
            seasonal_factor = np.sin(
                2 * np.pi * (date.timetuple().tm_yday - 80) / 365
            )
            weather_noise = np.random.normal(0, 0.1, (n_lat, n_lon))

            ndvi_base = 0.3 + 0.2 * seasonal_factor
            ndvi = np.clip(
                ndvi_base
                + weather_noise
                + 0.1 * np.sin(lat_grid * 0.1)
                + np.random.uniform(-0.05, 0.05, (n_lat, n_lon)),
                0, 1,
            )

            lst_base = 25 + 15 * seasonal_factor
            lst = lst_base + np.random.normal(0, 3, (n_lat, n_lon))
            lst -= (ndvi - 0.5) * 8  # vegetation cooling effect

            cloud_base = 0.4 + 0.2 * np.abs(seasonal_factor)
            cloud_cover = np.clip(
                cloud_base + np.random.normal(0, 0.15, (n_lat, n_lon)),
                0, 1,
            )

            soil_base = 0.3 + 0.2 * seasonal_factor
            soil_moisture = np.clip(
                soil_base
                + weather_noise * 0.5
                + (1 - ndvi) * 0.1
                + np.random.uniform(-0.08, 0.08, (n_lat, n_lon)),
                0, 1,
            )

            for i in range(n_lat):
                for j in range(n_lon):
                    observations.append({
                        "date": date.strftime("%Y-%m-%d"),
                        "country": country,
                        "latitude": round(lats[i], 4),
                        "longitude": round(lons[j], 4),
                        "ndvi": round(float(ndvi[i, j]), 3),
                        "lst_celsius": round(float(lst[i, j]), 1),
                        "cloud_cover": round(float(cloud_cover[i, j]), 3),
                        "soil_moisture": round(
                            float(soil_moisture[i, j]), 3
                        ),
                        "pixel_count": int(n_lat * n_lon),
                        "resolution_km": resolution_km,
                    })

        return {
            "country": country,
            "grid_size": f"{n_lat}x{n_lon}",
            "total_pixels": n_lat * n_lon,
            "days": days,
            "observations": observations,
        }

    def analyze_ndvi_trends(
        self, observations: List[Dict]
    ) -> Dict:
        """
        Analyze NDVI time series for vegetation health trends.
        Detects deforestation, drought stress, and regrowth.
        """
        df = pd.DataFrame(observations)
        df["date"] = pd.to_datetime(df["date"])

        trends = []
        for (lat, lon), group in df.groupby(["latitude", "longitude"]):
            group = group.sort_values("date")
            ndvi_values = group["ndvi"].values

            if len(ndvi_values) < 5:
                continue

            x = np.arange(len(ndvi_values))
            slope = np.polyfit(x, ndvi_values, 1)[0]
            mean_ndvi = np.mean(ndvi_values)
            std_ndvi = np.std(ndvi_values)

            drought_stress = float(
                np.mean(ndvi_values[-7:]) < mean_ndvi - 2 * std_ndvi
            ) if std_ndvi > 0 else 0.0

            trends.append({
                "latitude": lat,
                "longitude": lon,
                "mean_ndvi": round(float(mean_ndvi), 3),
                "ndvi_slope": round(float(slope), 5),
                "ndvi_trend": (
                    "improving" if slope > 0.001
                    else "declining" if slope < -0.001
                    else "stable"
                ),
                "drought_stress": round(float(drought_stress), 3),
                "min_ndvi": round(float(np.min(ndvi_values)), 3),
                "max_ndvi": round(float(np.max(ndvi_values)), 3),
            })

        avg_slope = (
            np.mean([t["ndvi_slope"] for t in trends]) if trends else 0
        )
        declining_pct = (
            np.mean(
                [1 for t in trends if t["ndvi_trend"] == "declining"]
            )
            * 100
            if trends
            else 0
        )

        return {
            "total_pixels_analyzed": len(trends),
            "avg_ndvi_slope": round(float(avg_slope), 5),
            "declining_pixels_pct": round(float(declining_pct), 1),
            "pixel_trends": trends[:50],
            "assessment": (
                "vegetation_stress_detected"
                if avg_slope < -0.001
                else "healthy_vegetation" if avg_slope > 0.001
                else "stable_vegetation"
            ),
        }

    def detect_heat_islands(
        self, observations: List[Dict]
    ) -> Dict:
        """
        Detect urban heat island effects from LST data.
        Identifies anomalously warm areas relative to surroundings.
        """
        df = pd.DataFrame(observations)

        results = []
        for (lat, lon), group in df.groupby(["latitude", "longitude"]):
            lst_values = group["lst_celsius"].values
            if len(lst_values) < 3:
                continue

            mean_lst = float(np.mean(lst_values))
            std_lst = float(np.std(lst_values))

            results.append({
                "latitude": lat,
                "longitude": lon,
                "mean_lst": round(mean_lst, 1),
                "std_lst": round(std_lst, 1),
            })

        if not results:
            return {"heat_islands": [], "count": 0}

        global_mean = np.mean([r["mean_lst"] for r in results])
        global_std = np.std([r["mean_lst"] for r in results])

        heat_islands = [
            r for r in results
            if r["mean_lst"] > global_mean + 1.5 * global_std
        ]

        heat_islands.sort(key=lambda x: x["mean_lst"], reverse=True)

        return {
            "total_points": len(results),
            "global_mean_lst": round(float(global_mean), 1),
            "heat_island_threshold": round(
                float(global_mean + 1.5 * global_std), 1
            ),
            "heat_islands_found": len(heat_islands),
            "heat_islands": heat_islands[:20],
        }

    def get_cloud_coverage_stats(
        self, observations: List[Dict]
    ) -> Dict:
        """Calculate cloud coverage statistics for data quality assessment."""
        df = pd.DataFrame(observations)

        stats = (
            df.groupby("date")["cloud_cover"]
            .agg(["mean", "max", "min"])
            .reset_index()
        )

        return {
            "total_observations": len(df),
            "mean_cloud_cover": round(float(df["cloud_cover"].mean()), 3),
            "clear_sky_pct": round(
                float((df["cloud_cover"] < 0.2).mean()) * 100, 1
            ),
            "overcast_pct": round(
                float((df["cloud_cover"] > 0.8).mean()) * 100, 1
            ),
            "daily_stats": stats.to_dict("records"),
        }
