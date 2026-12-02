"""Semantic layer: what the numbers MEAN for the olive grove.

plots.json describes each plot (variety, area, normal moisture range, valve).
classify() turns a plot status into a business state.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "plots.json")) as f:
    PLOTS = {p["plot_id"]: p for p in json.load(f)}
with open(os.path.join(HERE, "forecast.json")) as f:
    FORECAST = json.load(f)


def plot_info(plot_id: str) -> dict:
    """Everything we know about a plot, or an error message."""
    return PLOTS.get(plot_id, {"error": f"unknown plot {plot_id}"})


def classify(status: dict) -> str:
    """Business rule. Returns one of: 'sensor_fault', 'dry', 'wet', 'ok'.

    status = {"plot_id": "P3", "avg_moisture": 17.4, "min_moisture": 15.9, "n_readings": 4, ...}
    """
    if status["min_moisture"] <= 1:
        return "sensor_fault"
    info = plot_info(status["plot_id"])
    if "error" in info:
        raise ValueError(info["error"])
    if status["avg_moisture"] < info["moisture_min"]:
        return "dry"
    if status["avg_moisture"] > info["moisture_max"]:
        return "wet"
    return "ok"
