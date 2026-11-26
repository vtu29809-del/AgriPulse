"""AgriPulse Flask application entry point."""

from __future__ import annotations

import csv
import os
import pickle
import traceback
from pathlib import Path
from typing import Any

import requests
from flask import Flask, jsonify, render_template, request
from services import (
    DECISION_SUPPORT_DISCLAIMER,
    CropRecommender,
    KnowledgeBase,
    SoilInput,
    compute_npk_advice,
)

BASE_DIR = Path(__file__).resolve().parent

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)

kb = KnowledgeBase(BASE_DIR)
recommender = CropRecommender(
    model_path=BASE_DIR / "crop_model.pkl",
    dataset_path=BASE_DIR / "crops.csv",
)

# Load datasets and model once at startup
try:
    crop_data = kb.load_crops_list()
    techniques_data = kb.load_techniques_list()
    columns = kb.load_feature_columns()
    recommender.load_model()
except (OSError, ValueError, KeyError, pickle.UnpicklingError) as exc:
    print(f"Error loading datasets or model: {exc}")
    crop_data, techniques_data, columns = [], [], kb.load_feature_columns()

CROP_DATABASE = kb.load_npk_advice_db()


def read_schemes_from_csv() -> list[dict[str, Any]]:
    """Read government schemes from schemes.csv."""
    try:
        return kb.load_schemes()
    except (OSError, csv.Error, ValueError, KeyError) as exc:
        print(f"Error reading schemes.csv: {exc}")
        return []


def read_csv() -> list[dict[str, str]]:
    """Read crop diseases from diseases.csv."""
    try:
        return kb.load_diseases()
    except (OSError, csv.Error) as exc:
        print(f"Error reading diseases.csv: {exc}")
        return []


@app.errorhandler(500)
def handle_internal_error(error):
    """Log unhandled exceptions to stderr for Vercel/server logs."""
    traceback.print_exc()
    cause = getattr(error, "original_exception", error)
    return f"Internal Server Error: {type(cause).__name__}", 500


@app.route("/")
def welc():
    """Render the AgriPulse landing page."""
    return render_template("welc.html")


@app.route("/home")
def homepage():
    """Render the interactive AgriPulse home page."""
    return render_template("homepageINT.html")


@app.route("/weather", methods=["POST"])
def get_weather():
    """Fetch current weather and 24-hour rainfall forecast for a city."""
    payload = request.get_json(silent=True) or {}
    city = str(payload.get("city", "")).strip()
    if not city:
        return jsonify({"error": "Please enter a valid city name."}), 400

    api_key = os.environ.get("OPENWEATHER_API_KEY", "").strip()
    if not api_key:
        return (
            jsonify(
                {
                    "error": (
                        "Weather service is not configured. Set the OPENWEATHER_API_KEY "
                        "environment variable to enable live forecasts."
                    )
                }
            ),
            503,
        )

    current_url = "https://api.openweathermap.org/data/2.5/weather"
    forecast_url = "https://api.openweathermap.org/data/2.5/forecast"

    try:
        response = requests.get(
            current_url,
            params={"q": city, "appid": api_key, "units": "metric"},
            timeout=10,
        )
        data = response.json()

        if str(data.get("cod")) != "200":
            status = 404 if str(data.get("cod")) == "404" else 502
            return jsonify({"error": data.get("message", "City not found")}), status

        weather: dict[str, Any] = {
            "city": data["name"],
            "temperature": data["main"]["temp"],
            "description": data["weather"][0]["description"].title(),
            "humidity": data["main"]["humidity"],
            "wind": data["wind"]["speed"],
            "icon": data["weather"][0]["icon"],
        }

        rain_data = data.get("rain", {})
        if "1h" in rain_data:
            weather["rainfall"] = rain_data["1h"]
            weather["rainfall_period"] = "1 hour"
        elif "3h" in rain_data:
            weather["rainfall"] = rain_data["3h"]
            weather["rainfall_period"] = "3 hours"
        else:
            weather["rainfall"] = 0
            weather["rainfall_period"] = "1 hour"

        forecast_response = requests.get(
            forecast_url,
            params={"q": city, "appid": api_key, "units": "metric"},
            timeout=10,
        )
        forecast_data = forecast_response.json()

        if str(forecast_data.get("cod")) == "200":
            total_rain_24h = 0.0
            for forecast in forecast_data.get("list", [])[:8]:
                if "rain" in forecast and "3h" in forecast["rain"]:
                    total_rain_24h += float(forecast["rain"]["3h"])
            weather["forecast_rainfall_24h"] = total_rain_24h

        return jsonify(weather)
    except requests.RequestException as exc:
        return jsonify({"error": f"Unable to reach weather service: {exc}"}), 502
    except (ValueError, KeyError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/chome")
def crop_recommendation():
    """Render the crop recommendation input page."""
    return render_template(
        "recommender.html",
        columns=columns,
        disclaimer=DECISION_SUPPORT_DISCLAIMER,
    )


def _handle_recommendation_request():
    """Validate inputs, predict crop, and attach cultivation technique guidance."""
    try:
        soil_input = SoilInput.from_mapping(request.form)
        recommended_crop, suggestions = recommender.predict_crop(soil_input)
        crop_guidance = kb.get_crop_guidance(recommended_crop, crop_data)
        related_techniques = [row["technique"] for row in techniques_data[:3]]
        return render_template(
            "index.html",
            columns=columns,
            recommendation=recommended_crop,
            suggestions=suggestions,
            crop_guidance=crop_guidance,
            related_techniques=related_techniques,
            disclaimer=DECISION_SUPPORT_DISCLAIMER,
        )
    except ValueError as exc:
        return (
            render_template(
                "index.html",
                columns=columns,
                error=str(exc),
                disclaimer=DECISION_SUPPORT_DISCLAIMER,
            ),
            400,
        )
    except (OSError, KeyError, TypeError, RuntimeError) as exc:
        return (
            render_template(
                "index.html",
                columns=columns,
                error=f"An error occurred during recommendation: {exc}",
                disclaimer=DECISION_SUPPORT_DISCLAIMER,
            ),
            500,
        )


@app.route("/chome/recommend", methods=["POST"])
def recommend():
    """Process user input from /chome to recommend crops."""
    return _handle_recommendation_request()


@app.route("/recommend", methods=["GET", "POST"])
def recommend_alias():
    """Direct /recommend route documented in the AgriPulse architecture."""
    if request.method == "GET":
        return render_template(
            "recommender.html",
            columns=columns,
            disclaimer=DECISION_SUPPORT_DISCLAIMER,
        )
    return _handle_recommendation_request()


@app.route("/crops")
def crops1():
    """Display the list of available crops."""
    crop_names = [row["Crop Name"] for row in crop_data]
    return render_template("crops.html", crop_names=crop_names)


@app.route("/crops/<crop_name>")
def crop_detail(crop_name: str):
    """Display cultivation details for a specific crop."""
    if not crop_data:
        return "Crop database is unavailable.", 503

    target = crop_name.strip().lower()
    crop_info = next(
        (row for row in crop_data if row["Crop Name"].strip().lower() == target),
        None,
    )
    if crop_info is None:
        return f"Crop '{crop_name}' not found.", 404

    crop_names = [row["Crop Name"] for row in crop_data]
    return render_template(
        "crop_detail.html",
        crop_name=crop_info["Crop Name"],
        crop_info=crop_info,
        crop_names=crop_names,
    )


@app.route("/techniques")
def techniques():
    """Display the list of agricultural techniques."""
    technique_names = [row["technique"] for row in techniques_data]
    return render_template("techniques1.html", technique_names=technique_names)


@app.route("/techniques/<technique_name>")
def technique_detail(technique_name: str):
    """Display details for a specific agricultural technique."""
    if not techniques_data:
        return "Techniques database is unavailable.", 503

    target = technique_name.strip().lower()
    technique_info = next(
        (row for row in techniques_data if row["technique"].strip().lower() == target),
        None,
    )
    if technique_info is None:
        return f"Technique '{technique_name}' not found.", 404

    technique_names = [row["technique"] for row in techniques_data]
    return render_template(
        "technique_detail1.html",
        technique_name=technique_info["technique"],
        technique_info=technique_info,
        technique_names=technique_names,
    )


@app.route("/sch")
def scheme_list():
    """Render the list of government agricultural schemes."""
    schemes = read_schemes_from_csv()
    return render_template("schemes.html", schemes=schemes)


@app.route("/sch/scheme/<int:scheme_id>")
def scheme_detail(scheme_id: int):
    """Render details for a specific government scheme."""
    schemes = read_schemes_from_csv()
    scheme_info = next((scheme for scheme in schemes if scheme["id"] == scheme_id), None)
    if scheme_info is None:
        return f"Scheme with ID {scheme_id} not found.", 404
    return render_template("scheme_details.html", scheme_info=scheme_info, schemes=schemes)


@app.route("/dis")
def disease_list():
    """Display the list of crop diseases."""
    diseases = read_csv()
    return render_template("diseases.html", diseases=diseases)


@app.route("/dis/disease/<int:disease_id>")
def disease_detail(disease_id: int):
    """Display symptoms and management guidance for a specific crop disease."""
    diseases = read_csv()
    if disease_id < 0 or disease_id >= len(diseases):
        return f"Disease with ID {disease_id} not found.", 404
    disease = diseases[disease_id]
    return render_template(
        "disease_details.html",
        disease=disease,
        diseases=diseases,
        current_disease=disease["Disease"],
    )


@app.route("/npk")
def npk_input():
    """Render the NPK advisor input page."""
    available_crops = sorted(name.title() for name in CROP_DATABASE)
    return render_template("advisor.html", crops=available_crops)


@app.route("/api/calculate", methods=["POST"])
def calculate_npk():
    """Calculate fertilizer and NPK balancing advice for a crop and acreage."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"advice": ["Invalid JSON request body."]}), 400

    required_keys = ("crop", "n", "p", "k", "acres")
    if any(key not in data for key in required_keys):
        return jsonify({"advice": ["Please provide crop, n, p, k, and acres."]}), 400

    try:
        crop = str(data["crop"])
        n = float(data["n"])
        p = float(data["p"])
        k = float(data["k"])
        acres = float(data["acres"])
    except (TypeError, ValueError):
        return jsonify({"advice": ["Numeric fields (n, p, k, acres) must be valid numbers."]}), 400

    advice, status_code = compute_npk_advice(CROP_DATABASE, crop, n, p, k, acres)
    return jsonify({"advice": advice}), status_code


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(debug=debug_mode)
