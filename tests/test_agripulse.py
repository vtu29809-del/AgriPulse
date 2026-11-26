"""Automated unit, integration, and system tests for AgriPulse (Report Table 5.1 & modules)."""

from __future__ import annotations

import sys
import tomllib
import warnings
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import appin
from services import CropRecommender, KnowledgeBase, SoilInput, compute_npk_advice


@pytest.fixture()
def client():
    """Return a Flask test client for AgriPulse."""
    appin.app.config.update(TESTING=True)
    with appin.app.test_client() as test_client:
        yield test_client


# --- Unit Tests ---


def test_soil_input_accepts_canonical_and_alias_fields():
    canonical = SoilInput.from_mapping(
        {
            "Soil_pH": "6.5",
            "Nitrogen_Content": "50",
            "Phosphorus_Content": "20",
            "Potassium_Content": "30",
            "Rainfall_mm": "100",
            "Temperature_C": "25",
            "Humidity_percent": "80",
        }
    )
    assert canonical.ph == 6.5
    assert canonical.n == 50.0

    alias = SoilInput.from_mapping(
        {
            "ph": "7.0",
            "N": "45",
            "P": "25",
            "K": "35",
            "rainfall": "200",
            "temperature": "28",
            "humidity": "85",
        }
    )
    assert alias.ph == 7.0
    assert alias.humidity == 85.0


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"Soil_pH": "6.5"},
        {
            "Soil_pH": "6.5",
            "Nitrogen_Content": "50",
            "Phosphorus_Content": "20",
            "Potassium_Content": "30",
            "Rainfall_mm": "",
            "Temperature_C": "25",
            "Humidity_percent": "80",
        },
        {
            "Soil_pH": "15.2",
            "Nitrogen_Content": "50",
            "Phosphorus_Content": "20",
            "Potassium_Content": "30",
            "Rainfall_mm": "100",
            "Temperature_C": "25",
            "Humidity_percent": "80",
        },
        {
            "Soil_pH": "-1",
            "Nitrogen_Content": "50",
            "Phosphorus_Content": "20",
            "Potassium_Content": "30",
            "Rainfall_mm": "100",
            "Temperature_C": "25",
            "Humidity_percent": "80",
        },
        {
            "Soil_pH": "6.5",
            "Nitrogen_Content": "50",
            "Phosphorus_Content": "20",
            "Potassium_Content": "30",
            "Rainfall_mm": "-10",
            "Temperature_C": "25",
            "Humidity_percent": "80",
        },
        {
            "Soil_pH": "6.5",
            "Nitrogen_Content": "50",
            "Phosphorus_Content": "20",
            "Potassium_Content": "30",
            "Rainfall_mm": "100",
            "Temperature_C": "25",
            "Humidity_percent": "120",
        },
    ],
)
def test_soil_input_rejects_missing_or_out_of_range(bad_payload):
    with pytest.raises(ValueError):
        SoilInput.from_mapping(bad_payload)


def test_model_loads_cleanly_without_warnings():
    recommender = CropRecommender()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        recommender.load_model()
        soil = SoilInput(ph=6.5, n=50, p=20, k=30, rainfall=100, temperature=25, humidity=80)
        crop, suggestions = recommender.predict_crop(soil)

    assert caught == []
    assert crop in [row["Crop Name"] for row in appin.crop_data]
    assert len(suggestions) == 3


def test_model_fallback_trains_when_pickle_missing(tmp_path):
    recommender = CropRecommender(
        model_path=tmp_path / "missing.pkl",
        dataset_path=PROJECT_ROOT / "crops.csv",
    )
    recommender.load_model()
    soil = SoilInput(ph=6.5, n=50, p=20, k=30, rainfall=100, temperature=25, humidity=80)
    crop, suggestions = recommender.predict_crop(soil)
    assert crop in [row["Crop Name"] for row in appin.crop_data]
    assert len(suggestions) == 3


def test_knowledge_base_datasets_load_cleanly():
    kb = KnowledgeBase()
    assert len(kb.load_crops_list()) == 15
    assert len(kb.load_techniques_list()) == 10
    assert len(kb.load_schemes()) == 9
    assert len(kb.load_diseases()) == 20
    assert len(kb.load_npk_advice_db()) == 15


def test_vercel_pyproject_entrypoint_config():
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["tool"]["vercel"]["entrypoint"] == "appin:app"
    assert hasattr(appin, "app")


def test_compute_npk_advice_validation_and_logic():
    db = appin.CROP_DATABASE
    advice, status = compute_npk_advice(db, "Wheat", 60, 50, 40, 2)
    assert status == 200
    assert any("Urea" in line for line in advice)

    advice_opt, status_opt = compute_npk_advice(db, "Wheat", 100, 50, 40, 1)
    assert status_opt == 200
    assert any("optimal" in line.lower() for line in advice_opt)

    _, status_bad_area = compute_npk_advice(db, "Wheat", 80, 40, 30, 0)
    assert status_bad_area == 400

    _, status_unknown = compute_npk_advice(db, "Dragonfruit", 80, 40, 30, 1)
    assert status_unknown == 404


# --- Integration & System Tests (Report Table 5.1: TC1 - TC6) ---


def test_landing_and_home_pages(client):
    res_root = client.get("/")
    assert res_root.status_code == 200
    assert b"AgriPulse" in res_root.data

    res_home = client.get("/home")
    assert res_home.status_code == 200
    assert b"AgriPulse" in res_home.data


def test_tc1_valid_recommendation_returns_crop_technique_and_disclaimer(client):
    payload = {
        "Soil_pH": "6.5",
        "Nitrogen_Content": "50",
        "Phosphorus_Content": "20",
        "Potassium_Content": "30",
        "Rainfall_mm": "100",
        "Temperature_C": "25",
        "Humidity_percent": "80",
    }
    for endpoint in ("/chome/recommend", "/recommend"):
        res = client.post(endpoint, data=payload)
        assert res.status_code == 200
        html = res.get_data(as_text=True)
        assert "Recommended Crop" in html
        assert "Cultivation &amp; Technique Guidance" in html
        assert "Related Farming Techniques" in html
        assert "not a guarantee of an agricultural outcome" in html


def test_tc2_empty_fields_rejected_with_error(client):
    payload = {
        "Soil_pH": "6.5",
        "Nitrogen_Content": "",
        "Phosphorus_Content": "20",
        "Potassium_Content": "30",
        "Rainfall_mm": "100",
        "Temperature_C": "25",
        "Humidity_percent": "80",
    }
    res = client.post("/recommend", data=payload)
    assert res.status_code == 400
    html = res.get_data(as_text=True)
    assert "Please enter all seven values." in html
    assert "Recommended Crop</h3>" not in html


def test_tc3_out_of_range_values_rejected(client):
    bad_rainfall = {
        "Soil_pH": "6.5",
        "Nitrogen_Content": "50",
        "Phosphorus_Content": "20",
        "Potassium_Content": "30",
        "Rainfall_mm": "-5",
        "Temperature_C": "25",
        "Humidity_percent": "80",
    }
    res = client.post("/chome/recommend", data=bad_rainfall)
    assert res.status_code == 400
    assert "out of range" in res.get_data(as_text=True)

    bad_ph = dict(bad_rainfall, Rainfall_mm="100", Soil_pH="15")
    res_ph = client.post("/recommend", data=bad_ph)
    assert res_ph.status_code == 400
    assert "out of range" in res_ph.get_data(as_text=True)


def test_tc4_disease_module_routes(client):
    res_list = client.get("/dis")
    assert res_list.status_code == 200
    assert "Rust Diseases" in res_list.get_data(as_text=True)

    res_detail = client.get("/dis/disease/0")
    assert res_detail.status_code == 200
    html = res_detail.get_data(as_text=True)
    assert "Symptoms:" in html
    assert "Prevention:" in html
    assert "Treatment:" in html

    assert client.get("/dis/disease/999").status_code == 404


def test_tc5_techniques_module_routes(client):
    res_list = client.get("/techniques")
    assert res_list.status_code == 200
    assert "Crop Rotation" in res_list.get_data(as_text=True)

    res_detail = client.get("/techniques/Crop%20Rotation")
    assert res_detail.status_code == 200
    assert "Details of Crop Rotation" in res_detail.get_data(as_text=True)

    assert client.get("/techniques/UnknownTech").status_code == 404


def test_tc6_schemes_module_routes(client):
    res_list = client.get("/sch")
    assert res_list.status_code == 200
    assert "PM-KISAN" in res_list.get_data(as_text=True)

    res_detail = client.get("/sch/scheme/1")
    assert res_detail.status_code == 200
    html = res_detail.get_data(as_text=True)
    assert "Pradhan Mantri Kisan Samman Nidhi (PM-KISAN) Details" in html

    assert client.get("/sch/scheme/999").status_code == 404


def test_crops_and_npk_routes(client):
    assert client.get("/crops").status_code == 200
    assert client.get("/crops/Wheat").status_code == 200
    assert client.get("/crops/wheat").status_code == 200
    assert client.get("/crops/NoSuchCrop").status_code == 404

    assert client.get("/npk").status_code == 200
    res_api = client.post(
        "/api/calculate",
        json={"crop": "Wheat", "n": 50, "p": 30, "k": 20, "acres": 2},
    )
    assert res_api.status_code == 200
    assert len(res_api.get_json()["advice"]) >= 2

    res_bad = client.post(
        "/api/calculate",
        json={"crop": "Wheat", "n": -5, "p": 30, "k": 20, "acres": 2},
    )
    assert res_bad.status_code == 400


def test_weather_endpoint_handles_config_and_mocked_response(client, monkeypatch):
    monkeypatch.delenv("OPENWEATHER_API_KEY", raising=False)
    res_unconfigured = client.post("/weather", json={"city": "Chennai"})
    assert res_unconfigured.status_code == 503

    res_empty = client.post("/weather", json={"city": ""})
    assert res_empty.status_code == 400

    monkeypatch.setenv("OPENWEATHER_API_KEY", "test-key")
    current_resp = MagicMock()
    current_resp.json.return_value = {
        "cod": 200,
        "name": "Chennai",
        "main": {"temp": 30.5, "humidity": 75},
        "weather": [{"description": "light rain", "icon": "10d"}],
        "wind": {"speed": 4.2},
        "rain": {"1h": 1.5},
    }
    forecast_resp = MagicMock()
    forecast_resp.json.return_value = {
        "cod": "200",
        "list": [{"rain": {"3h": 2.0}}, {"rain": {"3h": 1.0}}],
    }
    with patch("appin.requests.get", side_effect=[current_resp, forecast_resp]):
        res_ok = client.post("/weather", json={"city": "Chennai"})
        assert res_ok.status_code == 200
        body = res_ok.get_json()
        assert body["city"] == "Chennai"
        assert body["rainfall"] == 1.5
        assert body["forecast_rainfall_24h"] == 3.0
