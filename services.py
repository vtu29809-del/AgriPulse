"""Domain services and data-access helpers for AgriPulse."""

from __future__ import annotations

import csv
import math
import pickle
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = Path(__file__).resolve().parent

FEATURE_COLUMNS = [
    "Soil_pH",
    "Nitrogen_Content",
    "Phosphorus_Content",
    "Potassium_Content",
    "Rainfall_mm",
    "Temperature_C",
    "Humidity_percent",
]

# Maps alternative report field names (Chapter 10) to canonical dataset columns.
FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "Soil_pH": ("Soil_pH", "ph", "pH"),
    "Nitrogen_Content": ("Nitrogen_Content", "N", "n"),
    "Phosphorus_Content": ("Phosphorus_Content", "P", "p"),
    "Potassium_Content": ("Potassium_Content", "K", "k"),
    "Rainfall_mm": ("Rainfall_mm", "rainfall"),
    "Temperature_C": ("Temperature_C", "temperature"),
    "Humidity_percent": ("Humidity_percent", "humidity"),
}

FEATURE_RANGES: dict[str, tuple[float, float, str]] = {
    "Soil_pH": (0.0, 14.0, "Soil pH"),
    "Nitrogen_Content": (0.0, 500.0, "Nitrogen (N)"),
    "Phosphorus_Content": (0.0, 500.0, "Phosphorus (P)"),
    "Potassium_Content": (0.0, 500.0, "Potassium (K)"),
    "Rainfall_mm": (0.0, 5000.0, "Rainfall (mm)"),
    "Temperature_C": (0.0, 60.0, "Temperature (°C)"),
    "Humidity_percent": (0.0, 100.0, "Humidity (%)"),
}

DECISION_SUPPORT_DISCLAIMER = (
    "Disclaimer: This recommendation is intended as decision support based on the entered "
    "soil and environmental values, and is not a guarantee of an agricultural outcome."
)


@dataclass
class SoilInput:
    """Validated soil and environmental inputs for crop recommendation."""

    ph: float
    n: float
    p: float
    k: float
    rainfall: float
    temperature: float
    humidity: float

    @classmethod
    def from_mapping(cls, form_data: Any) -> SoilInput:
        """Parse and validate all seven inputs from a form or dict-like mapping."""
        parsed: dict[str, float] = {}
        missing: list[str] = []

        for canonical, aliases in FIELD_ALIASES.items():
            raw_value = None
            for key in aliases:
                if key in form_data:
                    candidate = str(form_data.get(key, "")).strip()
                    if candidate != "":
                        raw_value = candidate
                        break
            if raw_value is None:
                missing.append(FEATURE_RANGES[canonical][2])
                continue
            try:
                num = float(raw_value)
            except ValueError as exc:
                label = FEATURE_RANGES[canonical][2]
                raise ValueError(f"Invalid numeric value for {label}.") from exc
            if not math.isfinite(num):
                label = FEATURE_RANGES[canonical][2]
                raise ValueError(f"{label} must be a finite number.")
            parsed[canonical] = num

        if missing:
            raise ValueError("Please enter all seven values.")

        instance = cls(
            ph=parsed["Soil_pH"],
            n=parsed["Nitrogen_Content"],
            p=parsed["Phosphorus_Content"],
            k=parsed["Potassium_Content"],
            rainfall=parsed["Rainfall_mm"],
            temperature=parsed["Temperature_C"],
            humidity=parsed["Humidity_percent"],
        )
        instance.validate()
        return instance

    def validate(self) -> bool:
        """Validate that every parameter falls within sensible agronomic bounds."""
        for col, value in self.to_dict().items():
            low, high, label = FEATURE_RANGES[col]
            if value < low or value > high:
                raise ValueError(
                    f"{label} value ({value}) is out of range. Allowed range is {low} to {high}."
                )
        return True

    def to_dict(self) -> dict[str, float]:
        """Return features ordered to match the trained model's feature order."""
        return {
            "Soil_pH": self.ph,
            "Nitrogen_Content": self.n,
            "Phosphorus_Content": self.p,
            "Potassium_Content": self.k,
            "Rainfall_mm": self.rainfall,
            "Temperature_C": self.temperature,
            "Humidity_percent": self.humidity,
        }

    def to_array(self) -> np.ndarray:
        """Convert validated inputs into a 2D numpy array for inference."""
        ordered = [self.to_dict()[col] for col in FEATURE_COLUMNS]
        return np.asarray([ordered], dtype=float)


def load_training_arrays(dataset_path: Path | None = None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load crops.csv into feature matrix X, label vector y, and feature column names."""
    csv_path = dataset_path or (BASE_DIR / "crops.csv")
    with open(csv_path, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError("crops.csv is empty or missing headers.")
        feature_cols = [col for col in reader.fieldnames if col != "Recommended_Crop"]
        rows_x: list[list[float]] = []
        rows_y: list[str] = []
        for row in reader:
            crop = (row.get("Recommended_Crop") or "").strip()
            if not crop or any((row.get(col) or "").strip() == "" for col in feature_cols):
                continue
            rows_x.append([float(row[col]) for col in feature_cols])
            rows_y.append(crop)

    return np.asarray(rows_x, dtype=float), np.asarray(rows_y, dtype=str), feature_cols


class CropRecommender:
    """Loads the trained ML classifier and produces crop recommendations."""

    def __init__(
        self,
        model_path: Path | None = None,
        dataset_path: Path | None = None,
    ) -> None:
        self.model_path = model_path or (BASE_DIR / "crop_model.pkl")
        self.dataset_path = dataset_path or (BASE_DIR / "crops.csv")
        self.model: Any = None

    def _train_fallback_model(self) -> RandomForestClassifier:
        """Train RandomForestClassifier directly from crops.csv if pickle is incompatible."""
        X, y, _ = load_training_arrays(self.dataset_path)
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X, y)
        return model

    def load_model(self) -> Any:
        """Load the serialized model, falling back to in-memory training across sklearn versions."""
        if self.model_path.exists():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    try:
                        self.model = joblib.load(self.model_path)
                    except (OSError, pickle.UnpicklingError, ValueError, EOFError):
                        with open(self.model_path, "rb") as file:
                            self.model = pickle.load(file)
                return self.model
            except (Warning, OSError, pickle.UnpicklingError, ValueError, EOFError, AttributeError):
                pass

        self.model = self._train_fallback_model()
        return self.model

    def predict_crop(self, soil_input: SoilInput, top_k: int = 3) -> tuple[str, list[str]]:
        """Predict the best crop and top-k ranked suggestions."""
        if self.model is None:
            self.load_model()

        features = soil_input.to_array()
        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(features)[0]
            ranked = sorted(
                zip(self.model.classes_, probabilities),
                key=lambda item: item[1],
                reverse=True,
            )
            primary = str(ranked[0][0])
            suggestions = [str(crop) for crop, _ in ranked[:top_k]]
            return primary, suggestions

        prediction = str(self.model.predict(features)[0])
        return prediction, [prediction]


class KnowledgeBase:
    """Loads agricultural knowledge base CSV datasets relative to the project root."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = base_dir or BASE_DIR

    def load_feature_columns(self) -> list[str]:
        """Load feature column names from crops.csv."""
        crops_path = self.base_dir / "crops.csv"
        if not crops_path.exists():
            return list(FEATURE_COLUMNS)
        with open(crops_path, "r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if not reader.fieldnames:
                return list(FEATURE_COLUMNS)
            return [col for col in reader.fieldnames if col != "Recommended_Crop"]

    def load_crops_list(self) -> list[dict[str, str]]:
        """Load detailed crop cultivation records from crop_data.csv."""
        path = self.base_dir / "crop_data.csv"
        if not path.exists():
            return []
        with open(path, "r", newline="", encoding="utf-8") as file:
            return [
                row
                for row in csv.DictReader(file)
                if (row.get("Crop Name") or "").strip()
            ]

    def load_techniques_list(self) -> list[dict[str, str]]:
        """Load farming technique records from techniquesf.csv."""
        path = self.base_dir / "techniquesf.csv"
        if not path.exists():
            return []
        with open(path, "r", newline="", encoding="utf-8") as file:
            return [
                row
                for row in csv.DictReader(file)
                if (row.get("technique") or "").strip()
            ]

    def load_npk_advice_db(self) -> dict[str, dict[str, int]]:
        """Load ideal NPK ranges per crop from advice.csv."""
        advice_db: dict[str, dict[str, int]] = {}
        path = self.base_dir / "advice.csv"
        if not path.exists():
            return advice_db
        with open(path, "r", newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                crop_key = row["Crop"].strip().lower()
                advice_db[crop_key] = {
                    "N_min": int(row["N_min"]),
                    "N_max": int(row["N_max"]),
                    "P_min": int(row["P_min"]),
                    "P_max": int(row["P_max"]),
                    "K_min": int(row["K_min"]),
                    "K_max": int(row["K_max"]),
                }
        return advice_db

    def load_schemes(self) -> list[dict[str, Any]]:
        """Load government schemes from schemes.csv."""
        schemes: list[dict[str, Any]] = []
        path = self.base_dir / "schemes.csv"
        if not path.exists():
            return schemes
        with open(path, "r", newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                parsed_row: dict[str, Any] = dict(row)
                parsed_row["id"] = int(row["id"])
                schemes.append(parsed_row)
        return schemes

    def load_diseases(self) -> list[dict[str, str]]:
        """Load crop disease guidance from diseases.csv."""
        path = self.base_dir / "diseases.csv"
        if not path.exists():
            return []
        with open(path, "r", newline="", encoding="utf-8") as file:
            return list(csv.DictReader(file))

    def get_crop_guidance(
        self, crop_name: str, crops_list: list[dict[str, str]] | None = None
    ) -> dict[str, str] | None:
        """Look up cultivation guidance for a recommended crop."""
        records = crops_list if crops_list is not None else self.load_crops_list()
        target = crop_name.strip().lower()
        return next(
            (row for row in records if row["Crop Name"].strip().lower() == target),
            None,
        )


def compute_npk_advice(
    crop_database: dict[str, dict[str, int]],
    crop_name: str,
    n: float,
    p: float,
    k: float,
    acres: float,
) -> tuple[list[str], int]:
    """Generate NPK adjustment advice and HTTP status code for the given inputs."""
    crop_key = crop_name.strip().lower()
    if not crop_key:
        return ["Please enter a crop name."], 400
    if any(not math.isfinite(val) for val in (n, p, k, acres)):
        return ["All numeric values must be finite numbers."], 400
    if n < 0 or p < 0 or k < 0:
        return ["NPK values cannot be negative."], 400
    if acres <= 0:
        return ["Cultivation area (acres) must be greater than zero."], 400

    if crop_key not in crop_database:
        return [f"Crop '{crop_name}' is not in the database. Please choose a valid crop."], 404

    ranges = crop_database[crop_key]
    advice: list[str] = []

    if n < ranges["N_min"]:
        amount = round((ranges["N_min"] - n) * acres, 2)
        advice.append(f"Add {amount} kg of Urea to increase Nitrogen for {acres} acre(s).")
        advice.append(
            "Mix Urea evenly with the top 6-8 inches of soil and irrigate immediately to prevent nitrogen loss."
        )
    elif n > ranges["N_max"]:
        amount = round((n - ranges["N_max"]) * acres, 2)
        advice.append(
            f"Reduce Nitrogen by {amount} kg for {acres} acre(s) using controlled-release fertilizers."
        )
        advice.append(
            "Apply nitrogen in split doses during the crop's growth stages to avoid excessive buildup."
        )

    if p < ranges["P_min"]:
        amount = round((ranges["P_min"] - p) * acres, 2)
        advice.append(f"Add {amount} kg of Superphosphate for Phosphorus for {acres} acre(s).")
        advice.append(
            "Incorporate Superphosphate into the soil close to the root zone for better absorption."
        )
    elif p > ranges["P_max"]:
        amount = round((p - ranges["P_max"]) * acres, 2)
        advice.append(
            f"Reduce Phosphorus by {amount} kg for {acres} acre(s) using phosphate binders."
        )
        advice.append("Avoid applying additional phosphorus fertilizers until soil levels stabilize.")

    if k < ranges["K_min"]:
        amount = round((ranges["K_min"] - k) * acres, 2)
        advice.append(f"Use {amount} kg of Potash to increase Potassium for {acres} acre(s).")
        advice.append("Mix Potash thoroughly with the soil and water immediately for better uptake.")
    elif k > ranges["K_max"]:
        amount = round((k - ranges["K_max"]) * acres, 2)
        advice.append(
            f"Reduce Potassium by {amount} kg for {acres} acre(s) using potassium-binding substances."
        )
        advice.append("Apply less potassium in subsequent crop cycles to balance the soil.")

    if not advice:
        advice.append(
            f"Your soil's NPK values are optimal for {acres} acre(s) of {crop_key} cultivation."
        )

    advice.append(
        f"Ideal NPK ranges for {crop_key.title()} are: "
        f"N: {ranges['N_min']}-{ranges['N_max']}, "
        f"P: {ranges['P_min']}-{ranges['P_max']}, "
        f"K: {ranges['K_min']}-{ranges['K_max']}."
    )
    return advice, 200
