import math
from typing import Dict, List, Tuple

import numpy as np

from dataset import AnimalRecord


class FeatureEncoder:
    def __init__(self, records: List[AnimalRecord]) -> None:
        self.records = records
        self.ordinal_maps = {
            "activity_level": {"low": 0.0, "medium": 0.5, "high": 1.0},
            "trainability": {"low": 0.0, "medium": 0.5, "high": 1.0},
        }
        self.nominal_sets = {
            "habitat": ["land", "water", "air"],
            "diet": ["herbivore", "omnivore", "carnivore"],
            "animal_class": ["mammal", "bird", "reptile", "fish"],
        }
        self.binary_map = {"no": 0.0, "yes": 1.0}

        self.quant_fields = ["weight_kg", "height_cm", "speed_kmh", "lifespan_years"]
        self.quant_minmax: Dict[str, Tuple[float, float]] = {}
        self.log_scaled_fields = {"weight_kg", "height_cm", "speed_kmh", "lifespan_years"}
        for field in self.quant_fields:
            values = [self._prepare_numeric(field, getattr(r, field)) for r in records]
            self.quant_minmax[field] = (min(values), max(values))

        self.feature_size = (
            len(self.quant_fields)
            + len(self.ordinal_maps)
            + sum(len(v) for v in self.nominal_sets.values())
            + 1
        )

    def _norm(self, value: float, low: float, high: float) -> float:
        if math.isclose(high, low):
            return 0.0
        return (value - low) / (high - low)

    def _denorm(self, value: float, low: float, high: float) -> float:
        return value * (high - low) + low

    def _prepare_numeric(self, field: str, value: float) -> float:
        if field in self.log_scaled_fields:
            return math.log1p(value)
        return value

    def _restore_numeric(self, field: str, value: float) -> float:
        if field in self.log_scaled_fields:
            return math.expm1(value)
        return value

    def encode(self, record: AnimalRecord) -> np.ndarray:
        vec: List[float] = []
        for field in self.quant_fields:
            low, high = self.quant_minmax[field]
            raw_value = self._prepare_numeric(field, getattr(record, field))
            vec.append(self._norm(raw_value, low, high))

        vec.append(self.ordinal_maps["activity_level"][record.activity_level])
        vec.append(self.ordinal_maps["trainability"][record.trainability])

        for key in ["habitat", "diet", "animal_class"]:
            value = getattr(record, key)
            for option in self.nominal_sets[key]:
                vec.append(1.0 if option == value else 0.0)

        vec.append(self.binary_map[record.has_fur])
        return np.array(vec, dtype=np.float64)

    def decode(self, vector: np.ndarray, name: str = "decoded") -> AnimalRecord:
        idx = 0
        quant_values = {}
        for field in self.quant_fields:
            low, high = self.quant_minmax[field]
            restored = self._denorm(float(vector[idx]), low, high)
            quant_values[field] = round(self._restore_numeric(field, restored), 2)
            idx += 1

        activity_value = float(vector[idx])
        idx += 1
        trainability_value = float(vector[idx])
        idx += 1

        def nearest_ordinal(raw: float) -> str:
            options = list(self.ordinal_maps["activity_level"].items())
            return min(options, key=lambda p: abs(raw - p[1]))[0]

        activity = nearest_ordinal(activity_value)
        trainability = nearest_ordinal(trainability_value)

        habitat_scores = vector[idx : idx + len(self.nominal_sets["habitat"])]
        habitat = self.nominal_sets["habitat"][int(np.argmax(habitat_scores))]
        idx += len(self.nominal_sets["habitat"])

        diet_scores = vector[idx : idx + len(self.nominal_sets["diet"])]
        diet = self.nominal_sets["diet"][int(np.argmax(diet_scores))]
        idx += len(self.nominal_sets["diet"])

        class_scores = vector[idx : idx + len(self.nominal_sets["animal_class"])]
        animal_class = self.nominal_sets["animal_class"][int(np.argmax(class_scores))]
        idx += len(self.nominal_sets["animal_class"])

        has_fur = "yes" if float(vector[idx]) >= 0.5 else "no"

        return AnimalRecord(
            name=name,
            weight_kg=quant_values["weight_kg"],
            height_cm=quant_values["height_cm"],
            speed_kmh=quant_values["speed_kmh"],
            lifespan_years=quant_values["lifespan_years"],
            activity_level=activity,
            trainability=trainability,
            habitat=habitat,
            diet=diet,
            animal_class=animal_class,
            has_fur=has_fur,
        )
