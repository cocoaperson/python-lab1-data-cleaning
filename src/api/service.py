"""Load artifacts once; all dataset and model logic stays on the server."""

import hashlib
import json
import logging

import joblib
import pandas as pd

from .config import Settings
from .schemas import EXAMPLE, FeatureImportance, GroupStats, Health, PredictIn, PredictOut

LOGGER = logging.getLogger(__name__)
GROUP = "scientific_name"
TARGET = "minimum_distance_above_surface_in_meters"
SCOPE = (
    "Модель различает два вида чаек по GPS и метаданным INBO 2013–2016. "
    "Качество на других местах и периодах не проверено."
)


class ServiceUnavailable(Exception):
    pass


class UnknownGroup(Exception):
    pass


class BirdService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = None
        self.version = None
        self.frame = None
        self.importance = None
        self.issues = []
        self.stats = {}

    def load(self):
        try:
            self.model = joblib.load(self.settings.model_path)
            if not callable(getattr(self.model, "predict_proba", None)):
                raise TypeError("Expected a classifier with predict_proba")
            digest = hashlib.sha256(self.settings.model_path.read_bytes()).hexdigest()[:12]
            self.version = "lr3-rf-" + digest
        except Exception:
            self.model = None
            self.version = None
            self.issues.append("Модель не загружена; см. README, раздел Данные.")
            LOGGER.exception("Model load failed")
        try:
            self.frame = pd.read_parquet(self.settings.features_path, columns=[GROUP, TARGET])
            for name, group in self.frame.groupby(GROUP, observed=True):
                values = group[TARGET]
                valid = values.dropna()
                self.stats[str(name)] = GroupStats(
                    group=str(name),
                    count=len(group),
                    target=TARGET,
                    unit="м",
                    median=float(valid.median()) if len(valid) else None,
                    mean=round(float(valid.mean()), 6) if len(valid) else None,
                    missing_share=round(float(values.isna().mean()), 6),
                )
        except Exception:
            self.frame = None
            self.stats = {}
            self.issues.append("Витрина не загружена; см. README, раздел Данные.")
            LOGGER.exception("Feature table load failed")
        try:
            raw = json.loads(self.settings.importance_path.read_text(encoding="utf-8"))
            self.importance = sorted(
                [FeatureImportance.model_validate(row) for row in raw],
                key=lambda row: row.importance,
                reverse=True,
            )
            if not self.importance:
                raise ValueError("Empty importance file")
        except Exception:
            self.importance = None
            self.issues.append("Важности не загружены; см. README, раздел Данные.")
            LOGGER.exception("Importance load failed")
        return self

    def health(self):
        return Health(
            status="degraded" if self.issues else "ok",
            model_loaded=self.model is not None,
            rows=0 if self.frame is None else len(self.frame),
            model_version=self.version,
            groups=sorted(self.stats),
            issues=self.issues,
            input_example=PredictIn(**EXAMPLE),
            sex_options=["male", "female", "unknown"],
            scope=SCOPE,
        )

    def group_stats(self, name):
        if self.frame is None:
            raise ServiceUnavailable("Витрина не загружена; см. README, раздел Данные.")
        if name not in self.stats:
            raise UnknownGroup("Группа не найдена. Список доступен в /health.")
        return self.stats[name]

    def top_features(self, limit):
        if self.importance is None:
            raise ServiceUnavailable("Важности не загружены; см. README, раздел Данные.")
        return self.importance[:limit]

    def predict(self, item: PredictIn):
        if self.model is None:
            raise ServiceUnavailable("Модель не загружена; см. README, раздел Данные.")
        # The serialized Pipeline owns exactly the same fitted FeatureBuilder as LR3.
        frame = pd.DataFrame([item.model_dump()])
        probability = self.model.predict_proba(frame)[0]
        prediction = str(self.model.classes_[probability.argmax()])
        return PredictOut(
            prediction=prediction,
            probabilities={
                str(c): round(float(p), 6)
                for c, p in zip(self.model.classes_, probability, strict=True)
            },
            model_version=self.version,
            notice=SCOPE,
        )
