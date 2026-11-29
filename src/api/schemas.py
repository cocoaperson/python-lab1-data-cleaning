"""Eight original columns; validation preserves the original JSON text."""

import json
from datetime import UTC, date, datetime
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

LOCATIONS = (
    "APM Terminals, Zeebrugge",
    "Kleine Vlakte, Zeebrugge",
    "Vismijn, Oostende",
    "Visserskaai, Oostende",
    "Vlissingen",
)
EXAMPLE = {
    "event_date": "2014-06-15T12:00:00Z",
    "sex": "female",
    "dynamic_properties": '{"device_info_serial":801,"catch_location":"Vismijn, Oostende",'
    '"tracking_started_at":"2013-05-17"}',
    "sampling_effort": '{"seconds_since_last_occurrence":1800}',
    "decimal_latitude": 51.23,
    "decimal_longitude": 2.93,
    "coordinate_uncertainty_in_meters": 20,
    "seconds_since_previous": 1800,
}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class DynamicProperties(StrictModel):
    device_info_serial: int = Field(strict=True, gt=0, le=2147483647)
    catch_location: Literal[
        "APM Terminals, Zeebrugge",
        "Kleine Vlakte, Zeebrugge",
        "Vismijn, Oostende",
        "Visserskaai, Oostende",
        "Vlissingen",
    ]
    tracking_started_at: date = Field(ge=date(2000, 1, 1), le=date(2100, 1, 1))


class SamplingEffort(StrictModel):
    seconds_since_last_occurrence: int = Field(strict=True, ge=0, le=31536000)


class PredictIn(StrictModel):
    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, json_schema_extra={"example": EXAMPLE}
    )
    event_date: AwareDatetime = Field(
        ge=datetime(2000, 1, 1, tzinfo=UTC),
        le=datetime(2100, 1, 1, tzinfo=UTC),
        description="Дата GPS-наблюдения ISO 8601 с часовым поясом",
    )
    sex: Literal["male", "female", "unknown"]
    dynamic_properties: str = Field(min_length=2, max_length=1000)
    sampling_effort: str = Field(min_length=2, max_length=200)
    decimal_latitude: float = Field(ge=-90, le=90)
    decimal_longitude: float = Field(ge=-180, le=180)
    coordinate_uncertainty_in_meters: float = Field(ge=0, le=2147483647)
    seconds_since_previous: float | None = Field(ge=0, le=31536000)

    @field_validator("dynamic_properties", "sampling_effort")
    @classmethod
    def validate_json(cls, value, info):
        schema = DynamicProperties if info.field_name == "dynamic_properties" else SamplingEffort
        try:
            schema.model_validate_json(value)
        except ValueError as error:
            raise ValueError(f"Неверный JSON в {info.field_name}: {error}") from None
        # Spacing and key order affect text_length in the trained LR3 pipeline.
        return value

    @model_validator(mode="after")
    def dates_in_order(self):
        started = date.fromisoformat(json.loads(self.dynamic_properties)["tracking_started_at"])
        if started > self.event_date.astimezone(UTC).date():
            raise ValueError("Начало отслеживания позже GPS-наблюдения")
        return self


class Health(StrictModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    rows: int = Field(ge=0)
    model_version: str | None
    groups: list[str]
    issues: list[str]
    input_example: PredictIn
    sex_options: list[str]
    scope: str


class GroupStats(StrictModel):
    group: str
    count: int = Field(ge=1)
    target: str
    unit: str
    median: float | None
    mean: float | None
    missing_share: float = Field(ge=0, le=1)


class FeatureImportance(StrictModel):
    feature: str
    importance: float
    std: float = Field(ge=0)


class PredictOut(StrictModel):
    prediction: str
    probabilities: dict[str, float]
    model_version: str
    notice: str


class ErrorOut(StrictModel):
    detail: str
