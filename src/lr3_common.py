"""Shared input contract for LR3, independent of the current directory."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/lr3"
PLOTS = ROOT / "plots/lr3"
TARGET = "minimum_distance_above_surface_in_meters"
GROUP = "scientific_name"
DATE = "event_date"
SEED = 42
RAW = [
    "id",
    TARGET,
    GROUP,
    DATE,
    "organism_id",
    "sex",
    "dynamic_properties",
    "sampling_effort",
    "decimal_latitude",
    "decimal_longitude",
    "coordinate_uncertainty_in_meters",
    "seconds_since_previous",
]


def load():
    d = pd.read_parquet(ROOT / "data/processed/clean.parquet", columns=RAW)
    mapping = {v: json.loads(v) for v in d.dynamic_properties.dropna().unique()}
    d["catch_location"] = d.dynamic_properties.map(
        {v: x.get("catch_location", "unknown") for v, x in mapping.items()}
    ).astype("string")
    return d


def save(name, obj):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def table(name, df):
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / f"{name}.csv", index=False, encoding="utf-8-sig")


def plot(name):
    PLOTS.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(PLOTS / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close()
