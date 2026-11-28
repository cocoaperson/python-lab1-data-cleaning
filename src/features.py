"""Deterministic features reusable by the LR4 API; fitted statistics stay in Pipeline."""

import itertools
import json
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit

from .lr3_common import DATE, GROUP, ROOT, SEED, TARGET, load, plot, save, table

ENTITY_PATTERNS = {
    "device": re.compile(r'"device_info_serial"\s*:\s*(\d+)'),
    "date": re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    "interval": re.compile(r'"seconds_since_last_occurrence"\s*:\s*(\d+)'),
}
STOP = {
    "device",
    "info",
    "serial",
    "catch",
    "location",
    "tracking",
    "started",
    "at",
    "seconds",
    "since",
    "last",
    "occurrence",
}


def tokens(text):
    return [
        w
        for w in re.findall(r"[a-zа-я]+", str(text).lower().replace("ё", "е"))
        if w not in STOP and len(w) > 2
    ]


def metadata(d):
    unique = {v: json.loads(v) for v in d.dynamic_properties.dropna().unique()}
    return pd.DataFrame(
        {
            "location": d.dynamic_properties.map(
                {v: x.get("catch_location", "unknown") for v, x in unique.items()}
            ),
            "device": d.dynamic_properties.map(
                {v: str(x.get("device_info_serial", "unknown")) for v, x in unique.items()}
            ),
            "started": pd.to_datetime(
                d.dynamic_properties.map(
                    {v: x.get("tracking_started_at") for v, x in unique.items()}
                ),
                utc=True,
            ),
        },
        index=d.index,
    )


def sample_and_split(d):
    s = (
        d.dropna(subset=[TARGET])
        .sample(n=min(20000, d[TARGET].count()), random_state=SEED)
        .reset_index(drop=True)
    )
    tr, te = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(
            s, groups=s.organism_id
        )
    )
    return s, tr, te


class FeatureBuilder(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        m = metadata(X)
        self.device_freq_ = m.device.value_counts(normalize=True).to_dict()
        g = X.assign(_location=m.location).groupby("_location", observed=True)
        self.location_count_ = g.size().to_dict()
        self.location_uncertainty_ = (
            g.coordinate_uncertainty_in_meters.median().astype(float).to_dict()
        )
        self.default_uncertainty_ = float(X.coordinate_uncertainty_in_meters.median())
        return self

    def transform(self, X):
        m = metadata(X)
        t = pd.to_datetime(X[DATE], utc=True)
        o = pd.DataFrame(index=X.index)
        for c in [
            "decimal_latitude",
            "decimal_longitude",
            "coordinate_uncertainty_in_meters",
            "seconds_since_previous",
        ]:
            o[c] = X[c].astype(float)
        o["sex"] = X.sex.astype("string").fillna("unknown").astype(object)
        o["catch_location"] = m.location.fillna("unknown").astype(object)
        o["device_frequency"] = m.device.map(self.device_freq_).fillna(0).astype(float)
        for name, value in {
            "year": t.dt.year,
            "month": t.dt.month,
            "day": t.dt.day,
            "hour": t.dt.hour,
            "minute": t.dt.minute,
            "weekday": t.dt.dayofweek,
            "dayofyear": t.dt.dayofyear,
            "weekofyear": t.dt.isocalendar().week,
        }.items():
            o[name] = value.astype(float)
        o["weekend"] = (t.dt.dayofweek >= 5).astype(float)
        o["days_from_start"] = (t - pd.Timestamp("2013-05-17", tz="UTC")).dt.total_seconds() / 86400
        o["days_since_deployment"] = (t - m.started).dt.total_seconds() / 86400
        o["deployment_month"] = m.started.dt.month.astype(float)
        for name, period in [("hour", 24), ("month", 12), ("weekday", 7), ("minute", 60)]:
            o[name + "_sin"] = np.sin(2 * np.pi * o[name] / period)
            o[name + "_cos"] = np.cos(2 * np.pi * o[name] / period)
        o["night_utc"] = ((t.dt.hour < 6) | (t.dt.hour >= 20)).astype(float)
        o["location_count"] = m.location.map(self.location_count_).fillna(0).astype(float)
        o["location_uncertainty_median"] = (
            m.location.map(self.location_uncertainty_)
            .fillna(self.default_uncertainty_)
            .astype(float)
        )
        o["uncertainty_deviation"] = (
            o.coordinate_uncertainty_in_meters - o.location_uncertainty_median
        )
        text = X.dynamic_properties.fillna("") + " " + X.sampling_effort.fillna("")
        o["text_length"] = text.str.len().astype(float)
        o["text_words"] = text.map(lambda x: len(tokens(x))).astype(float)
        for name, pattern in ENTITY_PATTERNS.items():
            o["entity_" + name + "_count"] = text.str.count(pattern).astype(float)
        for word in ["oostende", "zeebrugge", "vlissingen", "terminals", "vismijn"]:
            o["text_has_" + word] = text.str.lower().str.contains(word, regex=False).astype(float)
        o["distance_capture_coast"] = np.hypot(
            (o.decimal_latitude - 51.23) * 111, (o.decimal_longitude - 2.93) * 70
        )
        o["solar_hour"] = (o.hour + o.decimal_longitude / 15) % 24
        o["latitude_band"] = (
            pd.cut(
                o.decimal_latitude,
                [-90, 40, 48, 51, 53, 90],
                labels=["south", "mid", "coast_south", "coast", "north"],
            )
            .astype("string")
            .fillna("unknown")
            .astype(object)
        )
        return o


class FeatureSelector(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.dropped_ = {}
        keep = []
        for c in X:
            if X[c].value_counts(normalize=True, dropna=False).iloc[0] > 0.95:
                self.dropped_[c] = "dominant_share > 0.95"
            else:
                keep.append(c)
        numeric = X[keep].select_dtypes(include="number")
        corr = numeric.corr().abs()
        accepted = []
        for c in numeric:
            duplicate = next((a for a in accepted if corr.loc[c, a] > 0.9), None)
            if duplicate:
                self.dropped_[c] = f"|Pearson| > 0.9 with {duplicate}"
            else:
                accepted.append(c)
        self.columns_ = [c for c in keep if c not in self.dropped_]
        return self

    def transform(self, X):
        return X[self.columns_].copy()


def source(c):
    if c.startswith(("text_", "entity_")):
        return "Текст"
    if c.startswith(("location_", "uncertainty_deviation")):
        return "Агрегаты по группе"
    if c in ["sex", "catch_location", "device_frequency", "latitude_band"]:
        return "Категории"
    if c in [
        "decimal_latitude",
        "decimal_longitude",
        "coordinate_uncertainty_in_meters",
        "seconds_since_previous",
        "distance_capture_coast",
    ]:
        return "Исходные числовые"
    return "Дата"


def text_analysis(d):
    texts = d.dynamic_properties.fillna("") + " " + d.sampling_effort.fillna("")
    counts = texts.value_counts()
    freq = Counter()
    pairs = Counter()
    for t, n in counts.items():
        words = tokens(t)
        freq.update({w: k * int(n) for w, k in Counter(words).items()})
        pairs.update({p: k * int(n) for p, k in Counter(itertools.pairwise(words)).items()})
    topwords = freq.most_common(30)
    topbi = pairs.most_common(30)
    t6 = pd.DataFrame(
        [
            {
                "Ранг": i + 1,
                "Слово": topwords[i][0] if i < len(topwords) else "—",
                "Частота слова": topwords[i][1] if i < len(topwords) else 0,
                "Биграмма": " ".join(topbi[i][0]) if i < len(topbi) else "—",
                "Частота биграммы": topbi[i][1] if i < len(topbi) else 0,
            }
            for i in range(max(len(topwords), len(topbi)))
        ]
    )
    table("table6_full", t6)
    table("table6", t6.head(5))
    lex = pd.DataFrame(
        {
            w: texts.str.lower().str.contains(r"\b" + w + r"\b", regex=True)
            for w in ["oostende", "zeebrugge", "vlissingen", "terminals", "vismijn"]
        }
    )
    lex.index = d[DATE]
    lex.resample("MS").mean().plot(figsize=(9, 3.5))
    plt.ylabel("Доля записей")
    plt.xlabel("Месяц UTC")
    plot("09_lexicon")
    vec = TfidfVectorizer(tokenizer=tokens, token_pattern=None, lowercase=False)
    unique = list(counts.index)
    mat = vec.fit_transform(unique)
    lookup = {t: i for i, t in enumerate(unique)}
    weights = counts.reindex(unique).to_numpy()
    overall = np.asarray(mat.T.dot(weights) / weights.sum()).ravel()
    names = vec.get_feature_names_out()
    rows = []
    for group, idx in d.groupby(GROUP, observed=True).groups.items():
        gc = texts.loc[idx].value_counts()
        w = np.zeros(len(unique))
        for t, n in gc.items():
            w[lookup[t]] = n
        means = np.asarray(mat.T.dot(w) / w.sum()).ravel()
        contrast = means - overall
        ranked = [j for j in np.argsort(contrast)[::-1] if means[j] > 0][:5]
        for j in ranked:
            rows.append(
                {
                    "group": str(group),
                    "word": names[j],
                    "mean_tfidf": float(means[j]),
                    "delta": float(contrast[j]),
                }
            )
    table("tfidf", pd.DataFrame(rows))
    return {
        "vocabulary": len(freq),
        "bigrams": len(pairs),
        "text_kind": "Structured JSON metadata; no free-form descriptions",
        "tfidf": rows,
    }


def run():
    d = load()
    text_summary = text_analysis(d)
    s, tr, te = sample_and_split(d)
    builder = FeatureBuilder().fit(s.iloc[tr])
    cand = builder.transform(s)
    selector = FeatureSelector().fit(cand.iloc[tr])
    selected = selector.transform(cand)
    if len(selected.columns) < 20:
        raise ValueError(f"Only {len(selected.columns)} retained features")
    base = s.copy()
    base["split"] = "train"
    base.loc[te, "split"] = "test"
    for c in selected:
        base["f__" + c] = selected[c]
    base.to_parquet(ROOT / "data/processed/features.parquet", index=False)
    rows = []
    for src in ["Категории", "Дата", "Агрегаты по группе", "Текст", "Исходные числовые"]:
        cols = [c for c in selected if source(c) == src]
        drops = [c for c in selector.dropped_ if source(c) == src]
        rows.append(
            {
                "Источник": src,
                "Колонок": len(cols),
                "Примеры": ", ".join(cols[:3]),
                "Отброшено": ", ".join(drops) or "—",
            }
        )
    table("table7", pd.DataFrame(rows))
    lines = [
        "# Витрина ЛР3",
        "",
        "20000 случайных записей (seed=42), непустая высота. Имена сохраняются для ЛР4.",
        "Модель получает исходные поля и вычисляет признаки своим Pipeline; f__ — материализованная витрина.",
        "Экспортные статистики и отбор обучены только на train; каждый CV-fold переобучает их самостоятельно.",
        "Идентификаторы и обе цели сохранены для аудита, но не являются входами модели. Разбиение по птицам.",
        "",
        "| Колонка | Тип | Источник | Расчёт / роль | Модель |",
        "|---|---|---|---|---|",
    ]
    formulas = {
        "device_frequency": "Доля device_info_serial в train; новая птица = 0",
        "location_count": "Число train-записей места отлова",
        "location_uncertainty_median": "Медиана неопределённости координат места отлова на train",
        "uncertainty_deviation": "Неточность минус медиана места отлова",
        "distance_capture_coast": "Приближённое расстояние от (51.23,2.93), км",
        "solar_hour": "(UTC-час + долгота/15) mod 24",
        "days_from_start": "Дни с фиксированной даты 2013-05-17",
        "days_since_deployment": "Дни с tracking_started_at",
        "latitude_band": "Интервалы широты -90,40,48,51,53,90",
        "text_length": "Число символов двух исходных JSON-строк",
        "text_words": "Число токенов после regex и STOP",
        "night_utc": "Час <6 или >=20",
        "weekend": "День недели >=5",
        "catch_location": "Поле из dynamic_properties",
        "sex": "Исходный пол, пропуск = unknown",
    }
    for c in base:
        original = c.removeprefix("f__")
        if c.startswith("f__"):
            if original.endswith(("_sin", "_cos")):
                component, func = original.rsplit("_", 1)
                period = {"hour": 24, "month": 12, "weekday": 7, "minute": 60}[component]
                rule = f"{func}(2π × {component} / {period})"
            elif original.startswith("text_has_"):
                rule = f"1, если {original[9:]} есть в JSON-метаданных без учёта регистра; иначе 0"
            elif original in [
                "year",
                "month",
                "day",
                "hour",
                "minute",
                "weekday",
                "deployment_month",
            ]:
                rule = (
                    "Месяц tracking_started_at, 1–12"
                    if original == "deployment_month"
                    else f"Компонента {original} event_date в UTC; weekday 0–6"
                )
            else:
                rule = formulas.get(
                    original, "Исходное числовое измерение без преобразования, float64"
                )
            role = "Да, через тот же FeatureBuilder"
        else:
            rule = (
                "Исходное поле для FeatureBuilder"
                if c
                in [
                    DATE,
                    "sex",
                    "dynamic_properties",
                    "sampling_effort",
                    "decimal_latitude",
                    "decimal_longitude",
                    "coordinate_uncertainty_in_meters",
                    "seconds_since_previous",
                ]
                else "Ключ / цель / аудит разбиения"
            )
            role = "Сырой вход" if rule.startswith("Исходное поле") else "Нет"
        lines.append(
            f"| {c} | {base[c].dtype} | {source(original) if c.startswith('f__') else 'clean.parquet'} | {rule} | {role} |"
        )
    lines += ["", "## Отброшенные кандидаты"] + [
        f"- {c}: {reason}" for c, reason in selector.dropped_.items()
    ]
    lines += [
        "",
        "## Исключение утечки",
        "- Высота и height_missing/height_negative/height_iqr_flag/height_mad_flag не подаются ни в одну модель.",
        "- scientific_name и vernacular_name не подаются в классификатор; species не используется и в регрессоре для общего контракта.",
        "- id, occurrence_id, organism_id, organism_name и буквальный device_info_serial исключены; organism_id используется только для разбиения.",
        "- Агрегаты высоты не создаются. Все частоты, групповые медианы, отбор и импутация обучаются внутри CV.",
        "- Статистика текста описывает структуру метаданных и географию отлова, а не свободную речь.",
    ]
    (ROOT / "FEATURES.md").write_text("\n".join(lines), encoding="utf-8")
    result = {
        "rows": len(base),
        "features": len(selected.columns),
        "selected": list(selected),
        "dropped": selector.dropped_,
        "train_rows": len(tr),
        "test_rows": len(te),
        "train_birds": s.iloc[tr].organism_id.nunique(),
        "test_birds": s.iloc[te].organism_id.nunique(),
        "text": text_summary,
    }
    save("features", result)
    return result


if __name__ == "__main__":
    run()
    print("Completed: results/lr3/features.json")
