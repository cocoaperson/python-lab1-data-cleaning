"""Rebuild both saved pipelines from features.parquet without test leakage."""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from .features import FeatureBuilder, FeatureSelector
from .lr3_common import DATE, GROUP, ROOT, SEED, TARGET, plot, save, table

INPUTS = [
    DATE,
    "sex",
    "dynamic_properties",
    "sampling_effort",
    "decimal_latitude",
    "decimal_longitude",
    "coordinate_uncertainty_in_meters",
    "seconds_since_previous",
]


def pipeline(estimator):
    prep = ColumnTransformer(
        [
            (
                "num",
                Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                make_column_selector(dtype_include=np.number),
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                make_column_selector(dtype_exclude=np.number),
            ),
        ]
    )
    return Pipeline(
        [
            ("features", FeatureBuilder()),
            ("select", FeatureSelector()),
            ("prep", prep),
            ("model", estimator),
        ]
    )


def run():
    d = pd.read_parquet(ROOT / "data/processed/features.parquet")
    tr = d.split == "train"
    te = ~tr
    X = d[INPUTS]
    groups = d.loc[tr, "organism_id"]
    Xtr = X.loc[tr]
    Xte = X.loc[te]
    assert set(d.loc[tr, "organism_id"]).isdisjoint(set(d.loc[te, "organism_id"]))
    cv = GroupKFold(5)
    split = list(cv.split(Xtr, groups=groups))
    rows = []
    saved = {}
    detail = {}
    imps = {}
    (ROOT / "models").mkdir(exist_ok=True)
    candidates = {
        "regression": {
            "Baseline": DummyRegressor(strategy="median"),
            "Linear": Ridge(alpha=1),
            "Trees": RandomForestRegressor(
                n_estimators=60, max_depth=12, min_samples_leaf=10, random_state=SEED, n_jobs=2
            ),
        },
        "classification": {
            "Baseline": DummyClassifier(strategy="most_frequent"),
            "Linear": LogisticRegression(max_iter=1500, C=1),
            "Trees": RandomForestClassifier(
                n_estimators=60,
                max_depth=12,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=2,
            ),
        },
    }
    with threadpool_limits(limits=2):
        for task, choices in candidates.items():
            y = d[TARGET] if task == "regression" else d[GROUP].astype(str)
            scoring = "neg_mean_absolute_error" if task == "regression" else "f1_macro"
            fits = {}
            scores = {}
            metrics = {}
            for name, est in choices.items():
                p = pipeline(est)
                sc = cross_val_score(p, Xtr, y[tr], cv=split, scoring=scoring, n_jobs=1)
                p.fit(Xtr, y[tr])
                pred = p.predict(Xte)
                metric = float(
                    mean_absolute_error(y[te], pred)
                    if task == "regression"
                    else f1_score(y[te], pred, average="macro")
                )
                row = {
                    "task": task,
                    "model": name,
                    "cv_mean": float(-sc.mean() if task == "regression" else sc.mean()),
                    "cv_std": float(sc.std()),
                    "test": metric,
                }
                if task == "regression":
                    row.update(
                        rmse=float(root_mean_squared_error(y[te], pred)),
                        r2=float(r2_score(y[te], pred)),
                    )
                else:
                    row.update(accuracy=float(accuracy_score(y[te], pred)))
                rows.append(row)
                fits[name] = p
                scores[name] = float(sc.mean())
                metrics[name] = metric
                print(task, name, "CV", scores[name], flush=True)
            best = max(scores, key=scores.get)
            p = fits[best]
            saved[task] = p
            pred = p.predict(Xte)
            detail[task] = {
                "best": best,
                "selection": "5-fold GroupKFold training scores only",
                "baseline_test": metrics["Baseline"],
                "best_test": metrics[best],
            }
            if task == "regression":
                detail[task].update(
                    rmse=float(root_mean_squared_error(y[te], pred)),
                    r2=float(r2_score(y[te], pred)),
                    gain=float((metrics["Baseline"] - metrics[best]) / metrics["Baseline"]),
                )
            else:
                detail[task].update(
                    accuracy=float(accuracy_score(y[te], pred)),
                    gain=float((metrics[best] - metrics["Baseline"]) / metrics["Baseline"]),
                    confusion=confusion_matrix(y[te], pred, labels=p.classes_).tolist(),
                    classes=p.classes_.tolist(),
                )
                ConfusionMatrixDisplay.from_predictions(y[te], pred, xticks_rotation=15)
                plot("14_confusion")
            # Permute selected, nonredundant engineered features, using the fitted tail
            # of the same pipeline; raw JSON fields otherwise bundle many features.
            f = p.named_steps["select"].transform(p.named_steps["features"].transform(Xte))
            tail = Pipeline([("prep", p.named_steps["prep"]), ("model", p.named_steps["model"])])
            idx = np.random.default_rng(SEED).choice(len(f), min(2000, len(f)), replace=False)
            pi = permutation_importance(
                tail,
                f.iloc[idx],
                y[te].iloc[idx],
                scoring=scoring,
                n_repeats=5,
                random_state=SEED,
                n_jobs=1,
            )
            imp = [
                {"feature": c, "importance": float(m), "std": float(s)}
                for c, m, s in zip(f.columns, pi.importances_mean, pi.importances_std)
            ]
            imp = sorted(imp, key=lambda r: r["importance"], reverse=True)
            imps[task] = imp[:10]
            name = "regressor" if task == "regression" else "classifier"
            joblib.dump(p, ROOT / f"models/{name}.joblib")
            np.testing.assert_array_equal(
                joblib.load(ROOT / f"models/{name}.joblib").predict(Xte.iloc[:20]), pred[:20]
            )
        depthrows = []
        for depth in [1, 2, 4, 8, 16, None]:
            p = pipeline(DecisionTreeRegressor(max_depth=depth, random_state=SEED))
            p.fit(Xtr, d.loc[tr, TARGET])
            depthrows.append(
                {
                    "depth": "unlimited" if depth is None else str(depth),
                    "train_mae": float(mean_absolute_error(d.loc[tr, TARGET], p.predict(Xtr))),
                    "test_mae": float(mean_absolute_error(d.loc[te, TARGET], p.predict(Xte))),
                }
            )
    table("table10", pd.DataFrame(rows))
    table("table11", pd.DataFrame(depthrows))
    plt.figure(figsize=(8, 3.5))
    plt.plot(
        [r["depth"] for r in depthrows], [r["train_mae"] for r in depthrows], "o-", label="train"
    )
    plt.plot(
        [r["depth"] for r in depthrows], [r["test_mae"] for r in depthrows], "o-", label="test"
    )
    plt.xlabel("Глубина дерева")
    plt.ylabel("MAE, м")
    plt.legend()
    plot("12_overfit")
    selected = max(detail, key=lambda t: detail[t]["gain"])
    chosen = imps[selected]
    _fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for task, ax in zip(["regression", "classification"], axs):
        imp = imps[task][::-1]
        ax.barh(
            [i["feature"] for i in imp],
            [i["importance"] for i in imp],
            xerr=[i["std"] for i in imp],
        )
        ax.set_title(task)
        ax.set_xlabel("Падение качества при перестановке")
    plot("13_importance")
    table("table12", pd.DataFrame(chosen[:5]))
    (ROOT / "models/importance.json").write_text(
        json.dumps(chosen, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (ROOT / "models/importance_all.json").write_text(
        json.dumps(imps, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    detail.update(
        selected_for_lr4=selected,
        relative_gain_definition="regression: (MAE_base-MAE)/MAE_base; classification: (F1-F1_base)/F1_base; descriptive cross-task heuristic",
        train_rows=int(tr.sum()),
        test_rows=int(te.sum()),
        group_overlap=0,
        cv_folds=5,
        importance_test_sample=min(2000, int(te.sum())),
        input_columns=INPUTS,
        importance=imps,
    )
    (ROOT / "models/metadata.json").write_text(
        json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save("models", detail)
    return detail


if __name__ == "__main__":
    run()
    print("Completed: results/lr3/models.json")
