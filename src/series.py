"""Monthly series; holdout is isolated before descriptive training operations."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf

from .lr3_common import DATE, GROUP, load, plot, save, table


def forecasts(s, h=6, season=12, k=4):
    train, tail = s.iloc[:-h], s.iloc[-h:]
    if len(train) < season or h > season:
        raise ValueError("Insufficient history")
    return (
        train,
        tail,
        {
            "Последнее": np.repeat(train.iloc[-1], h),
            "Сезонный": train.iloc[-season:].to_numpy()[:h],
            "Среднее 4": np.repeat(train.iloc[-k:].mean(), h),
        },
    )


def run():
    d = load()
    s = d.set_index(DATE).resample("MS").size().rename("records")
    train, tail, pred = forecasts(s)
    smooth = pd.DataFrame(
        {
            "series": train,
            "rolling": train.rolling(4).mean(),
            "ewm": train.ewm(alpha=0.3, adjust=False).mean(),
        }
    )
    smooth.plot(figsize=(9, 3.5))
    plt.ylabel("Число GPS-записей")
    plt.xlabel("Месяц UTC (обучающая часть)")
    plot("04_smooth")
    dec = seasonal_decompose(train, model="additive", period=12)
    fig = dec.plot()
    fig.set_size_inches(9, 6)
    plot("05_decomposition")
    resid = dec.resid.dropna()
    mad = float(1.4826 * (resid - resid.median()).abs().median())
    out = resid[(resid - resid.median()).abs() > 3 * mad]
    dif = train.diff().dropna()
    ac = acf(dif, nlags=24, fft=False)
    acs = {i: float(ac[i]) for i in range(1, 25)}
    best = max(acs, key=lambda i: abs(acs[i]))
    plot_acf(dif, lags=24, zero=False)
    plt.xlabel("Лаг, месяцев")
    plt.title("ACF первых разностей train")
    plot("06_acf")
    changes = pd.Series(
        {
            train.index[i]: train.iloc[i : i + 4].mean() - train.iloc[i - 4 : i].mean()
            for i in range(4, len(train) - 3)
        }
    )
    candidate = changes.abs().idxmax()
    fig, axs = plt.subplots(2, 1, figsize=(9, 6))
    baseline_info = {}
    for col, ax in [(GROUP, axs[0]), ("catch_location", axs[1])]:
        pivot = (
            d.groupby([pd.Grouper(key=DATE, freq="MS"), col], observed=True)
            .size()
            .unstack(fill_value=0)
            .reindex(s.index, fill_value=0)
        )
        base = pd.Series(
            {c: pivot[c].loc[pivot[c].ne(0).idxmax() :].iloc[:4].mean() for c in pivot}
        )
        (pivot / base * 100).plot(ax=ax)
        ax.set_ylabel("Индекс, первые 4 месяца группы = 100")
        ax.legend(fontsize=7)
        baseline_info[col] = {
            "included": list(map(str, pivot.columns)),
            "baseline": base.to_dict(),
            "rule": "First four calendar months starting at first nonzero observation of each group; pre-start zeroes are not activity",
        }
    plot("07_group_indices")
    plt.figure(figsize=(9, 3.5))
    plt.plot(train.index, train, label="train")
    plt.plot(tail.index, tail, "ko-", label="test")
    rows = []
    for name, p in pred.items():
        plt.plot(tail.index, p, "--", label=name)
        rows.append(
            {
                "Правило": name,
                "MAE": float(np.abs(tail.to_numpy() - p).mean()),
                "MAPE %": None
                if (tail == 0).any()
                else float((np.abs(tail.to_numpy() - p) / tail.to_numpy()).mean() * 100),
                "Комментарий": "h=6; season=12; k=4 заданы заранее",
            }
        )
    plt.legend(fontsize=8)
    plt.ylabel("GPS-записи")
    plot("08_forecast")
    table("table5", pd.DataFrame(rows))
    summary = {
        "periods": len(s),
        "train_periods": len(train),
        "empty": int((s == 0).sum()),
        "h": 6,
        "window": 4,
        "season": 12,
        "acf_lag": best,
        "acf": acs[best],
        "outliers": [x.strftime("%Y-%m") for x in out.index],
        "break_candidate": candidate.strftime("%Y-%m"),
        "break_change": float(changes[candidate]),
        "group_indices": baseline_info,
        "forecast": rows,
    }
    table(
        "table4",
        pd.DataFrame(
            {
                "Показатель": [
                    "Величина и период",
                    "Число периодов / пустых",
                    "Train / хвост",
                    "Окно / сезон",
                    "Максимум |ACF|",
                    "Выбросы остатка",
                    "Кандидат перелома",
                ],
                "Значение": [
                    "Число записей; месяц",
                    f"{len(s)} / {int((s == 0).sum())}",
                    f"{len(train)} / 6",
                    "4 / 12",
                    f"лаг {best}: {acs[best]:.3f}",
                    ", ".join(summary["outliers"]) or "Нет",
                    f"{summary['break_candidate']}; причина не установлена",
                ],
            }
        ),
    )
    table("monthly_series", s.reset_index())
    save("series", summary)
    return summary


if __name__ == "__main__":
    run()
    print("Completed: results/lr3/series.json")
