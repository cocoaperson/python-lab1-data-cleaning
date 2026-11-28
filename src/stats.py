"""Pre-registered hypotheses; repeated GPS fixes are not independent birds."""

import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportions_ztest

from .lr3_common import DATE, GROUP, SEED, TARGET, load, plot, save, table


def bootstrap_median(values, n_boot=2000, seed=SEED):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        raise ValueError("Empty observations")
    v, c = np.unique(values, return_counts=True)
    n = len(values)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        cumulative = np.cumsum(rng.multinomial(n, c / n))
        out[i] = (
            v[np.searchsorted(cumulative, (n - 1) // 2 + 1)]
            + v[np.searchsorted(cumulative, n // 2 + 1)]
        ) / 2
    return out


def run():
    d = load()
    y = d[TARGET].dropna()
    shift = float(y.min())
    z = np.log1p(y - shift)
    ci = np.quantile(bootstrap_median(y), [0.025, 0.975])
    t2 = pd.DataFrame(
        {
            "Показатель": [
                "Среднее, м",
                "Медиана, м",
                "Асимметрия исходная",
                "Асимметрия log1p(y-min)",
                "95% CI медианы, м",
                "Повторов",
            ],
            "Значение": [y.mean(), y.median(), y.skew(), z.skew(), str(ci.tolist()), 2000],
        }
    )
    table("table2", t2)
    _fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    axs[0].hist(y, bins=100)
    axs[0].set(xlabel="Высота, м (полный диапазон)", ylabel="Число записей")
    axs[1].hist(z, bins=100)
    axs[1].set(xlabel=f"log1p(высота + {-shift:g})", ylabel="Число записей")
    plot("01_distribution")
    birds = (
        d.groupby("organism_id", observed=True)
        .agg(
            height=(TARGET, "median"),
            species=(GROUP, "first"),
            location=("catch_location", "first"),
        )
        .dropna(subset=["height"])
    )
    a = birds.loc[birds.species == "Larus argentatus", "height"].to_numpy()
    b = birds.loc[birds.species == "Larus fuscus", "height"].to_numpy()
    effect = float(np.median(b) - np.median(a))
    diff = bootstrap_median(b, seed=43) - bootstrap_median(a, seed=44)
    h1p = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    h1ci = np.quantile(diff, [0.025, 0.975]).tolist()
    groups = {str(k): v.height.to_numpy() for k, v in birds.groupby("location")}
    kstat, kp = kruskal(*groups.values())
    pairs = list(itertools.combinations(groups, 2))
    pp = [mannwhitneyu(groups[a], groups[b], alternative="two-sided").pvalue for a, b in pairs]
    reject, adj, _, _ = multipletests(pp, method="holm")
    pairdf = pd.DataFrame(
        [
            {
                "a": a,
                "b": b,
                "p_raw": p,
                "p_holm": q,
                "reject": bool(r),
                "median_b_minus_a": float(np.median(groups[b]) - np.median(groups[a])),
            }
            for (a, b), p, q, r in zip(pairs, pp, adj, reject)
        ]
    )
    table("holm_pairs", pairdf)
    table("bird_groups", birds.groupby("location").height.agg(["size", "median"]).reset_index())
    summer = d.loc[(d[DATE] >= "2015-06-01") & (d[DATE] < "2015-09-01")].dropna(subset=[TARGET])
    autumn = d.loc[(d[DATE] >= "2015-09-01") & (d[DATE] < "2015-12-01")].dropna(subset=[TARGET])
    counts = np.array([(summer[TARGET] < 0).sum(), (autumn[TARGET] < 0).sum()])
    ns = np.array([len(summer), len(autumn)])
    _, zp = proportions_ztest(counts, ns)
    propdiff = float(np.diff(counts / ns)[0] * 100)
    before = summer.assign(neg=summer[TARGET] < 0).groupby("organism_id", observed=True).neg.mean()
    after = autumn.assign(neg=autumn[TARGET] < 0).groupby("organism_id", observed=True).neg.mean()
    paired = pd.concat([before, after], axis=1, keys=["before", "after"]).dropna()
    dv = (paired.after - paired.before).to_numpy() * 100
    rng = np.random.default_rng(SEED)
    paired_ci = np.quantile(
        [rng.choice(dv, len(dv)).mean() for _ in range(2000)], [0.025, 0.975]
    ).tolist()
    locmed = [np.median(x) for x in groups.values()]
    h2effect = float(max(locmed) - min(locmed))
    eps = float(max(0, (kstat - len(groups) + 1) / (len(birds) - len(groups))))
    t3 = pd.DataFrame(
        [
            {
                "№": 1,
                "Гипотеза": "Различия видов, по птицам",
                "Тест": "Mann–Whitney",
                "p": h1p,
                "Эффект": f"{effect:.2f} м; CI {h1ci[0]:.2f}..{h1ci[1]:.2f}",
                "Вывод": f"p<0.05: {h1p < 0.05}; порог 5 м: {abs(effect) >= 5}",
            },
            {
                "№": 2,
                "Гипотеза": "Пять мест отлова, по птицам",
                "Тест": "Kruskal–Wallis",
                "p": float(kp),
                "Эффект": f"Размах {h2effect:.2f} м; eps²={eps:.3f}",
                "Вывод": f"Holm: {int(reject.sum())}/{len(pairs)} пар",
            },
            {
                "№": 3,
                "Гипотеза": "Отрицательные высоты осень–лето",
                "Тест": "Z двух долей",
                "p": float(zp),
                "Эффект": f"{propdiff:.2f} п.п.",
                "Вывод": "p описательный: зависимые GPS-точки",
            },
        ]
    )
    table("table3", t3)
    cols = [
        TARGET,
        "decimal_latitude",
        "decimal_longitude",
        "coordinate_uncertainty_in_meters",
        "seconds_since_previous",
    ]
    pear = d[cols].corr(method="pearson")
    spear = d[cols].corr(method="spearman")
    delta = pear - spear
    labels = ["высота", "широта", "долгота", "неточность", "интервал"]
    plt.figure(figsize=(6, 4.8))
    plt.imshow(delta, vmin=-1, vmax=1, cmap="coolwarm")
    plt.colorbar(label="Pearson − Spearman")
    plt.xticks(range(5), labels, rotation=30, ha="right")
    plt.yticks(range(5), labels)
    for i in range(5):
        for j in range(5):
            plt.text(j, i, f"{delta.iloc[i, j]:.2f}", ha="center", va="center")
    plot("02_correlations")
    table("pearson", pear.reset_index())
    table("spearman", spear.reset_index())
    ij = np.unravel_index(np.triu(np.abs(delta.to_numpy()), 1).argmax(), delta.shape)
    sim = []
    for name, part in [("Все записи", d)] + [
        (str(n), p) for n, p in d.groupby(GROUP, observed=True)
    ]:
        med = part.groupby("sex", observed=True)[TARGET].median()
        sim.append({"group": name, "male_minus_female": float(med["male"] - med["female"])})
    st = pd.DataFrame(sim)
    table("simpson", st)
    plt.figure(figsize=(8, 3))
    plt.barh(st.group, st.male_minus_female)
    plt.axvline(0, color="black")
    plt.xlabel("Разность медиан male − female, м")
    plot("03_simpson")
    result = {
        "n": len(d),
        "valid": len(y),
        "birds": len(birds),
        "mean": float(y.mean()),
        "median": float(y.median()),
        "skew": float(y.skew()),
        "shifted_skew": float(z.skew()),
        "shift": -shift,
        "bootstrap_ci": ci.tolist(),
        "bootstrap_repeats": 2000,
        "h1": {"p": h1p, "effect": effect, "ci": h1ci, "n_argentatus": len(a), "n_fuscus": len(b)},
        "h2": {
            "p": float(kp),
            "holm_significant": int(reject.sum()),
            "pairs": len(pairs),
            "epsilon_squared": eps,
        },
        "h3": {
            "p": float(zp),
            "difference_pp": propdiff,
            "counts": counts.tolist(),
            "totals": ns.tolist(),
            "paired_birds": len(dv),
            "paired_mean_difference_pp": float(dv.mean()),
            "paired_ci": paired_ci,
        },
        "largest_correlation_difference": {
            "a": cols[ij[0]],
            "b": cols[ij[1]],
            "pearson": float(pear.iloc[ij]),
            "spearman": float(spear.iloc[ij]),
        },
        "simpson": sim,
    }
    save("stats", result)
    return result


if __name__ == "__main__":
    run()
    print("Completed: results/lr3/stats.json")
