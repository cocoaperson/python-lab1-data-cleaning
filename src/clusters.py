"""KMeans and DBSCAN on label-free standardized features."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .lr3_common import GROUP, ROOT, SEED, TARGET, plot, save, table


def silhouette(X, labels):
    mask = labels >= 0
    if len(np.unique(labels[mask])) < 2:
        return None
    return float(
        silhouette_score(
            X[mask], labels[mask], sample_size=min(2000, mask.sum()), random_state=SEED
        )
    )


def run():
    d = pd.read_parquet(ROOT / "data/processed/features.parquet")
    cols = [c for c in d if c.startswith("f__") and pd.api.types.is_numeric_dtype(d[c])]
    X = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(d[cols]))
    rows = []
    fits = {}
    with threadpool_limits(limits=2):
        for k in range(2, 11):
            km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
            fits[k] = km
            rows.append(
                {
                    "method": "KMeans",
                    "k": k,
                    "inertia": float(km.inertia_),
                    "silhouette": silhouette(X, km.labels_),
                    "noise": 0.0,
                }
            )
        kval = max(rows, key=lambda r: r["silhouette"])["k"]
        km = fits[kval]
        distances = NearestNeighbors(n_neighbors=10).fit(X).kneighbors(X)[0][:, -1]
        dbrows = []
        dbfit = None
        for quantile in [0.6, 0.75, 0.85, 0.9, 0.95, 0.99]:
            eps = float(np.quantile(distances, quantile))
            db = DBSCAN(eps=max(eps, 0.01), min_samples=10, n_jobs=1).fit(X)
            noise = float((db.labels_ == -1).mean())
            score = silhouette(X, db.labels_)
            dbrows.append(
                {
                    "eps": eps,
                    "quantile": quantile,
                    "noise": noise,
                    "k": len(set(db.labels_) - {-1}),
                    "silhouette": score,
                }
            )
            if noise <= 0.2 and score is not None:
                dbfit = db
                break
        if dbfit is None:
            raise ValueError("No DBSCAN setting with <=20% noise and >=2 clusters")
    dbrow = dbrows[-1]
    rows.append(
        {
            "method": f"DBSCAN eps={dbrow['eps']:.3f}",
            "k": dbrow["k"],
            "inertia": None,
            "silhouette": dbrow["silhouette"],
            "noise": dbrow["noise"],
        }
    )
    table("table8", pd.DataFrame(rows))
    table("dbscan_search", pd.DataFrame(dbrows))
    _fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    axs[0].plot(range(2, 11), [r["inertia"] for r in rows[:-1]], "o-")
    axs[0].set(xlabel="k", ylabel="Инерция")
    axs[1].plot(range(2, 11), [r["silhouette"] for r in rows[:-1]], "o-")
    axs[1].set(xlabel="k", ylabel="Силуэт (2000 строк)")
    plot("10_elbow_silhouette")
    pca = PCA(n_components=2, random_state=SEED)
    xy = pca.fit_transform(X)
    plt.figure(figsize=(8, 4.5))
    for k in range(kval):
        mask = km.labels_ == k
        plt.scatter(
            xy[mask, 0],
            xy[mask, 1],
            s=3,
            color=plt.get_cmap("tab10")(k),
            alpha=0.4,
            label=f"Кластер {k}",
        )
    plt.legend(markerscale=4)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(f"PCA: две компоненты {pca.explained_variance_ratio_.sum():.1%} дисперсии")
    plot("11_pca")
    passport = []
    examples = []
    for k in range(kval):
        mask = km.labels_ == k
        center = X[mask].mean(axis=0)
        top = np.argsort(np.abs(center))[-3:][::-1]
        markers = [f"{cols[i][3:]} {center[i]:+.2f}σ" for i in top]
        leader = cols[top[0]][3:]
        names = {
            "text_has_vlissingen": "Место отлова Vlissingen",
            "text_has_oostende": "Место отлова Oostende",
            "text_has_zeebrugge": "Место отлова Zeebrugge",
        }
        name = names.get(leader, f"{'Выше' if center[top[0]] > 0 else 'Ниже'} среднего: {leader}")
        passport.append(
            {
                "Кластер": k,
                "Название": name,
                "Размер %": float(mask.mean() * 100),
                "Признаки": "; ".join(markers),
                "Медиана высоты": float(d.loc[mask, TARGET].median()),
            }
        )
        idx = np.flatnonzero(mask)
        nearest = idx[np.argsort(np.linalg.norm(X[mask] - km.cluster_centers_[k], axis=1))[:3]]
        for i in nearest:
            examples.append(
                {
                    "cluster": k,
                    "id": d.iloc[i]["id"],
                    "height": float(d.iloc[i][TARGET]),
                    "species": str(d.iloc[i][GROUP]),
                }
            )
    table("table9", pd.DataFrame(passport))
    table("cluster_examples", pd.DataFrame(examples))
    cross = pd.crosstab(km.labels_, d[GROUP])
    table("cluster_species", cross.reset_index())
    result = {
        "sample": len(d),
        "numeric_features": len(cols),
        "chosen_k": kval,
        "selection": "Maximum fixed-sample silhouette; elbow and profiles inspected",
        "pca_variance": pca.explained_variance_ratio_.tolist(),
        "dbscan": dbrow,
        "purity": float(cross.max(axis=1).sum() / cross.values.sum()),
        "profiles": passport,
    }
    save("clusters", result)
    return result


if __name__ == "__main__":
    run()
    print("Completed: results/lr3/clusters.json")
