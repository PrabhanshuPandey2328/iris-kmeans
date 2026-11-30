import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans as SkKMeans
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUT, exist_ok=True)

# ---- chart styling (light surface, categorical slots 1-3) -------------------
SURFACE = "#ffffff"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
CLUSTER_COLORS = ["#257de0", "#f47230", "#00b894"]  # blue, orange, aqua
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.facecolor": SURFACE,
        "figure.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


# ---- K-Means from scratch ---------------------------------------------------
class KMeansScratch:
    """Lloyd's algorithm with k-means++ initialisation."""

    def __init__(self, k, max_iter=300, tol=1e-6, seed=42):
        self.k, self.max_iter, self.tol = k, max_iter, tol
        self.rng = np.random.default_rng(seed)

    def _init_centroids(self, X):
        # k-means++: spread the initial centroids out
        centroids = [X[self.rng.integers(len(X))]]
        for _ in range(1, self.k):
            d2 = np.min(((X[:, None, :] - np.array(centroids)[None]) ** 2).sum(2), axis=1)
            probs = d2 / d2.sum()
            centroids.append(X[self.rng.choice(len(X), p=probs)])
        return np.array(centroids)

    def fit(self, X):
        self.centroids = self._init_centroids(X)
        self.history = []
        for it in range(self.max_iter):
            # 1) assignment step: nearest centroid
            d2 = ((X[:, None, :] - self.centroids[None]) ** 2).sum(2)
            labels = d2.argmin(1)
            # 2) update step: mean of each cluster
            new = np.array(
                [X[labels == j].mean(0) if np.any(labels == j) else self.centroids[j] for j in range(self.k)]
            )
            shift = np.linalg.norm(new - self.centroids)
            self.centroids = new
            self.history.append(float(((X - self.centroids[labels]) ** 2).sum()))
            if shift < self.tol:
                break
        self.labels_ = labels
        self.inertia_ = float(((X - self.centroids[labels]) ** 2).sum())
        self.n_iter_ = it + 1
        return self


def best_of(X, k, n_init=10):
    """Run several random starts and keep the lowest-inertia model."""
    best = None
    for s in range(n_init):
        m = KMeansScratch(k, seed=s).fit(X)
        if best is None or m.inertia_ < best.inertia_:
            best = m
    return best


def main():
    # ---- data ---------------------------------------------------------------
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    y_true = iris.target
    species = list(iris.target_names)
    X = StandardScaler().fit_transform(df.values)  # K-Means is distance based -> scale features

    # ---- choose k: elbow + silhouette ---------------------------------------
    ks = list(range(2, 9))
    inertias, sils = [], []
    for k in ks:
        m = best_of(X, k)
        inertias.append(m.inertia_)
        sils.append(float(silhouette_score(X, m.labels_)))
    k_best_sil = ks[int(np.argmax(sils))]
    print("k   inertia   silhouette")
    for k, i, s in zip(ks, inertias, sils):
        print(f"{k}   {i:8.2f}   {s:.3f}")
    print("Best silhouette at k =", k_best_sil)

    # ---- final model (k = 3, matching the 3 known species) ------------------
    K = 3
    model = best_of(X, K)
    sk = SkKMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
    ari = adjusted_rand_score(y_true, model.labels_)
    sil = float(silhouette_score(X, model.labels_))
    print(f"\nFrom-scratch inertia: {model.inertia_:.3f} ({model.n_iter_} iterations)")
    print(f"scikit-learn inertia: {sk.inertia_:.3f}")
    print(f"Silhouette (k=3): {sil:.3f} | Adjusted Rand Index vs species: {ari:.3f}")

    crosstab = pd.crosstab(pd.Series([species[i] for i in y_true], name="species"),
                           pd.Series(model.labels_, name="cluster"))
    print("\nSpecies vs cluster:\n", crosstab)
    # purity: how many points sit in the majority species of their cluster
    purity = float(crosstab.max(axis=0).sum() / len(y_true))
    print(f"Purity: {purity:.3f}")

    # cluster profile in original units
    df["cluster"] = model.labels_
    profile = df.groupby("cluster").mean().round(2)
    profile["size"] = df.groupby("cluster").size()
    print("\nCluster profiles (cm):\n", profile)

    # ---- charts -------------------------------------------------------------
    # 1) elbow
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    ax.plot(ks, inertias, color=CLUSTER_COLORS[0], lw=2, marker="o", ms=7,
            markeredgecolor=SURFACE, markeredgewidth=2)
    ax.plot([3], [inertias[ks.index(3)]], marker="o", ms=11, color=CLUSTER_COLORS[1],
            markeredgecolor=SURFACE, markeredgewidth=2)
    ax.annotate("elbow at k = 3", (3, inertias[ks.index(3)]), xytext=(3.35, inertias[ks.index(3)] + 28),
                color=INK, fontsize=11, arrowprops=dict(arrowstyle="-", color=AXIS))
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia (within-cluster sum of squares)")
    ax.set_xticks(ks)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "elbow.png"))
    plt.close(fig)

    # 2) silhouette
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    colors = [CLUSTER_COLORS[1] if k == k_best_sil else CLUSTER_COLORS[0] for k in ks]
    ax.bar(ks, sils, color=colors, width=0.55)
    for k, s in zip(ks, sils):
        ax.text(k, s + 0.008, f"{s:.2f}", ha="center", color=INK2, fontsize=10)
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Average silhouette score")
    ax.set_xticks(ks)
    ax.set_ylim(0, max(sils) * 1.15)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "silhouette.png"))
    plt.close(fig)

    # 3) clusters in 2-D PCA space, with centroids
    pca = PCA(n_components=2, random_state=0)
    Z = pca.fit_transform(X)
    C = pca.transform(model.centroids)
    # name clusters by the species they mostly contain (readable legend)
    cluster_species = {j: species[int(crosstab[j].values.argmax())] for j in range(K)}
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=200)
    for j in range(K):
        pts = Z[model.labels_ == j]
        ax.scatter(pts[:, 0], pts[:, 1], s=46, color=CLUSTER_COLORS[j], edgecolor=SURFACE,
                   linewidth=0.8, alpha=0.95,
                   label=f"Cluster {j + 1} (mostly {cluster_species[j]}, n={len(pts)})")
    ax.scatter(C[:, 0], C[:, 1], marker="X", s=190, color=INK, edgecolor=SURFACE, linewidth=1.5,
               label="Centroid", zorder=5)
    ax.set_xlabel(f"Principal component 1 ({pca.explained_variance_ratio_[0] * 100:.0f}% of variance)")
    ax.set_ylabel(f"Principal component 2 ({pca.explained_variance_ratio_[1] * 100:.0f}% of variance)")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="upper center",
              bbox_to_anchor=(0.5, -0.17), ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "clusters.png"), bbox_inches="tight")
    plt.close(fig)

    # 4) petal scatter (original units), as in the classic Iris picture
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    for j in range(K):
        sub = df[df.cluster == j]
        ax.scatter(sub["petal length (cm)"], sub["petal width (cm)"], s=40, color=CLUSTER_COLORS[j],
                   edgecolor=SURFACE, linewidth=0.8, label=f"Cluster {j + 1}")
    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=10, labelcolor=INK2, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "petals.png"))
    plt.close(fig)

    # ---- metrics for the slides ---------------------------------------------
    metrics = {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "features": list(iris.feature_names),
        "ks": ks,
        "inertias": [round(v, 2) for v in inertias],
        "silhouettes": [round(v, 3) for v in sils],
        "k_best_silhouette": k_best_sil,
        "final_k": K,
        "scratch_inertia": round(model.inertia_, 3),
        "sklearn_inertia": round(float(sk.inertia_), 3),
        "iterations": model.n_iter_,
        "silhouette_k3": round(sil, 3),
        "ari": round(ari, 3),
        "purity": round(purity, 3),
        "crosstab": {str(c): {str(s): int(v) for s, v in crosstab[c].items()} for c in crosstab.columns},
        "cluster_species": {str(j): cluster_species[j] for j in range(K)},
        "profile": profile.reset_index().to_dict(orient="records"),
        "pca_var": [round(float(v), 3) for v in pca.explained_variance_ratio_],
    }
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("\nSaved charts and metrics.json to", OUT)


if __name__ == "__main__":
    main()