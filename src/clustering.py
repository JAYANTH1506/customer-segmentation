# src/clustering.py
# Elbow Method + KMeans Clustering

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")


def get_features(df):
    """Select and scale features for clustering."""
    X = df[["Annual Income (k$)", "Spending Score (1-100)"]]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def elbow_method(X_scaled, max_k=10, save_path="outputs/figures/elbow_curve.png"):
    """Plot Elbow curve to find optimal K."""
    wcss = []

    for k in range(1, max_k + 1):
        km = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
        km.fit(X_scaled)
        wcss.append(km.inertia_)

    # Plot
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, max_k + 1), wcss, marker="o",
             color="steelblue", linewidth=2)
    plt.title("Elbow Method — Optimal K", fontsize=14)
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("WCSS (Inertia)")
    plt.xticks(range(1, max_k + 1))
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    print(f"[✓] Elbow curve saved → {save_path}")


def apply_kmeans(df, X_scaled, n_clusters=5):
    """Apply KMeans and add cluster labels to dataframe."""
    km = KMeans(n_clusters=n_clusters, init="k-means++",
                random_state=42, n_init=10)
    df["Cluster"] = km.fit_predict(X_scaled)
    print(f"[✓] KMeans applied with K={n_clusters}")
    print(f"    Cluster counts:\n{df['Cluster'].value_counts().sort_index()}")
    return df, km
