import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


CLUSTER_NAMES = {
    0: "Careful Savers",
    1: "Target Customers",
    2: "Average Customers",
    3: "Impulsive Buyers",
    4: "Budget Shoppers",
}

CLUSTER_COLORS = {
    0: "#E74C3C",
    1: "#2ECC71",
    2: "#3498DB",
    3: "#F39C12",
    4: "#9B59B6",
}


def plot_clusters(df, save_path="outputs/figures/cluster_scatter.png"):
    """Scatter plot: Annual Income vs Spending Score, colored by cluster."""
    plt.figure(figsize=(10, 7))

    for cluster_id, group in df.groupby("Cluster"):
        plt.scatter(
            group["Annual Income (k$)"],
            group["Spending Score (1-100)"],
            label=f"Cluster {cluster_id}: {CLUSTER_NAMES[cluster_id]}",
            color=CLUSTER_COLORS[cluster_id],
            s=80,
            alpha=0.8,
            edgecolors="white",
            linewidth=0.5
        )

    plt.title("Customer Segments — Annual Income vs Spending Score", fontsize=14)
    plt.xlabel("Annual Income (k$)", fontsize=12)
    plt.ylabel("Spending Score (1-100)", fontsize=12)
    plt.legend(loc="upper left", fontsize=9)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    print(f"[✓] Cluster scatter plot saved → {save_path}")


def plot_cluster_distribution(df, save_path="outputs/figures/cluster_distribution.png"):
    """Bar chart showing customer count per cluster."""
    counts = df["Cluster"].value_counts().sort_index()
    labels = [f"C{i}: {CLUSTER_NAMES[i]}" for i in counts.index]
    colors = [CLUSTER_COLORS[i] for i in counts.index]

    plt.figure(figsize=(10, 5))
    bars = plt.bar(labels, counts.values, color=colors,
                   edgecolor="white", linewidth=0.8)

    for bar, val in zip(bars, counts.values):
        plt.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 1, str(val),
                 ha="center", va="bottom", fontsize=10)

    plt.title("Customer Count per Segment", fontsize=14)
    plt.ylabel("Number of Customers")
    plt.xticks(rotation=15, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    print(f"[✓] Cluster distribution saved → {save_path}")


def plot_feature_boxplots(df, save_path="outputs/figures/feature_boxplots.png"):
    """Boxplots of Age, Income, Spending Score per cluster."""
    features = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    palette = list(CLUSTER_COLORS.values())

    for ax, feature in zip(axes, features):
        sns.boxplot(data=df, x="Cluster", y=feature,
                    palette=palette, ax=ax, width=0.5)
        ax.set_title(f"{feature} by Cluster", fontsize=11)
        ax.set_xlabel("Cluster")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle("Feature Distribution per Cluster", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.show()
    print(f"[✓] Feature boxplots saved → {save_path}")
