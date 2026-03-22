from src.analytics import cluster_profile_table, print_marketing_strategy, save_labeled_data
from src.visualize import plot_clusters, plot_cluster_distribution, plot_feature_boxplots
from src.clustering import get_features, elbow_method, apply_kmeans
from src.preprocessing import load_and_clean
import os


os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/results", exist_ok=True)


# ── Step 1: Load & Clean ───────────────────────────────────────────────────────
print("\n" + "="*55)
print(" STEP 1 — Load & Clean Data")
print("="*55)
df = load_and_clean("data/Mall_Customers.csv")


# ── Step 2: Feature Selection & Scaling ───────────────────────────────────────
print("\n" + "="*55)
print(" STEP 2 — Feature Selection & Scaling")
print("="*55)
X_scaled, scaler = get_features(df)
print("[✓] Features: Annual Income + Spending Score")
print("[✓] StandardScaler applied")


# ── Step 3: Elbow Method ───────────────────────────────────────────────────────
print("\n" + "="*55)
print(" STEP 3 — Elbow Method (Finding Optimal K)")
print("="*55)
elbow_method(X_scaled, max_k=10)


# ── Step 4: Apply KMeans ───────────────────────────────────────────────────────
print("\n" + "="*55)
print(" STEP 4 — Apply KMeans (K=5)")
print("="*55)
df, km_model = apply_kmeans(df, X_scaled, n_clusters=5)


# ── Step 5: Visualizations ────────────────────────────────────────────────────
print("\n" + "="*55)
print(" STEP 5 — Visualizations")
print("="*55)
plot_clusters(df)
plot_cluster_distribution(df)
plot_feature_boxplots(df)


# ── Step 6: Analytics ─────────────────────────────────────────────────────────
print("\n" + "="*55)
print(" STEP 6 — Cluster Analytics & Profiling")
print("="*55)
profile = cluster_profile_table(df)


# ── Step 7: Interpretation & Marketing Strategy ───────────────────────────────
print("\n" + "="*55)
print(" STEP 7 — Interpretation & Marketing Strategy")
print("="*55)
print_marketing_strategy()


# ── Step 8: Save Final Data ───────────────────────────────────────────────────
print("\n" + "="*55)
print(" STEP 8 — Save Results")
print("="*55)
df = save_labeled_data(df)


print("\n" + "="*55)
print(" PIPELINE COMPLETE")
print("="*55)
print("\n Outputs:")
print("   outputs/figures/elbow_curve.png")
print("   outputs/figures/cluster_scatter.png")
print("   outputs/figures/cluster_distribution.png")
print("   outputs/figures/feature_boxplots.png")
print("   outputs/results/cluster_profiles.csv")
print("   outputs/results/customers_segmented.csv\n")
