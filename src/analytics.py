import pandas as pd


# ── Cluster Names & Descriptions ──────────────────────────────────────────────
CLUSTER_NAMES = {
    0: "Careful Savers",
    1: "Target Customers",
    2: "Average Customers",
    3: "Impulsive Buyers",
    4: "Budget Shoppers",
}

CLUSTER_DESCRIPTIONS = {
    0: {
        "income":    "High",
        "spending":  "Low",
        "behavior":  "Earn well but spend cautiously. Likely value-conscious or saving for goals.",
        "strategy": [
            "Offer exclusive loyalty rewards and premium memberships",
            "Send personalized 'value deal' emails with ROI messaging",
            "Highlight product quality and long-term value over price",
            "Use retargeting ads showing items they viewed but didn't buy",
        ]
    },
    1: {
        "income":    "High",
        "spending":  "High",
        "behavior":  "Best customers. Earn and spend freely. Brand-loyal and experience-driven.",
        "strategy": [
            "Invite to VIP events, early product launches, exclusive sales",
            "Offer premium bundles and upsell higher-margin products",
            "Create a referral program — they influence others",
            "Personalized thank-you messages to build brand loyalty",
        ]
    },
    2: {
        "income":    "Medium",
        "spending":  "Medium",
        "behavior":  "Balanced customers. Neither extreme. Responsive to the right offers.",
        "strategy": [
            "Send seasonal discount offers (10–20%) to nudge purchases",
            "Use 'buy more, save more' bundle deals",
            "Highlight trending or bestselling products",
            "Email campaigns with 'others like you also bought' social proof",
        ]
    },
    3: {
        "income":    "Low",
        "spending":  "High",
        "behavior":  "Spend beyond their means. Impulse-driven, trend-sensitive, deal-seekers.",
        "strategy": [
            "Flash sales and limited-time offers create urgency",
            "Promote buy-now-pay-later (BNPL) payment options",
            "Target with trending, social-media-driven products",
            "Push notifications for new arrivals and daily deals",
        ]
    },
    4: {
        "income":    "Low",
        "spending":  "Low",
        "behavior":  "Budget-conscious. Spend only on necessities. Hard to convert but worth retaining.",
        "strategy": [
            "Clearance sales, heavy discounts, and coupons",
            "Highlight essential and utility products",
            "Low-price-guarantee messaging to build trust",
            "Loyalty points program to incentivize repeat visits",
        ]
    },
}


def cluster_profile_table(df):
    """Generate mean stats per cluster — the analytics table."""
    profile = df.groupby("Cluster").agg(
        Customer_Count=("Cluster", "count"),
        Avg_Age=("Age", "mean"),
        Avg_Income=("Annual Income (k$)", "mean"),
        Avg_Spending_Score=("Spending Score (1-100)", "mean"),
        Female_Pct=("Gender_Encoded", lambda x: round(
            (x == 1).sum() / len(x) * 100, 1))
    ).round(1).reset_index()

    # Add cluster names
    profile["Segment_Name"] = profile["Cluster"].map(CLUSTER_NAMES)

    # Reorder columns
    profile = profile[["Cluster", "Segment_Name", "Customer_Count",
                       "Avg_Age", "Avg_Income", "Avg_Spending_Score", "Female_Pct"]]

    print("\n── Cluster Profile Table ──────────────────────────────────────")
    print(profile.to_string(index=False))
    print("───────────────────────────────────────────────────────────────\n")

    # Save to CSV
    profile.to_csv("outputs/results/cluster_profiles.csv", index=False)
    print("[✓] Cluster profiles saved → outputs/results/cluster_profiles.csv")
    return profile


def print_marketing_strategy():
    """Print full cluster interpretation + marketing strategy."""
    print("\n── Cluster Interpretation & Marketing Strategy ─────────────────\n")

    for cluster_id, info in CLUSTER_DESCRIPTIONS.items():
        print(f"Cluster {cluster_id} — {CLUSTER_NAMES[cluster_id]}")
        print(f"  Income   : {info['income']}")
        print(f"  Spending : {info['spending']}")
        print(f"  Behavior : {info['behavior']}")
        print(f"  Marketing Strategies:")
        for i, s in enumerate(info["strategy"], 1):
            print(f"    {i}. {s}")
        print()


def save_labeled_data(df):
    """Save final dataframe with cluster labels and names."""
    df["Segment_Name"] = df["Cluster"].map(CLUSTER_NAMES)
    df.to_csv("outputs/results/customers_segmented.csv", index=False)
    print("[✓] Segmented customer data saved → outputs/results/customers_segmented.csv")
    return df
