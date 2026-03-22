# 🛍️ Mall Customer Segmentation

Behavioral customer segmentation using K-Means clustering on mall shopping data.
Customers are grouped by **Annual Income** and **Spending Score** to derive actionable marketing strategies.

---

## 📁 Project Structure

```
customer_segmentation/
├── data/
│   └── Mall_Customers.csv          # Raw dataset (200 customers)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py            # Data cleaning & encoding
│   ├── clustering.py               # Elbow method & KMeans
│   ├── visualize.py                # All plots & charts
│   └── analytics.py                # Cluster profiling & marketing strategy
├── outputs/
│   ├── figures/                    # Saved plots (PNG)
│   └── results/                    # Saved CSVs with cluster labels
├── main.py                         # Full pipeline — run this
└── requirements.txt
```

---

## 📊 Dataset

| Column                 | Description                           |
| ---------------------- | ------------------------------------- |
| CustomerID             | Unique identifier (dropped)           |
| Gender                 | Male / Female                         |
| Age                    | Customer age (18–70)                  |
| Annual Income (k$)     | Yearly income in thousands            |
| Spending Score (1–100) | Mall-assigned spending behavior score |

**200 customers · 5 columns · No missing values**

---

## ⚙️ Setup

**1. Clone or download the project**

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Place dataset**

```
data/Mall_Customers.csv
```

**4. Run the pipeline**

```bash
python main.py
```

---

## 🔍 Methodology

```
Raw Data
   ↓
Clean & Encode (Gender → 0/1, drop CustomerID)
   ↓
Feature Selection (Annual Income + Spending Score)
   ↓
StandardScaler (normalize features)
   ↓
Elbow Method (find optimal K)
   ↓
KMeans Clustering (K=5)
   ↓
Visualizations + Analytics
   ↓
Marketing Strategy per Segment
```

---

## 👥 Customer Segments (K=5)

| Cluster | Segment Name      | Income | Spending | Strategy                         |
| ------- | ----------------- | ------ | -------- | -------------------------------- |
| 0       | Careful Savers    | High   | Low      | Loyalty rewards, value messaging |
| 1       | Target Customers  | High   | High     | VIP events, upsell, referrals    |
| 2       | Average Customers | Medium | Medium   | Seasonal discounts, bundles      |
| 3       | Impulsive Buyers  | Low    | High     | Flash sales, BNPL options        |
| 4       | Budget Shoppers   | Low    | Low      | Coupons, clearance, essentials   |

---

## 📈 Outputs

| File                                       | Description                       |
| ------------------------------------------ | --------------------------------- |
| `outputs/figures/elbow_curve.png`          | Optimal K selection               |
| `outputs/figures/cluster_scatter.png`      | Income vs Spending by segment     |
| `outputs/figures/cluster_distribution.png` | Customer count per segment        |
| `outputs/figures/feature_boxplots.png`     | Age, Income, Spending per cluster |
| `outputs/results/cluster_profiles.csv`     | Mean stats per cluster            |
| `outputs/results/customers_segmented.csv`  | Full data with segment labels     |

---

## 🛠️ Tech Stack

- **Python 3.x**
- **pandas** — data manipulation
- **scikit-learn** — KMeans, StandardScaler
- **matplotlib / seaborn** — visualizations

---

## 👤 Author

Jayan
Customer Segmentation · Hackathon Project
