# E-commerce Customer Segmentation — RFM Analysis & K-Means Clustering

**Author:** Amit Choudhury  
**Tools:** Python · pandas · NumPy · scikit-learn (K-Means, StandardScaler) · matplotlib · seaborn  
**Domain:** Customer Analytics | Marketing Segmentation | Unsupervised ML

---

## 📌 Project Overview

Segments 1,400+ e-commerce customers using RFM (Recency, Frequency, Monetary) analysis combined with K-Means clustering. Identifies Champion, Loyal, At-Risk, and Lost customer segments to support targeted retention strategy.

---

## 📊 What This Project Does

| Step | Description |
|------|-------------|
| **RFM Calculation** | Computes Recency, Frequency, Monetary value per customer from transaction data |
| **RFM Scoring** | Quartile-based 1–4 scoring system, rule-based segment labels |
| **K-Means Clustering** | Standardized + log-transformed features, optimal k selection via silhouette score |
| **Business Mapping** | Maps clusters to business-friendly names: Champion, Loyal, At Risk, Lost |
| **Dashboard** | 6-panel segmentation dashboard with revenue contribution analysis |

---

## 📁 Project Structure

```
project4_customer_segmentation/
├── generate_data.py                       # Generates 8,000-row transaction dataset
├── segmentation.py                        # RFM + clustering + dashboard pipeline
├── customer_segmentation_dashboard.png    # Final dashboard output
└── rfm_segmented_customers.csv            # Segmented customer data (auto-generated)
```

---

## 🚀 How to Run

```bash
pip install pandas numpy scikit-learn matplotlib seaborn

python generate_data.py
python segmentation.py
```

---

## 📈 Key Findings

- **Champion segment** (469 customers, 33% of customer base) drives **78.5% of total revenue**
- **Loyal segment** contributes an additional 16.6% of revenue
- Combined, the top 2 segments generate **95%+ of revenue** from just 58% of customers — a clear 80/20 pattern
- **At-Risk and Lost segments** (576 customers) represent prime targets for win-back campaigns

---

## 🛠️ Skills Demonstrated

- RFM analysis methodology — industry-standard customer value framework
- `scikit-learn` — K-Means clustering, StandardScaler, silhouette score for model selection
- `pandas` — groupby aggregation, quartile-based scoring (qcut)
- Business translation — converting clustering output into actionable customer segments
