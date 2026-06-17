"""
E-commerce Customer Segmentation — RFM Analysis + K-Means Clustering
Author: Amit Choudhury
Tools: Python (pandas, NumPy, scikit-learn), matplotlib, seaborn
Description: Segments customers using Recency-Frequency-Monetary (RFM) analysis
             and K-Means clustering to identify Champions, Loyal, At-Risk, and Lost customers.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

BLUE, ACCENT, GREEN, RED, ORANGE, GRAY, PURPLE = '#1B3A6B','#2563EB','#16A34A','#DC2626','#EA580C','#64748B','#7C3AED'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.3, 'figure.facecolor': '#F8FAFC', 'axes.facecolor': '#F8FAFC',
})

# ══════════════════════════════════════════════════════════════════════════
# STEP 1 — LOAD DATA & CALCULATE RFM METRICS
# ══════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 1: RFM METRIC CALCULATION")
print("=" * 60)

df = pd.read_csv('ecommerce_transactions.csv', parse_dates=['order_date'])
print(f"Total transactions: {len(df):,} | Unique customers: {df['customer_id'].nunique():,}")

snapshot_date = df['order_date'].max() + pd.Timedelta(days=1)

rfm = df.groupby('customer_id').agg(
    recency=('order_date', lambda x: (snapshot_date - x.max()).days),
    frequency=('order_date', 'count'),
    monetary=('order_value', 'sum')
).reset_index()

print(f"\nRFM table created: {len(rfm)} customers")
print(rfm.describe().round(1).to_string())
print()

# ══════════════════════════════════════════════════════════════════════════
# STEP 2 — RFM SCORING (Quartile-based, 1-4 scale)
# ══════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 2: RFM SCORING")
print("=" * 60)

rfm['R_score'] = pd.qcut(rfm['recency'], 4, labels=[4,3,2,1]).astype(int)
rfm['F_score'] = pd.qcut(rfm['frequency'].rank(method='first'), 4, labels=[1,2,3,4]).astype(int)
rfm['M_score'] = pd.qcut(rfm['monetary'], 4, labels=[1,2,3,4]).astype(int)
rfm['RFM_score'] = rfm['R_score'] + rfm['F_score'] + rfm['M_score']

def segment_label(score):
    if score >= 10: return 'Champion'
    elif score >= 8: return 'Loyal'
    elif score >= 6: return 'At Risk'
    elif score >= 4: return 'New/Occasional'
    else: return 'Lost'

rfm['segment_rule_based'] = rfm['RFM_score'].apply(segment_label)
print(rfm['segment_rule_based'].value_counts())
print()

# ══════════════════════════════════════════════════════════════════════════
# STEP 3 — K-MEANS CLUSTERING
# ══════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 3: K-MEANS CLUSTERING")
print("=" * 60)

X = rfm[['recency', 'frequency', 'monetary']].copy()
X['monetary'] = np.log1p(X['monetary'])  # reduce skew
X['frequency'] = np.log1p(X['frequency'])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Find optimal k using silhouette score
sil_scores = {}
for k in range(2, 7):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    sil_scores[k] = silhouette_score(X_scaled, labels)

best_k_silhouette = max(sil_scores, key=sil_scores.get)
best_k = 4  # fixed at 4 for business-interpretable segments (Champion/Loyal/At Risk/Lost)
print(f"Silhouette scores by k: { {k: round(v,3) for k,v in sil_scores.items()} }")
print(f"Best silhouette score at k={best_k_silhouette}, but k=4 chosen for business-actionable segments")

kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
rfm['cluster'] = kmeans.fit_predict(X_scaled)

cluster_summary = rfm.groupby('cluster').agg(
    avg_recency=('recency', 'mean'),
    avg_frequency=('frequency', 'mean'),
    avg_monetary=('monetary', 'mean'),
    count=('customer_id', 'count')
).round(1)
print(f"\nCluster Summary:\n{cluster_summary}")

# Map clusters to business-friendly names based on monetary value
cluster_order = cluster_summary.sort_values('avg_monetary', ascending=False).index.tolist()
cluster_names_map = {}
labels_pool = ['Champion', 'Loyal', 'At Risk', 'Lost'] if best_k == 4 else \
              [f'Segment {i+1}' for i in range(best_k)]
for i, c in enumerate(cluster_order):
    cluster_names_map[c] = labels_pool[i] if i < len(labels_pool) else f'Segment {i+1}'
rfm['segment_cluster'] = rfm['cluster'].map(cluster_names_map)
print()

# ══════════════════════════════════════════════════════════════════════════
# STEP 4 — BUSINESS METRICS PER SEGMENT
# ══════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 4: SEGMENT BUSINESS VALUE")
print("=" * 60)

seg_value = rfm.groupby('segment_cluster').agg(
    customers=('customer_id', 'count'),
    total_revenue=('monetary', 'sum'),
    avg_order_freq=('frequency', 'mean')
).sort_values('total_revenue', ascending=False)
seg_value['pct_of_revenue'] = (seg_value['total_revenue'] / seg_value['total_revenue'].sum() * 100).round(1)
print(seg_value.round(0))
print()

rfm.to_csv('rfm_segmented_customers.csv', index=False)
print("✓ Segmented customer data saved: rfm_segmented_customers.csv")
print()

# ══════════════════════════════════════════════════════════════════════════
# STEP 5 — DASHBOARD
# ══════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 5: GENERATING DASHBOARD")
print("=" * 60)

seg_colors = {'Champion': GREEN, 'Loyal': ACCENT, 'At Risk': ORANGE, 'Lost': RED}
color_list = [seg_colors.get(s, PURPLE) for s in seg_value.index]

fig, axes = plt.subplots(2, 3, figsize=(20, 11))
fig.suptitle('Customer Segmentation Dashboard — RFM Analysis & K-Means Clustering',
             fontsize=16, fontweight='bold', color=BLUE, y=0.99)

# 1. Segment distribution
seg_counts = rfm['segment_cluster'].value_counts()
seg_colors_pie = [seg_colors.get(s, PURPLE) for s in seg_counts.index]
axes[0,0].pie(seg_counts.values, labels=seg_counts.index, autopct='%1.1f%%',
              colors=seg_colors_pie, startangle=90, textprops={'fontsize':9},
              wedgeprops={'edgecolor':'white','linewidth':2})
axes[0,0].set_title('Customer Distribution by Segment', fontweight='bold', color=BLUE)

# 2. Revenue contribution
bars = axes[0,1].bar(seg_value.index, seg_value['pct_of_revenue'], color=color_list, width=0.6)
axes[0,1].set_ylabel('% of Total Revenue', color=GRAY)
axes[0,1].set_title('Revenue Contribution by Segment', fontweight='bold', color=BLUE)
for bar, val in zip(bars, seg_value['pct_of_revenue']):
    axes[0,1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5, f'{val}%',
                   ha='center', fontsize=10, fontweight='bold', color=GRAY)
axes[0,1].tick_params(axis='x', rotation=15)

# 3. Recency vs Frequency scatter (clusters)
scatter_colors = [seg_colors.get(s, PURPLE) for s in rfm['segment_cluster']]
axes[0,2].scatter(rfm['recency'], rfm['frequency'], c=scatter_colors, alpha=0.5, s=20)
axes[0,2].set_xlabel('Recency (days since last order)', color=GRAY)
axes[0,2].set_ylabel('Frequency (number of orders)', color=GRAY)
axes[0,2].set_title('Customer Clusters: Recency vs Frequency', fontweight='bold', color=BLUE)

# 4. RFM heatmap by segment
rfm_means = rfm.groupby('segment_cluster')[['recency','frequency','monetary']].mean()
rfm_norm = (rfm_means - rfm_means.min()) / (rfm_means.max() - rfm_means.min())
sns.heatmap(rfm_norm.T, annot=rfm_means.T.round(0), fmt='.0f', cmap='RdYlGn_r',
            ax=axes[1,0], cbar=False, linewidths=2, linecolor='white')
axes[1,0].set_title('RFM Profile by Segment (avg values)', fontweight='bold', color=BLUE)
axes[1,0].set_ylabel('')

# 5. Monetary distribution boxplot
segments_order = seg_value.index.tolist()
box_data = [rfm[rfm['segment_cluster']==s]['monetary'] for s in segments_order]
bp = axes[1,1].boxplot(box_data, labels=segments_order, patch_artist=True)
for patch, seg in zip(bp['boxes'], segments_order):
    patch.set_facecolor(seg_colors.get(seg, PURPLE))
    patch.set_alpha(0.7)
axes[1,1].set_ylabel('Total Spend (₹)', color=GRAY)
axes[1,1].set_title('Spend Distribution by Segment', fontweight='bold', color=BLUE)
axes[1,1].tick_params(axis='x', rotation=15)

# 6. Silhouette score chart (model validation)
ks = list(sil_scores.keys())
scores = list(sil_scores.values())
bar_colors_sil = [GREEN if k == best_k else (ACCENT if k == best_k_silhouette else GRAY) for k in ks]
axes[1,2].bar(ks, scores, color=bar_colors_sil, width=0.5)
axes[1,2].set_xlabel('Number of Clusters (k)', color=GRAY)
axes[1,2].set_ylabel('Silhouette Score', color=GRAY)
axes[1,2].set_title(f'Model Selection\n(k={best_k} chosen for business segments)', fontweight='bold', color=BLUE)
for k, s in zip(ks, scores):
    axes[1,2].text(k, s + 0.005, f'{s:.3f}', ha='center', fontsize=9, color=GRAY)

plt.tight_layout()
plt.savefig('customer_segmentation_dashboard.png', dpi=150, bbox_inches='tight', facecolor='#F8FAFC')
plt.close()
print("✓ Dashboard saved: customer_segmentation_dashboard.png")
print()
print("=" * 60)
top_seg = seg_value.index[0]
print(f"KEY INSIGHT: '{top_seg}' segment drives {seg_value.loc[top_seg,'pct_of_revenue']}% of revenue")
print(f"from only {seg_value.loc[top_seg,'customers']} customers — high-value retention priority")
print("=" * 60)
