import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(21)
n_customers = 1500
n_transactions = 8000

customer_ids = [f'CUST{str(i).zfill(5)}' for i in range(n_customers)]

# Assign customer "types" to create realistic clusters
cust_type = np.random.choice(['champion', 'loyal', 'at_risk', 'new', 'lost'], n_customers,
                              p=[0.10, 0.25, 0.20, 0.25, 0.20])

today = datetime(2025, 12, 31)
rows = []
for i, cid in enumerate(customer_ids):
    ctype = cust_type[i]
    if ctype == 'champion':
        n_orders = np.random.randint(15, 30)
        recency_days = np.random.randint(1, 15)
        avg_value = np.random.uniform(2000, 5000)
    elif ctype == 'loyal':
        n_orders = np.random.randint(8, 15)
        recency_days = np.random.randint(5, 40)
        avg_value = np.random.uniform(1000, 2500)
    elif ctype == 'at_risk':
        n_orders = np.random.randint(5, 12)
        recency_days = np.random.randint(90, 180)
        avg_value = np.random.uniform(800, 2000)
    elif ctype == 'new':
        n_orders = np.random.randint(1, 3)
        recency_days = np.random.randint(1, 30)
        avg_value = np.random.uniform(500, 1800)
    else:  # lost
        n_orders = np.random.randint(1, 5)
        recency_days = np.random.randint(200, 365)
        avg_value = np.random.uniform(300, 1200)

    for _ in range(n_orders):
        days_ago = recency_days + np.random.randint(0, 60)
        order_date = today - timedelta(days=int(days_ago))
        order_value = max(100, np.random.normal(avg_value, avg_value * 0.3))
        rows.append({
            'customer_id': cid,
            'order_date': order_date,
            'order_value': round(order_value, 2),
            'product_category': np.random.choice(['Electronics','Apparel','Home','Beauty','Sports'])
        })

df = pd.DataFrame(rows)
df = df.sample(min(n_transactions, len(df)), random_state=1).reset_index(drop=True)
df.to_csv('ecommerce_transactions.csv', index=False)
print(f"Transaction dataset created: {len(df)} rows | {df['customer_id'].nunique()} unique customers")
