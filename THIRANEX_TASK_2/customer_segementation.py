import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load (upload the file to Colab first)
df = pd.read_excel('Online Retail (1).xlsx')

# Clean
df = df.dropna(subset=['CustomerID'])
df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]

# Engineer features
df['LineTotal'] = df['Quantity'] * df['UnitPrice']
spend   = df.groupby('CustomerID')['LineTotal'].sum().reset_index(name='Annual_Spend')
freq    = df.groupby('CustomerID')['InvoiceNo'].nunique().reset_index(name='Order_Frequency')
cust    = spend.merge(freq, on='CustomerID')

# Remove top 1% outliers
cust = cust[cust['Annual_Spend']     < cust['Annual_Spend'].quantile(0.99)]
cust = cust[cust['Order_Frequency'] < cust['Order_Frequency'].quantile(0.99)]

# Scale + KMeans
X        = cust[['Annual_Spend', 'Order_Frequency']].values
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cust['Cluster'] = kmeans.fit_predict(X_scaled)

# Label clusters by spend
centres  = cust.groupby('Cluster')['Annual_Spend'].mean().sort_values(ascending=False)
label_map = {centres.index[0]: 'High Value', centres.index[1]: 'Mid Value', centres.index[2]: 'Budget'}
cust['Segment'] = cust['Cluster'].map(label_map)

# Plot
palette = {'High Value': '#FFD700', 'Mid Value': '#6EE7B7', 'Budget': '#93C5FD'}
fig, ax = plt.subplots(figsize=(10, 7))
for seg, grp in cust.groupby('Segment'):
    ax.scatter(grp['Annual_Spend'], grp['Order_Frequency'],
               c=palette[seg], s=50, alpha=0.75, label=seg)

ax.set_title('Customer Segmentation', fontsize=14, fontweight='bold')
ax.set_xlabel('Annual Spend (£)')
ax.set_ylabel('Order Frequency')
ax.legend(title='Segment')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

print(cust.groupby('Segment')[['Annual_Spend', 'Order_Frequency']].mean().round(2))