import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

# Example dataset
df = pd.DataFrame({
    "Annual Income (k$)": [15, 16, 17, 45, 46, 47, 80, 81, 82],
    "Spending Score (1-100)": [39, 81, 6, 77, 40, 76, 6, 94, 3]
})

X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)

# Plot clusters
plt.figure(figsize=(6, 4))
sns.scatterplot(x="Annual Income (k$)", y="Spending Score (1-100)",
                hue="Cluster", data=df, palette="deep")
plt.title("Customer Segments")
plt.show(block=True)
