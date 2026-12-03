import pandas as pd
import numpy as np
import os
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

subscribers_df = pd.read_csv("data/clean/subscribers.csv")

cluster_df = subscribers_df[["tenure_months","hours_watched_per_week","monthly_recharge_inr"]]

print("Shape of cluster_df:", cluster_df.shape)
scaler = StandardScaler()

scaled_df = scaler.fit_transform(cluster_df)
#results = []
for k in range(2,9):
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    lables = kmeans.fit_predict(scaled_df)
    sil = silhouette_score(scaled_df, lables)
    inertia = kmeans.inertia_
    #results.append({"K":k, "Inertia":inertia})
    print(f"K={k}: inertia={inertia:.1f}, silhouttescore={sil:.3f}")

# Choosing final K as 4
kmeans = KMeans(n_clusters=4, n_init=10, random_state=42)

subscribers_df['segment_id'] = kmeans.fit_predict(scaled_df)

print(subscribers_df['segment_id'].value_counts().sort_index())

segment_metrics = subscribers_df.groupby('segment_id').agg(
    subscriber_count=('subscriber_id', 'count'),
    avg_tenure=('tenure_months', 'mean'),
    avg_weekly_hours=('hours_watched_per_week', 'mean'),
    avg_monthly_recharge=('monthly_recharge_inr', 'mean'),
    churn_rate=('churned', 'mean')
).reset_index()

# Converting churn rate into percentage
segment_metrics['churn_rate'] = (
    segment_metrics['churn_rate'] * 100
)

print("\nSegment Profile:\n",segment_metrics.round(2))

# Identify Premium and At-Risk segment IDs
premium_id = segment_metrics.loc[segment_metrics['avg_monthly_recharge'].idxmax(), 'segment_id']

risk_id = segment_metrics.loc[segment_metrics['churn_rate'].idxmax(), 'segment_id']

loyal_subscribers = segment_metrics.loc[segment_metrics['avg_tenure'][:2].idxmax(), 'segment_id']

regular_subscribers = segment_metrics.loc[segment_metrics['avg_weekly_hours'].idxmin(), 'segment_id']

segment_names = {
    premium_id: "Premium_Subscribers",
    risk_id: "At-Risk_Subscribers",
    loyal_subscribers: "Loyal_Subscribers",
    regular_subscribers: "Regular_Subscribers"
}
print(f"segment names:\npremium_id={premium_id} \nrisk_id={risk_id} \nloyal_subscribers_id={loyal_subscribers} \nregular_subscribers_id={regular_subscribers}\n")

segment_metrics['segment_name'] = segment_metrics['segment_id'].map(segment_names)
print("\nSegment Profile with segment names:\n",segment_metrics.round(2))

new_subscriber = pd.DataFrame({
    "tenure_months": [4],
    "hours_watched_per_week": [15],
    "monthly_recharge_inr": [520]
})

scaled_sub = scaler.transform(new_subscriber)

centroids = kmeans.cluster_centers_

distances = np.linalg.norm(centroids - scaled_sub, axis=1)

for i, distance in enumerate(distances):
    print(f"Cluster {i}: Distance = {distance:.4f}")

nearest_cluster = int(np.argmin(distances))

print("Nearest cluster:", nearest_cluster)

print("Nearest cluster name:", segment_names[nearest_cluster])

print("Nearest distance:", distances[nearest_cluster])

predicted_cluster = kmeans.predict(scaled_sub)

print("Manual assignment:", nearest_cluster)
print("KMeans prediction:", predicted_cluster)

subscribers_df['segment_name'] = (subscribers_df['segment_id'].map(segment_names))

segments_output = subscribers_df[['subscriber_id', 'segment_id', 'segment_name']]

os.makedirs('outputs', exist_ok=True)

subscribers_df.to_csv("data/clean/subscribers.csv", index=False)
segments_output.to_csv('outputs/segments.csv', index=False)

print("segments.csv created successfully!")

print(segments_output.head())
print("Total subscribers:", len(segments_output))
