import pandas as pd
import numpy as np
import os
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score,mean_absolute_error, root_mean_squared_error,silhouette_score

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

####################################################################################
# Linear Regressio, Ridge and Lasso

corr_matrix = subscribers_df[['hours_watched_per_week', 'hd_hours_per_week', 'sports_hours_per_week', 'channels_watched']].corr()

print(corr_matrix.round(3))

for i in range(len(corr_matrix.columns)):
    for j in range(i+1, len(corr_matrix.columns)):
        value = round(corr_matrix.iloc[i,j],3)
        if abs(value)>0.9:
            print(f"{corr_matrix.columns[i]} - {corr_matrix.columns[j]} = {value}")

stayed_subs_df = subscribers_df[subscribers_df["churned"]==0]
X_columns = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d"]
X = stayed_subs_df[X_columns]

y = stayed_subs_df["next_cycle_recharge_inr"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training rows:",len(X_train))
print("Testing rows:", len(X_test))

lr_pipe = Pipeline([
    ("scale", StandardScaler()),
    ("model", LinearRegression())
])

ridge_pipe = Pipeline([
    ("scale", StandardScaler()),
    ("model", Ridge())
])

lasso_pipe = Pipeline([
    ("scale", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

alpha_grid = {'model__alpha': [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]}

#lasso_alpha_grid = {'lasso__alpha': [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]}

ridge_grid = GridSearchCV(
    estimator= ridge_pipe,
    param_grid= alpha_grid,
    scoring= 'r2',
    cv= 5
)

ridge_grid.fit(X_train, y_train)
best_ridge_model = ridge_grid.best_estimator_

print("\nBest Ridge alpha:", ridge_grid.best_params_)
print("Ridge GridSearchCV R2:", ridge_grid.best_score_)

lasso_grid = GridSearchCV(
    estimator= lasso_pipe,
    param_grid= alpha_grid,
    scoring= 'r2',
    cv= 5
)

lasso_grid.fit(X_train, y_train)
best_lasso_model = lasso_grid.best_estimator_

print("\nBest Lasso alpha:", lasso_grid.best_params_)
print("Lasso GridSearchCV R2:", round(lasso_grid.best_score_,3))

linear_cv_scores = cross_val_score(
    estimator=lr_pipe,
    X=X_train,
    y=y_train,
    cv=5,
    scoring='r2'
)

print("\nLinear Regression Cross Validation mean R2:", round(linear_cv_scores.mean(),3))

lr_pipe.fit(X_train, y_train)
lr_pred = lr_pipe.predict(X_test)
lr_test_r2 = round(r2_score(y_test, lr_pred),3)
lr_test_mae = round(mean_absolute_error(y_test, lr_pred))
lr_test_rmse = round(root_mean_squared_error(y_test, lr_pred))

print(f"\nLinear Regression Test results:\nR2 score = {lr_test_r2} \nMAE = {lr_test_mae} \nRMSE = {lr_test_rmse}")

ridge_pred = best_ridge_model.predict(X_test)
ridge_test_r2 = round(r2_score(y_test, ridge_pred),3)
ridge_test_mae = round(mean_absolute_error(y_test, ridge_pred))
ridge_test_rmse = round(root_mean_squared_error(y_test, ridge_pred))

print(f"\nRidge Test results:\nR2 score = {ridge_test_r2} \nMAE = {ridge_test_mae} \nRMSE = {ridge_test_rmse}")

lasso_pred = best_lasso_model.predict(X_test)
lasso_test_r2 = round(r2_score(y_test, lasso_pred),3)
lasso_test_mae = round(mean_absolute_error(y_test, lasso_pred))
lasso_test_rmse = round(root_mean_squared_error(y_test, lasso_pred))

print(f"\nLasso Test results:\nR2 score = {lasso_test_r2} \nMAE = {lasso_test_mae} \nRMSE = {lasso_test_rmse}")

lasso_coefficients = (best_lasso_model.named_steps["model"].coef_)
lasso_feature_coef = {"features":X_columns, "coefficients":lasso_coefficients}

lasso_feature_df = pd.DataFrame(lasso_feature_coef)

zero_features = lasso_feature_df.loc[lasso_feature_df["coefficients"]==0, "features"].to_list()
print("\nLasso removed feature:\n",zero_features)

linear_stability = Pipeline([
    ("scale", StandardScaler()),
    ("model", LinearRegression())
])

ridge_stability = Pipeline([
    ("scale", StandardScaler()),
    ("model", Ridge(alpha=30))
])

linear_coefficients = []
ridge_coefficients = []

feature_index = X_columns.index(
    'hours_watched_per_week'
)

for k in range(5):
    X_sample = X_train.sample(frac=0.8, random_state=k)

    y_sample = y_train.loc[X_sample.index]

    linear_stability.fit(X_sample, y_sample)
    linear_coef = linear_stability.named_steps['model'].coef_[feature_index]
    linear_coefficients.append(linear_coef)

    ridge_stability.fit(X_sample, y_sample)
    ridge_coef = ridge_stability.named_steps['model'].coef_[feature_index]
    ridge_coefficients.append(ridge_coef)

linear_std = np.std(linear_coefficients, ddof=0)

ridge_std = np.std(ridge_coefficients, ddof=0)

print("\nStability Experiment:\nLinear Regression coefficient values:", linear_coefficients)

print("Ridge coefficient values:", ridge_coefficients)

print("\nLinear Regression standard deviation:", round(linear_std,2))

print("Ridge standard deviation:", round(ridge_std,2))

test_sub_df = pd.read_csv('outputs/test_scores.csv')

print(test_sub_df.shape)
print(test_sub_df.columns.to_list())

retention_test_df = test_sub_df.merge(subscribers_df[['subscriber_id']+X_columns+['segment_name']], on='subscriber_id',how='left')

retention_test_df["predicted_next_recharge_inr"] = best_ridge_model.predict(retention_test_df[X_columns])

retention_test_df["revenue_at_risk_inr"] = retention_test_df["churn_probability"] * retention_test_df["predicted_next_recharge_inr"]

retention_priority = retention_test_df.sort_values(by="revenue_at_risk_inr", ascending=False).head(15)

retention_priority = retention_priority[['subscriber_id','churn_probability', 'predicted_next_recharge_inr','revenue_at_risk_inr','segment_name','churned']]

print(retention_priority.round(2))

total_revenue_at_risk = (retention_priority['revenue_at_risk_inr'].sum())

actual_churned = (retention_priority['churned'].sum())

print("Total revenue at risk:", round(total_revenue_at_risk, 2))

print("Number of subscribers who actually churned:", int(actual_churned))

os.makedirs('outputs', exist_ok=True)

retention_priority.to_csv('outputs/retention_priority.csv',index=False)

print("retention_priority.csv created successfully!")