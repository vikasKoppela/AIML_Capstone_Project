import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

recharges_df = pd.read_csv("data/clean/recharges.csv")
subscribers_df = pd.read_csv("data/clean/subscribers.csv")
recharges_df["recharge_date"] = pd.to_datetime(recharges_df["recharge_date"])
cutoff_date = pd.to_datetime('2026-03-31')
latest_df = recharges_df[recharges_df["recharge_date"]<=cutoff_date]

n_success_6m = (
    latest_df[latest_df['status'] == 'success']
    .groupby('subscriber_id')
    .size()
    .reset_index(name='n_success_6m')
)

n_failed_6m = (
    latest_df[latest_df['status'] == 'failed']
    .groupby('subscriber_id')
    .size()
    .reset_index(name='n_failed_6m')
)
success_df= recharges_df[(recharges_df["recharge_date"]<=cutoff_date) & (recharges_df["status"]=="success")]

last_success = success_df.groupby('subscriber_id')['recharge_date'].max().reset_index(name='last_success_date')

last_success['recency_days'] = (
    cutoff_date - last_success['last_success_date']
).dt.days

recency_days = last_success[['subscriber_id', 'recency_days']]

merged_df = subscribers_df.merge(
    n_success_6m,
    on='subscriber_id',
    how='left'
).merge(
    n_failed_6m,
    on='subscriber_id',
    how='left'
).merge(
    recency_days,
    on='subscriber_id',
    how='left'
)

model_df = merged_df.drop(columns=['subscriber_id', 'closure_request_logged', 'next_cycle_recharge_inr', 'churned'])

Output_df = merged_df['churned']

X, X_test, y, y_test = train_test_split(model_df, Output_df, test_size=0.2, stratify=Output_df, random_state=42)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

print("X - Training/validation/testing =", len(X_train),len(X_val), len(X_test))

print("Churners - Training/validation/testing =", (y_train==1).sum(), (y_val==1).sum(), (y_test==1).sum())

numerical_features = ['tenure_months', 'age', 'add_on_count', 'monthly_recharge_inr', 'hours_watched_per_week', 'hd_hours_per_week', 'sports_hours_per_week', 'channels_watched', 'support_calls_90d', 'n_success_6m', 'n_failed_6m', 'recency_days']
numerical_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler())
])

categorical_features = ['city', 'plan_id', 'payment_mode', 'auto_renew']
categorical_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("encode",OneHotEncoder(handle_unknown="ignore"))
])
preprocess = ColumnTransformer(
    transformers=[
        ('num', numerical_pipeline, numerical_features),
        ('cat', categorical_pipeline, categorical_features)
        ]
)

X_train_tr = preprocess.fit_transform(X_train)
X_test_tr = preprocess.transform(X_test)
X_val_tr = preprocess.transform(X_val)

print("Shape after preprocessing:", X_train_tr.shape)

median_age = (
    preprocess.named_transformers_['num']
    .named_steps['impute']
    .statistics_[numerical_features.index('age')]
)

print("Learned median age:", median_age)

tenure_mean = (
    preprocess.named_transformers_['num']
    .named_steps['scale']
    .mean_[numerical_features.index('tenure_months')]
)

print("Scaler mean tenure:", tenure_mean)

full_data_mean = merged_df[numerical_features]['tenure_months'].mean()

print("Full-data mean tenure:", full_data_mean)
#RandomForestClassifier(n_estimators=100, random_state=42)