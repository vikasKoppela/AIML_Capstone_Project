import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,f1_score,precision_score,recall_score
from features import build_features,get_features

recharges_df = pd.read_csv("data/clean/recharges.csv")
subscribers_df = pd.read_csv("data/clean/subscribers.csv")

recharges_df["recharge_date"] = pd.to_datetime(recharges_df["recharge_date"])
cutoff_date = pd.to_datetime('2026-03-31')
latest_df = recharges_df[recharges_df["recharge_date"]<=cutoff_date]

n_success_6m = (latest_df[latest_df['status'] == 'success'].groupby('subscriber_id').size().reset_index(name='n_success_6m'))

n_failed_6m = (latest_df[latest_df['status'] == 'failed'].groupby('subscriber_id').size().reset_index(name='n_failed_6m'))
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

merged_df[['n_success_6m', 'n_failed_6m']] = (merged_df[['n_success_6m', 'n_failed_6m']].fillna(0))

#model_df = merged_df.drop(columns=['subscriber_id', 'closure_request_logged', 'next_cycle_recharge_inr', 'churned'])
model_df = build_features(merged_df)

Output_df = merged_df['churned']

X, X_test, y, y_test = train_test_split(model_df, Output_df, test_size=0.2, stratify=Output_df, random_state=42)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

print("recency_days missing for:", model_df["recency_days"].isna().sum() , "subscribers")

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

print("The twelve numeric features are:", numerical_features)
print("the four categorical features are:", categorical_features)

print("X - Training/validation/testing =", len(X_train),len(X_val), len(X_test))

print("Churners - Training/validation/testing =", (y_train==1).sum(), (y_val==1).sum(), (y_test==1).sum())

preprocess = ColumnTransformer(
    transformers=[
        ('num', numerical_pipeline, numerical_features),
        ('cat', categorical_pipeline, categorical_features)
        ]
)

X_train_tr = preprocess.fit_transform(X_train)
X_test_tr = preprocess.transform(X_test)
X_val_tr = preprocess.transform(X_val)

print("Missing values after preprocess transform:\n",int(np.isnan(X_train_tr).sum()))

feature_names = preprocess.get_feature_names_out()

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

print("Scaler mean tenure:", round(tenure_mean, 3))

full_data_mean = merged_df[numerical_features]['tenure_months'].mean()

print("Full-data mean tenure:", full_data_mean)

print("\n************** Baseline (Dummy Classifier)) ***************")

baseline = DummyClassifier(strategy='most_frequent')

baseline.fit(X_train_tr, y_train)

y_pred_baseline = baseline.predict(X_val_tr)

baseline_accuracy = accuracy_score(y_val, y_pred_baseline)

baseline_f1 = f1_score(y_val, y_pred_baseline)

print("Baseline Accuracy:", round(baseline_accuracy, 3))
print("Baseline Churn F1:", round(baseline_f1, 3))

print("\n\n************** Logistic Regression ***************")

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_tr, y_train)

y_pred_lr = lr_model.predict(X_val_tr)

lr_accuracy = accuracy_score(y_val, y_pred_lr)
lr_precision = precision_score(y_val, y_pred_lr)
lr_recall = recall_score(y_val, y_pred_lr)
lr_f1 = f1_score(y_val, y_pred_lr)

print("Accuracy :", round(lr_accuracy, 3))
print("Precision:", round(lr_precision, 3))
print("Recall   :", round(lr_recall, 3))
print("F1 Score :", round(lr_f1, 3))

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

lr_param_grid = {'C': [0.01, 0.1, 1, 10, 100]}

lr_grid = GridSearchCV(
    estimator=lr_model,
    param_grid=lr_param_grid,
    scoring='f1',
    cv=skf,
    return_train_score=True
)

lr_grid.fit(X_train_tr, y_train)

print("Grid results:\n", lr_grid.cv_results_['mean_train_score'])
print("Logistic Regression Best Parameters:", lr_grid.best_params_)

print("Best Mean CV F1:", round(lr_grid.best_score_, 3))

lr_best_index = lr_grid.best_index_

lr_std = lr_grid.cv_results_['std_test_score'][lr_best_index]

print("\n\n************** Decision Tree ***************")

print("Standard Deviation:", round(lr_std, 3))

dt_model = DecisionTreeClassifier(random_state=42)

dt_model.fit(X_train_tr, y_train)

y_train_dt = dt_model.predict(X_train_tr)
y_val_dt = dt_model.predict(X_val_tr)

dt_train_accuracy = accuracy_score(y_train, y_train_dt)
dt_val_f1 = f1_score(y_val, y_val_dt)

print("Training Accuracy:", round(dt_train_accuracy, 2))
print("Validation F1:", round(dt_val_f1, 2))
depth_results = []

for depth in range(1, 11):

    dt = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    dt.fit(X_train_tr, y_train)
    train_pred = dt.predict(X_train_tr)
    val_pred = dt.predict(X_val_tr)

    train_acc = accuracy_score(y_train, train_pred)
    val_f1 = f1_score(y_val, val_pred)

    depth_results.append({
        'max_depth': depth,
        'train_accuracy': train_acc,
        'validation_f1': val_f1
    })

depth_df = pd.DataFrame(depth_results)

print(depth_df.round(3))

best_depth = depth_df.loc[depth_df['validation_f1'].idxmax()]

print("Best max_depth:", best_depth['max_depth'])
print("Best validation F1:", round(best_depth['validation_f1'], 3)) 

print("\n\n************** Random Forest ***************")

rf_model = RandomForestClassifier(random_state=42)

rf_model.fit(X_train_tr, y_train)

y_train_rf = rf_model.predict(X_train_tr)
y_val_rf = rf_model.predict(X_val_tr)

rf_train_accuracy = accuracy_score(y_train, y_train_rf)
rf_val_f1 = f1_score(y_val, y_val_rf)

print("Training Accuracy:", round(rf_train_accuracy, 2))
print("Validation F1:", round(rf_val_f1, 2))

rf_param_grid = {
    'n_estimators': [50, 100, 150],
    'max_depth': [3, 4, 5, 6, 8],
    'max_features': [3, 4, 5]
}

rf_grid = GridSearchCV(
    estimator=rf_model,
    param_grid=rf_param_grid,
    scoring='f1',
    cv=skf,
    n_jobs=-2,
    refit=False
)

rf_grid.fit(X_train_tr, y_train)

print("Random Forest Best Parameters:", rf_grid.best_params_)

print("Best Mean CV F1:", round(rf_grid.best_score_, 3))
rf_best_index = rf_grid.best_index_
rf_std = rf_grid.cv_results_['std_test_score'][rf_best_index]
print("Standard Deviation:", round(rf_std, 3))

def calculate_cost(y_true, y_pred):

    tn = ((y_true == 0) & (y_pred == 0)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    fn = ((y_true == 1) & (y_pred == 0)).sum()
    tp = ((y_true == 1) & (y_pred == 1)).sum()

    total_cost = (1200 * fn) + (300 * fp)

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    return {
        'TN': tn,
        'FP': fp,
        'FN': fn,
        'TP': tp,
        'Precision': precision,
        'Recall': recall,
        'F1': f1,
        'Total Cost': total_cost
    }

thresholds = np.arange(0.10, 0.905, 0.05)

# Training Logistic regression and Random Forest models again using best params on Training dataset. 
# Tuned Logistic Regression
best_lr_model =  LogisticRegression(
        max_iter=1000,
        C=lr_grid.best_params_['C']
    )

best_lr_model.fit(X_train_tr, y_train)

# Using validation data to predict probabilities
# Logistic Regression probabilities
lr_val_prob = best_lr_model.predict_proba(X_val_tr)

lr_churn_index = list(best_lr_model.classes_).index(1)

lr_val_prob = lr_val_prob[:, lr_churn_index]

# Tuned Random Forest
best_rf_model = Pipeline([
    ("preprocess", preprocess),
    ("model", RandomForestClassifier(
        n_estimators=rf_grid.best_params_['n_estimators'],
        max_depth=rf_grid.best_params_['max_depth'],
        max_features=rf_grid.best_params_['max_features'],
        random_state=42
    ))
    ])

best_rf_model.fit(X_train, y_train)

# Random Forest probabilities
rf_val_prob = best_rf_model.predict_proba(X_val)

rf_churn_index = list(best_rf_model.classes_).index(1)

rf_val_prob = rf_val_prob[:, rf_churn_index]

def find_best_threshold(y_true, probabilities):

    threshold_results = []

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        results = calculate_cost(np.asarray(y_true), predictions)

        threshold_results.append({
            'threshold': threshold,
            'FP': results['FP'],
            'FN': results['FN'],
            'cost': results['Total Cost']
        })

    threshold_df = pd.DataFrame(threshold_results)

    best_row = threshold_df.loc[threshold_df['cost'].idxmin()]

    return threshold_df, best_row

# Logistic Regression Threshold
lr_threshold_df, lr_best_threshold = find_best_threshold(y_val, lr_val_prob)

# Random Forest Threshold
rf_threshold_df, rf_best_threshold = find_best_threshold(y_val, rf_val_prob)

print("\nLogistic Regression Threshold and cost")
print("Best Threshold:", round(lr_best_threshold['threshold'],2))
print("Minimum Validation Cost:", lr_best_threshold['cost'])

print("\nRandom Forest threshold and cost")
print("Best Threshold:", round(rf_best_threshold['threshold'],2))
print("Minimum Validation Cost:", rf_best_threshold['cost'])

print("\nLogistic Regression Cost Curve:\n", lr_threshold_df.to_string(index=False))

print("\nRandom Forest Cost Curve:\n", rf_threshold_df.to_string(index=False))

# Logistic Regression test probabilities
lr_test_prob = best_lr_model.predict_proba(X_test_tr)[:, lr_churn_index]

# Random Forest test probabilities
rf_test_prob = best_rf_model.predict_proba(X_test)[:, rf_churn_index]

lr_test_pred = (lr_test_prob >= lr_best_threshold["threshold"]).astype(int)

rf_test_pred = (rf_test_prob >= rf_best_threshold["threshold"]).astype(int)

lr_test_results = calculate_cost(y_test, lr_test_pred)

rf_test_results = calculate_cost(y_test, rf_test_pred)

print("\nLogistic Regression Test Results")
for key, value in lr_test_results.items():
    print(key, ":", round(value, 3))

print("\nRandom Forest Test Results")
for key, value in rf_test_results.items():
    print(key, ":", round(value, 3))

sub_df = get_features('TP00986')

test_churners = len(y_test[y_test == 1])
test_non_churners = len(y_test[y_test == 0])

print("churners:", test_churners)
print("non_churners:", test_non_churners)

print("No Action Cost:", (1200 * test_churners))
#print("Predicted No Action Cost from Logistic Regression:", (1200 * len(lr_test_pred[lr_test_pred==1])))

print("Offer Everybody Cost:", (300 * test_non_churners))
#print("Predicted Offer Everybody Cost from Logistic Regression:", (300 * len(lr_test_pred[lr_test_pred==1])))

selected_model = "Random Forest"
selected_results = rf_test_results
selected_threshold = round(rf_best_threshold['threshold'],2)



print("Selected Model:", selected_model)
print("Selected Threshold:", selected_threshold)

print("\nFinal Test Results:")
print("Recall:", round(selected_results['Recall'], 3))
print("F1 Score:", round(selected_results['F1'], 3))
print("Total Cost:", selected_results['Total Cost'])

print("\ncost percentage to the no-action cost:", (selected_results['Total Cost']/(1200 * test_churners))*100)

# Get feature importance values
#rf_importances = best_rf_model.feature_importances_
rf_importances = best_rf_model.named_steps["model"].feature_importances_

# Create DataFrame
importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': rf_importances
})

# Sort in descending order
importance_df = importance_df.sort_values(
    by='importance',
    ascending=False
)

# Display top five
top_5_features = importance_df.head(5).round(2)

print("\nTop-5 features derived from Random forest:",top_5_features.to_string(index=False))

# Get coefficients
lr_coefficients = best_lr_model.coef_[0]
print("\nfeatures derived from Logistic regression:")
for col, coef in zip(feature_names, best_lr_model.coef_[0]):
    print(f"{col} : {coef}")

os.makedirs('outputs', exist_ok=True)

# Save model
joblib.dump(best_rf_model, 'outputs/churn_model.joblib')

print("Model saved successfully!")

#Reload the model
loaded_model = joblib.load('outputs/churn_model.joblib')

print("Model loaded successfully!")

# Reloaded Random Forest test probabilities
reload_rf_test_prob = best_rf_model.predict_proba(X_test)[:, rf_churn_index]

reload_rf_test_pred = (reload_rf_test_prob >= rf_best_threshold["threshold"]).astype(int)

reload_rf_test_results = calculate_cost(y_test, reload_rf_test_pred)

print("\nReloaded Random Forest Test Results")
for key, value in reload_rf_test_results.items():
    print(key, ":", round(value, 3))

test_scores_df = pd.DataFrame({
    'subscriber_id': merged_df.loc[X_test.index, 'subscriber_id'].values,

    'churn_probability': reload_rf_test_prob,

    'churned': reload_rf_test_pred
})

print(test_scores_df.head(5))

test_scores_df.to_csv('outputs/test_scores.csv', index=False)

print("Test scores saved successfully!")

saved_scores = pd.read_csv('outputs/test_scores.csv')

print("Number of rows:", len(saved_scores))

print("Columns:", saved_scores.columns.tolist())

print("Missing values:")
print(saved_scores.isnull().sum())

print("Duplicate subscriber IDs:",
      saved_scores['subscriber_id'].duplicated().sum())