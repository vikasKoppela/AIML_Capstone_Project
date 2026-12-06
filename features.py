import pandas as pd
import numpy as np
import sqlite3
subscribers_df = pd.read_csv("data/clean/subscribers.csv")
recharges_df = pd.read_csv("data/clean/recharges.csv")

NUMERICAL_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

MODEL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


def build_features(df):
    df = df.replace({None: np.nan})

    missing = [column for column in MODEL_FEATURES if column not in df.columns]

    if missing:
        raise ValueError(f"Missing model features: {missing}")
    
    return df[MODEL_FEATURES]

"""
def get_features(subscriber_id):    
    query = f"select subscriber_id,tenure_months,age,add_on_count,monthly_recharge_inr,hours_watched_per_week,hd_hours_per_week,sports_hours_per_week,channels_watched,support_calls_90d,city,plan_id,payment_mode,auto_renew from subscribers where subscriber_id='{subscriber_id}'"
    
    try:
        conn = sqlite3.connect("data/tataplay.db")
        df = pd.read_sql_query(query, conn)
        query1 = pd.read_sql_query(f"SELECT subscriber_id,max(recharge_date) AS Latest_date, count(*) AS n_success_6m FROM recharges where status='success' and subscriber_id='{subscriber_id}'  and recharge_date <= '2026-03-31' GROUP BY subscriber_id", conn)
        
        query2 = pd.read_sql_query(f"SELECT subscriber_id,max(recharge_date) AS Latest_date, count(*) AS n_failed_6m FROM recharges where subscriber_id='{subscriber_id}' and status='failed' and recharge_date <= '2026-03-31' GROUP BY subscriber_id", conn)
    
        query3 = pd.read_sql_query(f"SELECT subscriber_id,max(recharge_date) AS Latest_date, cast(julianday('2026-03-31') - julianday(max(recharge_date)) as integer) AS recency_days FROM recharges where subscriber_id='{subscriber_id}' and status='success' and  recharge_date <= '2026-03-31' GROUP BY subscriber_id ", conn)

        if query1["subscriber_id"].empty:
            query1["subscriber_id"] = query2["subscriber_id"] = query3["subscriber_id"] = subscriber_id
            query1.loc[0, "n_success_6m"] = 0
            query2.loc[0, "n_failed_6m"] = 0
            query3.loc[0, "recency_days"] = 0

        n_success = query1[["subscriber_id", "n_success_6m"]]
        n_failed=query2[["subscriber_id","n_failed_6m"]]
        recency= query3[["subscriber_id","recency_days"]]
        retention_df = df.merge(
            n_success,
            on='subscriber_id',
            how='left'
        ).merge(
            n_failed,
            on='subscriber_id',
            how='left'
        ).merge(
            recency,
            on='subscriber_id',
            how='left'
        )
        
    finally:
        conn.close()

    if df.empty:
        raise ValueError(
            f"Subscriber ID {subscriber_id} not found in database."
        )
    df = retention_df
    df = df.replace({None: np.nan})
    df = df[MODEL_FEATURES]
    return df

"""

def get_features(subscriber_id):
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
    df = merged_df[merged_df["subscriber_id"]==subscriber_id]
    return df[MODEL_FEATURES]

