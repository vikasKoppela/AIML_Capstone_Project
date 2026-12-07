import pandas as pd
import numpy as np
import sqlite3
import os

subscribers_df = pd.read_csv("data/raw/subscribers.csv")
recharges_df = pd.read_csv("data/raw/recharges.csv")

os.makedirs("data/clean/", exist_ok=True)

conn = sqlite3.connect('data/tataplay.db')

print("************ Info belongs to Subscriber.csv **************")

print("Shape:",subscribers_df.shape)

print("\nData types:\n", subscribers_df.dtypes)

print("\nMissing value count:\n",subscribers_df.isna().sum())

print("\nMissing value count Percentage:\n",subscribers_df.isna().mean() * 100)

print("\nExact duplicate rows =", subscribers_df.duplicated().sum())

print("Distinct subscriber Ids =", subscribers_df["subscriber_id"].nunique())

print("Blank age values:", subscribers_df["age"].isna().sum())

print("count of age values outside 10-100:", len(subscribers_df[(subscribers_df["age"]<10) | (subscribers_df["age"]>100)]))

print("Blank payment_mode values:", subscribers_df["payment_mode"].isna().sum())

print("distinct raw city spellings =", subscribers_df["city"].nunique())

print("distinct raw auto_renew spellings =", subscribers_df["auto_renew"].nunique())

print("Blank next_cycle_recharge_inr values:", subscribers_df["next_cycle_recharge_inr"].isna().sum())

print("\n************ Info belongs to Recharges.csv **************")

print("Shape:",recharges_df.shape)

print("\nData types:\n", recharges_df.dtypes)

print("\nMissing value count:\n", recharges_df.isna().sum())

print("\nMissing value count Percentage:\n", recharges_df.isna().mean() * 100)

print("\nExact duplicate rows =", recharges_df.duplicated().sum())

print("Distinct recharge Ids =", recharges_df["recharge_id"].nunique())

print("values that are not plain numbers =", pd.to_numeric(recharges_df["amount_inr"], errors="coerce").isna().sum())

print("distinct raw status spellings =", recharges_df["status"].nunique())

print("no of rows whose subscriber_id does not exist in recharges =", len(recharges_df[~recharges_df["subscriber_id"].isin(subscribers_df["subscriber_id"])]))

########################################################################################################
# Cleaning subscribers ...

print("\n\n************ cleaning subscribers.csv **************")
subscriber_df = subscribers_df.drop_duplicates()
print("Subscribers shape after removing exact duplicate rows:", subscriber_df.shape)

city_mapping = {
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata",
    "new delhi": "Delhi",
    "delhi": "Delhi",
    "chennai": "Chennai",
    "madras": "Chennai"
}
subscriber_df["city"] = subscriber_df["city"].str.strip().str.lower().map(city_mapping)
print("",subscriber_df["city"].value_counts())

renew_mapping = {
    "y": "Yes",
    "yes": "Yes",
    "n": "No",
    "no": "No"
}
subscriber_df["auto_renew"] = subscriber_df["auto_renew"].str.strip().str.lower().map(renew_mapping)
print(subscriber_df["auto_renew"].value_counts())

subscriber_df["age"] = subscriber_df["age"].mask((subscriber_df["age"]<10) | (subscriber_df["age"]>100), np.nan)
print("missing age count =", subscriber_df["age"].isna().sum())
print("missing payment mode count =", subscriber_df["payment_mode"].isna().sum())
churn_sub = len(subscriber_df[subscriber_df["churned"]==1])
print("Churned subscribers = ", churn_sub )
print("Churned subscribers percentage =", round(churn_sub*100/len(subscriber_df),2) , "%")

subscriber_df.to_csv("data/clean/subscribers.csv", index=False)

print("Successfully cleaned the data and saved in data/clean/subscribers.csv")

# storing subscribers table into tataplay.db
subscriber_df.to_sql('subscribers', conn, if_exists='replace',index=False)

###########################################################################################################

# Cleaning Recharges ...

print("\n\n************ cleaning recharges.csv **************")
recharges_df = recharges_df.drop_duplicates()

recharges_df = (recharges_df[recharges_df["subscriber_id"].isin(subscriber_df["subscriber_id"])])

print("Rows after removing duplicates and subscribers not present in subsciber.csv is:", len(recharges_df))

recharges_df["status"] = recharges_df["status"].str.lower()

print(recharges_df["status"].value_counts())

recharges_df["amount_inr"] = pd.to_numeric(recharges_df["amount_inr"], errors="coerce")

non_num_amount = recharges_df["amount_inr"].isna()

print("Rebuild count of non numneric amount:", non_num_amount.sum())

recharge_mapping = subscriber_df.set_index("subscriber_id")["monthly_recharge_inr"]

recharges_df.loc[non_num_amount ,"amount_inr"] = (recharges_df.loc[non_num_amount, "subscriber_id"].map(recharge_mapping))

recharges_df["recharge_date"] = pd.to_datetime(recharges_df["recharge_date"])

print("Data type of recharge_date:", recharges_df["recharge_date"].dtype)

print("Total successful recharge amount INR", recharges_df.loc[recharges_df["status"]=="success", "amount_inr"].sum())

recharges_df.to_csv("data/clean/recharges.csv", index=False)

print("Successfully cleaned the data and saved in data/clean/recharges.csv")

plans_df = pd.read_csv("data/raw/plans.csv")

plans_df.to_csv("data/clean/plans.csv", index=False)

print("Successfully copied plans data into data/clean/plans.csv")

recharges_df.to_sql('recharges',conn, if_exists='replace', index=False)

plans_df.to_sql('plans',conn, if_exists='replace', index=False)

tables = pd.read_sql_query(
    "SELECT name FROM sqlite_master WHERE type='table'",
    conn
)

print(tables)

revenue_df = (
    recharges_df[
        recharges_df['status'] == 'success'
    ]
    .merge(
        subscriber_df[['subscriber_id', 'plan_id']],
        on='subscriber_id',
        how='inner'
    )
    .merge(
        plans_df[['plan_id', 'plan_name']],
        on='plan_id',
        how='inner'
    )
    .groupby('plan_name')
    .agg(
        total_revenue=('amount_inr', 'sum'),
        avg_recharge=('amount_inr', 'mean'),
        unique_subscribers=('subscriber_id', 'nunique')
    )
    .reset_index()
)

revenue_df['avg_recharge'] = revenue_df['avg_recharge'].round(2)

revenue_df = revenue_df.sort_values(
    by='total_revenue',
    ascending=False
)


with open('data/sql/queries.sql', 'r') as f:
    sql_content = f.read()

queries = [query.strip()
    for query in sql_content.split(';')
    if query.strip()
]

q1_df = pd.read_sql_query(queries[0], conn)

q2_df = pd.read_sql_query(queries[1], conn)

q3a_df = pd.read_sql_query(queries[2], conn)

q3b_df = pd.read_sql_query(queries[3], conn)

q3c_df = pd.read_sql_query(queries[4], conn)

q4_df = pd.read_sql_query(queries[5], conn)

print("\nQ1 - Revenue by plan\n", q1_df)
print("Revenue calculated from pandas group for validation (Premium)\n", revenue_df[revenue_df["plan_name"]=="Premium"])
print("\nQ2 - Never successfully recharged\n", q2_df)

print("\nQ3 - City-wise ranking\n",q3a_df)

print("\nper city, how many subscribers have RANK() = 1:\n", q3b_df)

print("\nFor Kolkata the first four rows:\n", q3c_df)

print("\nQ4 - Running total\n", q4_df)

conn.close()