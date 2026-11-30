import pandas as pd
import sqlite3
import os

recharges_df = pd.read_csv("data/raw/recharges.csv")
subscribers_df = pd.read_csv("data/raw/subscribers.csv")
subscribers_df = subscribers_df.drop_duplicates()

recharges_df = recharges_df.drop_duplicates()

recharges_df = (recharges_df[recharges_df["subscriber_id"].isin(subscribers_df["subscriber_id"])])

print("Rows after removing duplicates and subscribers not present in subsciber.csv is:", len(recharges_df))

recharges_df["status"] = recharges_df["status"].str.lower()

print(recharges_df["status"].value_counts())

recharges_df["amount_inr"] = pd.to_numeric(recharges_df["amount_inr"], errors="coerce")

non_num_amount = recharges_df["amount_inr"].isna()

print("Rebuld count of non numneric amount:", non_num_amount.sum())

recharge_mapping = subscribers_df.set_index("subscriber_id")["monthly_recharge_inr"]

recharges_df.loc[non_num_amount ,"amount_inr"] = (recharges_df.loc[non_num_amount, "subscriber_id"].map(recharge_mapping))

recharges_df["recharge_date"] = pd.to_datetime(recharges_df["recharge_date"])

print("Data type of recharge_date:", recharges_df["recharge_date"].dtype)

print("Total successful recharge amount INR", recharges_df.loc[recharges_df["status"]=="success", "amount_inr"].sum())

os.makedirs("data/clean/", exist_ok=True)
recharges_df.to_csv("data/clean/recharges.csv", index=False)

print("Successfully cleaned the data and saved in data/clean/recharges.csv")

plans_df = pd.read_csv("data/raw/plans.csv")

plans_df.to_csv("data/clean/plans.csv", index=False)

print("Successfully copied plans data into data/clean/plans.csv")

conn = sqlite3.connect('data/tataplay.db')

recharges_df.to_sql(
    'recharges',
    conn,
    if_exists='replace',
    index=False
)

plans_df.to_sql(
    'plans',
    conn,
    if_exists='replace',
    index=False
)

tables = pd.read_sql_query(
    "SELECT name FROM sqlite_master WHERE type='table'",
    conn
)

print(tables)