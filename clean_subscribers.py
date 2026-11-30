import pandas as pd
import numpy as np
import sqlite3
import os

subscriber_df = pd.read_csv("data/raw/subscribers.csv")

subscriber_df = subscriber_df.drop_duplicates()
print("Shape after removing exact duplicate rows:", subscriber_df.shape)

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
print(subscriber_df["city"].value_counts())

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
print("Churned subscribers = ", len(subscriber_df[subscriber_df["churned"]==1]))

os.makedirs("data/clean/", exist_ok=True)
subscriber_df.to_csv("data/clean/subscribers.csv", index=False)

print("Successfully cleaned the data and saved in data/clean/subscribers.csv")

conn = sqlite3.connect('data/tataplay.db')

subscriber_df.to_sql(
    'subscribers',
    conn,
    if_exists='replace',
    index=False
)