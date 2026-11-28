import pandas as pd

subscribers_df = pd.read_csv("data/raw/subscribers.csv")
print("************ Info belongs to Subscriber.csv **************")

print("Shape:",subscribers_df.shape)

print("Data types:\n", subscribers_df.dtypes)

print("Missing value count:\n",subscribers_df.isna().sum())

print("Missing value count Percentage:\n",subscribers_df.isna().mean() * 100)

print("Exact duplicate rows =", subscribers_df.duplicated().sum())

print("Distinct subscriber Ids =", subscribers_df["subscriber_id"].nunique())

print("count of age values outside 10-100:", len(subscribers_df[(subscribers_df["age"]<10) | (subscribers_df["age"]>100)]))

print("distinct raw city spellings =", subscribers_df["city"].nunique())

print("distinct raw auto_renew spellings =", subscribers_df["auto_renew"].nunique())

recharges_df = pd.read_csv("data/raw/recharges.csv")
print("\n************ Info belongs to Recharges.csv **************")

print("Shape:",recharges_df.shape)

print("Data types:\n", recharges_df.dtypes)

print("Missing value count:\n", recharges_df.isna().sum())

print("Missing value count Percentage:\n", recharges_df.isna().mean() * 100)

print("Exact duplicate rows =", recharges_df.duplicated().sum())

print("Distinct recharge Ids =", recharges_df["recharge_id"].nunique())

print("values that are not plain numbers =", pd.to_numeric(recharges_df["amount_inr"], errors="coerce").isna().sum())

print("distinct raw status spellings =", recharges_df["status"].nunique())

print("no of rows whose subscriber_id does not exist in recharges =", len(recharges_df[~recharges_df["subscriber_id"].isin(subscribers_df["subscriber_id"])]))
