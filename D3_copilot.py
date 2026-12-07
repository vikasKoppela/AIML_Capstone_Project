import sqlite3
import pandas as pd
from features import build_features, get_features
import joblib
from chromadb.utils import embedding_functions
from D2_rag_policy_assistant import collection
from D1_llm_client import call_llm
import json
from typing import Literal
from pydantic import BaseModel, ValidationError

retention_priority_df = pd.read_csv("outputs/retention_priority.csv")
subscribers_df = pd.read_csv("data/clean/subscribers.csv")
segments_df = pd.read_csv("outputs/segments.csv")

conn = sqlite3.connect("data/tataplay.db")


query1 = pd.read_sql_query(f"SELECT subscriber_id,max(recharge_date) AS Latest_date, count(*) AS n_success_6m FROM recharges where status='success' GROUP BY subscriber_id HAVING Latest_date<'2026-03-31'", conn)
n_success_6m = query1[["subscriber_id", "n_success_6m"]]

query2 = pd.read_sql_query(f"SELECT subscriber_id,max(recharge_date) AS Latest_date, count(*) AS n_failed_6m FROM recharges where status='failed' GROUP BY subscriber_id HAVING Latest_date<'2026-03-31'", conn)
n_failed_6m=query2[["subscriber_id","n_failed_6m"]]

query3 = pd.read_sql_query(f"SELECT subscriber_id,max(recharge_date) AS Latest_date, cast(julianday('2026-03-31') - julianday(max(recharge_date)) as integer) AS recency_days FROM recharges where status='success' GROUP BY subscriber_id ", conn)
recency_days = query3[["subscriber_id","recency_days"]]


retention_df = retention_priority_df.merge(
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

merged_df = retention_df.merge(
    subscribers_df,
    on='subscriber_id',
    how='left'
)

model_df = build_features(merged_df)
print("Retention subscribers dataframe shape:", model_df.shape)

best_model = joblib.load("outputs/churn_model.joblib")

subscribers = retention_priority_df["subscriber_id"].to_list()

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High","Medium","Low"]
    recommended_action: str
    policy_source: str

valid_briefs = []


for sub in subscribers:
    sub_df = get_features(sub)
    tenure_months = sub_df["tenure_months"].iloc[0]
    n_failed = sub_df["n_failed_6m"].iloc[0]
    prob = best_model.predict_proba(sub_df)[0][1]
    prob = float(prob)
    churn_prob = merged_df.loc[merged_df["subscriber_id"] == sub,"churn_probability"].iloc[0]
    segment_name = segments_df.iloc[0]["segment_name"]
    assert round(prob, 4)== round(churn_prob, 4),(
        f"Probability mismatch for {sub}: "
        f"Prob={churn_prob:.6f}, "
        f"Model={prob:.6f}"
    )
    if churn_prob >= 0.40:
        risk_band = "High"

    elif churn_prob >= 0.20:
        risk_band = "Medium"

    else:
        risk_band = "Low"

    query = (f"retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {n_failed} failed recharges")
    results = collection.query(query_texts=[query],n_results=3)
    chunks = []
    for document, metadata in zip(results["documents"][0],results["metadatas"][0]):
        chunks.append({
            "text": document,
            "source": metadata["source"]
        })

    system_message = """
    RETENTION BRIEF
    You are a telecom customer retention assistant. Reply with one JSON object only. Do not include Markdown, explanations, or text outside the JSON object.
    Use only the supplied policy context to determine the recommended action. Do not invent offers or policy rules.

    Return these fields:
    subscriber_id
    risk_band
    recommended_action
    policy_source

    The policy_source must be the actual policy filename.
    """

    policy_context = ""
    for chunk in chunks:
        policy_context += (
            f"[{chunk['source']}]\n"
            f"{chunk['text']}\n"
        )

    user_message = (
        f"FACTS:\n"
        f"subscriber_id: {sub}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {int(tenure_months)}\n"
        f"failed_recharges_6m: {int(n_failed)}\n"
        f"segment: {segment_name}\n"
        f"\n"
        f"POLICY CONTEXT:\n"
        f"{policy_context}"
    )

    response = call_llm(messages=[
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message}
    ]
)
    try:
        # Parse JSON
        response_data = json.loads(response)

        # Validate using Pydantic
        brief = RetentionBrief.model_validate(response_data)

        # Consistency checks
        assert brief.subscriber_id == sub
        assert brief.risk_band == risk_band
        assert brief.policy_source == "retention_offers_policy.txt"
    except (json.JSONDecodeError,ValidationError,AssertionError) as e:
        raise ValueError(f"Invalid retention brief: {e}")

    result = brief.model_dump()
    try:
        valid_briefs.append(result)
        print(f"Successfully generated brief: {sub}")
    except Exception as e:
        print(f"Error processing {sub}: {e}")

print("\nRetention Copilot Summary")
print(f"Valid briefs: {len(valid_briefs)}/15")
results_df = pd.DataFrame(valid_briefs)

# Writing retention briefs into json file
with open("outputs/retention_briefs.jsonl","w") as file:
    for line in valid_briefs:
        file.write(json.dumps(line) + "\n")
print("retention_briefs.jsonl saved successfully")
if not results_df.empty:
    print(results_df.columns.tolist())
    print(results_df.head())
    print("\nRisk band counts:")
    print(results_df["risk_band"].value_counts())
    print("\nRecommended action counts:")
    print(results_df["recommended_action"].value_counts())


conn.close()